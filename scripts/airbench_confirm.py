"""Confirmatory run v3: exact polar factor, four NS steps, and QR against the polar factor.

Pre-registered in EXPERIMENT_PLAN.md section 6 before any test result of v2 was
read. The v2 validation ablation suggested that the exact polar factor
(power alpha=0) and four Newton–Schulz steps may beat Keller's three steps, but
the v2 test phase contains neither. This script tests those leads on the test
set with fresh seeds, and compares QR with the exact polar factor directly.

It lives outside airbench/ on purpose: airbench/run.py fingerprints that
package, and v2 must stay resumable with an unchanged fingerprint. Training,
data, timing and record format are reused from airbench/engine.py and
airbench/protocol.py without modification.

  python scripts/airbench_confirm.py search2 --out runs/airbench-v3 --data cifar10
  python scripts/airbench_confirm.py confirm --out runs/airbench-v3 --data cifar10
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import statistics as stats
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from airbench.protocol import GRID, cfg, key, records, save  # noqa: E402
from airbench.run import fingerprint  # noqa: E402

# confirm2 (EXPERIMENT_PLAN.md section 7) is an independent replication of the
# one contrast that v3 left unresolved, on seeds that no earlier phase used.
SEEDS = {"search2": list(range(10)), "confirm": list(range(200, 250)),
         "confirm2": list(range(250, 400))}
# Candidates whose learning rate was never searched in v2.
CANDIDATES = {"keller4": dict(method="keller", steps=4), "polar": dict(method="power", alpha=0.0)}
# QR learning rate selected on validation in v2 (runs/airbench-v2/search/selected.json).
QR_SELECTED_LR = 0.18
FIXED_LR = 0.24


def candidate(name: str, lr: float) -> dict:
    kwargs = dict(CANDIDATES[name])
    return cfg(kwargs.pop("method"), lr, **kwargs)


def design(phase: str, selected: dict | None = None) -> list[dict]:
    if phase == "search2":
        return [candidate(name, lr) for name in CANDIDATES for lr in GRID]
    if phase == "confirm":
        if not selected or set(selected) != set(CANDIDATES):
            raise ValueError("confirm needs a complete search2")
        jobs = [cfg("keller", FIXED_LR), candidate("keller4", FIXED_LR),
                candidate("polar", FIXED_LR), cfg("qr", FIXED_LR)]
        for extra in (*selected.values(), cfg("qr", QR_SELECTED_LR)):
            if extra not in jobs:
                jobs.append(extra)
        return jobs
    if phase == "confirm2":
        return [cfg("keller", FIXED_LR), candidate("polar", FIXED_LR)]
    raise ValueError(phase)


def select(root: Path) -> dict:
    """Highest mean validation TTA per candidate; ties keep the first grid entry."""
    _, data = records(root, "search2")
    chosen = {}
    for name in CANDIDATES:
        best = None
        for lr in GRID:
            c = candidate(name, lr)
            score = stats.mean(r["tta"] for r in data[key(c)].values())
            if best is None or score > best[0]:
                best = (score, c)
        chosen[name] = best[1]
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["plan", *SEEDS])
    parser.add_argument("--out", type=Path, default=Path("runs/airbench-v3"))
    parser.add_argument("--data", default="cifar10")
    args = parser.parse_args()
    phase, root = args.phase, args.out
    if phase == "plan":
        print("search2:", len(design("search2")), "configs x", len(SEEDS["search2"]), "seeds, validation")
        print("confirm: 5 to 7 configs x", len(SEEDS["confirm"]), "seeds, test")
        print("confirm2:", len(design("confirm2")), "configs x", len(SEEDS["confirm2"]), "seeds, test")
        return

    import torch
    import torchvision
    from airbench.engine import fit, loaders, ref, subset

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("use a BF16-capable CUDA GPU")
    code = hashlib.sha256((fingerprint() + hashlib.sha256(Path(__file__).read_bytes()).hexdigest()).encode()).hexdigest()
    env = dict(compiled=True, data=str(Path(args.data).resolve()), torch=str(torch.__version__),
               vision=str(torchvision.__version__), cuda=torch.version.cuda,
               gpu=torch.cuda.get_device_name(), python=platform.python_version(), code=code)
    root.mkdir(parents=True, exist_ok=True)
    run_env = root / "environment.json"
    if run_env.exists():
        if json.loads(run_env.read_text()) != env:
            parser.error("incompatible environment, code or options; use a new output root")
    else:
        save(run_env, env)

    selected = None
    if phase == "confirm":
        if not (root / "search2" / "selected.json").is_file():
            parser.error("complete search2 on this root before confirm")
        selected = select(root)
        if json.loads((root / "search2" / "selected.json").read_text()) != selected:
            parser.error("selection changed; verify search2 records")
    jobs = design(phase, selected)
    seeds = SEEDS[phase]
    folder = root / phase
    folder.mkdir(parents=True, exist_ok=True)
    manifest = dict(env, phase=phase, jobs=jobs, seeds=seeds, selected=selected)
    path = folder / "manifest.json"
    if path.exists():
        if json.loads(path.read_text()) != manifest:
            parser.error("manifest mismatch; use a new output root")
    else:
        save(path, manifest)

    todo = [(c, seed, folder / f"{key(c)}-{seed}.json") for seed in seeds for c in jobs]
    todo = [(c, s, f) for c, s, f in todo if not f.exists()]
    if todo:
        train, check = loaders(args.data, phase != "search2")
        model = ref.CifarNet().cuda().to(memory_format=torch.channels_last)
        model.compile(mode="max-autotune")
        warmed = set()
        for i, (c, seed, f) in enumerate(todo, 1):
            # Same warm-up rule as airbench/run.py: training samples only.
            signature = (c["direction"]["method"], c["direction"].get("steps"))
            if signature not in warmed:
                small = subset(train, slice(0, 6000), True)
                fit(model, small, subset(train, slice(0, 2000)), c, 12345, True, False, epochs=4)
                del small
                warmed.add(signature)
            row = fit(model, train, check, c, seed, True, False)
            save(f, row)
            print(f"{phase} {i}/{len(todo)} seed={seed} {c} TTA={row['tta']:.4f} "
                  f"train={row['train_s']:.3f}s", flush=True)
    records(root, phase)
    if phase == "search2":
        chosen = select(root)
        save(folder / "selected.json", chosen)
        for name, c in chosen.items():
            print("selected:", name, c["lr"],
                  "(grid boundary)" if c["lr"] in (min(GRID), max(GRID)) else "")
    print("complete:", folder)


if __name__ == "__main__":
    main()
