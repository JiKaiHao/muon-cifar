"""Finding 2 supplement (v5): updates without orthogonalization on the v3 test seeds.

Added after the v2-v4 results were known, so it is exploratory and not part of
the pre-registered plan. It puts the non-orthogonalized filter updates on the
same 50 test seeds (200-249) as the QR / Newton-Schulz / exact-polar comparison
of runs/airbench-v3, so that all six can be read in one table:

  fixed, mix=1   momentum direction at the norm of Muon's update, LR 0.24
  sgd            filters only, validation-selected LR 1e-3 (v2 search)
  adamw          filters only, validation-selected LR 3e-3 (v2 search)
  keller         original Muon again, as a reproducibility check against v3

  python scripts/airbench_f2.py --out runs/airbench-v5 --data cifar10
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from airbench.protocol import cfg, key, records, save  # noqa: E402
from airbench.run import fingerprint  # noqa: E402

PHASE = "f2"
SEEDS = list(range(200, 250))
JOBS = [cfg("keller", 0.24), cfg("fixed", 0.24, mix=1.0), cfg("sgd", 1e-3), cfg("adamw", 3e-3)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/airbench-v5"))
    parser.add_argument("--data", default="cifar10")
    args = parser.parse_args()
    root = args.out

    import torch
    import torchvision
    from airbench.engine import fit, loaders, ref, subset

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("use a BF16-capable CUDA GPU")
    code = hashlib.sha256((fingerprint() + hashlib.sha256(Path(__file__).read_bytes()).hexdigest()).encode()).hexdigest()
    env = dict(compiled=True, data=str(Path(args.data).resolve()), torch=str(torch.__version__),
               vision=str(torchvision.__version__), cuda=torch.version.cuda,
               gpu=torch.cuda.get_device_name(), python=platform.python_version(), code=code)
    folder = root / PHASE
    folder.mkdir(parents=True, exist_ok=True)
    manifest = dict(env, phase=PHASE, jobs=JOBS, seeds=SEEDS, selected=None)
    path = folder / "manifest.json"
    if path.exists():
        if json.loads(path.read_text()) != manifest:
            parser.error("manifest mismatch; use a new output root")
    else:
        save(root / "environment.json", env)
        save(path, manifest)

    todo = [(c, seed, folder / f"{key(c)}-{seed}.json") for seed in SEEDS for c in JOBS]
    todo = [(c, s, f) for c, s, f in todo if not f.exists()]
    if todo:
        train, check = loaders(args.data, True)
        model = ref.CifarNet().cuda().to(memory_format=torch.channels_last)
        model.compile(mode="max-autotune")
        warmed = set()
        for i, (c, seed, f) in enumerate(todo, 1):
            signature = (c["direction"]["method"], c["direction"].get("steps"))
            if signature not in warmed:  # warm-up on training samples only, as in airbench/run.py
                small = subset(train, slice(0, 6000), True)
                fit(model, small, subset(train, slice(0, 2000)), c, 12345, True, False, epochs=4)
                del small
                warmed.add(signature)
            row = fit(model, train, check, c, seed, True, False)
            save(f, row)
            print(f"{PHASE} {i}/{len(todo)} seed={seed} {c} TTA={row['tta']:.4f} "
                  f"train={row['train_s']:.3f}s", flush=True)
    records(root, PHASE)
    print("complete:", folder)


if __name__ == "__main__":
    main()
