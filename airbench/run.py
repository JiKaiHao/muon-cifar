"""Run from repository root with python -m airbench.run ..."""
import argparse
import hashlib
import json
import platform
from pathlib import Path

from .protocol import SEEDS, design, key, records, save, select, tables


def fingerprint():
    paths = sorted(Path(__file__).parent.glob("*.py")) + [Path("muon_opt/directions.py")]
    return hashlib.sha256(b"".join(p.read_bytes() for p in paths)).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["plan", "report", *SEEDS])
    p.add_argument("--out", type=Path, default=Path("runs/airbench"))
    p.add_argument("--data", default="cifar10")
    p.add_argument("--power", action="store_true", help="include expensive exact SVD control")
    p.add_argument("--eager", action="store_true", help="disable torch.compile for all methods")
    args = p.parse_args()
    phase, root = args.phase, args.out
    if phase == "plan":
        for name in ("smoke", "search", "ablate", "diagnose"):
            jobs = design(name, args.power)
            print(name, len(jobs), "configs x", len(SEEDS[name]), "seeds")
        print("final:", 7+int(args.power), "to", 12+2*int(args.power), "configs x",
              len(SEEDS["final"]), "seeds")
        return
    if phase == "report":
        if not any((root/d/"manifest.json").exists() for d in ("search", "ablate", "final")):
            p.error("no results here")
        (root/"TABLES.md").write_text(tables(root), encoding="utf8")
        print(root/"TABLES.md")
        return

    import torch
    import torchvision
    from .engine import fit, loaders, ref, subset

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        p.error("use a BF16-capable CUDA GPU; for CPU testing run python -m unittest test_airbench")
    env = dict(power=args.power, compiled=not args.eager, data=str(Path(args.data).resolve()),
               torch=str(torch.__version__), vision=str(torchvision.__version__),
               cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(), python=platform.python_version(),
               code=fingerprint())
    root.mkdir(parents=True, exist_ok=True)
    run_env = root/"environment.json"
    if run_env.exists():
        if json.loads(run_env.read_text()) != env:
            p.error("incompatible environment, code or options; use a new output root")
    else:
        save(run_env, env)
    selected = None
    if phase == "final":
        if not (root/"search"/"selected.json").is_file():
            p.error("complete search on this root before final")
        search = json.loads((root/"search"/"manifest.json").read_text())
        if any(search[k] != v for k,v in env.items()):
            p.error("search and final settings differ")
        selected = select(root)
        if json.loads((root/"search"/"selected.json").read_text()) != selected:
            p.error("selection changed; verify search records")
    jobs = design(phase, args.power, selected)
    seeds = SEEDS[phase]
    folder = root/phase
    folder.mkdir(parents=True, exist_ok=True)
    manifest = dict(env, phase=phase, jobs=jobs, seeds=seeds, selected=selected)
    path = folder/"manifest.json"
    if path.exists():
        if json.loads(path.read_text()) != manifest:
            p.error("manifest mismatch; use a new output root")
    else:
        save(path, manifest)

    todo = [(c, seed, folder/f"{key(c)}-{seed}.json") for seed in seeds for c in jobs]
    todo = [(c,s,f) for c,s,f in todo if not f.exists()]
    if todo:
        train, check = loaders(args.data, phase == "final")
        model = ref.CifarNet().cuda().to(memory_format=torch.channels_last)
        if not args.eager:
            model.compile(mode="max-autotune")
        warmed = set()
        for i, (c,seed,f) in enumerate(todo, 1):
            # Use only training samples for compilation. Exercise both bias modes.
            signature = (c["direction"]["method"], c["direction"].get("steps"))
            if signature not in warmed and phase != "smoke":
                small = subset(train, slice(0, 6000), True)
                fit(model, small, subset(train, slice(0, 2000)), c, 12345,
                    not args.eager, phase == "diagnose", epochs=4)
                del small
                warmed.add(signature)
            row = fit(model, train, check, c, seed, not args.eager, phase == "diagnose")
            save(f, row)
            print(f"{phase} {i}/{len(todo)} seed={seed} {c} TTA={row['tta']:.4f} "
                  f"train={row['train_s']:.3f}s", flush=True)
    records(root, phase)
    if phase == "search":
        chosen = select(root)
        save(folder/"selected.json", chosen)
        for m,c in chosen.items():
            rates = [j["lr"] for j in jobs if j["direction"]["method"] == m]
            if c["lr"] in (min(rates),max(rates)):
                print("WARNING: best LR on grid boundary:", m, c["lr"])
    print("complete:", folder)


if __name__ == "__main__":
    main()
