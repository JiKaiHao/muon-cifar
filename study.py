"""CIFAR-10 validation search and independent final retraining. See STUDY.md."""
import argparse
import copy
import itertools
import json
import math
import statistics
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from data import CIFAR10
from models import resnet18_cifar
from muon_opt.directions import METHODS
from train import (OPT_DEFAULTS, apply_lr, build_optimizer, evaluate, learning_rate,
                   set_seed, train_one_epoch)


def split(dataset, seed=2026):
    rng = torch.Generator().manual_seed(seed)
    train, val = [], []
    for label in range(10):
        idx = (dataset.labels == label).nonzero().flatten()
        idx = idx[torch.randperm(len(idx), generator=rng)]
        n = len(idx) // 10
        val.extend(idx[:n].tolist())
        train.extend(idx[n:].tolist())
    clean = copy.copy(dataset)
    clean.augment = False
    return Subset(dataset, train), Subset(clean, val)


def run(cfg, seed, datasets, device, workers, out, smoke=False):
    result = out / "result.json"
    if result.exists():
        saved = json.loads(result.read_text())
        if saved["config"] != cfg or saved["run"]["seed"] != seed:
            raise ValueError(f"configuration mismatch in {out}")
        return saved["run"]
    set_seed(seed)
    if out.exists():
        # Archive an interrupted run before restarting that seed.
        out.rename(out.with_name(f"{out.name}.partial-{time.time_ns()}"))
    model = resnet18_cifar().to(device)
    args = argparse.Namespace(**cfg)
    opt = build_optimizer(model, args)
    if args.optimizer == "muon":
        opt.param_groups[0].update(method=args.method, mix=args.mix, alpha=args.alpha,
                                   metrics_every=args.metrics_every)
    lrs = [g["lr"] for g in opt.param_groups]
    opts = dict(num_workers=workers, pin_memory=device.type == "cuda")
    train, evaluation = datasets
    loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, drop_last=True,
                        generator=torch.Generator().manual_seed(seed), **opts)
    if not len(loader):
        raise ValueError("batch size exceeds training set")
    if smoke:
        evaluation = Subset(evaluation, range(min(8, len(evaluation))))
    check = DataLoader(evaluation, batch_size=128, **opts)
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.json").write_text(json.dumps(dict(cfg, seed=seed, device=str(device),
                                                     workers=workers, torch_version=str(torch.__version__)), indent=2))
    total = 0
    with (out / "history.jsonl").open("w") as log:
        for e in range(args.epochs):
            apply_lr(opt, lrs, learning_rate(e, args.epochs, args.warmup, 1.0))
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start = time.perf_counter()
            loss, acc = train_one_epoch(model, loader, opt, device, int(smoke))
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            seconds = time.perf_counter() - start
            total += seconds
            if not math.isfinite(loss):
                raise FloatingPointError(f"nonfinite loss in {out}")
            row = dict(epoch=e+1, lr=opt.param_groups[0]["lr"], train_loss=loss,
                       train_acc=acc, train_seconds=seconds)
            if args.optimizer == "muon":
                row.update(opt.pop_metrics())
            if args.phase != "final" or e+1 == args.epochs:
                key = "test" if args.phase == "final" else "val"
                vloss, score = evaluate(model, check, device)
                row[key+"_loss"], row[key+"_acc"] = vloss, score
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            print(out, row, flush=True)
    if args.phase == "final":
        torch.save(model.state_dict(), out / "last.pt")
    record = dict(seed=seed, accuracy=score, train_seconds=total)
    temp = out / "result.tmp"
    temp.write_text(json.dumps(dict(config=cfg, run=record)))
    temp.replace(result)
    return record


def configs(a):
    for method in a.methods:
        name = method if method in ("sgd", "adamw") else "muon"
        defaults = OPT_DEFAULTS[name]
        rates = getattr(a, name+"_lrs")
        momentums = a.momenta if name == "muon" else [defaults["momentum"]]
        for lr, beta in itertools.product(rates, momentums):
            yield dict(phase=a.phase, method=method, optimizer=name, lr=lr, momentum=beta,
                       weight_decay=defaults["weight_decay"], aux_lr=a.aux_lr,
                       ns_steps=a.ns_steps, adjust_lr="match_rms_adamw", mix=a.mix,
                       alpha=a.alpha, batch_size=a.batch_size, epochs=a.epochs,
                       warmup=min(5, a.epochs//5), metrics_every=a.metrics_every,
                       split_seed=a.split_seed)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["plan", "smoke", "search", "final"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--selected", type=Path)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--methods", nargs="+", choices=(*METHODS, "sgd", "adamw"),
                   default=["sgd", "adamw", "shape", "rms", "qr", "fixed", "adaptive", "momentum"])
    p.add_argument("--seeds", type=int, nargs="+")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--data", default="data")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--split-seed", type=int, default=2026)
    p.add_argument("--metrics-every", type=int, default=0)
    p.add_argument("--muon-lrs", nargs="+", type=float, default=[0.0003, 0.001, 0.003])
    p.add_argument("--adamw-lrs", nargs="+", type=float, default=[0.0003, 0.001, 0.003])
    p.add_argument("--sgd-lrs", nargs="+", type=float, default=[0.03, 0.1, 0.3])
    p.add_argument("--momenta", nargs="+", type=float, default=[0.95])
    p.add_argument("--aux-lr", type=float, default=0.001)
    p.add_argument("--ns-steps", type=int, default=5)
    p.add_argument("--mix", type=float, default=0.25)
    p.add_argument("--alpha", type=float, default=0.5)
    a = p.parse_args()
    if not (0 <= a.mix <= 1 and 0 <= a.alpha <= 1 and a.metrics_every >= 0
            and a.ns_steps >= 0 and a.epochs > 0 and a.batch_size > 0
            and all(0 <= b < 1 for b in a.momenta)
            and all(math.isfinite(v) and v > 0 for v in
                    a.muon_lrs+a.adamw_lrs+a.sgd_lrs+[a.aux_lr])):
        p.error("invalid optimizer or budget settings")
    final = a.phase == "final"
    seeds = a.seeds or ([10, 11, 12] if final else [0])
    if len(set(seeds)) != len(seeds):
        p.error("duplicate seeds")
    if final:
        if not a.selected:
            p.error("final requires --selected from search")
        selected = json.loads(a.selected.read_text())
        if not selected or any(c["phase"] != "search" for c in selected.values()):
            p.error("expected selected.json from search")
        jobs = [dict(c, phase="final", metrics_every=0) for c in selected.values()]
    else:
        jobs = list(configs(a))
    if a.phase == "plan":
        print(json.dumps(jobs, indent=2), "runs:", len(jobs)*len(seeds))
        return
    if a.phase == "smoke":
        jobs = [dict(next(c for c in jobs if c["method"] == m), epochs=1, warmup=0,
                     metrics_every=1, batch_size=4) for m in a.methods]
    manifest = a.out / "manifest.json"
    plan = dict(jobs=jobs, seeds=seeds, data=str(Path(a.data).resolve()),
                workers=a.workers, device=a.device)
    if a.resume:
        if json.loads(manifest.read_text()) != plan:
            p.error("resume requires the original plan")
    else:
        a.out.mkdir(parents=True, exist_ok=False)
        manifest.write_text(json.dumps(plan, indent=2))
    full = CIFAR10(a.data, train=True, augment=True)
    datasets = (full, CIFAR10(a.data, train=False, augment=False)) if final else split(full, a.split_seed)
    best, summary = {}, []
    for i, cfg in enumerate(jobs):
        method = cfg["method"]
        runs = [run(cfg, seed, datasets, torch.device(a.device), a.workers,
                    a.out / f"{i:03d}_{method}_s{seed}", a.phase == "smoke") for seed in seeds]
        scores = [r["accuracy"] for r in runs]
        item = dict(config=cfg, runs=runs, mean=statistics.mean(scores),
                    std=statistics.stdev(scores) if len(scores)>1 else None)
        summary.append(item)
        if method not in best or item["mean"] > best[method]["mean"]:
            best[method] = item
        (a.out / "summary.json").write_text(json.dumps(summary, indent=2))
    if a.phase == "search":
        (a.out / "selected.json").write_text(json.dumps({m:v["config"] for m,v in best.items()}, indent=2))


if __name__ == "__main__":
    main()
