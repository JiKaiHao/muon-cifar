"""Frozen grids and reporting. Pure Python; works without CUDA or torch."""
import hashlib
import json
import statistics as stats

PRIMARY = ("keller", "rms", "qr", "fixed", "adaptive", "sgd", "adamw")
GRID = (.12, .18, .24, .30, .36)
# Protocol v2 (see EXPERIMENT_PLAN.md, section 5). The v1 validation run showed
# that three seeds cannot resolve differences of a few tenths of a point, and
# that the v1 SGD grid ended at its best value. Seeds were increased and the two
# baseline grids recentred using validation data only, before any test run.
RATES = {"sgd": (.0003, .001, .003, .01, .03),
         "adamw": (.001, .002, .003, .005, .01)}
SEEDS = {"smoke": [999], "search": list(range(10)), "ablate": list(range(20)),
         "diagnose": [0, 1, 2], "final": list(range(100, 150))}


def cfg(method, lr=.24, **kwargs):
    d = {"method": method}
    if method in ("keller", "rms", "fixed", "adaptive"):
        d["steps"] = 3
    if method in ("fixed", "adaptive"):
        d["mix"] = .25
    if method == "power":
        d["alpha"] = .5
    d.update(kwargs)
    return dict(direction=d, lr=lr)


def design(phase, power=False, selected=None):
    methods = PRIMARY + (("power",) if power else ())
    if phase == "search":
        return [cfg(m, lr) for m in methods for lr in RATES.get(m, GRID)]
    if phase == "ablate":
        return ([cfg(m, steps=k) for m in ("keller", "rms") for k in (1, 2, 3, 4, 5, 7)]
                + [cfg("fixed", mix=v) for v in (0., .05, .1, .25, .5, .75, 1.)]
                + [cfg("adaptive", mix=v) for v in (.1, .25, .5, .75, 1.)]
                + ([cfg("power", alpha=v) for v in (0., .25, .5, .75, 1.)] if power else []))
    if phase == "final":
        if not selected or set(selected) != set(methods):
            raise ValueError("final needs complete matching search")
        jobs = [cfg(m) for m in methods if m not in RATES]
        for m in methods:
            c = selected[m]
            if c not in [cfg(m, lr) for lr in RATES.get(m, GRID)]:
                raise ValueError("selected config outside grid")
            if c not in jobs:
                jobs.append(c)
        return jobs
    if phase == "diagnose":
        return [cfg(m) for m in methods if m not in RATES]
    if phase == "smoke":
        return [cfg(m, RATES.get(m, GRID)[2]) for m in methods]
    raise ValueError(phase)


def key(c):
    return hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest()[:16]


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n", encoding="utf8")
    tmp.replace(path)


def records(root, phase):
    folder = root / phase
    manifest = json.loads((folder / "manifest.json").read_text())
    data = {}
    for c in manifest["jobs"]:
        rows = {}
        for seed in manifest["seeds"]:
            f = folder / f"{key(c)}-{seed}.json"
            if not f.exists():
                raise ValueError(f"incomplete {phase}: {f}")
            row = json.loads(f.read_text())
            if row["config"] != c or row["seed"] != seed:
                raise ValueError(f"mismatched record {f}")
            rows[seed] = row
        data[key(c)] = rows
    return manifest, data


def select(root):
    meta, data = records(root, "search")
    selected, scores = {}, {}
    for c in meta["jobs"]:
        m = c["direction"]["method"]
        score = stats.mean(r["tta"] for r in data[key(c)].values())
        if m not in scores or score > scores[m]:
            scores[m], selected[m] = score, c
    return selected


def label(c):
    d = c["direction"]
    return " ".join([d["method"]] + [f"{k}={v}" for k,v in d.items() if k != "method"])


def row_text(c, rows, baseline):
    def mean_sd(values):
        return f"{stats.mean(values):.3f} ± {stats.stdev(values):.3f}"
    tta = [100*r["tta"] for r in rows.values()]
    plain = [100*r["plain"] for r in rows.values()]
    delta = [100*(r["tta"] - baseline[s]["tta"]) for s,r in rows.items()]
    secs = stats.median(r["train_s"] for r in rows.values())
    return (f"| {label(c)} | {c['lr']:g} | {len(rows)} | {mean_sd(plain)} | "
            f"{mean_sd(tta)} | {mean_sd(delta)} | {secs:.3f} |")


def tables(root=None, power=False):
    chunks = ["# CifarNet / CIFAR-10", "准确率为百分数，配对差为百分点。均值 ± 样本标准差，时间为训练中位数。"]
    if root is None:
        chunks.append("计划模板，破折号表示待测，power 行仅在 --power 时执行。n 为计划种子数。")
    for phase, title in [("final", "表 1A　原学习率，测试集"), ("final", "表 1B　各自选参，测试集"),
                         ("ablate", "表 2　机制消融，验证集"), ("search", "附表　学习率搜索，验证集")]:
        tuned = "1B" in title
        chunks.append("## "+title)
        if root is not None:
            if not (root/phase/"manifest.json").exists():
                chunks.append("未运行")
                continue
            meta, data = records(root, phase)
            power = meta["power"]
            jobs = meta["jobs"]
            if phase == "final":
                jobs = list(meta["selected"].values()) if tuned else [
                    cfg(m) for m in meta["selected"] if m not in RATES]
            base = meta["selected"]["keller"] if tuned else cfg("keller")
            baseline = data[key(base)]
        elif phase == "final":
            jobs = [cfg(m) for m in PRIMARY + (("power",) if power else ()) if tuned or m not in RATES]
        else:
            jobs = design(phase, power)
        lines = ["| 方法 | LR | n | 普通准确率 | TTA 准确率 | Δ vs Keller | 训练秒 |",
                 "|---|---:|---:|---:|---:|---:|---:|"]
        for c in jobs:
            if root is None:
                lr = "待选" if tuned else f"{c['lr']:g}"
                lines.append(f"| {label(c)} | {lr} | {len(SEEDS[phase])} | — | — | — | — |")
            else:
                lines.append(row_text(c, data[key(c)], baseline))
        chunks.append("\n".join(lines))
    if root is None or (root/"diagnose"/"manifest.json").exists():
        lines = ["| 方法 | RMS | 归一化正交残差 | 与动量的余弦 | 混合比例 |",
                 "|---|---:|---:|---:|---:|"]
        if root is None:
            for c in design("diagnose", power):
                lines.append(f"| {label(c)} | — | — | — | — |")
        else:
            meta, data = records(root, "diagnose")
            for c in meta["jobs"]:
                values = [layer for row in data[key(c)].values() for layer in row["layer_means"]]
                cells = [f"{stats.mean(col):.5f}" for col in zip(*values)]
                if c["direction"]["method"] not in ("fixed", "adaptive"):
                    cells[-1] = "—"
                lines.append(f"| {label(c)} | " + " | ".join(cells) + " |")
        chunks.extend(["## 诊断附表　验证种子、六层和全部更新等权平均", "\n".join(lines)])
    return "\n\n".join(chunks)+"\n"
