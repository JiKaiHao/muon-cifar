"""Inferential statistics for an airbench output root.

airbench/protocol.py reports mean ± sd of the paired difference. That is a
description, not a test: with four interventions compared against one baseline
it cannot say which differences are distinguishable from seed noise. This
script adds, for every comparison against the Keller baseline on the same
seeds:

  * the paired mean difference in percentage points and its 95% t interval;
  * a two-sided paired t-test p-value, and an exact-in-the-limit sign-flip
    permutation p-value (no normality assumption);
  * Holm-adjusted p-values within each table's family of comparisons;
  * a verdict against a smallest effect size of interest (SESOI), fixed at
    0.10 percentage points of TTA accuracy before any result was seen:
      "better"/"worse"  Holm p < 0.05; marked "(< SESOI)" when the whole
                        interval also lies inside ±SESOI,
      "equivalent"      the 95% interval lies inside ±SESOI,
      "unresolved"      neither.

Differences are taken within a seed: each seed fixes the initialisation and
the data order for every method (airbench/engine.py calls
torch.manual_seed(seed)). Runs are not bit-reproducible across code paths or
process histories, so the pairing removes only part of the seed variance; the
tests stay valid either way, because they use the differences themselves.

  python scripts/analyze_airbench.py runs/airbench-v1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from airbench.protocol import RATES, cfg, key, label, records  # noqa: E402

SESOI = 0.10
ALPHA = 0.05


def holm(pvalues: list[float]) -> list[float]:
    order = np.argsort(pvalues)
    adjusted = np.empty(len(pvalues))
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(pvalues) - rank) * pvalues[index])
        adjusted[index] = min(1.0, running)
    return adjusted.tolist()


def sign_flip_p(diff: np.ndarray, draws: int = 200_000, seed: int = 0) -> float:
    """Two-sided sign-flip test of mean(diff) = 0. Exact when 2^n <= draws."""
    n = len(diff)
    observed = abs(diff.mean())
    if 2**n <= draws:
        signs = np.array(np.meshgrid(*[[-1.0, 1.0]] * n)).reshape(n, -1).T
        null = np.abs(signs @ diff) / n
        return float((null >= observed - 1e-12).mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(draws, n))
    null = np.abs(signs @ diff) / n
    return float(((null >= observed - 1e-12).sum() + 1) / (draws + 1))


def compare(rows: dict, baseline: dict, metric: str = "tta") -> dict:
    seeds = sorted(rows)
    values = np.array([100 * rows[s][metric] for s in seeds])
    base = np.array([100 * baseline[s][metric] for s in seeds])
    diff = values - base
    n = len(seeds)
    out = dict(n=n, mean=values.mean(), sd=values.std(ddof=1), diff=diff.mean(),
               train_s=float(np.median([rows[s]["train_s"] for s in seeds])))
    if np.allclose(diff, 0):
        out.update(lo=0.0, hi=0.0, p=1.0, p_perm=1.0, same=True)
        return out
    se = diff.std(ddof=1) / np.sqrt(n)
    half = stats.t.ppf(1 - ALPHA / 2, n - 1) * se
    out.update(lo=diff.mean() - half, hi=diff.mean() + half, same=False,
               p=float(stats.ttest_1samp(diff, 0.0).pvalue), p_perm=sign_flip_p(diff),
               sd_diff=diff.std(ddof=1))
    return out


def verdict(row: dict, p_adj: float) -> str:
    if row["same"]:
        return "identical"
    if p_adj < ALPHA:
        word = "better" if row["diff"] > 0 else "worse"
        # Detectable, yet the whole interval is smaller than the effect of interest.
        return word + " (< SESOI)" if -SESOI < row["lo"] and row["hi"] < SESOI else word
    if -SESOI < row["lo"] and row["hi"] < SESOI:
        return "equivalent"
    return "unresolved"


def table(title: str, jobs: list[dict], data: dict, baseline_cfg: dict, note: str = "") -> list[str]:
    baseline = data[key(baseline_cfg)]
    rows = [(c, compare(data[key(c)], baseline)) for c in jobs]
    family = [i for i, (c, r) in enumerate(rows) if c != baseline_cfg and not r["same"]]
    adjusted = dict(zip(family, holm([rows[i][1]["p"] for i in family]))) if family else {}
    lines = [f"## {title}", ""]
    if note:
        lines += [note, ""]
    lines += ["| 方法 | LR | n | TTA % (mean ± sd) | Δ vs 基线 (pp) | 95% CI | p (t) | p (置换) | p (Holm) | 判定 | 训练秒 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|"]
    for i, (c, r) in enumerate(rows):
        head = f"| {label(c)} | {c['lr']:g} | {r['n']} | {r['mean']:.3f} ± {r['sd']:.3f} "
        if c == baseline_cfg:
            lines.append(head + f"| 基线 | — | — | — | — | — | {r['train_s']:.3f} |")
        elif r["same"]:
            lines.append(head + f"| 0.000 | — | — | — | — | identical | {r['train_s']:.3f} |")
        else:
            lines.append(head + f"| {r['diff']:+.3f} | [{r['lo']:+.3f}, {r['hi']:+.3f}] | {r['p']:.4f} "
                         f"| {r['p_perm']:.4f} | {adjusted[i]:.4f} | {verdict(r, adjusted[i])} | {r['train_s']:.3f} |")
    lines.append("")
    return lines


def search_table(meta: dict, data: dict) -> list[str]:
    lines = ["## 学习率搜索，验证集", "",
             "每种方法内部：均值、均值标准误，以及入选学习率与其他学习率的配对差。",
             "“边界”表示入选值落在网格端点，此时不能声称找到了该方法的最优学习率。", "",
             "| 方法 | LR | n | TTA % | SE | Δ vs 入选 (pp) | 95% CI | 备注 |",
             "|---|---:|---:|---:|---:|---:|---:|---|"]
    by_method: dict[str, list[dict]] = {}
    for c in meta["jobs"]:
        by_method.setdefault(c["direction"]["method"], []).append(c)
    for method, jobs in by_method.items():
        means = [np.mean([r["tta"] for r in data[key(c)].values()]) for c in jobs]
        best = jobs[int(np.argmax(means))]
        rates = [c["lr"] for c in jobs]
        for c in jobs:
            r = compare(data[key(c)], data[key(best)])
            se = r["sd"] / np.sqrt(r["n"])
            if c == best:
                edge = "入选，边界" if c["lr"] in (min(rates), max(rates)) else "入选"
                lines.append(f"| {label(c)} | {c['lr']:g} | {r['n']} | {r['mean']:.3f} | {se:.3f} | — | — | {edge} |")
            else:
                lines.append(f"| {label(c)} | {c['lr']:g} | {r['n']} | {r['mean']:.3f} | {se:.3f} "
                             f"| {r['diff']:+.3f} | [{r['lo']:+.3f}, {r['hi']:+.3f}] | |")
    lines.append("")
    return lines


def noise_table(root: Path) -> list[str]:
    lines = ["## 噪声水平", "",
             "Keller 基线（LR 0.24，NS 3 步）在各阶段的跨种子标准差，用来判断多大的差值可分辨。", "",
             "| 阶段 | 评估集 | n | TTA % (mean ± sd) | 普通 % (mean ± sd) |", "|---|---|---:|---:|---:|"]
    for phase, name in [("search", "验证 5000"), ("ablate", "验证 5000"), ("final", "测试 10000")]:
        if not (root / phase / "manifest.json").exists():
            continue
        _, data = records(root, phase)
        rows = data.get(key(cfg("keller")))
        if not rows:
            continue
        tta = np.array([100 * r["tta"] for r in rows.values()])
        plain = np.array([100 * r["plain"] for r in rows.values()])
        lines.append(f"| {phase} | {name} | {len(tta)} | {tta.mean():.3f} ± {tta.std(ddof=1):.3f} "
                     f"| {plain.mean():.3f} ± {plain.std(ddof=1):.3f} |")
    lines.append("")
    return lines


def diagnose_table(root: Path) -> list[str]:
    meta, data = records(root, "diagnose")
    lines = ["## 诊断，验证集", "",
             "各验证种子、六个卷积层、全部训练步等权平均。正交残差在去掉整体尺度后计算。", "",
             "| 方法 | 更新 RMS | 正交残差 | 与动量的余弦 | 混合比例 λ |", "|---|---:|---:|---:|---:|"]
    for c in meta["jobs"]:
        layers = [layer for row in data[key(c)].values() for layer in row["layer_means"]]
        cells = [f"{np.mean(col):.4f}" for col in zip(*layers)]
        if c["direction"]["method"] not in ("fixed", "adaptive"):
            cells[-1] = "—"
        lines.append(f"| {label(c)} | " + " | ".join(cells) + " |")
    lines.append("")
    return lines


def confirm_tables(root: Path) -> list[str]:
    """v3: three pre-registered contrasts, each with its own reference arm."""
    meta, data = records(root, "confirm")
    selected = meta["selected"]
    k3, k4 = cfg("keller"), cfg("keller", steps=4)
    polar, qr = cfg("power", alpha=0.0), cfg("qr")
    lines = ["## 确认实验　各组测试集准确率", "",
             "| 方法 | LR | n | 普通 % (mean ± sd) | TTA % (mean ± sd) | 训练秒 |", "|---|---:|---:|---:|---:|---:|"]
    for c in meta["jobs"]:
        rows = data[key(c)]
        tta = np.array([100 * r["tta"] for r in rows.values()])
        plain = np.array([100 * r["plain"] for r in rows.values()])
        secs = np.median([r["train_s"] for r in rows.values()])
        lines.append(f"| {label(c)} | {c['lr']:g} | {len(tta)} | {plain.mean():.3f} ± {plain.std(ddof=1):.3f} "
                     f"| {tta.mean():.3f} ± {tta.std(ddof=1):.3f} | {secs:.3f} |")
    lines.append("")
    families = [
        ("确认实验　主比较，固定学习率 0.24，测试集",
         [("C1 power α=0 − keller steps=3", polar, k3),
          ("C2 keller steps=4 − keller steps=3", k4, k3),
          ("C3 qr − power α=0", qr, polar)]),
        ("确认实验　次要比较，各自验证集选参，测试集",
         [("C1 power α=0 − keller steps=3", selected["polar"], k3),
          ("C2 keller steps=4 − keller steps=3", selected["keller4"], k3),
          ("C3 qr − power α=0", next(c for c in meta["jobs"] if c["direction"]["method"] == "qr"
                                      and c != qr) if any(c["direction"]["method"] == "qr" and c != qr
                                                          for c in meta["jobs"]) else qr, selected["polar"])]),
    ]
    for title, contrasts in families:
        results = [compare(data[key(a)], data[key(b)]) for _, a, b in contrasts]
        adjusted = holm([r["p"] for r in results])
        lines += [f"## {title}", "",
                  "| 比较 | LR（前者 / 后者） | n | Δ (pp) | 95% CI | p (t) | p (置换) | p (Holm) | 判定 |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---|"]
        for (name, a, b), r, p_adj in zip(contrasts, results, adjusted):
            lines.append(f"| {name} | {a['lr']:g} / {b['lr']:g} | {r['n']} | {r['diff']:+.3f} "
                         f"| [{r['lo']:+.3f}, {r['hi']:+.3f}] | {r['p']:.4f} | {r['p_perm']:.4f} "
                         f"| {p_adj:.4f} | {verdict(r, p_adj)} |")
        lines.append("")
    return lines


def confirm2_table(root: Path) -> list[str]:
    """v4: one contrast, exact polar factor against three NS steps, fresh seeds."""
    meta, data = records(root, "confirm2")
    k3, polar = cfg("keller"), cfg("power", alpha=0.0)
    lines = ["## 独立复现　power α=0 − keller steps=3，固定学习率 0.24，测试集", "",
             "只有一项比较，不做多重校正。", "",
             "| 指标 | n | keller steps=3 % | power α=0 % | Δ (pp) | 95% CI | p (t) | p (置换) | 判定 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for metric, name in [("tta", "TTA"), ("plain", "普通")]:
        r = compare(data[key(polar)], data[key(k3)], metric)
        base = np.array([100 * row[metric] for row in data[key(k3)].values()])
        lines.append(f"| {name} | {r['n']} | {base.mean():.3f} ± {base.std(ddof=1):.3f} "
                     f"| {r['mean']:.3f} ± {r['sd']:.3f} | {r['diff']:+.3f} | [{r['lo']:+.3f}, {r['hi']:+.3f}] "
                     f"| {r['p']:.4f} | {r['p_perm']:.4f} | {verdict(r, r['p'])} |")
    secs = [np.median([row["train_s"] for row in data[key(c)].values()]) for c in (k3, polar)]
    lines += ["", f"训练秒中位数：keller steps=3 {secs[0]:.3f}，power α=0 {secs[1]:.3f}。", ""]
    return lines


def search2_table(root: Path) -> list[str]:
    meta, data = records(root, "search2")
    lines = ["## 确认实验　学习率搜索，验证集", "",
             "| 方法 | LR | n | TTA % | SE | 备注 |", "|---|---:|---:|---:|---:|---|"]
    groups: dict[str, list[dict]] = {}
    for c in meta["jobs"]:
        groups.setdefault(label(c), []).append(c)
    for jobs in groups.values():
        means = [np.mean([r["tta"] for r in data[key(c)].values()]) for c in jobs]
        best = int(np.argmax(means))
        rates = [c["lr"] for c in jobs]
        for i, c in enumerate(jobs):
            values = np.array([100 * r["tta"] for r in data[key(c)].values()])
            note = ""
            if i == best:
                note = "入选，边界" if c["lr"] in (min(rates), max(rates)) else "入选"
            lines.append(f"| {label(c)} | {c['lr']:g} | {len(values)} | {values.mean():.3f} "
                         f"| {values.std(ddof=1) / np.sqrt(len(values)):.3f} | {note} |")
    lines.append("")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    root = args.root
    env = json.loads((root / "environment.json").read_text())
    lines = [f"# 统计分析 · {root.name}", "",
             f"GPU：{env['gpu']}；torch {env['torch']}；代码指纹 {env['code'][:12]}。",
             f"SESOI = {SESOI:.2f} 个百分点；显著性水平 {ALPHA}；Holm 校正按每张表内的比较族进行。", ""]
    lines += noise_table(root)
    if (root / "final" / "manifest.json").exists():
        meta, data = records(root, "final")
        selected = meta["selected"]
        fixed = [cfg(m) for m in selected if m not in RATES]
        lines += table("表 1A　固定学习率 0.24，测试集", fixed, data, cfg("keller"))
        lines += table("表 1B　各自验证集选参，测试集", list(selected.values()), data, selected["keller"],
                       "基线为验证集选出学习率的 Keller。")
    if (root / "ablate" / "manifest.json").exists():
        meta, data = records(root, "ablate")
        lines += table("表 2　机制消融，验证集", meta["jobs"], data, cfg("keller"),
                       "基线为 keller steps=3。fixed mix=0 与基线逐位相同时记为 identical。")
    if (root / "search" / "manifest.json").exists():
        meta, data = records(root, "search")
        lines += search_table(meta, data)
    if (root / "diagnose" / "manifest.json").exists():
        lines += diagnose_table(root)
    if (root / "confirm" / "manifest.json").exists():
        lines += confirm_tables(root)
    if (root / "search2" / "manifest.json").exists():
        lines += search2_table(root)
    if (root / "confirm2" / "manifest.json").exists():
        lines += confirm2_table(root)
    text = "\n".join(lines)
    out = args.out or root / "ANALYSIS.md"
    out.write_text(text, encoding="utf8")
    print(text)


if __name__ == "__main__":
    main()
