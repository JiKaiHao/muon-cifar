"""Slide-ready figures and tables, one factor per figure, grouped by finding.

  python scripts/slide_assets.py            # writes slides/*.png and slides/TABLES.md
  python scripts/slide_assets.py --paper    # writes bare PDF figures into the report folder

Every number is recomputed from the per-seed records under runs/airbench-v{2,3,4}.
"""

from __future__ import annotations

import statistics as st
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from airbench.protocol import cfg, key, records  # noqa: E402

OUT = ROOT / "slides"
PAPER = False  # --paper: bare PDF figures for the report (captions carry titles and notes)
INK, GRID, ACCENT, MUTED, BAD, GOOD = "#1b2a41", "#d9dde3", "#1f6feb", "#6c757d", "#d1495b", "#2a9d8f"
plt.rcParams.update({"font.size": 15, "axes.titlesize": 17, "axes.labelsize": 16,
                     "xtick.labelsize": 14, "ytick.labelsize": 14, "font.family": "DejaVu Sans",
                     "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": INK, "ytick.color": INK})

_cache: dict = {}


def rows(version: str, phase: str, c: dict) -> dict:
    if (version, phase) not in _cache:
        _cache[version, phase] = records(ROOT / "runs" / f"airbench-{version}", phase)[1]
    return _cache[version, phase][key(c)]


def acc(r: dict, field: str = "tta") -> np.ndarray:
    return np.array([100 * r[s][field] for s in sorted(r)])


def half(v: np.ndarray) -> float:
    return float(stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))


def diff(a: dict, b: dict, field: str = "tta") -> tuple[float, float, float, int]:
    assert sorted(a) == sorted(b), "seed sets differ"
    d = acc(a, field) - acc(b, field)
    return float(d.mean()), float(d.mean() - half(d)), float(d.mean() + half(d)), len(d)


def secs(r: dict) -> float:
    return st.median(r[s]["train_s"] for s in r)


def fmt_diff(t: tuple) -> str:
    return f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"


def fmt_acc(r: dict) -> str:
    v = acc(r)
    return f"{v.mean():.3f} ± {v.std(ddof=1):.3f}"


def clean(ax) -> None:
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def footnote(ax, text: str, drop: int = 64, x: float = 0.0, ha: str = "left", size: int = 12,
             keep: bool = False) -> None:
    """Text below the x label, placed in points so it never collides with it."""
    if PAPER and not keep:
        return
    ax.annotate(text, xy=(x, 0), xycoords="axes fraction", xytext=(0, -drop),
                textcoords="offset points", ha=ha, va="top", color=MUTED, fontsize=size)


def save(fig, name: str) -> None:
    if PAPER:
        for ax in fig.axes:
            ax.set_title("", loc="left")
            ax.set_title("")
        fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
        plt.close(fig)
        return
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(OUT / f"{name}.png")


def curve(name: str, xs, groups, xlabel: str, title: str, note: str, color: str,
          ylim=None, ref: float | None = None, ref_label: str = "", ends=None, ticks=None,
          label_from: float | None = None) -> None:
    """One line: mean accuracy with 95% t interval of each mean."""
    fig, ax = plt.subplots(figsize=(9, 5))
    means = [acc(g).mean() for g in groups]
    errs = [half(acc(g)) for g in groups]
    if ref is not None:
        ax.axhline(ref, color=MUTED, lw=1.5, ls="--")
        ax.text(1.0, ref, f" {ref_label}", transform=ax.get_yaxis_transform(), ha="right",
                va="top", color=MUTED, fontsize=13)
    ax.errorbar(xs, means, yerr=errs, color=color, marker="o", ms=9, lw=2.5, capsize=5)
    for x, m in zip(xs, means):
        if label_from is None or x >= label_from:
            ax.annotate(f"{m:.2f}", (x, m), textcoords="offset points", xytext=(0, 12), ha="center",
                        fontsize=13)
    ax.set_xticks(list(ticks or xs))
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Validation TTA accuracy (%)")
    ax.set_title(title, loc="left", fontweight="bold")
    if ylim:
        ax.set_ylim(*ylim)
    if ends:
        footnote(ax, ends[0], 62, size=13, keep=True)
        footnote(ax, ends[1], 62, x=1.0, ha="right", size=13, keep=True)
    footnote(ax, note, 88 if ends else 64)
    clean(ax)
    save(fig, name)


def dots(name: str, labels, groups, colors, title: str, note: str, callout: str = "") -> None:
    """Horizontal dot plot of mean accuracy with 95% interval, one row per method."""
    fig, ax = plt.subplots(figsize=(9, 1.3 + 1.0 * len(labels)))
    for i, (g, c) in enumerate(zip(groups, colors)):
        v = acc(g)
        ax.errorbar(v.mean(), i, xerr=half(v), color=c, marker="o", ms=12, lw=3, capsize=6)
        ax.annotate(f"{v.mean():.2f}", (v.mean(), i), textcoords="offset points", xytext=(0, 14),
                    ha="center", fontsize=14, color=c, fontweight="bold")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_ylim(-0.6, len(labels) - 0.3)
    ax.invert_yaxis()
    ax.set_xlabel("TTA accuracy (%)")
    ax.set_title(title, loc="left", fontweight="bold")
    if callout:
        ax.text(0.02, 0.06, callout, transform=ax.transAxes, fontsize=14, color=INK,
                bbox=dict(boxstyle="round,pad=0.4", fc="#f3f5f8", ec=GRID))
    footnote(ax, note)
    clean(ax)
    save(fig, name)


def forest(name: str, labels, ds, title: str, note: str) -> None:
    """Paired differences with 95% interval and the +-0.10 pp equivalence band."""
    fig, ax = plt.subplots(figsize=(9, 1.3 + 0.95 * len(labels)))
    ax.axvspan(-0.10, 0.10, color="#eceff3")
    ax.axvline(0, color=INK, lw=1)
    for i, d in enumerate(ds):
        c = GOOD if d[1] > 0 else BAD if d[2] < 0 else MUTED
        ax.errorbar(d[0], i, xerr=[[d[0] - d[1]], [d[2] - d[0]]], color=c, marker="o", ms=11,
                    lw=3, capsize=6)
        ax.annotate(f"{d[0]:+.3f}", (d[0], i), textcoords="offset points", xytext=(0, 13),
                    ha="center", fontsize=13, color=c, fontweight="bold",
                    bbox=dict(fc="white", ec="none", pad=1.5, alpha=0.9))
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_ylim(-0.6, len(labels) - 0.3)
    ax.invert_yaxis()
    ax.set_xlabel("Paired difference in TTA accuracy (pp), 95% CI")
    ax.set_title(title, loc="left", fontweight="bold")
    footnote(ax, note)
    clean(ax)
    save(fig, name)


def table(name: str, header, body, title: str, note: str = "", bold_rows=(), widths=None) -> str:
    """Render a table as PNG and return it as Markdown."""
    if PAPER:
        return ""
    n = len(body) + 1
    fig, ax = plt.subplots(figsize=(16, 0.62 * n))
    ax.axis("off")
    t = ax.table(cellText=body, colLabels=header, loc="upper center", cellLoc="center")
    t.auto_set_font_size(False)
    t.set_fontsize(14)
    t.scale(1, 2.0)
    t.auto_set_column_width(list(range(len(header))))
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor(GRID)
        if r == 0:
            cell.set_facecolor(INK)
            cell.set_text_props(color="white", fontweight="bold")
        else:
            cell.set_facecolor("#f6f8fa" if r % 2 == 0 else "white")
            if c == 0:
                cell.set_text_props(fontweight="bold")
            if r - 1 in bold_rows:
                cell.set_text_props(fontweight="bold", color=ACCENT)
    for cell in t.get_celld().values():
        cell.PAD = 0.06
    ax.set_title(title, loc="center", fontweight="bold", pad=10)
    if note:
        ax.annotate(note, xy=(0.5, 0), xycoords="axes fraction", xytext=(0, -6),
                    textcoords="offset points", ha="center", va="top", color=MUTED, fontsize=12)
    save(fig, name)
    md = [f"### {title}", "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    md += ["| " + " | ".join(str(x) for x in r) + " |" for r in body]
    return "\n".join(md + (["", note] if note else []) + [""])


def main() -> None:
    global OUT, PAPER
    if "--paper" in sys.argv:
        PAPER, OUT = True, ROOT / "paper" / "iclr2026_submission" / "figures"
    OUT.mkdir(exist_ok=True)
    md = ["# Slide tables", "",
          "Generated by `scripts/slide_assets.py` from the per-seed records. "
          "Each table also exists as a PNG with the same name in this folder.", ""]
    K, R, Q = cfg("keller"), cfg("rms"), cfg("qr")
    polar, k4 = cfg("power", alpha=0.0), cfg("keller", steps=4)

    # ---- Setup -------------------------------------------------------------------
    md.append(table("setup_training", ["Item", "Setting"], [
        ["Dataset", "CIFAR-10, 50,000 train / 10,000 test"],
        ["Validation split", "5,000 held out (500 per class); train on 45,000"],
        ["Network", "AirBench CifarNet: whitening conv + 6 conv 3x3 + linear head"],
        ["Budget", "8 epochs, batch size 2,000 (200 steps on the full training set)"],
        ["Precision", "FP16 network, Newton-Schulz in bfloat16"],
        ["Loss", "Cross-entropy, label smoothing 0.2"],
        ["Augmentation", "Random flip, random translation (2 px)"],
        ["LR schedule", "Linear decay to zero, no warmup"],
        ["Metric", "Accuracy after the last epoch, with test-time augmentation (TTA)"],
    ], "Training setup (shared by every run)", widths=[3, 9]))
    md.append(table("setup_optimizer", ["Parameter group", "Optimizer", "LR", "Momentum", "Other"], [
        ["6 conv filters (studied)", "Muon, 3 Newton-Schulz steps", "0.24", "0.6, Nesterov",
         "weight norm reset each step"],
        ["Whitening bias", "SGD", "0.053", "0.85, Nesterov", "frozen after epoch 3"],
        ["BatchNorm biases", "SGD", "0.053", "0.85, Nesterov", "-"],
        ["Linear head", "SGD", "0.67", "0.85, Nesterov", "-"],
    ], "Optimizer hyperparameters (baseline recipe)",
        "Only the first row is changed by the interventions. Weight decay 2e-6 x batch size on the SGD groups.",
        bold_rows=(0,), widths=[3.4, 4, 1.2, 2.4, 3.6]))
    md.append(table("setup_protocol", ["Phase", "Data", "Seeds", "Purpose"], [
        ["LR search", "validation", "10", "pick LR from {0.12, 0.18, 0.24, 0.30, 0.36}"],
        ["Ablation", "validation", "20", "one factor at a time, LR 0.24"],
        ["Final", "test", "50", "main comparison, paired by seed"],
        ["Confirmation", "test", "50 (new)", "re-test leads found on validation"],
        ["Replication", "test", "150 (new)", "exact polar vs 3 steps"],
    ], "Evaluation protocol",
        "Paired differences, 95% t intervals, Holm correction. Equivalence margin +-0.10 pp, fixed in advance.",
        widths=[2.4, 2, 2, 6.4]))

    muon_v = rows("v2", "ablate", K)
    ref = acc(muon_v).mean()
    diag = {m: rows("v2", "diagnose", cfg(m)) for m in ("keller", "qr", "fixed", "adaptive")}

    def dstat(m: str, col: int) -> float:  # columns: update RMS, residual, cosine, mixing weight
        return float(np.mean([np.array(r["layer_means"])[:, col].mean() for r in diag[m].values()]))

    # ---- Finding 1: spectral flattening -------------------------------------------
    alphas = (0.0, 0.25, 0.5, 0.75, 1.0)
    power = [rows("v2", "ablate", cfg("power", alpha=a)) for a in alphas]
    curve("f1_spectrum", alphas, power, "Singular-value exponent  α   (update = U Σ^α Vᵀ)",
          "Finding 1  Keeping more of the spectrum hurts",
          "Exact SVD, update norm fixed. Validation, 20 seeds, LR 0.24. Bars: 95% CI.",
          INK, ylim=(76, 95.5),
          ends=("α = 0: flat spectrum (polar factor)", "α = 1: original spectrum (momentum)"))
    md.append(table("f1_spectrum_table", ["α", "Spectrum", "Val. TTA % (n=20)", "Δ vs Muon (pp) [95% CI]"],
                    [[f"{a:g}", lab, fmt_acc(r), fmt_diff(diff(r, muon_v))] for a, lab, r in zip(
                        alphas, ["fully flat (exact polar)", "mostly flat", "half kept", "mostly kept",
                                 "original (momentum)"], power)],
                    "Finding 1  Performance falls as more of the spectrum is kept",
                    f"Validation, LR 0.24, same Frobenius norm for every α. Muon (3 NS steps): {fmt_acc(muon_v)}.",
                    bold_rows=(0,)))

    # ---- Finding 2: orthogonality is not sufficient ----------------------------------
    # All six updates on the same 50 test seeds (200-249): v3 confirm plus the v5 supplement.
    qr3, ns3, po3 = rows("v3", "confirm", Q), rows("v3", "confirm", K), rows("v3", "confirm", polar)
    mom5, sgd5, adam5 = (rows("v5", "f2", c) for c in (cfg("fixed", mix=1.0), cfg("sgd", lr=1e-3),
                                                         cfg("adamw", lr=3e-3)))
    d2 = diff(qr3, po3)
    six = [("Muon without orthogonalization", "no", mom5, MUTED), ("SGD, Nesterov", "no", sgd5, MUTED),
           ("AdamW", "no", adam5, MUTED), ("QR", "exactly", qr3, BAD),
           ("Newton-Schulz, 3 steps (Muon)", "approximately", ns3, ACCENT), ("Exact polar factor", "exactly", po3, GOOD)]
    dots("f2_orthogonality", [f"{n}\n({'not orthogonal' if o == 'no' else o + ' orthogonal'})" for n, o, _, _ in six],
         [g for _, _, g, _ in six], [c for _, _, _, c in six],
         "Finding 2  Orthogonalization helps, but orthogonality is not enough",
         "Test set, the same 50 seeds (200-249) for every row. Bars: 95% CI of the mean.",
         f"QR - Exact polar = {d2[0]:+.2f} pp  [{d2[1]:+.2f}, {d2[2]:+.2f}]")
    md.append(table("f2_table", ["Update", "Orthogonal?", "Test TTA % (n=50)", "Row - Exact polar (pp) [95% CI]"],
                    [[n, o, fmt_acc(g), "reference" if g is po3 else fmt_diff(diff(g, po3))] for n, o, g, _ in six],
                    "Finding 2  Orthogonality alone does not explain Muon",
                    "Test set, seeds 200-249. LR 0.24, except SGD 1e-3 and AdamW 3e-3 (selected on validation, filters only). "
                    f"Orthogonality residual / cosine to momentum: QR {dstat('qr', 1):.3f} / {dstat('qr', 2):.3f}, "
                    f"Newton-Schulz {dstat('keller', 1):.3f} / {dstat('keller', 2):.3f}.",
                    bold_rows=(3,)))
    k5 = rows("v5", "f2", K)
    print("v5 reproducibility: Muon v5 - v3 on the same seeds", fmt_diff(diff(k5, ns3)), fmt_acc(k5), fmt_acc(ns3))
    print("v5 vs Muon (v5):", {n: fmt_diff(diff(g, k5)) for n, g in [("mom", mom5), ("sgd", sgd5), ("adamw", adam5)]})
    print("secs:", {n: round(secs(g), 2) for n, g in [("mom", mom5), ("sgd", sgd5), ("adamw", adam5), ("k5", k5)]})

    # ---- Finding 3: how exact does the polar factor need to be ---------------------------
    ks = (1, 2, 3, 4, 5, 7)
    steps = [rows("v2", "ablate", cfg("keller", steps=k)) for k in ks]
    curve("f3_ns_steps", ks, steps, "Newton-Schulz steps  K", "Finding 3  Accuracy saturates after three steps",
          "Validation, 20 seeds, LR 0.24. Bars: 95% CI.", ACCENT, ylim=(90, 94.3))
    md.append(table("f3_ns_steps_table", ["NS steps"] + [str(k) for k in ks], [
        ["Val. TTA %"] + [f"{acc(r).mean():.3f}" for r in steps],
        ["Δ vs 3 steps (pp)"] + ["0" if k == 3 else f"{diff(r, muon_v)[0]:+.3f}" for k, r in zip(ks, steps)],
    ], "Finding 3  Newton-Schulz step ablation", "Validation, 20 seeds, LR 0.24."))
    n3, p4 = rows("v4", "confirm2", K), rows("v4", "confirm2", polar)
    d4 = diff(p4, n3)
    pval = float(stats.ttest_rel(acc(p4), acc(n3)).pvalue)
    conf = [("4 steps - 3 steps   (n=50)", diff(rows("v3", "confirm", k4), ns3)),
            ("Exact polar - 3 steps   (n=50)", diff(po3, ns3)),
            ("Exact polar - 3 steps   (n=150, new seeds)", d4)]
    forest("f3_confirmation", [c[0] for c in conf], [c[1] for c in conf],
           "Finding 3  More exact updates on the test set",
           "Test set, fresh seeds, LR 0.24. Gray band: margin of practical interest, ±0.10 pp.")
    md.append(table("f3_significance_table", ["Question", "Evidence (150 paired seeds)", "Answer"], [
        ["Statistically significant?", f"Δ = {d4[0]:+.3f} pp, 95% CI [{d4[1]:+.3f}, {d4[2]:+.3f}], p = {pval:.3f}",
         "Yes: the interval excludes 0"],
        ["Practically significant?", "margin fixed in advance: 0.10 pp", "No: the whole interval is below 0.10"],
        ["Worth the cost?", f"{secs(n3):.1f} s vs {secs(p4):.1f} s per run ({secs(p4) / secs(n3):.1f}x)",
         "No: 3 steps are enough here"],
    ], "Finding 3  Statistical vs practical significance (exact polar - 3 NS steps)",
        "Test set, seeds 250-399, LR 0.24, paired t-test."))
    fig, ax = plt.subplots(figsize=(9, 5))
    for r, c, name in [(n3, ACCENT, "Newton-Schulz, 3 steps"), (p4, GOOD, "Exact polar factor (SVD)")]:
        v = acc(r)
        ax.errorbar(secs(r), v.mean(), yerr=half(v), color=c, marker="o", ms=13, lw=3, capsize=6)
        ax.annotate(f"{name}\n{v.mean():.3f}%   {secs(r):.1f} s", (secs(r), v.mean()),
                    textcoords="offset points", xytext=(14, -6), fontsize=14, color=c, fontweight="bold")
    ax.set_xlim(0, 26)
    ax.set_ylim(93.9, 94.15)
    ax.set_xlabel("Training time per run (s, median)")
    ax.set_ylabel("Test TTA accuracy (%)")
    ax.set_title("Finding 3  Accuracy against cost", loc="left", fontweight="bold")
    ax.text(0.03, 0.9, f"{d4[0]:+.3f} pp  [{d4[1]:+.3f}, {d4[2]:+.3f}]  for {secs(p4) / secs(n3):.1f}x the time",
            transform=ax.transAxes, fontsize=14, bbox=dict(boxstyle="round,pad=0.4", fc="#f3f5f8", ec=GRID))
    footnote(ax, "Test set, 150 paired seeds (250-399), LR 0.24. Bars: 95% CI of the mean.")
    clean(ax)
    save(fig, "f3_tradeoff")
    md.append(table("f3_tradeoff_table", ["Update", "Test TTA % (n=150)", "Train (s, median)", "Time ratio"], [
        ["Newton-Schulz, 3 steps", fmt_acc(n3), f"{secs(n3):.2f}", "1.00x"],
        ["Exact polar factor", fmt_acc(p4), f"{secs(p4):.2f}", f"{secs(p4) / secs(n3):.2f}x"],
    ], "Finding 3  Accuracy against cost", f"Paired difference {fmt_diff(d4)} pp."))

    # ---- Finding 4: the proposed modifications do not help -------------------------------
    kf = rows("v2", "final", K)
    names = [("RMS-normalized Muon", R), ("Adaptive Mixing (cap 0.25)", cfg("adaptive")),
             ("Fixed Mixing (0.25)", cfg("fixed")), ("QR-based Muon", Q), ("Power-based Muon (α = 0.5)", cfg("power"))]
    fin = [(n, rows("v2", "final", c)) for n, c in names]
    ds = [diff(r, kf) for _, r in fin]
    forest("f4_interventions", [n for n, _ in fin], ds, "Finding 4  No modification beats original Muon",
           "Test set, 50 paired seeds (100-149), LR 0.24. Difference to original Muon. Gray band: ±0.10 pp.")
    verdicts = ["equivalent", "equivalent", "worse", "worse", "worse"]
    md.append(table("f4_table", ["Method", "Test TTA % (n=50)", "Δ vs Muon (pp)", "95% CI (pp)", "Verdict"],
                    [["Original Muon", fmt_acc(kf), "-", "-", "baseline"]]
                    + [[n, fmt_acc(r), f"{d[0]:+.3f}", f"[{d[1]:+.3f}, {d[2]:+.3f}]", v]
                       for (n, r), d, v in zip(fin, ds, verdicts)],
                    "Finding 4  The proposed modifications bring no gain",
                    "Test set, seeds 100-149, LR 0.24. Equivalent = 95% CI inside ±0.10 pp.", bold_rows=(0,)))
    fig, ax = plt.subplots(figsize=(9, 5))
    traj = np.mean([np.array(r["step_means"])[:, 3] for r in diag["adaptive"].values()], axis=0)
    ax.axhline(0.25, color="#8e6bbf", lw=2.5, ls="--")
    ax.text(len(traj) - 1, 0.25, "cap = 0.25 (what Fixed Mixing always applies)", ha="right", va="bottom",
            color="#8e6bbf", fontsize=14)
    ax.plot(traj, color="#d4a017", lw=2.5)
    ax.text(len(traj) - 1, 0.125, f"Adaptive Mixing, mean {dstat('adaptive', 3):.3f}", ha="right",
            color="#d4a017", fontsize=14, fontweight="bold")
    ax.set_ylim(0, 0.29)
    ax.set_xlabel("Training step")
    ax.set_ylabel("Mixing weight actually applied  λ")
    ax.set_title("Finding 4  Adaptive Mixing barely mixes", loc="left", fontweight="bold")
    footnote(ax, "Validation diagnostics, mean over 3 seeds and 6 conv filters, LR 0.24.")
    clean(ax)
    save(fig, "f4_adaptive_weight")
    lams = (0.0, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0)
    curve("f4_fixed_mixing", lams, [rows("v2", "ablate", cfg("fixed", mix=v)) for v in lams],
          "Fixed mixing weight  λ", "Finding 4  More momentum mixed in, lower accuracy",
          "Validation, 20 seeds, LR 0.24. Bars: 95% CI.", "#8e6bbf", ylim=(84, 95),
          ref=ref, ref_label="Muon  ", ends=("λ = 0: Muon", "λ = 1: momentum direction"),
          ticks=(0, 0.25, 0.5, 0.75, 1.0), label_from=0.25)
    caps = (0.1, 0.25, 0.5, 0.75, 1.0)
    curve("f4_adaptive_mixing", caps, [rows("v2", "ablate", cfg("adaptive", mix=v)) for v in caps],
          "Adaptive mixing cap  λmax", "Finding 4  Larger adaptive caps also hurt",
          "Validation, 20 seeds, LR 0.24. Bars: 95% CI. Note the narrow y-axis.", "#d4a017",
          ylim=(92.8, 93.8), ref=ref, ref_label="Muon")
    md.append(table("f4_mixing_table", ["Fixed weight λ"] + [f"{v:g}" for v in lams],
                    [["Δ vs Muon (pp)"] + [f"{diff(rows('v2', 'ablate', cfg('fixed', mix=v)), muon_v)[0]:+.2f}"
                                           for v in lams]],
                    "Finding 4  Fixed-mixing ablation",
                    f"Validation, 20 seeds, LR 0.24. Adaptive Mixing applies about {dstat('adaptive', 3):.2f} on average, "
                    "in the flat part of this curve."))

    if not PAPER:
        (OUT / "TABLES.md").write_text("\n".join(md), encoding="utf8")
        print(OUT / "TABLES.md")


if __name__ == "__main__":
    main()
