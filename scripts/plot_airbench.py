"""Figures for an airbench output root. Means with 95% t intervals across seeds.

  python scripts/plot_airbench.py runs/airbench-v2
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from airbench.protocol import cfg, key, label, records  # noqa: E402

# Fixed colour per method so every panel reads the same way.
COLORS = {"keller": "#1f3a5f", "rms": "#2a9d8f", "qr": "#e76f51", "fixed": "#8e6bbf",
          "adaptive": "#d4a017", "power": "#6c757d", "sgd": "#b5179e", "adamw": "#4d908e"}


def mean_ci(rows: dict, baseline: dict | None = None) -> tuple[float, float]:
    seeds = sorted(rows)
    values = np.array([100 * rows[s]["tta"] for s in seeds])
    if baseline is not None:
        values = values - np.array([100 * baseline[s]["tta"] for s in seeds])
    if len(values) < 2 or np.allclose(values.std(), 0):
        return float(values.mean()), 0.0
    half = stats.t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values))
    return float(values.mean()), float(half)


def style(ax, xlabel: str, ylabel: str, title: str) -> None:
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10, loc="left")
    ax.grid(True, color="#dddddd", linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def plot_search(root: Path, out: Path) -> None:
    meta, data = records(root, "search")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3))
    panels = [("Muon family", ("keller", "rms", "qr", "fixed", "adaptive", "power"), False),
              ("SGD on filters", ("sgd",), True), ("AdamW on filters", ("adamw",), True)]
    for ax, (title, methods, log) in zip(axes, panels):
        for m in methods:
            jobs = [c for c in meta["jobs"] if c["direction"]["method"] == m]
            if not jobs:
                continue
            pts = [mean_ci(data[key(c)]) for c in jobs]
            ax.errorbar([c["lr"] for c in jobs], [p[0] for p in pts], yerr=[p[1] for p in pts],
                        marker="o", ms=4, lw=1.4, capsize=2, color=COLORS[m], label=m)
        if log:
            ax.set_xscale("log")
        style(ax, "learning rate", "validation TTA accuracy (%)", title)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "search.png", dpi=180)
    fig.savefig(out / "search.pdf")
    plt.close(fig)


def plot_ablate(root: Path, out: Path) -> None:
    meta, data = records(root, "ablate")
    base = data[key(cfg("keller"))]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3))
    groups = [(("keller", "rms"), "steps", "Newton–Schulz steps"),
              (("fixed", "adaptive"), "mix", "mixing weight / cap"),
              (("power",), "alpha", "singular-value exponent")]
    for ax, (methods, field, xlabel) in zip(axes, groups):
        drawn = False
        for m in methods:
            jobs = [c for c in meta["jobs"] if c["direction"]["method"] == m]
            if not jobs:
                continue
            pts = [mean_ci(data[key(c)], base) for c in jobs]
            ax.errorbar([c["direction"][field] for c in jobs], [p[0] for p in pts],
                        yerr=[p[1] for p in pts], marker="o", ms=4, lw=1.4, capsize=2,
                        color=COLORS[m], label=m)
            drawn = True
        ax.axhline(0, color="#555555", lw=0.8)
        style(ax, xlabel, "Δ TTA vs keller steps=3 (pp)", xlabel)
        if drawn:
            ax.legend(frameon=False, fontsize=8)
        else:
            ax.text(0.5, 0.5, "not run", transform=ax.transAxes, ha="center", color="#888888")
    fig.tight_layout()
    fig.savefig(out / "ablate.png", dpi=180)
    fig.savefig(out / "ablate.pdf")
    plt.close(fig)


def plot_final(root: Path, out: Path) -> None:
    meta, data = records(root, "final")
    selected = meta["selected"]
    fixed = [cfg(m) for m in selected if m not in ("sgd", "adamw")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.3), gridspec_kw=dict(width_ratios=[1, 1.4]))
    for ax, jobs, base_cfg, title in [
            (axes[0], fixed, cfg("keller"), "Fixed LR 0.24, test"),
            (axes[1], list(selected.values()), selected["keller"], "Validation-selected LR, test")]:
        base = data[key(base_cfg)]
        jobs = [c for c in jobs if c != base_cfg]
        # The filter-only SGD and AdamW controls sit about four points lower;
        # on a shared axis they would hide every difference among Muon variants.
        far = [c for c in jobs if c["direction"]["method"] in ("sgd", "adamw")]
        jobs = [c for c in jobs if c not in far]
        if far:
            text = "off scale: " + ", ".join(
                f"{c['direction']['method']} {mean_ci(data[key(c)], base)[0]:+.2f}" for c in far)
            ax.text(0.02, 0.86, text, transform=ax.transAxes, fontsize=8, color="#555555")
        pts = [mean_ci(data[key(c)], base) for c in jobs]
        ys = np.arange(len(jobs))[::-1]
        for y, c, p in zip(ys, jobs, pts):
            ax.errorbar(p[0], y, xerr=p[1], marker="o", ms=5, capsize=3,
                        color=COLORS[c["direction"]["method"]])
        ax.set_yticks(ys)
        ax.set_yticklabels([f"{label(c)} @ {c['lr']:g}" for c in jobs], fontsize=8)
        ax.axvline(0, color="#555555", lw=0.8)
        ax.axvspan(-0.1, 0.1, color="#eeeeee", zorder=0)
        style(ax, "Δ TTA vs Keller (pp), 95% CI; band = ±0.10 pp", "", title)
    fig.tight_layout()
    fig.savefig(out / "final.png", dpi=180)
    fig.savefig(out / "final.pdf")
    plt.close(fig)


def plot_diagnose(root: Path, out: Path) -> None:
    meta, data = records(root, "diagnose")
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.1))
    names = ["update RMS", "orthogonality residual", "cosine to momentum", "mixing weight λ"]
    for c in meta["jobs"]:
        m = c["direction"]["method"]
        steps = np.mean([row["step_means"] for row in data[key(c)].values()], axis=0)
        for j, ax in enumerate(axes):
            if j == 3 and m not in ("fixed", "adaptive"):
                continue
            ax.plot(steps[:, j], color=COLORS[m], lw=1.3, label=label(c))
    for ax, name in zip(axes, names):
        style(ax, "training step", "", name)
    axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "diagnose.png", dpi=180)
    fig.savefig(out / "diagnose.pdf")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, help="figure directory (default: <root>/figures)")
    parser.add_argument("--scale", type=float, default=1.0,
                        help="shrink the canvas by this factor so text is larger in print")
    args = parser.parse_args()
    out = args.out or args.root / "figures"
    out.mkdir(exist_ok=True)
    if args.scale != 1.0:
        subplots = plt.subplots

        def scaled(*a, figsize, **kw):
            return subplots(*a, figsize=tuple(args.scale * v for v in figsize), **kw)
        plt.subplots = scaled
    for phase, fn in [("search", plot_search), ("ablate", plot_ablate),
                      ("final", plot_final), ("diagnose", plot_diagnose)]:
        if (args.root / phase / "manifest.json").exists():
            fn(args.root, out)
            print(out / f"{phase}.png")


if __name__ == "__main__":
    main()
