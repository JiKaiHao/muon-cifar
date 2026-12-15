#!/usr/bin/env python
"""Build the two camera-ready figures for the ICLR course report.

Only reads existing runs/*/history.jsonl files; does not train anything.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
OUT = ROOT / "paper" / "iclr2026_submission" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 9.2,
        "axes.titlesize": 10.0,
        "axes.labelsize": 9.2,
        "legend.fontsize": 8.3,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "lines.linewidth": 1.45,
        "axes.linewidth": 0.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    }
)


def read_history(run_dir: Path) -> list[dict]:
    with (run_dir / "history.jsonl").open() as f:
        return [json.loads(line) for line in f if line.strip()]


def stack(histories: list[list[dict]], key: str) -> np.ndarray:
    return np.asarray([[h[key] for h in hist] for hist in histories], dtype=float)


def time_stack(histories: list[list[dict]]) -> np.ndarray:
    rows = []
    for hist in histories:
        seconds = np.cumsum([h["seconds"] for h in hist])
        rows.append(seconds)
    return np.asarray(rows, dtype=float) / 60.0


def mean_sd(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return x.mean(axis=0), x.std(axis=0, ddof=1)


# --------------------------------------------------------------------------
# Figure 1: epoch- and wall-clock-to-accuracy for all four main configurations
# --------------------------------------------------------------------------
configs = [
    ("sgd", "SGD ($\\eta$ = 0.05)", "#1f77b4", [RUNS / "main" / f"sgd_s{s}" for s in range(3)]),
    ("sgd01", "SGD ($\\eta$ = 0.1)", "#6a3d9a", [RUNS / "sgd_lr01" / f"sgd_s{s}" for s in range(3)]),
    ("adamw", "AdamW ($\\eta$ = $10^{-3}$)", "#e08214", [RUNS / "main" / f"adamw_s{s}" for s in range(3)]),
    ("muon", "Muon (5 NS steps, $\\eta$ = $3\\times10^{-3}$)", "#3a923a", [RUNS / "main" / f"muon_s{s}" for s in range(3)]),
]

fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.65), sharey=True)
for key, label, color, paths in configs:
    hists = [read_history(p) for p in paths]
    epochs = np.arange(1, len(hists[0]) + 1)
    acc_mean, acc_sd = mean_sd(stack(hists, "test_acc") * 100)
    t_mean, t_sd = mean_sd(time_stack(hists))
    axes[0].plot(epochs, acc_mean, color=color, label=label)
    axes[0].fill_between(epochs, acc_mean - acc_sd, acc_mean + acc_sd, color=color, alpha=0.12, linewidth=0)
    axes[1].plot(t_mean, acc_mean, color=color, label=label)
    axes[1].fill_between(t_mean, acc_mean - acc_sd, acc_mean + acc_sd, color=color, alpha=0.12, linewidth=0)

axes[0].set_xlim(0, 100)
axes[1].set_xlim(0, 38)
for ax in axes:
    ax.set_ylim(50, 96.5)
    ax.grid(alpha=0.18, linewidth=0.45)
axes[0].set_xlabel("Epoch")
axes[1].set_xlabel("Wall-clock time (minutes)")
axes[0].set_ylabel("Test accuracy (%)")
axes[0].set_title("(a) Progress per epoch", loc="left")
axes[1].set_title("(b) Progress per wall-clock minute", loc="left")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.09), columnspacing=0.9, handlelength=1.4)
fig.tight_layout(w_pad=1.2)
fig.savefig(OUT / "main_curves.pdf")
fig.savefig(OUT / "main_curves.png", dpi=220)
plt.close(fig)


# --------------------------------------------------------------------------
# Figure 2: Newton--Schulz step ablation, three diagnostics of the last epoch
# --------------------------------------------------------------------------
steps = [1, 2, 3, 5]
step_dirs = {
    1: [RUNS / "ablation" / f"ns1_s{s}" for s in range(3)],
    2: [RUNS / "ablation" / f"ns2_s{s}" for s in range(3)],
    3: [RUNS / "ablation" / f"ns3_s{s}" for s in range(3)],
    5: [RUNS / "main" / f"muon_s{s}" for s in range(3)],
}

acc_last, acc_best, residual, rms = [], [], [], []
for ns in steps:
    hists = [read_history(p) for p in step_dirs[ns]]
    acc = stack(hists, "test_acc") * 100
    acc_last.append(acc[:, -1])
    acc_best.append(acc.max(axis=1))
    residual.append(np.array([h[-1]["ortho_residual"] for h in hists]))
    rms.append(np.array([h[-1]["update_rms"] for h in hists]))

fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.05))
# Accuracy: show final-epoch values; best values are reported in the table.
m, s = mean_sd(np.stack(acc_last, axis=1))
axes[0].errorbar(steps, m, yerr=s, color="#1f4e79", marker="o", ms=4, capsize=2.5, lw=1.1)
axes[0].set_ylabel("Final test accuracy (%)")
axes[0].set_ylim(93.6, 95.15)

m, s = mean_sd(np.stack(residual, axis=1))
axes[1].errorbar(steps, m, yerr=s, color="#9c5700", marker="o", ms=4, capsize=2.5, lw=1.1)
axes[1].set_ylabel("Orthogonality residual $r$")
axes[1].set_ylim(0.3, 1.02)

m, s = mean_sd(np.stack(rms, axis=1))
axes[2].errorbar(steps, m, yerr=s, color="#2e7d32", marker="o", ms=4, capsize=2.5, lw=1.1)
axes[2].set_ylabel("Update RMS")
axes[2].set_ylim(0.02, 0.21)

titles = ["(a) Accuracy", "(b) Orthogonality residual", "(c) Update RMS"]
for ax, title in zip(axes, titles):
    ax.set_xlabel("Newton--Schulz steps")
    ax.set_xticks(steps)
    ax.set_xlim(0.6, 5.4)
    ax.set_title(title, loc="left")
    ax.grid(alpha=0.18, linewidth=0.45)
fig.tight_layout(w_pad=1.0)
fig.savefig(OUT / "ns_ablation.pdf")
fig.savefig(OUT / "ns_ablation.png", dpi=220)
plt.close(fig)

print("wrote", OUT / "main_curves.pdf", "and", OUT / "ns_ablation.pdf")
