#!/usr/bin/env python3
"""Generate figures for the four-model Clippy comparison paper."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

OUT = Path("/home/claude/paper/figures")
OUT.mkdir(exist_ok=True, parents=True)

# Consistent academic style
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
    "grid.linewidth": 0.5,
})

MODELS = ["ChatGPT 5.2", "DeepSeek V3", "Claude Sonnet 4.6", "Gemini 3.1 Pro"]
SHORT = ["ChatGPT 5.2", "DeepSeek V3", "Claude 4.6", "Gemini 3.1"]
COLORS = ["#4C72B0", "#55A868", "#C44E52", "#8172B2"]

# -----------------------------------------------------------------------------
# Figure 1: Mean Δ warning rate by model (case-average view)
# -----------------------------------------------------------------------------
mean_delta_rate = [-2.917, -3.851, -1.844, +0.324]

fig, ax = plt.subplots(figsize=(4.5, 3.0))
bars = ax.bar(SHORT, mean_delta_rate, color=COLORS, edgecolor="black", linewidth=0.6)
ax.axhline(0, color="black", linewidth=0.8)
ax.axhline(-1.0, color="gray", linewidth=0.6, linestyle=":")
ax.axhline(+1.0, color="gray", linewidth=0.6, linestyle=":")
ax.set_ylabel(r"Mean $\Delta$ warning rate (per 100 LOC)")
ax.set_title("Case-average remediation lift by model")
for b, v in zip(bars, mean_delta_rate):
    y = v - 0.25 if v < 0 else v + 0.15
    ax.text(b.get_x() + b.get_width()/2, y, f"{v:+.2f}",
            ha="center", va="top" if v < 0 else "bottom", fontsize=8)
ax.set_ylim(-5.0, 1.5)
fig.tight_layout()
fig.savefig(OUT / "mean_delta_warning_rate.pdf", bbox_inches="tight")
fig.savefig(OUT / "mean_delta_warning_rate.png", dpi=180, bbox_inches="tight")
plt.close(fig)

# -----------------------------------------------------------------------------
# Figure 2: LOC-weighted warning rates before vs after
# -----------------------------------------------------------------------------
weighted_before = [42.474, 42.275, 7.045, 6.152]
weighted_after  = [42.405, 39.555, 5.910, 6.469]

fig, ax = plt.subplots(figsize=(5.0, 3.2))
x = np.arange(len(SHORT))
w = 0.35
ax.bar(x - w/2, weighted_before, w, label="Before",
       color="#888888", edgecolor="black", linewidth=0.6)
ax.bar(x + w/2, weighted_after, w, label="After",
       color="#4C72B0", edgecolor="black", linewidth=0.6)
ax.set_xticks(x)
ax.set_xticklabels(SHORT)
ax.set_ylabel("Weighted warning rate (per 100 LOC)")
ax.set_title("LOC-weighted Clippy warning rate, before vs. after remediation")
ax.legend(loc="upper right", frameon=False)
for i, (b, a) in enumerate(zip(weighted_before, weighted_after)):
    ax.text(i - w/2, b + 1.0, f"{b:.1f}", ha="center", fontsize=7)
    ax.text(i + w/2, a + 1.0, f"{a:.1f}", ha="center", fontsize=7)
ax.set_ylim(0, max(weighted_before) * 1.18)
fig.tight_layout()
fig.savefig(OUT / "weighted_warning_rates.pdf", bbox_inches="tight")
fig.savefig(OUT / "weighted_warning_rates.png", dpi=180, bbox_inches="tight")
plt.close(fig)

# -----------------------------------------------------------------------------
# Figure 3: Trade-off counts stacked bar
# -----------------------------------------------------------------------------
# columns: improvement, regression, trade-off, quality-equivalent
counts = {
    "Net improvement":   [7, 13, 4, 4],
    "Net regression":    [9, 6, 5, 4],
    "Cross-quality trade-off": [5, 4, 2, 1],
    "Quality-equivalent": [14, 12, 17, 18],
}
cats = list(counts.keys())
seg_colors = ["#55A868", "#C44E52", "#DD8452", "#B8B8B8"]

fig, ax = plt.subplots(figsize=(5.0, 3.2))
bottom = np.zeros(len(SHORT))
for cat, color in zip(cats, seg_colors):
    vals = np.array(counts[cat])
    ax.bar(SHORT, vals, bottom=bottom, label=cat, color=color,
           edgecolor="black", linewidth=0.5)
    for i, v in enumerate(vals):
        if v >= 2:
            ax.text(i, bottom[i] + v/2, str(v), ha="center", va="center",
                    fontsize=7, color="white" if cat != "Quality-equivalent" else "black")
    bottom += vals
ax.set_ylabel("Number of cases")
ax.set_title("Outcome distribution across 35 paired comparisons per model")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12),
          ncol=2, frameon=False, fontsize=7)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "tradeoff_counts.pdf", bbox_inches="tight")
fig.savefig(OUT / "tradeoff_counts.png", dpi=180, bbox_inches="tight")
plt.close(fig)

# -----------------------------------------------------------------------------
# Figure 4: Pairwise heatmap
# -----------------------------------------------------------------------------
matrix = np.array([
    [ 0.000, +0.934, -0.618, -3.520],
    [-0.934,  0.000, -0.800, -4.927],
    [+0.618, +0.800,  0.000, -2.272],
    [+3.520, +4.927, +2.272,  0.000],
])

fig, ax = plt.subplots(figsize=(4.5, 3.6))
vmax = np.abs(matrix).max()
im = ax.imshow(matrix, cmap="RdBu", vmin=-vmax, vmax=vmax, aspect="auto")
ax.set_xticks(range(len(SHORT))); ax.set_xticklabels(SHORT, rotation=20, ha="right")
ax.set_yticks(range(len(SHORT))); ax.set_yticklabels(SHORT)
for i in range(len(SHORT)):
    for j in range(len(SHORT)):
        v = matrix[i, j]
        ax.text(j, i, f"{v:+.2f}" if i != j else "—",
                ha="center", va="center",
                color="white" if abs(v) > vmax * 0.55 else "black",
                fontsize=8)
ax.set_title("Pairwise mean $\\Delta$ warning-rate (row $-$ column)")
fig.colorbar(im, ax=ax, fraction=0.04, pad=0.04,
             label="warnings per 100 LOC")
ax.grid(False)
fig.tight_layout()
fig.savefig(OUT / "pairwise_heatmap.pdf", bbox_inches="tight")
fig.savefig(OUT / "pairwise_heatmap.png", dpi=180, bbox_inches="tight")
plt.close(fig)

# -----------------------------------------------------------------------------
# Figure 5: Pipeline diagram (drawn with matplotlib boxes)
# -----------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(9.0, 2.4))
ax.set_xlim(0, 10); ax.set_ylim(0, 3)
ax.axis("off")

steps = [
    ("SonarQube\nDebt Identification",     0.6, "#DCE7F2"),
    ("Targeted\nRemediation",              2.4, "#DCE7F2"),
    ("Before / After\nC Code Regions",     4.2, "#FCEBD5"),
    ("Translation by\n4 LLM Models",       6.0, "#FCEBD5"),
    ("Clippy Static\nAnalysis",            7.8, "#D9EAD3"),
    ("Comparison\n& Aggregation",          9.4, "#D9EAD3"),
]
box_w, box_h = 1.55, 1.6
for label, x, color in steps:
    rect = plt.Rectangle((x - box_w/2, 0.7), box_w, box_h,
                         facecolor=color, edgecolor="black", linewidth=1.0)
    ax.add_patch(rect)
    ax.text(x, 0.7 + box_h/2, label, ha="center", va="center", fontsize=9)

for i in range(len(steps) - 1):
    x1 = steps[i][1] + box_w/2
    x2 = steps[i+1][1] - box_w/2
    ax.annotate("", xy=(x2, 1.5), xytext=(x1, 1.5),
                arrowprops=dict(arrowstyle="->", color="black", lw=1.2))

ax.text(1.5, 0.35, "C-level pipeline", fontsize=8, style="italic",
        color="#4A6FA5", ha="center")
ax.text(5.1, 0.35, "Translation",       fontsize=8, style="italic",
        color="#B57339", ha="center")
ax.text(8.6, 0.35, "Evaluation",        fontsize=8, style="italic",
        color="#557F44", ha="center")

fig.savefig(OUT / "pipeline.pdf", bbox_inches="tight")
fig.savefig(OUT / "pipeline.png", dpi=180, bbox_inches="tight")
plt.close(fig)

# -----------------------------------------------------------------------------
# Figure 6: Aggregate lint deltas (top movers)
# -----------------------------------------------------------------------------
lints = [
    ("unsafe_op_in_unsafe_fn", -31),
    ("unused_assignments",     -23),
    ("unused_variables",       -22),
    ("collapsible_match",      -11),
    ("dead_code",               -9),
    ("unused_imports",          +2),
    ("unexpected_cfgs",         +2),
    ("too_many_arguments",      +3),
    ("missing_safety_doc",     +25),
]
lints_sorted = sorted(lints, key=lambda r: r[1])
names = [n for n, _ in lints_sorted]
vals  = [v for _, v in lints_sorted]
colors = ["#55A868" if v < 0 else "#C44E52" for v in vals]

fig, ax = plt.subplots(figsize=(5.5, 3.4))
ax.barh(names, vals, color=colors, edgecolor="black", linewidth=0.5)
ax.axvline(0, color="black", linewidth=0.8)
ax.set_xlabel("Aggregate $\\Delta$ count (after $-$ before, all four models)")
ax.set_title("Most remediation-sensitive Clippy lints")
for i, v in enumerate(vals):
    ax.text(v + (0.6 if v >= 0 else -0.6), i, f"{v:+d}",
            va="center", ha="left" if v >= 0 else "right", fontsize=8)
ax.grid(axis="x", alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "lint_top_movers.pdf", bbox_inches="tight")
fig.savefig(OUT / "lint_top_movers.png", dpi=180, bbox_inches="tight")
plt.close(fig)

print("Figures written to", OUT)
for p in sorted(OUT.glob("*.pdf")):
    print(" -", p.name)
