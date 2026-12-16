"""Render the chunking comparison chart from eval_chunking.py --json output.
Usage: python plot_chunking.py docs/chunking_results_tfidf.json docs/chunking_comparison.png
"""
import json, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

src, out = sys.argv[1], sys.argv[2]
res = json.load(open(src))
embedder = res[0].get("embedder") or "structural"
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]   # fixed per strategy (validated palette)
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
all_panels = [
    ("clean_end",      "Chunks ending on a sentence boundary (%)"),
    ("answer_intact",  "Answer kept whole in one chunk (%)"),
    ("hit@3",          f"Answer in top-3 retrieved (%)\nembedder: {embedder}, {len(res[0].get('hit@3', []) or [])} questions"),
]
panels = [(k, t) for k, t in all_panels if isinstance(res[0].get(k), (int, float))]
fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 4.6), facecolor="white")
axes = [axes] if len(panels) == 1 else list(axes)
for ax, (key, title) in zip(axes, panels):
    vals = [r[key] for r in res]
    bars = ax.bar(range(len(res)), vals, color=COLORS, width=0.68, edgecolor="white", linewidth=2)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 2, f"{v}", ha="center", va="bottom",
                fontsize=11, color=INK, fontweight="bold")
    ax.set_ylim(0, 112); ax.set_xticks([])
    ax.set_title(title, fontsize=10.5, color=INK, loc="left", pad=10)
    ax.set_facecolor("white")
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    ax.tick_params(axis="y", colors=MUTED, length=0, labelsize=9)
handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in COLORS]
fig.legend(handles, [r["strategy"] for r in res], loc="lower center", ncol=2, frameon=False,
           fontsize=10, labelcolor=INK)
total_chars = sum(r["mean_chars"] * r["chunks"] for r in res) // len(res)
fig.suptitle(f"Chunking strategies  ·  ~{total_chars:,} chars  ·  500-char target",
             fontsize=12.5, color=INK, x=0.01, ha="left", y=0.99)
fig.tight_layout(rect=(0, 0.14, 1, 0.95))
fig.savefig(out, dpi=150, facecolor="white", bbox_inches="tight")
