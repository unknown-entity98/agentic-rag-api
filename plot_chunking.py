"""Render the chunking comparison chart from eval_chunking.py --json output.
Usage: python plot_chunking.py docs/chunking_results_tfidf.json docs/chunking_comparison.png
"""
import json, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

src, out = sys.argv[1], sys.argv[2]
res = json.load(open(src))
embedder = res[0]["embedder"]
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]   # fixed per strategy (validated palette)
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
panels = [
    ("clean_end", "Chunks ending on a sentence boundary (%)"),
    ("answer_intact", "Answer kept whole in one chunk (%)"),
    ("hit@3", f"Answer in top-3 retrieved (%)\nTF-IDF stand-in for MiniLM, 10 questions"),
]
fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), facecolor="white")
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
fig.legend(handles, [r["strategy"] for r in res], loc="lower center", ncol=4, frameon=False,
           fontsize=10, labelcolor=INK)
fig.suptitle("Chunking strategies on the ProofFlow AI PDF (28k chars, 500-char chunks)",
             fontsize=12.5, color=INK, x=0.01, ha="left", y=0.99)
fig.tight_layout(rect=(0, 0.08, 1, 0.95))
fig.savefig(out, dpi=150, facecolor="white")
