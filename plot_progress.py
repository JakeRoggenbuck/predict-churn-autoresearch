"""
Regenerate progress.png from results.tsv.
Usage: uv run plot_progress.py
"""

import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

data = []
with open("results.tsv") as f:
    reader = csv.DictReader(f, delimiter="\t")
    for i, row in enumerate(reader, 1):
        try:
            auc = float(row["val_auc"])
        except (ValueError, KeyError):
            continue
        data.append((i, auc, row["status"].strip(), row["description"].strip()))

xs     = [d[0] for d in data]
aucs   = [d[1] for d in data]
status = [d[2] for d in data]

# Running best
best, cur = [], -1.0
for a in aucs:
    cur = max(cur, a)
    best.append(cur)

fig, ax = plt.subplots(figsize=(13, 5))
fig.patch.set_facecolor('#0d1117')
ax.set_facecolor('#0d1117')

ax.plot(xs, best, color='#58a6ff', linewidth=2, zorder=2)

for x, auc, st in zip(xs, aucs, status):
    color  = '#3fb950' if st == 'keep' else '#f85149'
    marker = 'o'       if st == 'keep' else 'x'
    ax.scatter(x, auc, color=color, marker=marker, s=81, zorder=3,
               linewidths=2 if st == 'discard' else 1)

# Annotate first, last-best, and any new bests
best_auc = max(aucs)
annotated = set()
for x, auc, st, lbl in data:
    if x == 1 or (auc == best_auc and x not in annotated):
        short = lbl.split('(')[0].strip()[:30]
        if x == 1:
            short = "baseline"
        elif auc == best_auc:
            short = f"best ({auc:.5f})"
        ax.annotate(short, xy=(x, auc), xytext=(0, 13), textcoords='offset points',
                    ha='center', fontsize=7.5, color='#8b949e',
                    arrowprops=dict(arrowstyle='-', color='#30363d', lw=0.8))
        annotated.add(x)

ax.set_xlabel('experiment', color='#8b949e', fontsize=11)
ax.set_ylabel('val_auc', color='#8b949e', fontsize=11)
ax.set_title('Kaggle Playground S6E3 — Churn Prediction', color='#e6edf3', fontsize=13, pad=12)
ax.tick_params(colors='#8b949e')
ax.set_xticks(xs)
for spine in ax.spines.values():
    spine.set_edgecolor('#30363d')
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:.4f}'))
ax.set_ylim(min(aucs) - 0.0003, max(aucs) + 0.0006)
ax.set_xlim(0.5, len(data) + 0.5)
ax.grid(axis='y', color='#21262d', linewidth=0.8, zorder=0)

keep_patch    = mpatches.Patch(color='#3fb950', label='kept')
discard_patch = mpatches.Patch(color='#f85149', label='discarded')
best_line     = mpatches.Patch(color='#58a6ff', label='best so far')
ax.legend(handles=[keep_patch, discard_patch, best_line],
          facecolor='#161b22', edgecolor='#30363d',
          labelcolor='#8b949e', fontsize=9)

plt.tight_layout()
plt.savefig('progress.png', dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
print(f"Saved progress.png ({len(data)} experiments, best val_auc={best_auc:.6f})")
