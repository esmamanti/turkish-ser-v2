"""Figure for README section 6: every model on the three test sets.

Numbers from docs/deney_notlari.md, "Tur 5" (TURK-SER: speaker-normalized; TurEV LOSO and
real clips: global, müziksiz ses, 2 s window). Missing bars: test not valid for that model.

    python scripts/plot_round5.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "docs" / "img"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10.5, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
                     "xtick.color": TEXT, "ytick.color": TEXT2, "font.family": "DejaVu Sans"})

MODELS = ["Yalnız\nTurEV", "TurEV +\nMELD", "Yalnız\nTURK-SER", "TurEV + MELD\n+ TURK-SER",
          "TurEV + MELD\n13 katman", "TurEV + MELD\nLoRA"]
TESTS = [("TURK-SER (yeni konuşmacılar)", "#b4b4b4", [0.65, 0.66, 0.80, 0.78, 0.65, 0.64]),
         ("TurEV LOSO", "#f47230", [0.55, 0.49, None, 0.54, 0.49, None]),
         ("Dizi klipleri", "#257de0", [0.49, 0.75, 0.28, 0.66, 0.59, 0.65])]

fig, ax = plt.subplots(figsize=(10, 4.4), dpi=150)
x = np.arange(len(MODELS))
w = 0.8 / len(TESTS)
for i, (name, color, vals) in enumerate(TESTS):
    xs = x - 0.4 + w * (i + 0.5)
    for xi, v in zip(xs, vals):
        if v is None:
            ax.text(xi, 0.02, "–", ha="center", va="bottom", color=TEXT2, fontsize=9)
            continue
        ax.bar(xi, v, width=w - 0.03, color=color, label=name if xi == xs[0] or vals[0] is None else None)
        ax.text(xi, v + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5, color=TEXT)
handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, c, _ in TESTS]
ax.legend(handles, [n for n, _, _ in TESTS], frameon=False, loc="upper left", bbox_to_anchor=(0, -0.2), ncol=3)
ax.set_xticks(x, MODELS)
ax.set_ylim(0, 1.0)
ax.set_ylabel("Macro-F1")
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.grid(axis="y", color=GRID, lw=0.8)
ax.set_axisbelow(True)
ax.tick_params(length=0)
ax.set_title("Her test setinde ona en çok benzeyen eğitim verisi kazanıyor", loc="left", color=TEXT, fontsize=12)
fig.tight_layout()
fig.savefig(OUT / "round5_summary.png")
print("->", OUT / "round5_summary.png")
