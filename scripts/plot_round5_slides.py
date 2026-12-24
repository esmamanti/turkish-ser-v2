"""Slide figures for the round-5 results (TURK-SER, normalization, transfer, methods, layer weights).

Numbers from docs/deney_notlari.md, "Tur 5".

    python scripts/plot_round5_slides.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "docs" / "img"
BLUE, ORANGE, GRAY, LIGHT = "#257de0", "#f47230", "#b4b4b4", "#dcdcdc"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
                     "xtick.color": TEXT, "ytick.color": TEXT2, "font.family": "DejaVu Sans"})


def style(ax, grid="y"):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.grid(axis=grid, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def grouped(ax, groups, series, colors, ymax=1.0, fmt="{:.2f}"):
    x = np.arange(len(groups))
    w = 0.8 / len(series)
    for i, ((name, vals), c) in enumerate(zip(series, colors)):
        xs = x - 0.4 + w * (i + 0.5)
        ax.bar(xs, vals, width=w - 0.04, color=c, label=name)
        for xi, v in zip(xs, vals):
            ax.text(xi, v + ymax * 0.015, fmt.format(v), ha="center", va="bottom", fontsize=10, color=TEXT)
    ax.set_xticks(x, groups)
    ax.set_ylim(0, ymax)
    style(ax)
    # push the legend below the tallest (multi-line) group label
    lines = max(g.count("\n") + 1 for g in groups)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, -0.13 - 0.065 * max(0, lines - 2)), ncol=len(series))


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name)
    plt.close(fig)
    print("->", OUT / name)


# 1. Test type decides the winner: TURK-SER vs real clips
fig, ax = plt.subplots(figsize=(9, 4.3), dpi=150)
grouped(ax, ["TurEV ile\neğitilen", "TurEV + MELD\nile eğitilen", "TURK-SER ile\neğitilen", "TurEV + MELD\n+ TURK-SER\nile eğitilen"],
        [("Test: TURK-SER (okunan konuşma, 83 konuşmacı)", [0.65, 0.66, 0.80, 0.78]),
         ("Test: Dizi klipleri (doğal konuşma, 60 satır)", [0.49, 0.75, 0.28, 0.66])],
        [GRAY, BLUE])
ax.set_ylabel("Macro-F1")
ax.set_title("Her test seti, kendine benzeyen veriyle eğitilen modelde en iyi", loc="left", color=TEXT, fontsize=12.5)
save(fig, "slide_turkser_vs_dizi.png")

# 2. Speaker normalization: same model (trained on TurEV), two test sets
fig, axes = plt.subplots(1, 2, figsize=(9, 4.4), dpi=150, sharey=True)
panels = [
    ("TURK-SER testi", [0.26, 0.65], "Her konuşmacı bütün duyguları okuyor:\nkişinin ortalaması dengeli, normalizasyon işe yarıyor."),
    ("Dizi klipleri testi", [0.49, 0.46], "Karakter sahne boyunca tek duyguda:\nkişinin ortalaması o duygu oluyor, normalizasyon bozuyor."),
]
for ax, (name, vals, note) in zip(axes, panels):
    style(ax)
    bars = ax.bar([0, 1], vals, width=0.6, color=[LIGHT, BLUE])
    for x, v in zip([0, 1], vals):
        ax.text(x, v + 0.02, f"{v:.2f}", ha="center", color=TEXT, fontsize=12, fontweight="bold" if x == 1 else "normal")
    ax.set_xticks([0, 1], ["Normalizasyonsuz", "Konuşmacı\nnormalizasyonlu"])
    ax.set_ylim(0, 1)
    ax.set_title(name, color=TEXT, fontsize=12)
    ax.text(0.5, -0.30, note, transform=ax.transAxes, ha="center", va="top", fontsize=9.5, color=TEXT2)
axes[0].set_ylabel("Macro-F1")
fig.suptitle("Konuşmacı normalizasyonu: TURK-SER'de büyük kazanç, dizide işe yaramıyor", x=0.02, ha="left",
             color=TEXT, fontsize=12.5)
fig.tight_layout()
fig.text(0.02, -0.06, "Aynı model: Whisper-small katman 12 + lojistik regresyon, TurEV ile eğitildi.", fontsize=9, color=TEXT2)
# notes sit below the axes, so save with a tight bbox instead of save()
fig.savefig(OUT / "slide_normalizasyon.png", bbox_inches="tight", pad_inches=0.25)
plt.close(fig)

# 3. Transfer between the two Turkish corpora
fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
labels = ["TurEV → TURK-SER\n(6 konuşmacıdan öğren)", "TURK-SER → TurEV\n(83 konuşmacıdan öğren)"]
own, cross = [0.80, 0.67], [0.65, 0.58]
y = np.arange(2)[::-1]
ax.barh(y + 0.18, own, height=0.34, color=LIGHT, label="Test verisinin kendi içinde eğitilen model")
ax.barh(y - 0.18, cross, height=0.34, color=BLUE, label="Diğer veri setiyle eğitilen model")
for yi, o, c in zip(y, own, cross):
    ax.text(o + 0.01, yi + 0.18, f"{o:.2f}", va="center", fontsize=10, color=TEXT)
    ax.text(c + 0.01, yi - 0.18, f"{c:.2f}   (kayıp {c - o:+.2f})", va="center", fontsize=10, color=TEXT,
            fontweight="bold")
ax.set_yticks(y, labels)
ax.set_xlim(0, 1)
ax.set_xlabel("Macro-F1 (konuşmacı normalizasyonlu)")
style(ax, "x")
ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, -0.2), ncol=1)
ax.set_title("Çok konuşmacılı veri daha iyi genelliyor", loc="left", color=TEXT, fontsize=12.5)
save(fig, "slide_aktarim.png")

# 4. Methods: frozen layer 12 vs layer fusion vs LoRA
fig, ax = plt.subplots(figsize=(9, 4.3), dpi=150)
grouped(ax, ["Dizi klipleri", "TURK-SER"],
        [("Dondurulmuş Whisper, katman 12", [0.75, 0.66]),
         ("13 katman birleşimi", [0.59, 0.65]),
         ("LoRA fine-tuning", [0.65, 0.64])],
        [BLUE, GRAY, LIGHT])
ax.set_ylabel("Macro-F1")
ax.set_title("Daha karmaşık yöntemler basit modeli geçemedi (TurEV + MELD)", loc="left", color=TEXT, fontsize=12.5)
save(fig, "slide_yontemler.png")

# 5. Learned layer weights
w = [0.01, 0.01, 0.01, 0.01, 0.01, 0.02, 0.01, 0.48, 0.09, 0.04, 0.07, 0.21, 0.05]
fig, ax = plt.subplots(figsize=(8, 3.8), dpi=150)
cols = [BLUE if v == max(w) else (ORANGE if v >= 0.2 else GRAY) for v in w]
ax.bar(range(13), w, color=cols, width=0.7)
for i, v in enumerate(w):
    if v >= 0.05:
        ax.text(i, v + 0.01, f"{v:.2f}", ha="center", fontsize=10, color=TEXT)
ax.set_xticks(range(13), [str(i) for i in range(13)])
ax.set_xlabel("Whisper-small katmanı (0 = giriş, 12 = son)")
ax.set_ylabel("Öğrenilen ağırlık")
ax.set_ylim(0, 0.56)
style(ax)
ax.set_title("Doğal veriyle model en çok orta katmana (7) bakıyor", loc="left", color=TEXT, fontsize=12.5)
save(fig, "slide_katman_agirliklari.png")


# 6. All training-data choices on the real clips, TURK-SER included
rows = [("Yalnız TurEV (önceki)", 0.49, GRAY),
        ("TurEV + MELD", 0.75, BLUE),
        ("TurEV + MELD + CREMA-D", 0.72, GRAY),
        ("TurEV + MELD + ShEMO", 0.69, GRAY),
        ("TurEV + MELD + TURK-SER", 0.66, ORANGE),
        ("TurEV + MELD + metin", 0.66, GRAY),
        ("emotion2vec+ (eğitimsiz)", 0.47, GRAY),
        ("Yalnız TURK-SER", 0.28, ORANGE),
        ('Hep "Üzgün" (referans)', 0.22, LIGHT)]
fig, ax = plt.subplots(figsize=(8.5, 4.6), dpi=150)
y = np.arange(len(rows))[::-1]
ax.barh(y, [r[1] for r in rows], color=[r[2] for r in rows], height=0.62)
for yi, (name, v, _) in zip(y, rows):
    ax.text(v + 0.01, yi, f"{v:.2f}", va="center", fontsize=10, color=TEXT,
            fontweight="bold" if name == "TurEV + MELD" else "normal")
ax.set_yticks(y, [r[0] for r in rows])
ax.set_xlim(0, 1)
ax.set_xlabel("Macro-F1 (gerçek dizi klipleri, 60 satır)")
style(ax, "x")
handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, ORANGE, GRAY)]
ax.legend(handles, ["En iyi", "TURK-SER ile", "Diğer denemeler"], frameon=False,
          loc="upper left", bbox_to_anchor=(0, -0.13), ncol=3)
ax.set_title("Hangi eğitim verisi gerçek konuşmada işe yaradı?", loc="left", color=TEXT, fontsize=12.5)
save(fig, "slide_egitim_verisi.png")


# 7-8. Per-emotion recall tables as shaded grids
def recall_grid(rows, cols, title, note, name, best):
    vals = np.array([r[1] for r in rows], dtype=float)
    fig, ax = plt.subplots(figsize=(1.6 * len(cols) + 3.4, 0.5 * len(rows) + 1.7), dpi=150)
    cmap = plt.matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#f4f8fd", "#257de0"])
    ax.imshow(vals, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            v = vals[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=10.5,
                    color="white" if v > 0.62 else TEXT, fontweight="bold" if rows[i][0] == best else "normal")
    ax.set_xticks(range(len(cols)), cols, color=TEXT)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], color=TEXT)
    for t in ax.get_yticklabels():
        if t.get_text() == best:
            t.set_fontweight("bold")
    ax.set_xticks(np.arange(-0.5, len(cols)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(rows)), minor=True)
    ax.grid(which="minor", color="white", lw=2)
    ax.axvline(len(cols) - 1.5, color=TEXT2, lw=1.2)
    ax.tick_params(length=0, which="both")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, loc="left", color=TEXT, fontsize=12.5, pad=28)
    fig.text(0.01, 0.01, note, fontsize=9, color=TEXT2)
    save(fig, name)


recall_grid(
    [("Yalnız TurEV", [0.65, 0.00, 0.90, 0.49]),
     ("TurEV + MELD", [0.95, 0.45, 0.79, 0.75]),
     ("TurEV + MELD + CREMA-D", [0.85, 0.45, 0.76, 0.72]),
     ("TurEV + MELD + ShEMO", [0.65, 0.55, 0.86, 0.69]),
     ("TurEV + MELD + TURK-SER", [0.95, 0.55, 0.52, 0.66]),
     ("Yalnız TURK-SER", [0.25, 0.73, 0.10, 0.28]),
     ("TurEV + MELD, 13 katman", [1.00, 0.36, 0.48, 0.59]),
     ("TurEV + MELD, LoRA", [0.95, 0.73, 0.45, 0.65]),
     ("emotion2vec+ (eğitimsiz)", [0.35, 0.55, 0.34, 0.47])],
    ["Kızgın", "Sakin", "Üzgün", "Macro-F1"],
    "Dizi klipleri: duygu bazında doğru bulma oranı (recall)",
    "Müziksiz ses, 2 sn pencere, global model; 60 satır. Kliplerde mutlu sahne yok.",
    "slide_duygu_dizi.png", "TurEV + MELD")

recall_grid(
    [("Yalnız TurEV", [0.74, 0.59, 0.76, 0.51, 0.65]),
     ("TurEV + MELD", [0.78, 0.48, 0.75, 0.68, 0.66]),
     ("TurEV + MELD + CREMA-D", [0.76, 0.50, 0.82, 0.74, 0.70]),
     ("TurEV + MELD + ShEMO", [0.77, 0.46, 0.74, 0.67, 0.65]),
     ("TurEV + MELD, 13 katman", [0.80, 0.38, 0.78, 0.71, 0.65]),
     ("TurEV + MELD, LoRA", [0.73, 0.42, 0.69, 0.77, 0.64]),
     ("Yalnız TURK-SER", [0.88, 0.71, 0.90, 0.73, 0.80]),
     ("TURK-SER + TurEV + MELD", [0.89, 0.58, 0.87, 0.81, 0.78])],
    ["Kızgın", "Sakin", "Mutlu", "Üzgün", "Macro-F1"],
    "TURK-SER: duygu bazında doğru bulma oranı (recall)",
    "Konuşmacı normalizasyonlu; TURK-SER ile eğitilenler görülmemiş konuşmacılarda test edildi (5 kat).",
    "slide_duygu_turkser.png", "Yalnız TURK-SER")
