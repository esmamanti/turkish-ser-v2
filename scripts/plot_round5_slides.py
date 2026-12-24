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
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, -0.13), ncol=len(series))


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name)
    plt.close(fig)
    print("->", OUT / name)


# 1. Test type decides the winner: TURK-SER vs real clips
fig, ax = plt.subplots(figsize=(9, 4.3), dpi=150)
grouped(ax, ["Yalnız TurEV", "TurEV + MELD", "Yalnız TURK-SER", "TurEV + MELD\n+ TURK-SER"],
        [("TURK-SER (okunan konuşma, 83 konuşmacı)", [0.65, 0.66, 0.80, 0.78]),
         ("Dizi klipleri (doğal konuşma, 60 satır)", [0.49, 0.75, 0.28, 0.66])],
        [GRAY, BLUE])
ax.set_ylabel("Macro-F1")
ax.set_title("Okunan konuşmada TURK-SER, doğal konuşmada MELD kazanıyor", loc="left", color=TEXT, fontsize=12.5)
save(fig, "slide_turkser_vs_dizi.png")

# 2. Speaker normalization on TURK-SER
fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
grouped(ax, ["Yalnız TurEV", "TurEV + MELD", "TurEV + MELD\n+ CREMA-D"],
        [("Normalizasyonsuz", [0.26, 0.36, 0.38]), ("Konuşmacı normalizasyonlu", [0.65, 0.66, 0.70])],
        [LIGHT, BLUE])
ax.axhline(0.25, color=TEXT2, lw=1, ls="--", label="Şans düzeyi ≈ 0.25")
ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, -0.13), ncol=3)
ax.set_ylabel("Macro-F1 (TURK-SER)")
ax.set_title("TURK-SER'de konuşmacı normalizasyonu şart", loc="left", color=TEXT, fontsize=12.5)
save(fig, "slide_normalizasyon.png")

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
