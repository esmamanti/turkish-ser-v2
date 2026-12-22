"""Learned weighted sum of all 13 Whisper-small layers instead of layer 12 alone.

Same data and tests as the layer-12 LogReg so the two can be compared directly:
  1. TurEV LOSO, trained on TurEV only and on TurEV + MELD
     (layer-12 LogReg for reference: 0.543 and 0.493, normalization-free)
  2. A final TurEV + MELD model saved as models/fusion_meld_whisper_small-all.joblib, which
     eval_testset.py (real clips) and eval_turkser.py --feature whisper_small@all --only a
     (TURK-SER) pick up like any other model.
The learned layer weights are printed, so we see which layers the model leans on.

Weight decay (the L2 strength of the linear head) is chosen like C for the LogReg: inner
GroupKFold over speakers, grid 0.01 / 0.03 / 0.1 / 0.3 (roughly the C = 0.1 ... 0.001 range).
In LOSO it is chosen on the first fold's training data and reused for the other folds.

Uses the cached features (data/features/*_whisper_small_norm.npz); no GPU needed.

    python scripts/layer_fusion.py
    python scripts/eval_testset.py --set dev --device cuda --model models/multi_meld_whisper_small-12.joblib models/fusion_meld_whisper_small-all.joblib
    python scripts/eval_turkser.py --feature whisper_small@all --only a
"""
import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import yaml
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from predict import load_cached  # noqa: E402
from train_eval import speaker_normalize  # noqa: E402
from ser.classifiers import LayerWeightedClassifier  # noqa: E402
from ser.dataset import read_manifest, read_splits  # noqa: E402

FEATURE = "whisper_small@all"
WD_GRID = [0.01, 0.03, 0.1, 0.3]


def load(name):
    cfg = yaml.safe_load(open(ROOT / "configs" / f"{name}.yaml", encoding="utf-8"))
    d = read_manifest(ROOT / cfg["manifest"])
    return load_cached(cfg, FEATURE, d), d.label.to_numpy(), (name + ":" + d.speaker.astype(str)).to_numpy(), cfg


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--extra", nargs="*", default=["meld"])
    ap.add_argument("--weight-decay", type=float, nargs="*", default=WD_GRID,
                    help="values to choose from by inner CV (one value = no search)")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--no-loso", action="store_true")
    args = ap.parse_args()

    Xt, yt, gt, cfg = load("turev")
    parts = [(Xt, yt, gt)] + [load(n)[:3] for n in args.extra]
    X = np.vstack([p[0] for p in parts])
    y = np.concatenate([p[1] for p in parts])
    g = np.concatenate([p[2] for p in parts])
    is_t = np.arange(len(y)) < len(yt)
    tag = "+".join(args.extra) or "turev"

    def model(wd):
        return LayerWeightedClassifier(weight_decay=wd, epochs=args.epochs)

    def pick_wd(Xp, yp, gp, label):
        if len(args.weight_decay) == 1:
            return args.weight_decay[0]
        res = {}
        for wd in args.weight_decay:
            f1s = [f1_score(yp[te], model(wd).fit(Xp[tr], yp[tr]).predict(Xp[te]), average="macro")
                   for tr, te in GroupKFold(n_splits=4).split(Xp, yp, gp)]
            res[wd] = float(np.mean(f1s))
        best = max(res, key=res.get)
        print(f"  [{label}] iç CV: " + "  ".join(f"wd={k:g}: {v:.3f}" for k, v in res.items()) + f"  -> {best:g}",
              flush=True)
        return best

    if not args.no_loso:
        print("== TurEV LOSO, 13 katman ağırlıklı toplam (normalizasyonsuz)")
        res = {"sadece turev": [], f"turev+{tag}": []}
        wds = {}
        for f in read_splits(ROOT / cfg["splits"]):
            test = is_t & np.isin(g, ["turev:" + s for s in f["test_speakers"]])
            for key, train in (("sadece turev", is_t & ~test), (f"turev+{tag}", ~test)):
                if key not in wds:
                    wds[key] = pick_wd(X[train], y[train], g[train], key)
                m = model(wds[key]).fit(X[train], y[train])
                res[key].append(f1_score(y[test], m.predict(X[test]), average="macro"))
            print(f"  {f['test_speakers'][0]}: sadece turev {res['sadece turev'][-1]:.3f} | "
                  f"turev+{tag} {res[f'turev+{tag}'][-1]:.3f}", flush=True)
        for k, v in res.items():
            print(f"  {k:20s} macro-F1 {np.mean(v):.3f} ± {np.std(v):.3f}")
        print("  karşılaştırma (katman 12 + LogReg): sadece turev 0.543, turev+meld 0.493")

    print(f"\n== Son model: TurEV + {tag}, tüm veri")
    m_glob = model(pick_wd(X, y, g, "global")).fit(X, y)
    Xn = speaker_normalize(X, g, np.ones(len(y), dtype=bool))
    m_spk = model(pick_wd(Xn, y, g, "konuşmacı norm.")).fit(Xn, y)
    w = m_glob.layer_weights_
    print("  öğrenilen katman ağırlıkları (0 = giriş, 12 = son):")
    print("   " + "  ".join(f"{i}:{v:.2f}" for i, v in enumerate(w)))
    print(f"  en ağır katman: {int(np.argmax(w))}")
    out = ROOT / "models" / f"fusion_{tag}_whisper_small-all.joblib"
    joblib.dump({"feature": FEATURE, "sr": int(cfg["sample_rate"]), "labels": list(cfg["labels"]),
                 "global_model": m_glob, "speaker_model": m_spk, "trained_on": ["turev", *args.extra],
                 "layer_weights": w}, out)
    print(f"-> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
