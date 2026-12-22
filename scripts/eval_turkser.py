"""TURK-SER experiments: test the saved models on it (scenario A) and train on it (scenario B1).

TURK-SER: 83 amateur speakers read 5 sentences in 8 emotions. Only Angry, Calm, Happy, Sad
(codes 5, 2, 3, 4) are shared with TurEV, so scores are on those 4 classes.

Scenario A, no retraining: every saved Whisper@12 model in models/ (turev_whisper_small-12,
multi_*) predicts all TURK-SER clips.
    global   model trained without speaker normalization, features as they are
    spknorm  speaker-normalized model; each TURK-SER speaker is standardized with the mean and
             std of their own 4-class clips (they read every emotion, so the reference is balanced)
  Code check: the TurEV-only speaker-normalized model's predictions for all 8 codes (each speaker
  normalized with all 8 of their emotions, so no code is favoured). If code 4 is mostly "Sad",
  the RAVDESS-style code reading (4 = sad) is supported. The global model is not used: on
  TURK-SER it calls almost everything "Sad".

Scenario B1, train and test on TURK-SER only (Whisper@12 + LogReg, C by inner GroupKFold):
    speaker-independent  5-fold GroupKFold over speakers (test speakers never seen)
    random               5-fold stratified random split, like the paper (the same speaker
                         can be in train and test)
  The gap between the two shows how much of a random-split score comes from known speakers.

Scenario B2 needs no new code:
    python scripts/train_multicorpus.py --extra meld turkser

    python scripts/prepare_extra.py turkser
    python scripts/extract_features.py --config configs/turkser_all.yaml --feature whisper_small --loudness-norm --device cuda
    python scripts/eval_turkser.py

Outputs in results/turkser/: senaryo_a.csv, kod_kontrol.csv, senaryo_b1.csv
"""
import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from train_eval import select_layers, speaker_normalize  # noqa: E402
from ser.dataset import read_manifest  # noqa: E402

LABELS = ["Angry", "Calm", "Happy", "Sad"]
HIGH = {"Angry", "Happy"}
TR = {"Angry": "Kızgın", "Calm": "Sakin", "Happy": "Mutlu", "Sad": "Üzgün"}
CODE_NAMES = {1: "1 (nötr?)", 2: "2 Sakin", 3: "3 Mutlu", 4: "4 (üzgün?)", 5: "5 Kızgın",
              6: "6 (korku?)", 7: "7 İğrenme", 8: "8 Şaşkınlık"}


def load_all(feature: str):
    """TURK-SER manifest (all 8 codes) and its features; also writes the 4-class cache for train_multicorpus."""
    cfg = yaml.safe_load(open(ROOT / "configs" / "turkser_all.yaml", encoding="utf-8"))
    df = read_manifest(ROOT / cfg["manifest"])
    name, _, layer = feature.partition("@")
    path = ROOT / cfg["features_dir"] / f"turkser_all_{name}_norm.npz"
    if not path.exists():
        raise SystemExit(f"{path.name} yok; önce: python scripts/extract_features.py --config configs/turkser_all.yaml "
                         f"--feature {name} --loudness-norm --device cuda")
    z = np.load(path, allow_pickle=True)
    if list(z["paths"]) != list(df.path):
        raise SystemExit(f"{path.name} manifest ile uyuşmuyor; extract_features.py'yi yeniden çalıştır")
    X_raw = np.nan_to_num(z["X"]).astype(np.float32)

    # 4-class cache with the same layout, so `train_multicorpus.py --extra turkser` can load it
    sub = ROOT / cfg["features_dir"] / f"turkser_{name}_norm.npz"
    four = read_manifest(ROOT / "data" / "manifests" / "turkser.csv")
    idx = pd.Series(range(len(df)), index=df.path)[four.path].to_numpy()
    if not sub.exists():
        np.savez_compressed(sub, X=X_raw[idx], paths=four.path.to_numpy(), feature_names=z["feature_names"])
        print(f"  4 sınıflı özellik dosyası yazıldı: {sub.relative_to(ROOT)}")
    return df, select_layers(X_raw, layer)


def scores(y, yp) -> dict:
    hi_t, hi_p = np.isin(y, list(HIGH)), np.isin(yp, list(HIGH))
    return {"macro_f1": f1_score(y, yp, labels=LABELS, average="macro"),
            "accuracy": accuracy_score(y, yp),
            "arousal_acc": float((hi_t == hi_p).mean()),
            **{f"recall_{TR[c]}": recall_score(y, yp, labels=[c], average="macro", zero_division=0)
               for c in LABELS}}


def scenario_a(df, X, out: Path) -> None:
    four = df.label.isin(LABELS).to_numpy()
    y = df.label.to_numpy()[four]
    spk = df.speaker.to_numpy()
    Xn = speaker_normalize(X, spk, four)  # reference: each speaker's own 4-class clips
    Xn_all = speaker_normalize(X, spk, np.ones(len(df), dtype=bool))  # for the code check: all 8 codes
    rows, check = [], None
    models = sorted(p for p in (ROOT / "models").glob("*.joblib")
                    if joblib.load(p).get("feature") == "whisper_small@12")
    for p in models:
        b = joblib.load(p)
        for kind, model, feats in (("global", b["global_model"], X), ("spknorm", b["speaker_model"], Xn)):
            yp_all = model.predict(feats)
            rows.append({"model": p.stem.replace("turev_", ""), "mod": kind, **scores(y, yp_all[four])})
        if p.stem == "turev_whisper_small-12":
            yp_check = b["speaker_model"].predict(Xn_all)
            check = pd.crosstab(df.code.map(CODE_NAMES), pd.Series(yp_check, name="tahmin").map(TR),
                                normalize="index").round(2)
    a = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
    a.to_csv(out / "senaryo_a.csv", index=False)
    print(f"\n== Senaryo A: kayıtlı modeller TURK-SER'de ({int(four.sum())} klip, "
          f"{df[four].speaker.nunique()} konuşmacı, yeniden eğitim yok)")
    print(a.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    if check is not None:
        check.to_csv(out / "kod_kontrol.csv")
        print("\n== Kod kontrolü: yalnız TurEV modeli (konuşmacı norm., 8 kodla) her kodu neye benzetiyor? (satır oranları)")
        print(check.to_string())


def fit_logreg(X, y, groups):
    est = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced"))
    search = GridSearchCV(est, {"logisticregression__C": [0.001, 0.01, 0.1, 1]}, scoring="f1_macro",
                          cv=GroupKFold(n_splits=4), n_jobs=-1)
    return search.fit(X, y, groups=groups).best_estimator_


def scenario_b1(df, X, out: Path) -> None:
    four = df.label.isin(LABELS).to_numpy()
    X, y, spk = X[four], df.label.to_numpy()[four], df.speaker.to_numpy()[four]
    Xn = speaker_normalize(X, spk, np.ones(len(y), dtype=bool))
    rows = []
    splits = {"konuşmacıdan bağımsız": list(GroupKFold(n_splits=5).split(X, y, spk)),
              "rastgele (makaledeki gibi)": list(StratifiedKFold(5, shuffle=True, random_state=0).split(X, y))}
    for split_name, folds in splits.items():
        for norm, feats in (("normalizasyonsuz", X), ("konuşmacı norm.", Xn)):
            per = []
            for tr, te in folds:
                m = fit_logreg(feats[tr], y[tr], spk[tr])
                per.append(scores(y[te], m.predict(feats[te])))
            d = pd.DataFrame(per)
            rows.append({"bölme": split_name, "özellik": norm,
                         "macro_f1": d.macro_f1.mean(), "macro_f1_std": d.macro_f1.std(),
                         **{k: d[k].mean() for k in d.columns if k != "macro_f1"}})
            print(f"  {split_name:28s} {norm:17s} macro-F1 {d.macro_f1.mean():.3f} ± {d.macro_f1.std():.3f}")
    b = pd.DataFrame(rows)
    b.to_csv(out / "senaryo_b1.csv", index=False)
    print(f"\n== Senaryo B1: yalnız TURK-SER ile eğitim ve test ({len(y)} klip, 5 kat)")
    print(b.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--feature", default="whisper_small@12")
    ap.add_argument("--only", choices=["a", "b1"], help="run one scenario")
    args = ap.parse_args()
    out = ROOT / "results" / "turkser"
    out.mkdir(parents=True, exist_ok=True)
    df, X = load_all(args.feature)
    if args.only != "b1":
        scenario_a(df, X, out)
    if args.only != "a":
        print("\n== Senaryo B1 hesaplanıyor...")
        scenario_b1(df, X, out)
    print(f"\n-> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
