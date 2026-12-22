"""TURK-SER experiments: test the saved models on it (scenario A) and train on it (scenario B1).

TURK-SER: 83 amateur speakers read 5 sentences in 8 emotions. Only Angry, Calm, Happy, Sad
(codes 5, 2, 3, 4) are shared with TurEV, so scores are on those 4 classes.

Scenario A, no retraining: every saved model in models/ that uses --feature (turev_whisper_small-12,
multi_*) predicts all TURK-SER clips.
    global   model trained without speaker normalization, features as they are
    spknorm  speaker-normalized model; each TURK-SER speaker is standardized with the mean and
             std of their own 4-class clips (they read every emotion, so the reference is balanced)
  Code check: the TurEV-only speaker-normalized model's predictions for all 8 codes (each speaker
  normalized with all 8 of their emotions, so no code is favoured). The codes are confirmed by
  the dataset page (4 = Sad); the table shows how the model sees the 4 emotions it was not trained on. The global model is not used: on
  TURK-SER it calls almost everything "Sad".

Scenario B1, train and test on TURK-SER only (Whisper@12 + LogReg, C by inner GroupKFold):
    speaker-independent  5-fold GroupKFold over speakers (test speakers never seen)
    random               5-fold stratified random split, like the paper (the same speaker
                         can be in train and test)
  The gap between the two shows how much of a random-split score comes from known speakers.

Scenario C, the reverse of A: train on all of TURK-SER (4 classes), test on TurEV. Scored on the
5 TurEV test speakers of the LOSO split (1157 has only Angry and Sad, so it is left out, as in
LOSO), next to the TurEV LOSO results of the TurEV-trained model. The model is saved as
models/turkser_whisper_small-12.joblib, so eval_testset.py can test it on the real clips too.

Scenario B2, TURK-SER plus the other corpora: the same 5 speaker folds as B1; each fold trains on
the TURK-SER train speakers alone, + TurEV, and + TurEV + MELD, and tests on the held-out
TURK-SER speakers. C is chosen once per setting on the first fold (inner GroupKFold over
corpus:speaker) and reused. The final TurEV + MELD + TURK-SER model, its TurEV LOSO check and the
real-clip test come from the existing scripts:
    python scripts/train_multicorpus.py --extra meld turkser
    python scripts/eval_testset.py --set dev --device cuda --model models/multi_meld+turkser_whisper_small-12.joblib

    python scripts/prepare_extra.py turkser
    python scripts/extract_features.py --config configs/turkser_all.yaml --feature whisper_small --loudness-norm --device cuda
    python scripts/eval_turkser.py

Outputs in results/turkser/: senaryo_a_<feature>.csv, kod_kontrol.csv, senaryo_b1.csv, senaryo_b2.csv, senaryo_c.csv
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
from predict import load_cached  # noqa: E402
from train_eval import select_layers, speaker_normalize  # noqa: E402
from ser.dataset import read_manifest  # noqa: E402

LABELS = ["Angry", "Calm", "Happy", "Sad"]
HIGH = {"Angry", "Happy"}
TR = {"Angry": "Kızgın", "Calm": "Sakin", "Happy": "Mutlu", "Sad": "Üzgün"}
CODE_NAMES = {1: "1 Nötr", 2: "2 Sakin", 3: "3 Mutlu", 4: "4 Üzgün", 5: "5 Kızgın",
              6: "6 Korku", 7: "7 İğrenme", 8: "8 Şaşkınlık"}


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


def scenario_a(df, X, out: Path, feature: str = "whisper_small@12") -> None:
    four = df.label.isin(LABELS).to_numpy()
    y = df.label.to_numpy()[four]
    spk = df.speaker.to_numpy()
    Xn = speaker_normalize(X, spk, four)  # reference: each speaker's own 4-class clips
    Xn_all = speaker_normalize(X, spk, np.ones(len(df), dtype=bool))  # for the code check: all 8 codes
    rows, check = [], None
    # models that saw TURK-SER in training would be tested on their own training data: skipped
    models = sorted(p for p in (ROOT / "models").glob("*.joblib")
                    if joblib.load(p).get("feature") == feature
                    and "turkser" not in joblib.load(p).get("trained_on", []) and "turkser" not in p.stem)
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
    a.to_csv(out / f"senaryo_a_{feature.replace('@', '-')}.csv", index=False)  # one file per feature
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


def load_corpus(name: str, feature: str):
    cfg = yaml.safe_load(open(ROOT / "configs" / f"{name}.yaml", encoding="utf-8"))
    d = read_manifest(ROOT / cfg["manifest"])
    return load_cached(cfg, feature, d), d.label.to_numpy(), (name + ":" + d.speaker.astype(str)).to_numpy()


def pick_c(X, y, groups):
    est = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced"))
    search = GridSearchCV(est, {"logisticregression__C": [0.001, 0.01, 0.1, 1]}, scoring="f1_macro",
                          cv=GroupKFold(n_splits=4), n_jobs=-1)
    return search.fit(X, y, groups=groups).best_params_["logisticregression__C"]


def scenario_b2(df, X, out: Path, feature: str) -> None:
    four = df.label.isin(LABELS).to_numpy()
    Xs, ys = X[four], df.label.to_numpy()[four]
    gs = ("turkser:" + df.speaker.astype(str)).to_numpy()[four]
    extra = {name: load_corpus(name, feature) for name in ("turev", "meld")}
    settings = {"yalnız TURK-SER": [], "TURK-SER + TurEV": ["turev"], "TURK-SER + TurEV + MELD": ["turev", "meld"]}
    folds = list(GroupKFold(n_splits=5).split(Xs, ys, gs))
    rows = []
    for norm in ("normalizasyonsuz", "konuşmacı norm."):
        def prep(Xp, groups):
            return speaker_normalize(Xp, groups, np.ones(len(Xp), dtype=bool)) if norm != "normalizasyonsuz" else Xp
        S = prep(Xs, gs)
        E = {k: (prep(v[0], v[2]), v[1], v[2]) for k, v in extra.items()}
        for setting, names in settings.items():
            C, per = None, []
            for i, (tr, te) in enumerate(folds):
                Xtr = np.vstack([S[tr]] + [E[n][0] for n in names])
                ytr = np.concatenate([ys[tr]] + [E[n][1] for n in names])
                gtr = np.concatenate([gs[tr]] + [E[n][2] for n in names])
                if C is None:
                    C = pick_c(Xtr, ytr, gtr)
                m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000, class_weight="balanced"))
                m.fit(Xtr, ytr)
                per.append(scores(ys[te], m.predict(S[te])))
                print(f"  {norm:17s} {setting:24s} kat {i + 1}/5: {per[-1]['macro_f1']:.3f}", flush=True)
            d = pd.DataFrame(per)
            rows.append({"eğitim": setting, "özellik": norm, "C": C, "macro_f1": d.macro_f1.mean(),
                         "macro_f1_std": d.macro_f1.std(), **{k: d[k].mean() for k in d.columns if k != "macro_f1"}})
    b = pd.DataFrame(rows)
    b.to_csv(out / "senaryo_b2.csv", index=False)
    print(f"\n== Senaryo B2: test = görülmemiş TURK-SER konuşmacıları ({len(ys)} klip, 5 kat)")
    print(b.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


def scenario_c(df, X, out: Path, feature: str) -> None:
    four = df.label.isin(LABELS).to_numpy()
    Xs, ys, spk = X[four], df.label.to_numpy()[four], df.speaker.to_numpy()[four]
    Xs_n = speaker_normalize(Xs, spk, np.ones(len(ys), dtype=bool))
    print("  global model eğitiliyor...")
    m_glob = fit_logreg(Xs, ys, spk)
    print("  konuşmacı normalizasyonlu model eğitiliyor...")
    m_spk = fit_logreg(Xs_n, ys, spk)
    path = ROOT / "models" / f"turkser_{feature.replace('@', '-')}.joblib"
    joblib.dump({"feature": feature, "sr": 16000, "labels": LABELS, "global_model": m_glob,
                 "speaker_model": m_spk, "trained_on": ["turkser"]}, path)

    cfg = yaml.safe_load(open(ROOT / "configs" / "turev.yaml", encoding="utf-8"))
    tv = read_manifest(ROOT / cfg["manifest"])
    Xt = load_cached(cfg, feature, tv)
    yt, st = tv.label.to_numpy(), tv.speaker.astype(str).to_numpy()
    Xt_n = speaker_normalize(Xt, st, np.ones(len(yt), dtype=bool))
    test = ~np.isin(st, [str(s) for s in cfg.get("train_only_speakers", [])])
    rows = []
    for kind, m, feats in (("global", m_glob, Xt), ("spknorm", m_spk, Xt_n)):
        yp = m.predict(feats)
        per_spk = {f"F1_{s}": f1_score(yt[st == s], yp[st == s], labels=LABELS, average="macro")
                   for s in sorted(set(st[test]))}
        rows.append({"eğitim": "TURK-SER (tamamı)", "test": "TurEV (5 konuşmacı)", "mod": kind,
                     **scores(yt[test], yp[test]), **per_spk})
    c = pd.DataFrame(rows)
    c.to_csv(out / "senaryo_c.csv", index=False)
    print(f"\n== Senaryo C: TURK-SER ile eğit ({len(ys)} klip), TurEV'de test ({int(test.sum())} klip, "
          f"{len(set(st[test]))} konuşmacı)")
    print(c.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("  karşılaştırma: TurEV LOSO (TurEV ile eğitim) normalizasyonsuz 0.543, konuşmacı norm. ≈0.67")
    print(f"  model -> {path.relative_to(ROOT)}  (dizi klipleri için: python scripts/eval_testset.py --set dev "
          f"--device cuda --model {path.relative_to(ROOT).as_posix()})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--feature", default="whisper_small@12")
    ap.add_argument("--only", choices=["a", "b1", "b2", "c"], help="run one scenario")
    args = ap.parse_args()
    out = ROOT / "results" / "turkser"
    out.mkdir(parents=True, exist_ok=True)
    df, X = load_all(args.feature)
    if args.only in (None, "a"):
        scenario_a(df, X, out, args.feature)
    if args.only in (None, "b1"):
        print("\n== Senaryo B1 hesaplanıyor...")
        scenario_b1(df, X, out)
    if args.only in (None, "b2"):
        print("\n== Senaryo B2 hesaplanıyor (birkaç dakika sürebilir)...")
        scenario_b2(df, X, out, args.feature)
    if args.only in (None, "c"):
        print("\n== Senaryo C hesaplanıyor...")
        scenario_c(df, X, out, args.feature)
    print(f"\n-> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
