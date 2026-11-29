"""
Klasik ML deneyleri: LogReg, SVM (RBF), Random Forest, XGBoost.

Deneyler
  1. LOSO (leave-one-speaker-out): 7 konuşmacı (thorsten, ai_01..05, human_01);
     her seferinde biri test, kalanlar eğitim. Varyantlar:
       - ön işleme: trimmed (seviye korunmuş) / normalized (-23 LUFS)
       - konuşmacı normalizasyonu: yok / var (her konuşmacının özellikleri kendi
         içinde z-skorlanır; test konuşmacısının etiketsiz verisini kullanır)
  2. Kaynak transferi -> human_01 testi: Thorsten, AI, Thorsten+AI ile eğit.
  3. Thorsten içi: cümle gruplu 5-kat CV (aynı cümle hem eğitim hem testte olmaz).
  4. Özellik grubu karşılaştırması (eGeMAPS / MFCC / prozodi / hepsi), LOSO.

Eğitimde her konuşmacının toplam ağırlığı eşittir (Thorsten'in 600 kaydı baskın olmasın).

Kullanım:  python scripts/classical_ml.py
Çıktı:     results/classical_results.csv (tüm katlar), ekrana özet tablolar
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
FEAT, RES = ROOT / "features", ROOT / "results"
META = ["path", "source", "speaker", "language", "label", "orig_label", "sentence_id"]
SEED = 0


def models():
    return {
        "LogReg": make_pipeline(SimpleImputer(), StandardScaler(),
                                LogisticRegression(C=0.1, max_iter=5000)),
        "SVM": make_pipeline(SimpleImputer(), StandardScaler(),
                             SVC(C=1.0, kernel="rbf", probability=True, random_state=SEED)),
        "RF": make_pipeline(SimpleImputer(),
                            RandomForestClassifier(500, random_state=SEED, n_jobs=-1)),
        "XGB": make_pipeline(SimpleImputer(),
                             XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                                           subsample=0.8, colsample_bytree=0.5,
                                           random_state=SEED, n_jobs=-1, verbosity=0)),
    }


def load(variant: str) -> pd.DataFrame:
    df = pd.read_csv(FEAT / f"features_{variant}.csv")
    df["y"] = (df.label == "sleepy").astype(int)
    return df


def speaker_norm(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    df = df.copy()
    g = df.groupby("speaker")[cols]
    df[cols] = (df[cols] - g.transform("mean")) / (g.transform("std") + 1e-9)
    return df


def weights(spk: pd.Series) -> np.ndarray:
    return (1.0 / spk.map(spk.value_counts())).to_numpy() * len(spk) / spk.nunique()


def fit_eval(model, tr: pd.DataFrame, te: pd.DataFrame, cols: list[str]) -> dict:
    last = model.steps[-1][0]
    model.fit(tr[cols], tr.y, **{f"{last}__sample_weight": weights(tr.speaker)})
    p = model.predict_proba(te[cols])[:, 1]
    yhat = (p >= 0.5).astype(int)
    return dict(n_test=len(te), acc=accuracy_score(te.y, yhat),
                f1=f1_score(te.y, yhat, average="macro"),
                auc=roc_auc_score(te.y, p) if te.y.nunique() > 1 else np.nan)


def groups(df: pd.DataFrame) -> dict[str, list[str]]:
    c = [x for x in df.columns if x not in META + ["y"]]
    return {"all": c,
            "egemaps": [x for x in c if x.startswith("eg_")],
            "mfcc": [x for x in c if x.startswith("mfcc_")],
            "prosody": [x for x in c if x.startswith("pr_")]}


def main():
    RES.mkdir(exist_ok=True)
    rows = []

    # 1) LOSO
    for variant in ("trimmed", "normalized"):
        base = load(variant)
        cols = groups(base)["all"]
        for sn in (False, True):
            df = speaker_norm(base, cols) if sn else base
            for spk in sorted(df.speaker.unique()):
                tr, te = df[df.speaker != spk], df[df.speaker == spk]
                for name, m in models().items():
                    rows.append(dict(exp="LOSO", variant=variant, spk_norm=sn, features="all",
                                     model=name, train="others", test=spk, **fit_eval(m, tr, te, cols)))
            print(f"LOSO {variant} spk_norm={sn} tamam")

    # 2) kaynak transferi -> insan
    for variant in ("trimmed", "normalized"):
        base = load(variant)
        cols = groups(base)["all"]
        for sn in (False, True):
            df = speaker_norm(base, cols) if sn else base
            te = df[df.speaker == "human_01"]
            for tr_name, mask in (("thorsten", df.source == "thorsten"),
                                  ("ai", df.source == "ai"),
                                  ("thorsten+ai", df.source != "human")):
                for name, m in models().items():
                    rows.append(dict(exp="transfer", variant=variant, spk_norm=sn, features="all",
                                     model=name, train=tr_name, test="human_01",
                                     **fit_eval(m, df[mask], te, cols)))
    print("transfer tamam")

    # 3) Thorsten içi, cümle gruplu CV
    for variant in ("trimmed", "normalized"):
        df = load(variant)
        df = df[df.source == "thorsten"].reset_index(drop=True)
        cols = groups(df)["all"]
        for k, (a, b) in enumerate(GroupKFold(5).split(df, df.y, df.sentence_id)):
            for name, m in models().items():
                rows.append(dict(exp="thorsten_cv", variant=variant, spk_norm=False, features="all",
                                 model=name, train=f"fold{k}", test=f"fold{k}",
                                 **fit_eval(m, df.iloc[a], df.iloc[b], cols)))
    print("thorsten CV tamam")

    # 4) özellik grupları (normalized, LOSO, konuşmacı normalizasyonlu ve normalizasyonsuz)
    base = load("normalized")
    for sn in (False, True):
        for gname, cols in groups(base).items():
            if gname == "all":
                continue
            df = speaker_norm(base, cols) if sn else base
            for spk in sorted(df.speaker.unique()):
                tr, te = df[df.speaker != spk], df[df.speaker == spk]
                for name in ("SVM", "XGB"):
                    rows.append(dict(exp="LOSO", variant="normalized", spk_norm=sn, features=gname,
                                     model=name, train="others", test=spk,
                                     **fit_eval(models()[name], tr, te, cols)))
    print("özellik grupları tamam")

    res = pd.DataFrame(rows)
    res.to_csv(RES / "classical_results.csv", index=False)
    pd.set_option("display.width", 200)

    lo = res[(res.exp == "LOSO") & (res.features == "all")]
    print("\n=== 1) LOSO doğruluk (test konuşmacısı başına), 'ort' = 7 konuşmacının ortalaması ===")
    t = lo.pivot_table(index=["variant", "spk_norm", "model"], columns="test", values="acc")
    t["ort"] = t.mean(axis=1)
    print(t.round(2).to_string())

    print("\n=== 2) Transfer -> human_01 (doğruluk / AUC) ===")
    tr = res[res.exp == "transfer"]
    print(tr.pivot_table(index=["variant", "spk_norm", "model"], columns="train",
                         values=["acc", "auc"]).round(2).to_string())

    print("\n=== 3) Thorsten içi 5-kat CV (doğruluk ort.) ===")
    print(res[res.exp == "thorsten_cv"].pivot_table(index="model", columns="variant",
                                                    values="acc").round(3).to_string())

    print("\n=== 4) Özellik grupları, LOSO ort. doğruluk (normalized) ===")
    fg = res[(res.exp == "LOSO") & (res.variant == "normalized") & res.model.isin(["SVM", "XGB"])]
    print(fg.pivot_table(index=["spk_norm", "model"], columns="features", values="acc").round(2).to_string())
    print(f"\nTüm sonuçlar: {RES / 'classical_results.csv'}")


if __name__ == "__main__":
    main()
