"""
Yorgunluk derecelendirmesi.

Yorgunluk skoru = 100 × P(sleepy)  (0 = çok enerjik, 100 = çok uykulu)

Deneyler
  A) LOSO skorları: ikili model (energetic/sleepy), her konuşmacı için o konuşmacıyı
     görmeden üretilen skorlar -> dosya başına skor (grafik/arayüz için).
  B) Sıfırdan (zero-shot) derecelendirme: ikili model hiç görmediği Thorsten duygularını
     skorluyor. Beklenen sıra: canlı (amused, surprised) < neutral < sleepy.
       B1: sadece Türkçe veriyle (AI + insan) eğit -> Thorsten'in tüm duyguları
       B2: ana verinin tamamıyla eğit -> Thorsten'in görülmemiş duyguları
  C) Denetimli 3 seviye (sadece Thorsten): 0 = canlı (amused+surprised), 1 = neutral,
     2 = sleepy. Cümle gruplu 5-kat CV. Sınıflandırma (LogReg) + regresyon (Ridge).
     Ayrıca drunk/whisper/angry/disgusted için tahmini seviye (yan analiz).

Özellikler: wavlm (WavLM katman ortalaması, 768) ve classical (eGeMAPS+MFCC+prozodi, 143)

Gereken: önce preprocess.py --thorsten-extra çalışmış olmalı.
Kullanım: python scripts/grading.py
Çıktı:   results/grading_scores_files.csv, grading_zeroshot.csv, grading_3level.csv,
         grading_3level_confusion.csv, grading_probe.csv
"""
from __future__ import annotations

import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import extract_features as EF   # noqa: E402
import ssl_embeddings as SSL    # noqa: E402

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
PROC, FEAT, RES = ROOT / "dataset" / "processed", ROOT / "features", ROOT / "results"
VARIANT = "normalized"
LEVEL = {"amused": 0, "surprised": 0, "neutral": 1, "sleepy": 2}
EMO_ORDER = ["amused", "surprised", "angry", "disgusted", "neutral", "whisper", "drunk", "sleepy"]


# ---------------------------------------------------------------- veri yükleme
def classical_extra(meta_x: pd.DataFrame) -> pd.DataFrame:
    f = FEAT / f"features_thorsten_extra_{VARIANT}.csv"
    if f.exists():
        return pd.read_csv(f)
    jobs = [(str(PROC / VARIANT / p), t if isinstance(t, str) else "", l)
            for p, t, l in zip(meta_x.path, meta_x.text, meta_x.language)]
    with ProcessPoolExecutor() as ex:
        rows = list(ex.map(EF.features, jobs, chunksize=16))
    df = pd.DataFrame(rows)
    df.to_csv(f, index=False)
    return df


def load():
    meta = pd.read_csv(PROC / "metadata.csv")
    meta_x = pd.read_csv(PROC / "metadata_thorsten_extra.csv")
    cl = pd.read_csv(FEAT / f"features_{VARIANT}.csv")
    ccols = [c for c in cl.columns if c.startswith(("eg_", "mfcc_", "pr_"))]
    clx = classical_extra(meta_x)
    X = {
        "wavlm": (SSL.extract("wavlm", VARIANT, meta).mean(1),
                  SSL.extract("wavlm", VARIANT, meta_x, tag="_thorsten_extra").mean(1)),
        "classical": (cl[ccols].to_numpy(float), clx[ccols].to_numpy(float)),
    }
    allmeta = pd.concat([meta, meta_x], ignore_index=True)
    allmeta["y"] = (allmeta.label == "sleepy").astype(int)
    allmeta["is_main"] = np.r_[np.ones(len(meta), bool), np.zeros(len(meta_x), bool)]
    X = {k: np.vstack([a, b]) for k, (a, b) in X.items()}
    return allmeta, X


def spk_norm(X, m: pd.DataFrame):
    """Konuşmacı başına z-skor; istatistikler sadece ANA veriden (Thorsten için
    neutral+sleepy) hesaplanır, aynı istatistik o konuşmacının diğer kayıtlarına uygulanır."""
    X = X.copy()
    for s in m.speaker.unique():
        ref = (m.speaker == s).to_numpy() & m.is_main.to_numpy()
        allr = (m.speaker == s).to_numpy()
        mu, sd = np.nanmean(X[ref], 0), np.nanstd(X[ref], 0) + 1e-6
        X[allr] = (X[allr] - mu) / sd
    return X


def binary_clf():
    return make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression(C=0.01, max_iter=5000))


def fit_score(X, m, tr, te):
    spk = m.speaker.to_numpy()[tr]
    w = 1.0 / pd.Series(spk).map(pd.Series(spk).value_counts()).to_numpy()
    w = w * len(w) / w.sum()
    c = binary_clf()
    c.fit(X[tr], m.y.to_numpy()[tr], logisticregression__sample_weight=w)
    return 100 * c.predict_proba(X[te])[:, 1]


# ---------------------------------------------------------------- deneyler
def exp_a(m, X):
    rows = []
    main = m.is_main.to_numpy()
    for feat, XX in X.items():
        for sn in (False, True):
            Xn = spk_norm(XX, m) if sn else XX
            for s in sorted(m[main].speaker.unique()):
                te = main & (m.speaker == s).to_numpy()
                tr = main & (m.speaker != s).to_numpy()
                sc = fit_score(Xn, m, tr, te)
                sub = m[te]
                rows.append(pd.DataFrame(dict(path=sub.path, speaker=s, label=sub.label,
                                              features=feat, spk_norm=sn, score=sc)))
    return pd.concat(rows, ignore_index=True)


def exp_b(m, X):
    rows = []
    main = m.is_main.to_numpy()
    th = (m.speaker == "thorsten").to_numpy()
    setups = {"B1: AI+insan -> Thorsten (tüm duygular)": (main & ~th, th),
              "B2: ana veri -> Thorsten görülmemiş duygular": (main, ~main)}
    for feat, XX in X.items():
        for sn in (False, True):
            Xn = spk_norm(XX, m) if sn else XX
            for name, (tr, te) in setups.items():
                sc = fit_score(Xn, m, tr, te)
                sub = m[te].assign(score=sc)
                # B2'de neutral/sleepy test kümesinde yok; sıralamayı karşılaştırmak için
                # aynı modelin LOSO-dışı olmayan skorlarını eklemiyoruz, sadece özet veriyoruz
                g = sub.groupby("orig_label").score.agg(["mean", "std", "count"])
                lev = sub[sub.orig_label.isin(LEVEL)]
                rho = spearmanr(lev.orig_label.map(LEVEL), lev.score).statistic if lev.orig_label.nunique() > 2 else np.nan
                for emo, r in g.iterrows():
                    rows.append(dict(setup=name, features=feat, spk_norm=sn, emotion=emo,
                                     mean_score=r["mean"], std_score=r["std"], n=int(r["count"]),
                                     spearman_3level=rho))
    return pd.DataFrame(rows)


def exp_c(m, X):
    th = m[m.speaker == "thorsten"].copy()
    idx = th.index.to_numpy()
    lev_mask = th.orig_label.isin(LEVEL).to_numpy()
    rows, conf, probe = [], [], []
    for feat, XX in X.items():
        Xt = XX[idx]
        L = th.orig_label.map(LEVEL).to_numpy()
        Xl, Ll, G = Xt[lev_mask], L[lev_mask].astype(int), th.sentence_id.to_numpy()[lev_mask]
        pred_c, pred_r = np.zeros(len(Ll), int), np.zeros(len(Ll))
        for a, b in GroupKFold(5).split(Xl, Ll, G):
            clf = make_pipeline(SimpleImputer(), StandardScaler(),
                                LogisticRegression(C=0.01, max_iter=5000, class_weight="balanced"))
            clf.fit(Xl[a], Ll[a]); pred_c[b] = clf.predict(Xl[b])
            w = pd.Series(Ll[a]).map(1 / pd.Series(Ll[a]).value_counts()).to_numpy()
            reg = make_pipeline(SimpleImputer(), StandardScaler(), Ridge(alpha=100.0))
            reg.fit(Xl[a], Ll[a], ridge__sample_weight=w); pred_r[b] = reg.predict(Xl[b])
        rows.append(dict(features=feat, model="LogReg (3 sınıf)", acc=accuracy_score(Ll, pred_c),
                         macro_f1=f1_score(Ll, pred_c, average="macro"),
                         spearman=spearmanr(Ll, pred_c).statistic,
                         mae=np.abs(Ll - pred_c).mean()))
        pr = np.clip(np.rint(pred_r), 0, 2).astype(int)
        rows.append(dict(features=feat, model="Ridge (sürekli seviye)", acc=accuracy_score(Ll, pr),
                         macro_f1=f1_score(Ll, pr, average="macro"),
                         spearman=spearmanr(Ll, pred_r).statistic, mae=np.abs(Ll - pred_r).mean()))
        cm = confusion_matrix(Ll, pred_c, labels=[0, 1, 2])
        for i, t in enumerate(["canlı", "nötr", "uykulu"]):
            conf.append(dict(features=feat, true=t, pred_canli=cm[i, 0], pred_notr=cm[i, 1], pred_uykulu=cm[i, 2]))
        # yan analiz: 3 seviyenin tamamıyla eğit -> diğer duygular (sürekli seviye 0..2 -> 0..100)
        reg = make_pipeline(SimpleImputer(), StandardScaler(), Ridge(alpha=100.0))
        w = pd.Series(Ll).map(1 / pd.Series(Ll).value_counts()).to_numpy()
        reg.fit(Xl, Ll, ridge__sample_weight=w)
        other = ~lev_mask
        pv = reg.predict(Xt[other])
        for emo, v in pd.Series(pv, index=th.orig_label.to_numpy()[other]).groupby(level=0):
            probe.append(dict(features=feat, emotion=emo, mean_level=v.mean(), std_level=v.std(),
                              score_0_100=50 * v.mean(), n=len(v)))
    return pd.DataFrame(rows), pd.DataFrame(conf), pd.DataFrame(probe)


def main():
    m, X = load()
    RES.mkdir(exist_ok=True)
    pd.set_option("display.width", 220)

    a = exp_a(m, X)
    a.to_csv(RES / "grading_scores_files.csv", index=False)
    print("=== A) LOSO yorgunluk skoru (0-100), konuşmacı x etiket ortalaması ===")
    print(a.pivot_table(index=["features", "spk_norm", "label"], columns="speaker",
                        values="score").round(0).to_string())
    print("\nAUC (skorun energetic/sleepy ayırma gücü):")
    auc = a.groupby(["features", "spk_norm", "speaker"]).apply(
        lambda g: roc_auc_score(g.label == "sleepy", g.score)).unstack()
    print(auc.round(3).to_string())

    b = exp_b(m, X)
    b.to_csv(RES / "grading_zeroshot.csv", index=False)
    print("\n=== B) Sıfırdan derecelendirme: duygu başına ortalama skor (0-100) ===")
    t = b.pivot_table(index=["setup", "features", "spk_norm"], columns="emotion", values="mean_score")
    t = t[[e for e in EMO_ORDER if e in t.columns]]
    print(t.round(0).to_string())
    print("\nSpearman (canlı < nötr < uykulu sırası, sadece B1):")
    print(b[b.setup.str.startswith("B1")].groupby(["features", "spk_norm"]).spearman_3level.first().round(3).to_string())

    c, conf, probe = exp_c(m, X)
    c.to_csv(RES / "grading_3level.csv", index=False)
    conf.to_csv(RES / "grading_3level_confusion.csv", index=False)
    probe.to_csv(RES / "grading_probe.csv", index=False)
    print("\n=== C) Denetimli 3 seviye (Thorsten, cümle gruplu 5-kat CV) ===")
    print(c.round(3).to_string(index=False))
    print("\nKarışıklık matrisi (LogReg):")
    print(conf.to_string(index=False))
    print("\nYan analiz: diğer duyguların tahmini seviyesi (0 = canlı, 1 = nötr, 2 = uykulu):")
    print(probe.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
