"""
Arayüz (demo) için son modelleri eğitir ve kaydeder: models/final_models.joblib

İki model ailesi x iki mod:
  classical : eGeMAPS + MFCC + prozodi (143 özellik) -> Lojistik Regresyon
  wavlm     : WavLM katman ortalaması gömmesi (768)   -> Lojistik Regresyon
  mod "plain"      : özellikler olduğu gibi
  mod "calibrated" : her konuşmacının özelliklerinden kendi ENERJİK (dinlenmiş) kayıtlarının
                     ortalaması çıkarılır. Arayüzdeki "Kalibrasyon" sekmesinin karşılığı:
                     kullanıcı dinlenmişken birkaç cümle okur, onların ortalaması çıkarılır.

Eğitim verisi: ana verinin tamamı (1080 kayıt), konuşmacı dengeli ağırlık.

Ayrıca kalibrasyonlu modun gerçekçi değerlendirmesi (LOSO): test konuşmacısının sadece
5 rastgele enerjik kaydı kalibrasyon için kullanılır, kalan kayıtlarda test edilir.

"Neden?" tablosu için yorumlanabilir göstergelerin Türkçe verideki (AI + insan)
enerjik/uykulu ortalamaları da kaydedilir.

Kullanım: python scripts/train_final.py
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ssl_embeddings as SSL  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
PROC, FEAT, MODELS = ROOT / "dataset" / "processed", ROOT / "features", ROOT / "models"
VARIANT = "normalized"
N_CAL = 5

# arayüzde gösterilecek yorumlanabilir göstergeler: (sütun, Türkçe ad, birim)
# Sadece energetic->sleepy değişimi konuşmacılar arasında TUTARLI yönde olanlar seçildi
# (perde değişkenliği, HNR, duraklama oranı konuşmacıya göre ters yönlere gidiyor -> yanıltıcı).
INDICATORS = [
    ("pr_syll_rate", "Konuşma hızı", "hece/s"),
    ("eg_loudnessPeaksPerSec", "Vurgu sıklığı (ses gücü tepeleri)", "1/s"),
    ("eg_MeanUnvoicedSegmentLength", "Ortalama ötümsüz/sessiz bölüm", "s"),
    ("eg_loudness_sma3_stddevNorm", "Ses gücü değişkenliği (monotonluk)", "oran"),
    ("eg_slopeV0-500_sma3nz_amean", "Ses kalitesi: spektral eğim 0-500 Hz", "dB/Hz"),
    ("eg_F0semitoneFrom27.5Hz_sma3nz_amean", "Ses perdesi (ortalama)", "yarım ton"),
]


def clf():
    return make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression(C=0.01, max_iter=5000))


def weights(spk: np.ndarray) -> np.ndarray:
    s = pd.Series(spk)
    w = 1.0 / s.map(s.value_counts()).to_numpy()
    return w * len(w) / w.sum()


def baseline_shift(X: np.ndarray, spk: np.ndarray, ref_mask: np.ndarray) -> np.ndarray:
    """Her konuşmacıdan, ref_mask ile seçilen (enerjik) kayıtlarının ortalamasını çıkar."""
    X = X.copy()
    for s in np.unique(spk):
        m = spk == s
        X[m] = X[m] - np.nanmean(X[m & ref_mask], axis=0)
    return X


def evaluate_calibrated(X, y, spk, rng):
    """LOSO; test konuşmacısında sadece N_CAL enerjik kayıt kalibrasyon için kullanılır."""
    res = []
    for s in np.unique(spk):
        te_all = np.where(spk == s)[0]
        en = te_all[y[te_all] == 0]
        cal = rng.choice(en, N_CAL, replace=False)
        test = np.setdiff1d(te_all, cal)
        tr = spk != s
        Xtr = baseline_shift(X[tr], spk[tr], y[tr] == 0)
        Xte = X[test] - np.nanmean(X[cal], axis=0)
        c = clf()
        c.fit(Xtr, y[tr], logisticregression__sample_weight=weights(spk[tr]))
        p = c.predict_proba(Xte)[:, 1]
        res.append(dict(speaker=s, acc=accuracy_score(y[test], p >= 0.5), auc=roc_auc_score(y[test], p)))
    return pd.DataFrame(res)


def main():
    meta = pd.read_csv(PROC / "metadata.csv")
    y = (meta.label == "sleepy").to_numpy().astype(int)
    spk = meta.speaker.to_numpy()
    cl = pd.read_csv(FEAT / f"features_{VARIANT}.csv")
    ccols = [c for c in cl.columns if c.startswith(("eg_", "mfcc_", "pr_"))]
    feats = {"classical": cl[ccols].to_numpy(float),
             "wavlm": SSL.extract("wavlm", VARIANT, meta).mean(1)}

    out = {"classical_cols": ccols, "models": {}, "eval": {}}
    rng = np.random.default_rng(0)
    for name, X in feats.items():
        plain = clf().fit(X, y, logisticregression__sample_weight=weights(spk))
        cal = clf().fit(baseline_shift(X, spk, y == 0), y, logisticregression__sample_weight=weights(spk))
        out["models"][name] = {"plain": plain, "calibrated": cal}
        ev = evaluate_calibrated(X, y, spk, rng)
        out["eval"][name] = ev
        print(f"{name}: kalibrasyonlu mod LOSO ({N_CAL} enerjik kayıtla) ->")
        print(ev.round(3).to_string(index=False))
        print(f"  ortalama doğruluk {ev.acc.mean():.3f}\n")

    tr_mask = (meta.language == "tr").to_numpy()
    ref = {}
    for col, label, unit in INDICATORS:
        v = cl[col].to_numpy(float)
        ref[col] = dict(label=label, unit=unit,
                        energetic=float(np.nanmean(v[tr_mask & (y == 0)])),
                        sleepy=float(np.nanmean(v[tr_mask & (y == 1)])),
                        # kalibrasyonlu karşılaştırma için: konuşmacı içi ortalama değişim
                        delta=float(np.nanmean([np.nanmean(v[(spk == s) & (y == 1)]) -
                                                np.nanmean(v[(spk == s) & (y == 0)])
                                                for s in np.unique(spk[tr_mask])])))
    out["indicators"] = ref

    MODELS.mkdir(exist_ok=True)
    joblib.dump(out, MODELS / "final_models.joblib")
    print(f"Kaydedildi: {MODELS / 'final_models.joblib'}")


if __name__ == "__main__":
    main()
