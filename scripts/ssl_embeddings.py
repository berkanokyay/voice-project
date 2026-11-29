"""
Derin öğrenme 2: önceden eğitilmiş öz-denetimli (self-supervised) konuşma modelleri.
Model dondurulur (ince ayar yok); her katmanın çıktısı zaman üzerinden ortalanıp
kayıt başına bir gömme (embedding) vektörü elde edilir, üstüne basit sınıflandırıcı.

Modeller (HuggingFace):
  wavlm   : microsoft/wavlm-base-plus   (94M parametre)
  w2v2    : facebook/wav2vec2-base      (95M parametre)

Adım 1 (çıkarma, bir kez):  features/cache/ssl_<model>_<variant>.npy  (N, katman, 768)
Adım 2 (sınıflandırma):     LogReg ve SVM; LOSO + transfer (-> human_01);
                            konuşmacı normalizasyonu yok/var.
  Ana sonuç = tüm katmanların ortalaması (test verisine bakarak katman SEÇMİYORUZ).
  Katman bazında sonuçlar ayrıca kaydedilir (hangi katman yorgunluğu taşıyor analizi).

Kullanım:  python scripts/ssl_embeddings.py [--models wavlm w2v2] [--variant normalized]
Çıktı:     results/ssl_results.csv, results/ssl_layers.csv
"""
from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
PROC, RES, CACHE = ROOT / "dataset" / "processed", ROOT / "results", ROOT / "features" / "cache"
MODELS = {"wavlm": "microsoft/wavlm-base-plus", "w2v2": "facebook/wav2vec2-base"}


def extract(model_key: str, variant: str, meta: pd.DataFrame, tag: str = "") -> np.ndarray:
    """tag: farklı bir metadata için ayrı önbellek adı (ör. '_thorsten_extra')."""
    f = CACHE / f"ssl_{model_key}_{variant}{tag}.npy"
    if f.exists():
        return np.load(f)
    from transformers import AutoFeatureExtractor, AutoModel
    name = MODELS[model_key]
    fe, model = AutoFeatureExtractor.from_pretrained(name), AutoModel.from_pretrained(name)
    model.eval()
    out, t0 = [], time.time()
    for i, p in enumerate(meta.path):
        y, sr = sf.read(PROC / variant / p, dtype="float32")
        x = fe(y, sampling_rate=sr, return_tensors="pt")
        with torch.no_grad():
            hs = model(**x, output_hidden_states=True).hidden_states   # katman sayısı+1
        out.append(torch.stack([h[0].mean(0) for h in hs]).numpy())
        if (i + 1) % 100 == 0:
            print(f"  {model_key}: {i + 1}/{len(meta)}  ({time.time() - t0:.0f} s)", flush=True)
    arr = np.stack(out).astype(np.float32)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(f, arr)
    return arr


def spk_norm(X: np.ndarray, spk: np.ndarray) -> np.ndarray:
    X = X.copy()
    for s in np.unique(spk):
        m = spk == s
        X[m] = (X[m] - X[m].mean(0)) / (X[m].std(0) + 1e-6)
    return X


def clfs():
    return {"LogReg": make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=5000)),
            "SVM": make_pipeline(StandardScaler(), SVC(C=1.0, probability=True, random_state=0))}


def run(clf, X, y, spk, tr, te):
    w = 1.0 / pd.Series(spk[tr]).map(pd.Series(spk[tr]).value_counts()).to_numpy()
    w = w * len(w) / w.sum()
    last = clf.steps[-1][0]
    clf.fit(X[tr], y[tr], **{f"{last}__sample_weight": w})
    p = clf.predict_proba(X[te])[:, 1]
    yh = (p >= 0.5).astype(int)
    return dict(n_test=int(te.sum()), acc=accuracy_score(y[te], yh), f1=f1_score(y[te], yh, average="macro"),
                auc=roc_auc_score(y[te], p))


def splits(meta):
    spk = meta.speaker.to_numpy()
    for s in sorted(set(spk)):
        yield "LOSO", "others", s, spk != s, spk == s
    te = spk == "human_01"
    for name, m in (("thorsten", meta.source == "thorsten"), ("ai", meta.source == "ai"),
                    ("thorsten+ai", meta.source != "human")):
        yield "transfer", name, "human_01", m.to_numpy(), te


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--variant", default="normalized", choices=["normalized", "trimmed"])
    a = ap.parse_args()
    torch.set_num_threads(8)
    meta = pd.read_csv(PROC / "metadata.csv")
    y = (meta.label == "sleepy").to_numpy().astype(int)
    spk = meta.speaker.to_numpy()
    rows, lrows = [], []
    for mk in a.models:
        E = extract(mk, a.variant, meta)                       # (N, L, D)
        for sn in (False, True):
            Xavg = E.mean(1)
            Xavg = spk_norm(Xavg, spk) if sn else Xavg
            for exp, trn, tst, tr, te in splits(meta):
                for cn, c in clfs().items():
                    rows.append(dict(exp=exp, variant=a.variant, model=f"{mk}+{cn}", spk_norm=sn,
                                     layer="avg", train=trn, test=tst, **run(c, Xavg, y, spk, tr, te)))
            # katman analizi (sadece LogReg, hızlı)
            for L in range(E.shape[1]):
                XL = spk_norm(E[:, L], spk) if sn else E[:, L]
                for exp, trn, tst, tr, te in splits(meta):
                    lrows.append(dict(exp=exp, model=mk, spk_norm=sn, layer=L, train=trn, test=tst,
                                      **run(clfs()["LogReg"], XL, y, spk, tr, te)))
        print(f"{mk} tamam", flush=True)

    RES.mkdir(exist_ok=True)
    res, lay = pd.DataFrame(rows), pd.DataFrame(lrows)
    res.to_csv(RES / "ssl_results.csv", index=False)
    lay.to_csv(RES / "ssl_layers.csv", index=False)
    pd.set_option("display.width", 200)
    lo = res[res.exp == "LOSO"]
    t = lo.pivot_table(index=["spk_norm", "model"], columns="test", values="acc")
    t["ort"] = t.mean(axis=1)
    print("\n=== LOSO doğruluk (katman ortalaması gömmesi) ===\n" + t.round(2).to_string())
    print("\n=== Transfer -> human_01 doğruluk ===")
    print(res[res.exp == "transfer"].pivot_table(index=["spk_norm", "model"], columns="train",
                                                 values="acc").round(2).to_string())
    print("\n=== Katman bazında LOSO ort. doğruluk (LogReg) ===")
    print(lay[lay.exp == "LOSO"].pivot_table(index=["model", "spk_norm"], columns="layer",
                                             values="acc").round(2).to_string())


if __name__ == "__main__":
    main()
