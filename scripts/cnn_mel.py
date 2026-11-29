"""
Derin öğrenme 1: log-mel spektrogram üzerinde küçük CNN (sıfırdan eğitim, CPU).

- Girdi: 64 bantlı log-mel (25 ms pencere, 10 ms adım), bant başına normalize:
    --norm utt : her kayıt kendi içinde (varsayılan)
    --norm spk : her konuşmacı kendi tüm kayıtlarının istatistiğiyle
- Eğitim: rastgele 3 s kesitler + SpecAugment (zaman/frekans maskeleme).
  Kesit kullanıldığı için model "toplam süre" ipucunu kullanamaz.
- Test: kaydın tamamı (global ortalama havuzlama sayesinde değişken uzunluk olur).
- Konuşmacı dengeli örnekleme (Thorsten'in 600 kaydı baskın olmasın).
- Sabit epoch sayısı; test konuşmacısına bakarak erken durdurma YOK (sızıntı olmasın).

Deneyler
  loso      : 7 konuşmacı, biri test
  transfer  : Thorsten / AI / Thorsten+AI ile eğit -> human_01 test

Kullanım:
  python scripts/cnn_mel.py                       # normalized, loso + transfer
  python scripts/cnn_mel.py --variant trimmed
  python scripts/cnn_mel.py --norm spk --epochs 20 --seeds 0 1 2
Çıktı: results/cnn_results_<variant>_<norm>.csv  (tekrar çalıştırmada yeni seed'ler eklenir)
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
PROC, RES, CACHE = ROOT / "dataset" / "processed", ROOT / "results", ROOT / "features" / "cache"
SR, N_MELS, CROP = 16000, 64, 300          # 300 kare = 3 s


def load_raw_mels(variant: str, meta: pd.DataFrame) -> list[np.ndarray]:
    """Normalize edilmemiş log-mel'ler (önbellekli)."""
    f = CACHE / f"mel_raw_{variant}.npz"
    if f.exists():
        return list(np.load(f, allow_pickle=True)["mels"])
    mels = []
    for p in meta.path:
        y, _ = librosa.load(PROC / variant / p, sr=SR)
        m = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=400, hop_length=160, n_mels=N_MELS)
        mels.append(np.log(m + 1e-6).astype(np.float32))
    CACHE.mkdir(parents=True, exist_ok=True)
    arr = np.empty(len(mels), dtype=object)
    arr[:] = mels
    np.savez(f, mels=arr)
    return mels


def normalize_mels(mels: list[np.ndarray], speakers: np.ndarray, mode: str) -> list[np.ndarray]:
    """
    utt : her kayıt kendi içinde bant başına z-skor. Kanal etkisini siler ama kaydın
          genel spektral eğimi/seviyesi gibi durum ipuçlarını da siler.
    spk : her konuşmacının TÜM kayıtlarının istatistiği ile bant başına z-skor.
          Konuşmacı/kanal farkı gider, aynı konuşmacının energetic-sleepy farkı kalır.
          Test konuşmacısının etiketsiz kayıtlarını kullanır (klasik ML'deki spk_norm ile aynı).
    """
    if mode == "utt":
        return [((m - m.mean(1, keepdims=True)) / (m.std(1, keepdims=True) + 1e-5)).astype(np.float32)
                for m in mels]
    out = list(mels)
    for s in np.unique(speakers):
        idx = np.where(speakers == s)[0]
        cat = np.concatenate([mels[i] for i in idx], axis=1)
        mu, sd = cat.mean(1, keepdims=True), cat.std(1, keepdims=True) + 1e-5
        for i in idx:
            out[i] = ((mels[i] - mu) / sd).astype(np.float32)
    return out


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                                 nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                                 nn.MaxPool2d(2))
        self.f = nn.Sequential(block(1, 16), block(16, 32), block(32, 64), block(64, 96))
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(96, 1))

    def forward(self, x):                     # x: (B, 1, mel, T)
        h = self.f(x)
        return self.head(h.mean(dim=(2, 3))).squeeze(1)


def crop_batch(mels, idx, rng, augment=True):
    out = np.zeros((len(idx), 1, N_MELS, CROP), np.float32)
    for k, i in enumerate(idx):
        m = mels[i]
        T = m.shape[1]
        if T > CROP:
            s = rng.integers(0, T - CROP + 1); m = m[:, s:s + CROP]
        else:                                 # kısa kayıt: tekrarlayarak doldur
            m = np.tile(m, (1, int(np.ceil(CROP / T))))[:, :CROP]
        m = m.copy()
        if augment:
            for _ in range(2):
                f = rng.integers(0, 8); f0 = rng.integers(0, N_MELS - f); m[f0:f0 + f] = 0
                t = rng.integers(0, 30); t0 = rng.integers(0, CROP - t); m[:, t0:t0 + t] = 0
        out[k, 0] = m
    return torch.from_numpy(out)


def train_eval(mels, meta, tr_idx, te_idx, epochs, seed, batch=32, steps_per_epoch=40):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    y = (meta.label == "sleepy").to_numpy().astype(np.float32)
    spk = meta.speaker.to_numpy()[tr_idx]
    w = 1.0 / pd.Series(spk).map(pd.Series(spk).value_counts()).to_numpy()
    w = w / w.sum()
    model = CNN()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=epochs * steps_per_epoch)
    lossf = nn.BCEWithLogitsLoss()
    model.train()
    for ep in range(epochs):
        for _ in range(steps_per_epoch):
            b = rng.choice(tr_idx, size=batch, p=w)
            x = crop_batch(mels, b, rng)
            loss = lossf(model(x), torch.from_numpy(y[b]))
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    model.eval()
    with torch.no_grad():
        p = np.array([torch.sigmoid(model(torch.from_numpy(mels[i])[None, None])).item() for i in te_idx])
    yt = y[te_idx]
    yhat = (p >= 0.5).astype(int)
    return dict(n_test=len(te_idx), acc=accuracy_score(yt, yhat), f1=f1_score(yt, yhat, average="macro"),
                auc=roc_auc_score(yt, p) if len(set(yt)) > 1 else np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="normalized", choices=["normalized", "trimmed"])
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--exp", nargs="+", default=["loso", "transfer"])
    ap.add_argument("--norm", default="utt", choices=["utt", "spk"],
                    help="utt: kayıt başına normalizasyon, spk: konuşmacı başına normalizasyon")
    a = ap.parse_args()
    torch.set_num_threads(8)

    meta = pd.read_csv(PROC / "metadata.csv")
    mels = normalize_mels(load_raw_mels(a.variant, meta), meta.speaker.to_numpy(), a.norm)
    allidx = np.arange(len(meta))
    jobs = []
    if "loso" in a.exp:
        for s in sorted(meta.speaker.unique()):
            jobs.append(("LOSO", "others", s, allidx[meta.speaker != s], allidx[meta.speaker == s]))
    if "transfer" in a.exp:
        # not: thorsten+ai -> human_01, LOSO'daki human_01 katıyla aynı eğitim kümesi;
        # tekrar eğitmek yerine o sonuç kopyalanır (loso çalıştırıldıysa)
        te = allidx[meta.speaker == "human_01"]
        pairs = [("thorsten", meta.source == "thorsten"), ("ai", meta.source == "ai")]
        if "loso" not in a.exp:
            pairs.append(("thorsten+ai", meta.source != "human"))
        for name, m in pairs:
            jobs.append(("transfer", name, "human_01", allidx[m], te))

    RES.mkdir(exist_ok=True)
    out = RES / f"cnn_results_{a.variant}_{a.norm}.csv"
    old = pd.read_csv(out) if out.exists() else pd.DataFrame()
    rows = []

    def save():
        df = pd.concat([old, pd.DataFrame(rows)], ignore_index=True)
        df = df.drop_duplicates(["exp", "train", "test", "seed"], keep="last")
        df.to_csv(out, index=False)
        return df

    for seed in a.seeds:
        for exp, trn, tst, tr, te in jobs:
            t0 = time.time()
            r = train_eval(mels, meta, tr, te, a.epochs, seed)
            base = dict(variant=a.variant, norm=a.norm, model="CNN-mel", seed=seed, epochs=a.epochs, **r)
            rows.append(dict(exp=exp, train=trn, test=tst, **base))
            if exp == "LOSO" and tst == "human_01" and "transfer" in a.exp:
                rows.append(dict(exp="transfer", train="thorsten+ai", test="human_01", **base))
            print(f"[{a.norm} seed {seed}] {exp:8s} train={trn:12s} test={tst:9s} acc={r['acc']:.3f} "
                  f"auc={r['auc']:.3f}  ({time.time() - t0:.0f} s)", flush=True)
            save()

    res = save()
    print(f"\nOrtalama ± std ({res.seed.nunique()} seed):")
    print(res.groupby(["exp", "train", "test"])[["acc", "auc"]].agg(["mean", "std"]).round(3).to_string())
    lo = res[res.exp == "LOSO"]
    if len(lo):
        per_seed = lo.groupby("seed").acc.mean()
        print(f"\nLOSO ortalama doğruluk: {per_seed.mean():.3f} ± {per_seed.std() if len(per_seed) > 1 else 0:.3f}")
    print(f"Sonuçlar: {out}")


if __name__ == "__main__":
    main()
