"""
Özellik çıkarma (klasik ML için). Her ön işleme varyantı için bir CSV üretir:
  features/features_trimmed.csv
  features/features_normalized.csv

Özellik grupları (sütun önekleri):
  eg_*     openSMILE eGeMAPSv02 functionals (88 özellik: F0, jitter, shimmer,
           HNR, formantlar, loudness, spektral eğim, ritim/segment ölçüleri)
  mfcc_*   13 MFCC + delta, her biri için ortalama ve std (52 özellik)
  pr_*     basit prozodi: hece hızı (metindeki ünlü sayısı / süre),
           duraklama oranı, aktif konuşma süresi

Kullanım:  python scripts/extract_features.py
"""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import librosa
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "dataset" / "processed"
FEAT = ROOT / "features"
SR = 16000
VOWELS = set("aeıioöuüâîûäAEIİOÖUÜÂÎÛÄ") | set("y")  # Almanca 'y' ünlü sayılır

_smile = None


def smile():
    global _smile
    if _smile is None:
        import opensmile
        _smile = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02,
                                 feature_level=opensmile.FeatureLevel.Functionals)
    return _smile


def syllables(text: str, lang: str) -> int:
    t = text if lang == "de" else text.replace("y", "")   # Türkçede y ünsüz
    n, prev = 0, False
    for ch in t:
        v = ch in VOWELS
        if v and not prev:          # ardışık ünlüler (ei, au, ie...) tek hece
            n += 1
        prev = v
    return max(n, 1)


def features(args) -> dict:
    path, text, lang = args
    y, _ = librosa.load(path, sr=SR)
    out = {}
    eg = smile().process_signal(y, SR).iloc[0]
    out.update({f"eg_{k}": float(v) for k, v in eg.items()})

    m = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=13, n_fft=400, hop_length=160)
    d = librosa.feature.delta(m)
    for i in range(13):
        out[f"mfcc_{i}_mean"], out[f"mfcc_{i}_std"] = float(m[i].mean()), float(m[i].std())
        out[f"mfcc_d{i}_mean"], out[f"mfcc_d{i}_std"] = float(d[i].mean()), float(d[i].std())

    rms = librosa.feature.rms(y=y, frame_length=400, hop_length=160)[0]
    db = 20 * np.log10(rms + 1e-10)
    active = db > max(np.percentile(db, 10) + 12, db.max() - 35)
    act_s = active.sum() * 160 / SR
    dur = len(y) / SR
    out["pr_active_s"] = act_s
    out["pr_pause_ratio"] = 1 - act_s / dur
    out["pr_syll_rate"] = syllables(text, lang) / max(act_s, 0.1)
    return out


def main():
    meta = pd.read_csv(PROC / "metadata.csv")
    FEAT.mkdir(exist_ok=True)
    keep = ["path", "source", "speaker", "language", "label", "orig_label", "sentence_id"]
    for variant in ("trimmed", "normalized"):
        jobs = [(str(PROC / variant / p), t if isinstance(t, str) else "", l)
                for p, t, l in zip(meta.path, meta.text, meta.language)]
        with ProcessPoolExecutor(os.cpu_count()) as ex:
            rows = list(ex.map(features, jobs, chunksize=16))
        df = pd.concat([meta[keep].reset_index(drop=True), pd.DataFrame(rows)], axis=1)
        out = FEAT / f"features_{variant}.csv"
        df.to_csv(out, index=False)
        print(f"{variant}: {df.shape[0]} kayıt, {df.shape[1] - len(keep)} özellik -> {out}")


if __name__ == "__main__":
    main()
