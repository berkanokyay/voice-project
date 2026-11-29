"""
Ön işleme: tüm kaynakları ortak formata getirir ve metadata.csv üretir.

Adımlar (her dosya için):
  1. ffmpeg ile çöz -> 16 kHz, mono, float32
  2. Baştaki/sondaki sessizliği kırp (iPhone durdurma tıklaması gibi kısa
     kenar patlamaları da atılır), 100 ms pay bırakılır, 10 ms fade
  3. İki çıktı yazılır (16-bit PCM WAV):
       dataset/processed/trimmed/...     -> sadece kırpılmış (seviye korunur)
       dataset/processed/normalized/...  -> ayrıca -23 LUFS'e normalize
     Böylece "normalizasyonlu / normalizasyonsuz" deneyi yapılabilir.
  4. dataset/processed/metadata.csv

Kullanım:
  python scripts/preprocess.py                 # Thorsten neutral+sleepy, AI, insan
  python scripts/preprocess.py --thorsten-extra  # sadece amused/surprised/drunk/... (ayrı metadata)
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyloudnorm as pyln
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "dataset"
OUT = DATASET / "processed"

SR = 16000
TARGET_LUFS = -23.0
PEAK_CEIL_DB = -1.0          # normalize sonrası tepe bu değeri geçmesin
PAD_S = 0.10                 # kırpmada konuşmanın önüne/arkasına bırakılan pay
FADE_S = 0.01
FRAME, HOP = 400, 160        # 25 ms / 10 ms
MIN_RUN_S = 0.06             # bundan kısa kenar aktiviteleri (tıklama) atılır
MIN_GAP_S = 0.10             # ...eğer konuşmadan en az bu kadar sessizlikle ayrılıyorsa

THORSTEN_LABELS = {"neutral": "energetic", "sleepy": "sleepy"}
FFMPEG_FALLBACK = Path(os.environ.get("LOCALAPPDATA", "")) / (
    "Microsoft/WinGet/Packages/Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe/"
    "ffmpeg-9.1-full_build/bin/ffmpeg.exe")


def find_ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    if FFMPEG_FALLBACK.exists():
        return str(FFMPEG_FALLBACK)
    raise SystemExit("ffmpeg bulunamadı")


FFMPEG = find_ffmpeg()


def decode(path: Path) -> np.ndarray:
    cmd = [FFMPEG, "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(SR),
           "-af", "aresample=resampler=soxr", "-f", "f32le", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32).copy()


def frame_db(x: np.ndarray) -> np.ndarray:
    if len(x) < FRAME:
        x = np.pad(x, (0, FRAME - len(x)))
    n = 1 + (len(x) - FRAME) // HOP
    idx = np.arange(FRAME)[None, :] + HOP * np.arange(n)[:, None]
    rms = np.sqrt(np.mean(x[idx] ** 2, axis=1) + 1e-12)
    return 20 * np.log10(rms + 1e-10)


def runs(mask: np.ndarray) -> list[list[int]]:
    """Aktif çerçeve dizilerini [başlangıç, bitiş) olarak döndürür."""
    out, start = [], None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        elif not m and start is not None:
            out.append([start, i]); start = None
    if start is not None:
        out.append([start, len(mask)])
    return out


def trim(x: np.ndarray) -> tuple[np.ndarray, dict]:
    db = frame_db(x)
    peak, noise = db.max(), np.percentile(db, 10)
    # gürültü tabanı tahmini konuşmaya denk gelirse eşik çok yükselmesin
    thr = max(min(noise + 12, peak - 30), peak - 50)
    r = runs(db > thr)
    info = {"noise_db": round(float(noise), 1), "snr_db": round(float(np.percentile(db, 90) - noise), 1),
            "edge_clicks_removed": 0}
    if not r:
        return x, info
    min_run, min_gap = MIN_RUN_S * SR / HOP, MIN_GAP_S * SR / HOP
    # kenarlardaki kısa, ayrık patlamaları at (durdurma/başlatma tıklaması)
    while len(r) > 1 and r[-1][1] - r[-1][0] < min_run and r[-1][0] - r[-2][1] >= min_gap:
        r.pop(); info["edge_clicks_removed"] += 1
    while len(r) > 1 and r[0][1] - r[0][0] < min_run and r[1][0] - r[0][1] >= min_gap:
        r.pop(0); info["edge_clicks_removed"] += 1
    s = max(0, r[0][0] * HOP - int(PAD_S * SR))
    e = min(len(x), r[-1][1] * HOP + FRAME + int(PAD_S * SR))
    y = x[s:e].copy()
    f = min(int(FADE_S * SR), len(y) // 2)
    if f > 0:
        ramp = np.linspace(0, 1, f, dtype=np.float32)
        y[:f] *= ramp; y[-f:] *= ramp[::-1]
    return y, info


METER = pyln.Meter(SR)


def normalize(y: np.ndarray) -> tuple[np.ndarray, float, float]:
    lufs = METER.integrated_loudness(y.astype(np.float64))
    if not np.isfinite(lufs):
        return y, float("nan"), 0.0
    gain = TARGET_LUFS - lufs
    peak = 20 * np.log10(np.abs(y).max() + 1e-12)
    gain = min(gain, PEAK_CEIL_DB - peak)   # kırpılma (clipping) olmasın
    return (y * 10 ** (gain / 20)).astype(np.float32), float(lufs), float(gain)


def collect(thorsten_extra: bool) -> list[dict]:
    """thorsten_extra=False: ana veri (Thorsten neutral+sleepy, AI, insan).
    thorsten_extra=True : sadece Thorsten'in diğer duyguları (derecelendirme/yan analiz)."""
    items = []
    th = DATASET / "thorsten-emotional_v02"
    texts = {}
    with open(th / "thorsten-emotional-metadata.csv", encoding="utf-8") as fh:
        for line in fh:
            if "|" in line:
                k, v = line.rstrip("\n").split("|", 1)
                texts[k] = v
    for emo_dir in sorted(p for p in th.iterdir() if p.is_dir()):
        emo = emo_dir.name
        if (emo in THORSTEN_LABELS) == thorsten_extra:
            continue
        label = THORSTEN_LABELS.get(emo, emo)
        for f in sorted(emo_dir.glob("*.wav")):
            items.append(dict(src=f, source="thorsten", speaker="thorsten", language="de",
                              label=label, orig_label=emo, sentence_id=f.stem,
                              text=texts.get(f.stem, "")))
    if thorsten_extra:
        return items

    tr = {}
    with open(ROOT / "sentences.txt", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("s") and "\t" in line:
                k, v = line.rstrip("\n").split("\t", 1)
                tr[k] = v
    for source, folder in (("ai", "aimodelvoices"), ("human", "humanvoice")):
        for spk in sorted(p for p in (DATASET / folder).iterdir() if p.is_dir()):
            for label in ("energetic", "sleepy"):
                for f in sorted((spk / label).glob("[0-9][0-9].*")):
                    sid = f"s{f.stem}"
                    items.append(dict(src=f, source=source, speaker=spk.name, language="tr",
                                      label=label, orig_label=label, sentence_id=sid,
                                      text=tr.get(sid, "")))
    return items


def process(it: dict) -> dict:
    rel = Path(it["source"]) / it["speaker"] / it["orig_label"] / f"{it['sentence_id']}.wav"
    x = decode(it["src"])
    y, info = trim(x)
    yn, lufs, gain = normalize(y)
    for variant, data in (("trimmed", y), ("normalized", yn)):
        p = OUT / variant / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        sf.write(p, np.clip(data, -1, 1), SR, subtype="PCM_16")
    return {
        "path": rel.as_posix(),
        "source": it["source"], "speaker": it["speaker"], "language": it["language"],
        "label": it["label"], "orig_label": it["orig_label"],
        "sentence_id": it["sentence_id"], "text": it["text"],
        "codec": it["src"].suffix.lstrip(".").lower(),
        "orig_file": it["src"].relative_to(DATASET).as_posix(),
        "dur_orig_s": round(len(x) / SR, 3), "dur_trim_s": round(len(y) / SR, 3),
        "lufs_before": round(lufs, 2), "norm_gain_db": round(gain, 2), **info,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--thorsten-extra", action="store_true",
                    help="SADECE Thorsten'in diğer duygularını işle -> metadata_thorsten_extra.csv "
                         "(ana metadata.csv değişmez)")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    args = ap.parse_args()

    items = collect(args.thorsten_extra)
    print(f"{len(items)} dosya işlenecek -> {OUT}")
    with ThreadPoolExecutor(args.workers) as ex:
        rows = list(ex.map(process, items))

    OUT.mkdir(parents=True, exist_ok=True)
    meta_name = "metadata_thorsten_extra.csv" if args.thorsten_extra else "metadata.csv"
    with open(OUT / meta_name, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    # kısa özet
    from collections import defaultdict
    g = defaultdict(list)
    for r in rows:
        g[(r["speaker"], r["label"])].append(r)
    print(f"\n{'konuşmacı':<10} {'etiket':<10} {'n':>4} {'süre(s)':>8} {'kırpılan(s)':>11} {'LUFS':>7} {'kazanç':>7} {'tık':>4}")
    for (spk, lab), rs in sorted(g.items()):
        print(f"{spk:<10} {lab:<10} {len(rs):>4} "
              f"{np.mean([r['dur_trim_s'] for r in rs]):>8.2f} "
              f"{np.mean([r['dur_orig_s'] - r['dur_trim_s'] for r in rs]):>11.2f} "
              f"{np.nanmean([r['lufs_before'] for r in rs]):>7.1f} "
              f"{np.mean([r['norm_gain_db'] for r in rs]):>7.1f} "
              f"{sum(r['edge_clicks_removed'] for r in rs):>4}")
    print(f"\nmetadata: {OUT / meta_name}  ({len(rows)} satır)")


if __name__ == "__main__":
    main()
