"""
Sesten Yorgunluk Tespiti — demo arayüzü (Gradio, tamamen yerel çalışır).

Çalıştırma:
  python scripts/train_final.py   # bir kez: models/final_models.joblib
  python app/app.py               # tarayıcıda http://127.0.0.1:7860 açılır

Akış: kayıt/yükleme -> eğitimdekiyle aynı ön işleme (16 kHz mono, kırpma, -23 LUFS)
      -> klasik özellikler ve/veya WavLM gömmesi -> Lojistik Regresyon -> skor (0-100)
"""
from __future__ import annotations

import os
import random
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")          # model zaten indirildi, internete çıkma
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import gradio as gr                                     # noqa: E402
import joblib                                           # noqa: E402
import librosa                                          # noqa: E402
import librosa.display                                  # noqa: E402
import matplotlib                                      # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                         # noqa: E402
import numpy as np                                      # noqa: E402
import pandas as pd                                     # noqa: E402
import soundfile as sf                                  # noqa: E402
import torch                                            # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import extract_features as EF                           # noqa: E402
import preprocess as PP                                 # noqa: E402
import ssl_embeddings as SSL                            # noqa: E402

SR = 16000
MIN_SPEECH_S = 0.8
BUNDLE = joblib.load(ROOT / "models" / "final_models.joblib")
CCOLS = BUNDLE["classical_cols"]
IND = BUNDLE["indicators"]
NAMES = {"classical": "Klasik öğrenme", "wavlm": "Derin öğrenme"}
CHOICES = ["Klasik öğrenme", "Derin öğrenme", "İkisini karşılaştır"]

SENTENCES = [l.split("\t", 1)[1].strip() for l in open(ROOT / "sentences.txt", encoding="utf-8")
             if l.startswith("s") and "\t" in l]

_wavlm = None


def wavlm():
    global _wavlm
    if _wavlm is None:
        from transformers import AutoFeatureExtractor, AutoModel
        name = SSL.MODELS["wavlm"]
        _wavlm = (AutoFeatureExtractor.from_pretrained(name), AutoModel.from_pretrained(name).eval())
    return _wavlm


# ------------------------------------------------------------------ işleme
def prepare(path: str):
    """Ses dosyasını eğitimdeki ön işlemeden geçir; (sinyal, geçici wav yolu) döndür."""
    x = PP.decode(Path(path))
    if len(x) < SR * 0.3:
        raise gr.Error("Kayıt çok kısa. Lütfen cümlenin tamamını okuyun.")
    y, _ = PP.trim(x)
    if len(y) < SR * MIN_SPEECH_S:
        raise gr.Error("Kayıtta yeterli konuşma bulunamadı. Mikrofona daha yakın konuşmayı deneyin.")
    y, _, _ = PP.normalize(y)
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp.close()
    sf.write(tmp.name, np.clip(y, -1, 1), SR, subtype="PCM_16")
    return y, tmp.name


def features(path: str, text: str | None) -> dict:
    y, wav = prepare(path)
    try:
        f = EF.features((wav, text or "", "tr"))
    finally:
        os.unlink(wav)
    if not text:
        f["pr_syll_rate"] = np.nan           # metin bilinmiyorsa hece hızı hesaplanamaz
    fe, model = wavlm()
    with torch.no_grad():
        hs = model(**fe(y, sampling_rate=SR, return_tensors="pt"), output_hidden_states=True).hidden_states
    emb = torch.stack([h[0].mean(0) for h in hs]).mean(0).numpy()
    return {"y": y, "classical": np.array([f[c] for c in CCOLS], float), "wavlm": emb, "raw": f}


def score(feat: dict, key: str, cal: dict | None) -> float:
    x = feat[key][None, :]
    if cal:
        x = x - cal[key]
        m = BUNDLE["models"][key]["calibrated"]
    else:
        m = BUNDLE["models"][key]["plain"]
    return float(100 * m.predict_proba(x)[0, 1])


# ------------------------------------------------------------------ görseller
def gauge_html(title: str, s: float) -> str:
    sleepy = s >= 50
    verdict = "😴 UYKULU" if sleepy else "⚡ ENERJİK"
    color = "#d9534f" if sleepy else "#2e9d5b"
    return f"""
<div style="padding:12px 16px;border:1px solid #8884;border-radius:10px;margin-bottom:8px">
  <div style="font-weight:600;margin-bottom:6px">{title}</div>
  <div style="font-size:30px;font-weight:700;color:{color}">{s:.0f} <span style="font-size:16px">/ 100</span>
       &nbsp; <span style="font-size:20px">{verdict}</span></div>
  <div style="position:relative;height:16px;border-radius:8px;margin-top:8px;
              background:linear-gradient(90deg,#2e9d5b,#e8c547 50%,#d9534f)">
    <div style="position:absolute;left:calc({s:.1f}% - 3px);top:-4px;width:6px;height:24px;
                background:#222;border-radius:3px;border:1px solid #fff"></div>
  </div>
  <div style="display:flex;justify-content:space-between;font-size:12px;opacity:.75;margin-top:2px">
    <span>Enerjik</span><span>Uykulu</span></div>
</div>"""


def indicator_table(feat: dict, cal: dict | None) -> pd.DataFrame:
    rows = []
    for col, r in IND.items():
        v = feat["raw"].get(col, np.nan)
        e, s = r["energetic"], r["sleepy"]
        row = {"Gösterge": r["label"], "Birim": r["unit"], "Senin değerin": v,
               "Enerjik ort.": e, "Uykulu ort.": s}
        if not np.isfinite(v):
            row["Değerlendirme"] = "— (cümle okunmadı)"
        elif cal:
            d = v - cal["raw"][col]
            row["Kalibrasyona göre değişim"] = d
            same = np.sign(d) == np.sign(r["delta"]) and abs(d) > 0.25 * abs(r["delta"])
            row["Değerlendirme"] = "uykulu yönünde" if same else "normaline yakın / enerjik yönde"
        elif "F0semitone" in col:
            row["Değerlendirme"] = "kişiye bağlı (kalibrasyonla anlamlı)"
        else:
            # iki ortalamanın orta noktasına göre, uykulu yönü konuşmacı içi değişimden (delta)
            mid = (e + s) / 2
            row["Değerlendirme"] = "uykulu tarafta" if (v - mid) * np.sign(r["delta"]) > 0 else "enerjik tarafta"
        rows.append(row)
    df = pd.DataFrame(rows)
    for c in ("Senin değerin", "Enerjik ort.", "Uykulu ort.", "Kalibrasyona göre değişim"):
        if c in df:
            df[c] = df[c].map(lambda z: "" if not np.isfinite(z) else f"{z:.3g}")
    return df


def spectrogram(y: np.ndarray):
    fig, ax = plt.subplots(figsize=(8, 2.6))
    m = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=SR, n_fft=400, hop_length=160, n_mels=64))
    librosa.display.specshow(m, sr=SR, hop_length=160, x_axis="time", y_axis="mel", ax=ax, cmap="magma")
    ax.set_title("Mel-spektrogram (ön işlenmiş kayıt)")
    fig.tight_layout()
    return fig


def history_plot(hist: list[dict]):
    fig, ax = plt.subplots(figsize=(8, 2.6))
    if hist:
        df = pd.DataFrame(hist)
        for model, g in df.groupby("Model"):
            ax.plot(g["#"], g["Skor"], marker="o", label=model)
        ax.legend()
    ax.axhline(50, color="gray", ls="--", lw=1)
    ax.set_ylim(0, 100); ax.set_xlabel("Kayıt no"); ax.set_ylabel("Yorgunluk skoru")
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ olay işleyicileri
def analyze(audio, choice, read_prompt, prompt, use_cal, cal, hist):
    if not audio:
        raise gr.Error("Önce kayıt alın veya bir ses dosyası yükleyin.")
    if use_cal and not cal:
        gr.Warning("Kalibrasyon yapılmamış; kalibrasyonsuz analiz ediliyor.")
    c = cal if use_cal else None
    feat = features(audio, prompt if read_prompt else None)
    keys = ["classical", "wavlm"] if choice == CHOICES[2] else \
           ["classical"] if choice == CHOICES[0] else ["wavlm"]
    html, now = "", time.strftime("%H:%M:%S")
    hist = list(hist)
    n = max((h["#"] for h in hist), default=0) + 1
    for k in keys:
        s = score(feat, k, c)
        title = NAMES[k] + (" · kalibrasyonlu" if c else "")
        html += gauge_html(title, s)
        hist.append({"#": n, "Saat": now, "Model": NAMES[k], "Kalibrasyon": "evet" if c else "hayır",
                     "Skor": round(s, 1), "Sonuç": "Uykulu" if s >= 50 else "Enerjik"})
    if "wavlm" in keys:
        html += ("<div style='font-size:12px;opacity:.7'>Not: 'Neden?' tablosundaki göstergeler klasik "
                 "akustik özelliklerden hesaplanır; derin öğrenme modelinin kararı doğrudan yorumlanamaz.</div>")
    return (html, indicator_table(feat, c), spectrogram(feat["y"]), hist,
            pd.DataFrame(hist), history_plot(hist))


def cal_add(audio, read_prompt, prompt, pending):
    if not audio:
        raise gr.Error("Önce bir kalibrasyon kaydı alın.")
    f = features(audio, prompt if read_prompt else None)
    pending = list(pending) + [{"classical": f["classical"], "wavlm": f["wavlm"], "raw": f["raw"]}]
    return pending, f"{len(pending)} kayıt eklendi (en az 3, önerilen 5).", None, random.choice(SENTENCES)


def cal_finish(pending):
    if len(pending) < 3:
        raise gr.Error(f"En az 3 kayıt gerekli (şu an {len(pending)}).")
    cal = {k: np.nanmean(np.stack([p[k] for p in pending]), axis=0) for k in ("classical", "wavlm")}
    cal["raw"] = {c: float(np.nanmean([p["raw"].get(c, np.nan) for p in pending])) for c in IND}
    return cal, f"✅ Kalibrasyon tamam ({len(pending)} kayıt). Analiz sekmesinde 'Kişisel kalibrasyonu kullan' kutusunu işaretleyin."


def cal_reset():
    return [], None, "Kalibrasyon sıfırlandı."


def clear_hist():
    return [], pd.DataFrame(), history_plot([])


# ------------------------------------------------------------------ arayüz
def build():
    with gr.Blocks(title="Sesten Yorgunluk Tespiti") as demo:
        cal_state, pending_state, hist_state = gr.State(None), gr.State([]), gr.State([])
        gr.Markdown("# 🎙️ Sesten Yorgunluk Tespiti\n"
                    "Ekrandaki cümleyi doğal şekilde okuyun; model sesinizden enerjik mi uykulu mu "
                    "olduğunuzu tahmin etsin. Her şey bu bilgisayarda çalışır, ses hiçbir yere gönderilmez.")
        with gr.Tab("Analiz"):
            with gr.Row():
                prompt = gr.Textbox(value=random.choice(SENTENCES), label="Okunacak cümle", interactive=False, scale=5)
                new_btn = gr.Button("🔄 Yeni cümle", scale=1)
            audio = gr.Audio(sources=["microphone", "upload"], type="filepath", label="Kayıt veya dosya")
            with gr.Row():
                choice = gr.Radio(CHOICES, value=CHOICES[1], label="Model")
                with gr.Column():
                    read_prompt = gr.Checkbox(True, label="Ekrandaki cümleyi okudum")
                    use_cal = gr.Checkbox(False, label="Kişisel kalibrasyonu kullan")
            go = gr.Button("Analiz Et", variant="primary")
            result = gr.HTML()
            gr.Markdown("### Neden?\nYorgunlukla ilişkili akustik göstergeler. Ortalamalar eğitimdeki "
                        "Türkçe kayıtlardan (AI sesleri + insan) hesaplanmıştır.")
            table = gr.Dataframe(interactive=False, wrap=True)
            spec = gr.Plot(label="Spektrogram")
        with gr.Tab("Kalibrasyon"):
            gr.Markdown("Dinlenmiş/enerjik olduğunuz bir anda **3–5 cümle** okuyun. Sonraki analizler "
                        "bu kişisel referansa göre yapılır (\"normalinize göre ne kadar yorgunsunuz\"). "
                        "Farklı bir mikrofonun etkisini de azaltır.")
            with gr.Row():
                cal_prompt = gr.Textbox(value=random.choice(SENTENCES), label="Okunacak cümle", interactive=False, scale=5)
                cal_new = gr.Button("🔄 Yeni cümle", scale=1)
            cal_read = gr.Checkbox(True, label="Ekrandaki cümleyi okudum")
            cal_audio = gr.Audio(sources=["microphone", "upload"], type="filepath", label="Kalibrasyon kaydı")
            with gr.Row():
                add_btn = gr.Button("➕ Kaydı ekle")
                fin_btn = gr.Button("✅ Kalibrasyonu tamamla", variant="primary")
                reset_btn = gr.Button("Sıfırla")
            cal_status = gr.Markdown("Henüz kalibrasyon kaydı yok.")
        with gr.Tab("Geçmiş"):
            hist_plot = gr.Plot()
            hist_table = gr.Dataframe(interactive=False)
            clr = gr.Button("Geçmişi temizle")
        with gr.Tab("Hakkında"):
            gr.Markdown(
                "**Klasik öğrenme:** openSMILE eGeMAPS + MFCC + prozodi (143 özellik) → Lojistik Regresyon.\n\n"
                "**Derin öğrenme:** önceden eğitilmiş WavLM (microsoft/wavlm-base-plus) katman ortalaması "
                "gömmesi → Lojistik Regresyon.\n\n"
                "**Eğitim verisi:** Thorsten (Almanca, neutral/sleepy), 5 ElevenLabs Türkçe sesi ve 1 gerçek "
                "insan; toplam 1080 kayıt.\n\n"
                "**Skor:** 100 × P(uykulu). Model iki sınıfla eğitildiği için skor çoğunlukla uçlarda toplanır; "
                "bir derece değil, modelin kararından ne kadar emin olduğunu gösterir.\n\n"
                "**Sınırlılıklar:** sınırlı gerçek insan verisi; fısıltı ve nefesli ses uykulu ile karışabilir; "
                "farklı mikrofonlarda kalibrasyon önerilir. Tıbbi bir değerlendirme değildir.")

        new_btn.click(lambda: random.choice(SENTENCES), None, prompt)
        cal_new.click(lambda: random.choice(SENTENCES), None, cal_prompt)
        go.click(analyze, [audio, choice, read_prompt, prompt, use_cal, cal_state, hist_state],
                 [result, table, spec, hist_state, hist_table, hist_plot])
        add_btn.click(cal_add, [cal_audio, cal_read, cal_prompt, pending_state],
                      [pending_state, cal_status, cal_audio, cal_prompt])
        fin_btn.click(cal_finish, pending_state, [cal_state, cal_status])
        reset_btn.click(cal_reset, None, [pending_state, cal_state, cal_status])
        clr.click(clear_hist, None, [hist_state, hist_table, hist_plot])
    return demo


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-browser", action="store_true", help="tarayıcıyı otomatik açma")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    print("Model yükleniyor...")
    wavlm()
    build().launch(server_name="127.0.0.1", server_port=a.port, inbrowser=not a.no_browser)
