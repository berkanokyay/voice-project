# Sesten Yorgunluk Tespiti

Birkaç saniyelik konuşmadan kişinin **enerjik** mi **yorgun/uykulu** mu olduğunu tahmin eden bir sistem. Projede klasik makine öğrenmesi ve derin öğrenme yöntemleri karşılaştırılıyor, sonuç da yerel çalışan bir demo arayüzüyle sunuluyor.

![Arayüz](poster/vitrin.png)

## Veri seti (1080 kayıt, 7 konuşmacı)

| Kaynak | Dil | Konuşmacı | Kayıt |
|---|---|---|---|
| [Thorsten-Emotional v02](https://github.com/thorstenMueller/deep-learning-german-tts/) (neutral / sleepy) | Almanca | 1 (oyunculuk) | 600 |
| ElevenLabs (Eleven v4) Türkçe AI sesleri | Türkçe | 5 | 400 |
| Gerçek insan kaydı (dinlenmiş / gerçekten yorgun) | Türkçe | 1 | 80 |

Türkçe kayıtların hepsinde aynı 40 cümle ([sentences.txt](sentences.txt)) hem enerjik hem uykulu olarak okundu. AI seslerinin ayarları `dataset/aimodelvoices/ai_XX/notes.txt` dosyalarında.

> **Ses dosyaları depoda yok:** dosyalar büyük, insan kayıtları da kişisel veri. Thorsten veri seti CC0 lisanslı ve kendi sitesinden indirilebilir. Depoda kayıtlardan çıkarılan özellikler ve bütün sonuçlar var.

## Yöntem

![Akış şeması](poster/akis_semasi.png)

1. **Ön işleme:** 16 kHz mono, sessizlik ve tık kırpma, -23 LUFS ses seviyesi normalizasyonu ([preprocess.py](scripts/preprocess.py))
2. **Klasik öğrenme:** openSMILE eGeMAPS + MFCC + prozodi (143 özellik) → LogReg, SVM, Random Forest, XGBoost ([extract_features.py](scripts/extract_features.py), [classical_ml.py](scripts/classical_ml.py))
3. **Derin öğrenme:** log-mel CNN (sıfırdan eğitim) ve dondurulmuş WavLM / wav2vec2 gömmeleri + sınıflandırıcı ([cnn_mel.py](scripts/cnn_mel.py), [ssl_embeddings.py](scripts/ssl_embeddings.py))
4. **Değerlendirme:** konuşmacıdan bağımsız (leave-one-speaker-out) ve "sentetik/oyunculuk verisiyle eğit, gerçek insanda test et" deneyleri
5. **Derecelendirme:** 0–100 yorgunluk skoru, görülmemiş duygularda skor sırası, Thorsten ile 3 seviyeli model ([grading.py](scripts/grading.py))

## Sonuçlar

![Performans](poster/performans.png)

| Yöntem | Görülmemiş konuşmacı (LOSO ort.) | Gerçek insan testi |
|---|---|---|
| Klasik ML (eGeMAPS + LogReg) | %95,7 | %96,3 |
| CNN (log-mel, sıfırdan) | %89,8 | %51,2 (AUC 0,999: eşik kayması) |
| **WavLM + LogReg** | **%100** | **%100** |

- Sadece **sentetik Türkçe AI sesleriyle** eğitilen modeller gerçek insanı %97,5 (klasik) ve %100 (WavLM) doğrulukla tanıdı.
- **Kişisel kalibrasyon** (konuşmacı normalizasyonu), dört klasik modelin hepsinde LOSO doğruluğunu %91–96'dan %97–99'a çıkardı.
- **Ses seviyesi normalizasyonu** gerekli: normalizasyon olmadan bazı modeller çöküyor, çünkü Thorsten uykuluyken *daha yüksek*, Türkçe konuşmacılar ise *daha kısık* konuşuyor.
- Modeller yorgunluğu en çok **ses kalitesinden** (nefesli ses, H1–H2, spektral eğim), monotonlaşmadan ve azalan artikülasyondan tanıyor.

**Sınırlılıklar:** test edilen tek bir gerçek konuşmacı var. Enerjik ve uykulu kayıtlar farklı oturumlarda alındı. Oyunculuk ve sentetik veride yorgunluk abartılı. Fısıltı uykulu ile karışıyor. 0–100 skoru gerçek bir derece değil, modelin kararından ne kadar emin olduğunu gösteriyor.

Bütün sayısal sonuçlar [results/](results/) klasöründe.

## Kurulum

Python 3.13 ve [FFmpeg](https://ffmpeg.org/) gerekiyor.

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

GPU gerekmez, her şey işlemcide çalışır.

## Çalıştırma

**Demo arayüzü** (veri `dataset/` altında olmalı):

```bash
python scripts/preprocess.py         # 1. ön işleme
python scripts/extract_features.py   # 2. klasik özellikler
python scripts/ssl_embeddings.py     # 3. WavLM gömmeleri (+ deneyler)
python scripts/train_final.py        # 4. arayüz modelleri -> models/final_models.joblib
python app/app.py                    # 5. http://127.0.0.1:7860
```

Arayüzde mikrofondan kayıt alınabiliyor ya da dosya yüklenebiliyor. Model olarak "Klasik öğrenme", "Derin öğrenme" ya da "İkisini karşılaştır" seçilebiliyor. Kişisel kalibrasyon ve kayıt geçmişi de var. Ses hiçbir yere gönderilmiyor.

**Bütün deneyler:**

```bash
python scripts/classical_ml.py
python scripts/cnn_mel.py --epochs 20                 # ~1 saat (CPU)
python scripts/preprocess.py --thorsten-extra
python scripts/grading.py
python scripts/poster_assets.py                       # poster görselleri
```

## Klasör yapısı

```
app/app.py              demo arayüzü (Gradio)
scripts/                ön işleme, özellik çıkarma, deneyler, model eğitimi
dataset/                ses dosyaları (depoda yok), metadata ve AI ses notları
features/               çıkarılmış özellikler (CSV)
results/                deney sonuçları (CSV)
poster/                 poster görselleri ve metinleri
sentences.txt           kayıtlarda okunan 40 Türkçe cümle
```
