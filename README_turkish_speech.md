# 🎙️ Real-Time Turkish Speech Command Recognition
### MFCC + 2D-CNN · Gerçek Zamanlı Türkçe Komut Tanıma

> **Örüntü Tanıma Dersi**  
> Ankara Üniversitesi, Mühendislik Fakültesi  
> Danışman: Öğr. Gör. Şifa Özsarı · Mayıs 2026

[![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?logo=tensorflow)](https://tensorflow.org)
[![Accuracy](https://img.shields.io/badge/Validation%20Accuracy-99.00%25-brightgreen)](.)
[![Offline](https://img.shields.io/badge/Works-Offline-lightgrey)](.)

---

## 📌 Proje Özeti

14 Türkçe komut kelimesini **gerçek zamanlı** olarak tanıyan, internet bağlantısı gerektirmeyen uçtan uca bir konuşma tanıma sistemi. MFCC öznitelik çıkarımı ve 2D-CNN sınıflandırıcısı, Tkinter masaüstü arayüzüyle entegre edilmiştir.

**Tanınan kelimeler:**
`ac` · `asagi` · `baslat` · `devam` · `dur` · `evet` · `geri` · `hayir` · `ileri` · `iptal` · `kapa` · `sag` · `sol` · `yukari`

---

## 📊 Sonuçlar

| Metrik | Değer |
|--------|-------|
| En yüksek doğrulama doğruluğu | **%99.00** (28. epoch) |
| Son epoch doğrulama doğruluğu | %98.77 |
| Tüm sınıflarda minimum F1 | 0.972 (ileri) |
| Gerçek zamanlı tahmin süresi | < 1 saniye |
| Model boyutu | ~450 KB |
| Toplam parametre sayısı | 111.438 |

---

## 🗂️ Veri Seti

[Kaggle — Turkish Speech Command Dataset (Kurtkaya, 2023)](https://www.kaggle.com/datasets/muratkurtkaya/turkish-speech-command-dataset)

| Özellik | Değer |
|---------|-------|
| Toplam ses dosyası | ~26.484 adet .wav |
| Sınıf sayısı | 14 Türkçe komut |
| Dosya süresi | 1 saniye (sabit) |
| Örnekleme frekansı | 22.050 Hz |
| Format | WAV (PCM 16-bit) |

---

## 🏗️ Model Mimarisi

**Girdi:** MFCC (40×32 matris)

| Katman | Çıktı | Parametre |
|--------|-------|-----------|
| Conv2D (32 filtre, 3×3, ReLU) | (40, 32, 32) | 320 |
| BatchNorm + MaxPool + Dropout(0.25) | (20, 16, 32) | 128 |
| Conv2D (64 filtre, 3×3, ReLU) | (20, 16, 64) | 18.496 |
| BatchNorm + MaxPool + Dropout(0.25) | (10, 8, 64) | 256 |
| Conv2D (128 filtre, 3×3, ReLU) | (10, 8, 128) | 73.856 |
| GlobalAveragePooling + Dropout(0.30) | (128,) | — |
| Dense (128, ReLU) + Dropout(0.30) | (128,) | 16.512 |
| Dense (14, Softmax) | (14,) | 1.806 |
| **Toplam** | | **111.438** |

---

## 🔧 Sistem Akışı

```
Mikrofon → VAD (eşik: 1500 amp.) → PyAudio kayıt (1 sn)
         → noisereduce gürültü azaltma → normalizasyon
         → librosa MFCC (40×32) → 2D-CNN tahmini
         → Tkinter arayüzünde kelime + güven oranı
```

**VAD (Ses Aktivite Tespiti):**
- Eşik değeri: 1500 (16-bit PCM üst sınırının ~%4.6'sı)
- Sessiz ortam gürültüsü: 200–600 aralığı
- Normal konuşma: 2000–8000 aralığı
- Maksimum kayıt süresi: 2 saniye (askı koruması)

---

## 💾 RAM Optimizasyonu (12 GB Colab Kısıtı)

```python
# 26.484 dosya için batch tabanlı MFCC işleme
for i in range(0, total_files, 500):
    batch = load_audio_files(files[i:i+500])
    mfcc_batch = extract_mfcc(batch)
    np.save(f'/content/drive/mfcc_batch_{i}.npy', mfcc_batch)
    if i % 2500 == 0:
        gc.collect()  # Her 5 batch'te RAM temizle
# Sonuç: RAM kullanımı hiç 3 GB'ı geçmedi
```

---

## ⚙️ Eğitim Parametreleri

| Parametre | Değer |
|-----------|-------|
| Optimizer | Adam |
| Kayıp fonksiyonu | Sparse Categorical Crossentropy |
| Max epoch | 30 |
| Batch boyutu | 64 |
| Train/Test | %80 / %20 (stratified) |
| Early stopping patience | 5 |
| GPU | NVIDIA T4 (Google Colab) |

---

## 🛠️ Teknolojiler

`Python 3.10+` · `TensorFlow/Keras 2.x` · `librosa 0.10+` · `PyAudio 0.2+` · `NumPy` · `Tkinter` · `Matplotlib` · `noisereduce 3.0+` · `Google Colab T4 GPU`

---

## 👥 Ekip

| İsim | Numara |
|------|--------|
| Elif Meryem Çekin | 24290787 |
| İlknur Yıldırım | 24290786 |
