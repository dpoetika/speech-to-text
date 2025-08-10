# Türkçe Konuşma Tanıma (ASR) Projesi

Bu proje, Türkçe konuşmayı yazıya döken CTC tabanlı bir ASR sistemidir. Ham seslerden torchaudio ile özellik çıkarımı yapar ve CNN+GRU mimarisiyle eğitir. Eğitim sırasında `CTCLoss` ve `Adam` optimizasyonu tercih edilir.

## Kurulum

1) Python ve bağımlılıklar:
```bash
pip install -r requirements.txt
```

2) Öneriler
- Windows için mikrofon kullanımı planlanıyorsa `sounddevice` sürücülerinin düzgün çalıştığından emin olun.
- CUDA varsa, PyTorch CUDA kurulumunun uygun versiyonla yapıldığını doğrulayın.

## Proje Yapısı

```
speech-recognition-project-master/
├── data/
│   └── raw/
│       ├── clips/                 # Ses dosyaları (wav/mp3)
│       ├── validated.tsv          # Common Voice formatında tek bir TSV
│       └── validated*.tsv         # Birden fazla TSV varsa
├── src/
│   ├── train.py                   # Eğitim & vocab oluşturma
│   ├── evaluate.py                # Değerlendirme
│   ├── inference.py               # Çıkarım (mikrofon veya dosya)
│   ├── split.py                   # validated*.tsv → train/dev/test.tsv ayırma
│   └── tsv_creator.py             # Özel veri için TSV üretimi (ör. ISSAI)
├── vocab.json                     # Eğitim sırasında üretilir
├── requirements.txt
└── README.md
```

## Veri Hazırlama

### 1) Common Voice tarzı (Önerilen)
- `data/raw/clips/` içine ses dosyalarını koyun (TSV `path` alanıyla uyumlu)
- `data/raw/validated.tsv` veya `validated*.tsv` dosyalarınızı ekleyin
- Birden fazla `validated*.tsv` varsa şu komutla parçaları birleştirip bölün:
```bash
python src/split.py
```
Bu komut `data/raw/` altında `train.tsv`, `dev.tsv`, `test.tsv` oluşturur (varsayılan oran: %90 eğitim, %10 test; dev varsayılanı 0).

### 2) Özel veri → TSV üretimi
`src/tsv_creator.py` dosyasındaki `tsv_path` ve `folder` değişkenlerini kendi veri yollarınıza göre düzenleyin. Ardından çalıştırarak `path` ve `sentence` sütunları içeren bir TSV üretin.


## Eğitim (train.py)

`src/train.py` Mel-Spectrogram çıkarır ve basit bir CNN+GRU mimarisiyle eğitir. Eğitimden önce dosya içindeki yerel yol değişkenlerini kendi sisteminize göre güncelleyin:

- `train_tsv`: Eğitim TSV dosya yolu
- `audio_folder`: Ses dosyalarının bulunduğu klasör

Örnek (Windows yerel yolunuzu uyarlayın):
```python
train_tsv = 'C:/.../speech-recognition-project/data/raw/train.tsv'
audio_folder = 'C:/.../speech-recognition-project/data/raw/clips'
```

Çalıştırma:
```bash
python src/train.py
```

Çıktılar:
- `checkpoint.pth`: Model ve optimizer durumunu içeren kontrol noktası
- `vocab.json`: Karakter-sayı sözlüğü (değerlendirme/çıkarım için gereklidir)

Notlar:
- Eğitim GPU varsa otomatik olarak CUDA’yı kullanır, aksi halde CPU ile devam eder.
- `ReduceLROnPlateau` ile öğrenme oranı izlenir.

## Değerlendirme (evaluate.py)

`src/evaluate.py` dosyası eğitim sonrası modeli `WER`, `karakter doğruluğu` ve `loss` metrikleriyle test eder.


Ardından dosya sonundaki örnek çağrıdaki yolları düzenleyin:
- `model_path`: Eğitimde üretilen `checkpoint.pth` dosya yolu
- `tsv_path`: Test TSV dosya yolu (örn. `data/raw/test.tsv`)
- `audio_dir`: Ses klasörü (örn. `data/raw/clips`)

Çalıştırma:
```bash
python src/evaluate.py
```

## Çıkarım (inference.py)

`src/inference.py` tek bir dosya veya mikrofon girdisiyle metne döküm yapar.


Kullanım (dosyadan):
```python
text = run_inference(audio_path='path/to/file.wav', checkpoint_path='checkpoint.pth', vocab_path='vocab.json')
```

Kullanım (mikrofon):
```bash
python src/inference.py
```
Varsayılan olarak mikrofon kaydı yapılır (`use_microphone=True`). Windows’ta mikrofon izinleri ve varsayılan kayıt aygıtı doğru olmalıdır.

## (Opsiyonel) Yazım Düzeltme / Türkçe NLP

İhtiyaç duyarsanız `detector.py`/`spellchecker.py` içindeki araçlarla Türkçe yazım denetimi/düzeltme yapabilirsiniz. Bu, eğitim ve çıkarım akışından bağımsızdır.
