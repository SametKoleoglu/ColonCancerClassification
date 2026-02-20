# Colon Cancer Classification

![Colon Cancer Classification UI](assets/ui_overview.png)

Kolon kanseri histopatoloji görüntülerini çok sınıflı olarak (örneğin **normal**, **lympho**, **tumor**, **stroma**, **debris** vb.) sınıflandırmak için tasarlanmış, uçtan uca bir **derin öğrenme** projesi.  
Bu repoda **eğitimli model ağırlıkları (`models/best_model.pt`) yer almaz**; kullanıcıdan modeli
eğitip bu dosyayı üretmesi beklenir.

Bu proje:

- Ham veriden **train/val/test** ayrımı yapan veri hazırlama adımlarını,
- PyTorch tabanlı **transfer öğrenme** (ResNet) model eğitimini,
- Ayrıntılı metrikler ve grafikler içeren **değerlendirme pipeline’ını**,
- FastAPI ile **production-ready REST API** katmanını,
- Streamlit ile **modern ve interaktif bir kullanıcı arayüzünü**

## Özellikler

- **Transfer Öğrenme**
  - ImageNet üzerinde ön-eğitimli ResNet tabanlı mimari
  - 9 sınıflı kolon kanseri histopatoloji veri setiyle ince ayar

- **Veri Pipeline’ı**
  - `prepare_data.py` ile ham verinin `train/val/test` olarak bölünmesi
  - `src/data.py` içinde train/val/test için ayrı transform’lar
  - `torch.utils.data.DataLoader` ile GPU’ya uygun yükleyiciler

- **Eğitim**
  - CrossEntropy loss, AdamW optimizer, CosineAnnealingLR scheduler
  - Detaylı **konsol logları** (batch ve epoch seviyesinde loss/accuracy)
  - En iyi validation accuracy’ye göre `models/best_model.pt` kaydı
  - Eğitim sonunda:
    - `results/loss_curve.png`
    - `results/accuracy_curve.png`

- **Değerlendirme**
  - `evaluate.py` ile test seti üzerinde:
    - Accuracy
    - Classification report (precision/recall/F1)
    - Confusion matrix (hem sayısal hem `confusion_matrix.png` görseli)
    - Multi-class ROC AUC (macro OVR)
  - `results/test_predictions.csv` ile örnek bazlı çıktı

- **Production API (Backend)**
  - `backend/api.py` ile FastAPI tabanlı REST API
  - Endpoint’ler:
    - `GET /health` – model ve cihaz durumu
    - `POST /predict` – tek görüntü ile tahmin
  - CORS açık, JSON şemaları Pydantic ile tiplenmiş

- **Modern UI (Frontend)**
  - `frontend/streamlit_app.py` ile Streamlit tabanlı web arayüzü
  - İki sayfa:
    - **Tahmin** – görüntü yükleyip modelden tahmin alma
    - **Proje Hakkında** – mimari ve bileşenlerin özeti
  - Tahmin sonrası:
    - Görüntü önizlemesi
    - “Tahmin başarılı, aşağıdaki grafik ve tabloya göz atın” mesajı
    - Top olasılıkların bar grafiği ve tablo görünümü

---

## Veri Seti

Bu repoda, lisans ve boyut kısıtları nedeniyle ham veri dosyaları **bulunmamaktadır**.
Modeli yeniden eğitmek veya denemek için aşağıdaki kamu veri seti kullanılabilir:

- **Optimized CNN Colon Cancer Histopathological** (Kaggle)  
  https://www.kaggle.com/datasets/drtawfikrrahman/optimized-cnn-colon-cancer-histopathological

Bu veri seti, kolon kanseri histopatolojik patch’lerini çok sınıflı olarak içerir
(`Normal`, `Tumor`, `Stroma`, `Lympho`, `Complex`, `Debris`, `Mucosa`, `Adipose`,
`Background` vb.) ve bu projede kullanılan eğitim/değerlendirme pipeline’ı ile
uyumludur.

Veriyi indirdikten sonra sınıf klasörlerini şu yapıda konumlandırabilirsiniz:

- `data/raw/<sinif_adi>/*.png` veya `*.tif`
  - Örnek: `data/raw/tumor/`, `data/raw/stroma/`, `data/raw/lympho/`, `data/raw/debris/` ...

Ardından veri bölme adımını çalıştırın:

```bash
python scripts/prepare_data.py --data-root data/raw --output-dir data/split
```

Bu komut veriyi otomatik olarak `train/`, `val/` ve `test/` klasörlerine böler:

- `data/split/train/<sinif_adi>/...`
- `data/split/val/<sinif_adi>/...`
- `data/split/test/<sinif_adi>/...`

---


## Proje Yapısı

Yüksek seviyede klasör yapısı:

- `src/`
  - `data.py` – veri yükleme ve transform’lar
  - `model.py` – model ve optimizer/scheduler tanımı
  - `inference.py` – checkpoint’ten model yükleme ve tek görüntü tahmini

- `backend/`
  - `api.py` – FastAPI uygulaması (REST API)

- `frontend/`
  - `streamlit_app.py` – Streamlit kullanıcı arayüzü

- `data/`
  - `split/train/` – eğitim verisi
  - `split/val/` – doğrulama verisi
  - `split/test/` – test verisi

- `models/`
  - `best_model.pt` – en iyi validation accuracy’ye göre kaydedilmiş model  
    (Bu dosya repoda bulunmaz, eğitim adımını çalıştırarak siz üretmelisiniz.)

- `results/`
  - `loss_curve.png`, `accuracy_curve.png`
  - `confusion_matrix.png`
  - `test_metrics.txt`, `test_predictions.csv`

- `scripts/prepare_data.py` – veri bölme script’i  
- `scripts/train.py` – eğitim script’i  
- `scripts/evaluate.py` – test/değerlendirme script’i  

---

## Kurulum

1. Depoyu klonlayın:

```bash
git clone https://github.com/SametKoleoglu/ColonCancerClassification.git
cd ColonCancerClassification
```

2. Python ortamı oluşturun (isteğe bağlı, önerilir):

```bash
conda create -n coloncls python=3.10
conda activate coloncls
```

3. Bağımlılıkları yükleyin:

```bash
pip install -r requirements.txt
```

> Not: PyTorch’u, kullandığınız CUDA sürümüne uygun olacak şekilde
> [resmi dokümantasyondaki](https://pytorch.org/) komutlarla kurmanız önerilir.

---

## Veri Hazırlama

Ham veri setinizi proje kökünde uygun bir klasöre koyduktan sonra:

```bash
python scripts/prepare_data.py --data-root data/raw --output-dir data/split
```

- `data/raw/` altında sınıf klasörleri beklenir (örneğin `normal/`, `tumor/` vb.).
- Script, veriyi `train/`, `val/` ve `test/` klasörlerine böler.

---

## Model Eğitimi

Ön-eğitimli (ImageNet) bir ResNet ile transfer öğrenme:

```bash
python scripts/train.py --pretrained --data-root data/split --epochs 20 --batch-size 32
```

Eğitim sonunda:

- En iyi model: `models/best_model.pt`  
  (Bu dosya repoya dahil değildir; kendi ortamınızda bu komutla üretilir.)
- Eğitim eğrileri: `results/loss_curve.png`, `results/accuracy_curve.png`
- Konsolda detaylı epoch log’ları görüntülenir.

Backend API ve Streamlit arayüzünü **kendi eğittiğiniz modelle** kullanmak için:

1. Yukarıdaki komut ile eğitimi tamamlayın ve `models/best_model.pt` dosyasının oluştuğunu doğrulayın.
2. Ardından:
   - API için: `uvicorn backend.api:app --reload`
   - UI için: `streamlit run frontend/streamlit_app.py`

Bu iki bileşen, varsayılan olarak `models/best_model.pt` yolundaki ağırlıkları kullanacaktır.

---

## Değerlendirme (Test Pipeline’ı)

Kaydedilmiş modelle test seti üzerinde değerlendirme:

```bash
python scripts/evaluate.py \
  --data-root data/split \
  --image-size 224 \
  --batch-size 64 \
  --checkpoint models/best_model.pt \
  --output-dir results
```

Çıktılar:

- `results/test_metrics.txt` – Accuracy, ROC AUC, classification report, confusion matrix
- `results/confusion_matrix.png` – görsel confusion matrix
- `results/test_predictions.csv` – her örnek için gerçek sınıf, tahmin ve olasılıklar

---

## REST API (Backend)

FastAPI tabanlı API’yi başlatmak için:

```bash
uvicorn backend.api:app --reload
```

Varsayılan adresler:

- API: http://127.0.0.1:8000
- Swagger dokümantasyonu: http://127.0.0.1:8000/docs

Kullanım örneği (Python, requests):

```python
import requests

files = {"file": open("ornek_goruntu.png", "rb")}
resp = requests.post("http://127.0.0.1:8000/predict", files=files)
print(resp.json())
```

---

## Streamlit UI (Frontend)

Streamlit arayüzünü çalıştırmak için:

```bash
streamlit run frontend/streamlit_app.py
```

Arayüz üzerinde:

- Soldan **Tahmin** ve **Proje Hakkında** sayfaları seçilebilir.
- Tahmin sayfasında:
  - Sol panelden görüntü yükleyin.
  - Sağ panelde önizleme ve **Tahmin Et** butonunu kullanın.
  - Tahmin sonrası:
    - “Tahmin başarılı, aşağıdaki grafik ve tabloya göz atabilirsiniz.”
      mesajı ile alt kısımdaki detaylara yönlendirilirsiniz.
    - Aşağıda, top sınıflara ait olasılık grafiği ve detaylı tablo yer alır.

---

## Katkı ve Geliştirme

Projeyi fork’layarak veya pull request açarak katkıda bulunabilirsiniz.  
Özellikle ilgi duyulan alanlar:

- Yeni veri setleriyle yeniden eğitim
- Farklı mimarilerin eklenmesi (EfficientNet, ViT vb.)
- UI tarafında ek analiz sayfaları (örneğin sınıf bazlı istatistikler)

---

## Lisans

Bu proje kişisel/akademik kullanım için tasarlanmıştır.  
Kurumsal veya ticari kullanım senaryoları için lütfen lisans koşullarını
ve veri seti lisanslarını ayrıca değerlendirin.
