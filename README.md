# Sınıf Dengesizliği Altında Nadir Ağ Saldırılarının ONNX Hattında İzlenmesi

**Focal-loss MLP · NSL-KDD · UNSW-NB15 · ONNX Runtime**

![CI](https://github.com/sametkapan/ids-focal-onnx/actions/workflows/ci.yml/badge.svg)

| Alan | Proje konusu | Model | Veri |
|---|---|---|---|
| Ağ saldırı tespiti (IDS/IPS) | Sınıf dengesizliği altında nadir saldırıların ONNX hattında izlenmesi | Focal-loss MLP | NSL-KDD, UNSW-NB15 |

Ağ trafiğinde saldırıların çoğu birkaç büyük sınıfta toplanır (DoS, Generic, Exploits).
Asıl tehlikeli olanlar ise az görülen sınıflardır: **U2R** (kök yetkisi ele geçirme),
**R2L** (uzaktan yerel erişim), **Shellcode** ve **Worms**. Bunların payı eğitim
verisinin %0,04'ü ile %2'si arasındadır. Bu proje üç soruya cevap arıyor:

1. **Focal Loss**, standart ve ağırlıklı Cross-Entropy'ye göre nadir saldırıları daha iyi yakalıyor mu?
2. Model, ön işlemesiyle birlikte **tek bir ONNX dosyası** olarak dağıtılabilir mi?
3. Bu ONNX modeli bir trafik akışında çalışırken nadir saldırı **kampanyaları**, alarm yorgunluğu yaratmadan izlenebilir mi?

> 📄 **Proje raporu:** [RAPOR.md](RAPOR.md) · [PDF](rapor/ids-focal-onnx-rapor.pdf) · [Word](rapor/ids-focal-onnx-rapor.docx)

---

## Öne çıkan bulgular

* **Focal Loss nadir sınıflara yardım ediyor, ama γ doğru seçilmeli.** UNSW-NB15'te
  doğrulama setiyle seçilen **γ=1** ile nadir sınıf recall'u **0,213 → 0,316**,
  macro-F1 **0,450 → 0,466** (CE'ye göre, 3 tohum). Worms recall'u 0,15 → 0,47.
  Varsayılan γ=2 ise UNSW'de CE'den iyi değil.
* **NSL-KDD'de en büyük kazanç U2R'de:** recall 0,20 (CE) → 0,39 (Focal, α=CB).
  R2L'de ise hiçbir kayıp fonksiyonu fark yaratmıyor (≈0,13). Bunun sebebi modelden
  çok veri: test setindeki R2L örneklerinin %24'ü eğitimde hiç görülmeyen saldırı
  türlerinden geliyor (`snmpguess`, `snmpgetattack`, …) ve bu örnekler normal trafiğe çok benziyor.
* **UNSW-NB15'te bazı nadir sınıflar öğrenilemez durumda.** Eğitim setinde
  *Analysis* örneklerinin %72'si, *Backdoor*'un %77'si ve *DoS*'un %80'i, **başka
  bir sınıfla etiketlenmiş bir kayıtla birebir aynı öznitelik vektörüne** sahip.
  Bu yüzden recall'ları ≈0. Etiket çakışması %0,6 olan *Shellcode* ise %75 recall ile yakalanıyor.
  Yine de bu saldırıların %99,5'i en azından "saldırı" olarak işaretleniyor; kaçan, alt tür bilgisi.
* **ONNX hattı birebir aynı sonucu veriyor:** PyTorch ile ONNX Runtime çıktıları arasındaki en büyük fark
  < 1e-6, sınıf eşleşmesi %100. Model ~220 KB, 1000 kayıtlık pencere p99 ≈ 3 ms
  (≈430 bin kayıt/sn, tek CPU iş parçacığı).
* **Sabit eşikli alarm UNSW'de işe yaramıyor:** saldırı olmayan pencerelerin %94-99'unda
  alarm çalıyor. **Etiketsiz uyarlamalı eşik** (ilk %10 pencereden ortalama + 3σ) bu oranı
  **%0-2'ye** indiriyor ve 3 kampanyanın tüm pencerelerini yine yakalıyor.

---

## Proje yapısı

```
ids-focal-onnx/
├── ids/
│   ├── data.py          # NSL-KDD / UNSW-NB15 yükleme, saldırı → kategori eşlemesi, Preprocessor
│   ├── losses.py        # FocalLoss, class-balanced ağırlıklar (Cui ve ark. 2019)
│   ├── model.py         # Ön işlemeyi grafiğe gömen MLP + ONNX sarmalayıcı
│   ├── metrics.py       # macro-F1, nadir sınıf recall/F1/PR-AUC, DR, FAR
│   ├── train.py         # Eğitim CLI (erken durdurma: doğrulama macro-F1)
│   ├── export_onnx.py   # ONNX dışa aktarım + PyTorch/ORT eşlik kontrolü
│   ├── infer.py         # OnnxIDS: ham DataFrame → olasılık/etiket
│   ├── monitor.py       # Akış simülasyonu, nadir saldırı alarmı, PSI kayması, gecikme
│   └── plots.py         # README grafikleri
├── scripts/
│   ├── download_data.py     # veri setlerini data/raw/ altına indirir
│   ├── run_experiments.py   # tüm hattı çalıştırır (eğitim → ONNX → izleme → grafik)
│   └── label_overlap.py     # etiket çakışması analizi
├── artifacts/           # Dağıtıma hazır ONNX modelleri (meta veri gömülü)
├── results/             # Tablolar, JSON özetleri, grafikler
├── runs/                # Her çalıştırmanın metrics.json / preprocess.json dosyaları
├── tests/               # pytest birim testleri (veri seti gerektirmez)
├── RAPOR.md             # Proje raporu (Markdown kaynağı)
├── rapor/               # Raporun PDF ve Word sürümleri + derleme betiği
└── .github/workflows/ci.yml
```

---

## Yöntem

### Veri

| | NSL-KDD | UNSW-NB15 (resmi bölümleme) |
|---|---|---|
| Eğitim / test | 125.973 / 22.544 | 175.341 / 82.332 |
| Öznitelik | 38 sayısal + 3 kategorik | 39 sayısal + 3 kategorik |
| Sınıflar | normal, DoS, Probe, **R2L**, **U2R** | Normal, Generic, Exploits, Fuzzers, DoS, Reconnaissance, **Analysis**, **Backdoor**, **Shellcode**, **Worms** |
| Nadir sınıfların eğitim payı | R2L %0,79 · U2R %0,04 | Analysis %1,1 · Backdoor %1,0 · Shellcode %0,65 · Worms %0,07 |

Nadir sınıf tanımı: eğitim setindeki payı **%2'nin altında** olan sınıflar (otomatik belirlenir).
NSL-KDD'deki 40 saldırı türü standart 4 kategoriye eşlenir. Test setinde eğitimde olmayan
17 tür vardır ve bunlar da eşlenir (`results/nslkdd_novel_types.json`). Eğitim setinin
%15'i, sınıflara göre katmanlı (stratified) biçimde doğrulama setine ayrılır. **Test seti
model seçiminde ve γ seçiminde hiç kullanılmaz.**

### Model: ön işlemesi içinde MLP

```
num (ham, float32) ─► sign(x)·log1p|x| ─► (x-μ)/σ ─┐
cat (indeks, int64) ─► Embedding (her sütun için) ──┴► concat ─► [Linear-BN-ReLU-Dropout]×2 (256,128) ─► logits
```

Sayısal dönüşümün parametreleri (μ, σ) modelin içine buffer olarak kaydedilir. Böylece ONNX
dosyası **ham değerleri** kabul eder ve dağıtımda ayrı bir scaler taşımaya gerek kalmaz.
Eğitim ile çıkarım arasında ön işleme farkı oluşma riski de ortadan kalkar. Çıkış katmanının
biası `log(sınıf payı)` ile başlatılır (Focal Loss makalesindeki prior başlatma).

### Kayıp fonksiyonları

| Kısaltma | Tanım |
|---|---|
| `ce` | Standart Cross-Entropy |
| `wce` | Class-balanced ağırlıklı CE: w_c ∝ (1-β)/(1-β^n_c), β=0,999 |
| `focal_noalpha` | Focal Loss, γ=2, sınıf ağırlığı yok |
| `focal` | Focal Loss, γ ∈ {0,5; 1; 2; 5}, α = class-balanced ağırlık |

Focal Loss: `FL(p_t) = -α_t (1 - p_t)^γ log(p_t)`. Model doğru ve emin olduğu (kolay)
örneklerde `(1-p_t)^γ` çarpanı sayesinde neredeyse sıfır kayıp üretir. Böylece gradyanın
büyük kısmı zor ve nadir örneklere gider. γ=0 ve α=1 alındığında kayıp, standart CE'ye
indirgenir (`tests/` bunu doğrular).

Eğitim: AdamW (lr 2e-3, wd 1e-4), cosine LR, batch 1024, en fazla 40 epoch, doğrulama
macro-F1'e göre erken durdurma (patience 8). Her yapılandırma **3 tohumla** (0, 1, 2) çalıştırıldı.

### ONNX hattı

```
ham akış kayıtları ─► OnnxIDS.transform (sadece kategorik → indeks)
                   ─► ONNX Runtime  [num, cat] → [probs, label]
                   ─► pencere monitörü: nadir alarm sayısı · uyarlamalı eşik · PSI · gecikme
```

* Sınıf listesi, kategorik sözlükler ve nadir sınıflar gibi meta veriler ONNX dosyasının
  `metadata_props` alanına gömülür. Dağıtım için **tek dosya yeterli**.
* `export_onnx.py`, dışa aktarımdan sonra 5000 test satırında PyTorch ile ORT çıktılarını karşılaştırır.
  Fark 1e-4'ü geçerse işlem hata verir.
* `monitor.py`, test setini 1000 kayıtlık pencerelerden oluşan bir akış olarak oynatır.
  **Burst senaryosunda** nadir saldırılar akışın %20, %50 ve %80'inde üç kampanya halinde
  yoğunlaşır; diğer pencerelerde nadir saldırı yoktur. Böylece hem kampanyanın yakalanması
  hem de sessiz pencerelerdeki yanlış alarm ölçülebilir.
* **Uyarlamalı eşik:** İlk %10 pencerede, etiket kullanmadan, pencere başına nadir sınıf alarmı
  sayısının ortalaması ve standart sapması öğrenilir. Alarm için `sayı > ortalama + 3σ` gerekir.

---

## Sonuçlar

Tüm sayılar **test seti** üzerindedir ve **3 tohumun ortalama ± standart sapmasıdır**.
Ham sonuçlar: `results/all_runs.csv`, `results/summary.md`.
DR = saldırının "saldırı" olarak işaretlenme oranı, FAR = normal trafikte yanlış alarm oranı.

### NSL-KDD

| Kayıp | Macro-F1 | Nadir Recall | Nadir F1 | Nadir PR-AUC | DR | FAR |
|---|---|---|---|---|---|---|
| Cross-Entropy | 0,570 ± 0,036 | 0,167 ± 0,074 | 0,269 ± 0,107 | 0,494 ± 0,022 | 0,679 | 0,071 |
| Ağırlıklı CE (CB) | 0,608 ± 0,008 | 0,245 ± 0,017 | 0,343 ± 0,021 | 0,475 ± 0,022 | 0,697 | 0,061 |
| Focal (γ=2) | 0,621 ± 0,007 | 0,231 ± 0,020 | 0,351 ± 0,017 | 0,534 ± 0,057 | 0,686 | 0,060 |
| **Focal (γ=2, α=CB)** ← doğrulama seçimi | **0,621 ± 0,012** | **0,258 ± 0,055** | **0,363 ± 0,049** | **0,540 ± 0,031** | 0,661 | 0,062 |

### UNSW-NB15

| Kayıp | Macro-F1 | Nadir Recall | Nadir F1 | Nadir PR-AUC | DR | FAR |
|---|---|---|---|---|---|---|
| Cross-Entropy | 0,450 ± 0,003 | 0,213 ± 0,002 | 0,174 ± 0,006 | 0,220 ± 0,009 | 0,976 | 0,242 |
| Ağırlıklı CE (CB) | 0,458 ± 0,005 | 0,292 ± 0,025 | 0,188 ± 0,010 | 0,227 ± 0,013 | 0,980 | 0,242 |
| Focal (γ=2) | 0,446 ± 0,010 | 0,207 ± 0,010 | 0,168 ± 0,014 | 0,221 ± 0,010 | 0,975 | 0,236 |
| Focal (γ=2, α=CB) | 0,444 ± 0,005 | 0,243 ± 0,023 | 0,165 ± 0,018 | 0,206 ± 0,037 | 0,981 | 0,260 |
| **Focal (γ=1, α=CB)** ← doğrulama seçimi | **0,466 ± 0,005** | **0,316 ± 0,006** | **0,212 ± 0,007** | **0,240 ± 0,004** | 0,977 | 0,229 |

![Sınıf bazında recall](results/figures/per_class_recall.png)

### γ duyarlılığı (Focal, α=CB)

γ, **doğrulama setindeki macro-F1 ortalamasına** göre seçildi (`results/gamma_selection.json`).

| Veri seti | γ | Macro-F1 | Nadir Recall | Nadir F1 | Doğrulama Macro-F1 |
|---|---|---|---|---|---|
| NSL-KDD | 0,5 | 0,654 ± 0,025 | 0,329 ± 0,025 | 0,410 ± 0,023 | 0,914 |
| NSL-KDD | 1 | 0,620 ± 0,018 | 0,250 ± 0,038 | 0,367 ± 0,043 | 0,924 |
| NSL-KDD | **2** ✓ | 0,621 ± 0,012 | 0,258 ± 0,055 | 0,363 ± 0,049 | **0,924** |
| NSL-KDD | 5 | 0,626 ± 0,028 | 0,279 ± 0,082 | 0,366 ± 0,073 | 0,923 |
| UNSW-NB15 | 0,5 | 0,454 ± 0,010 | 0,283 ± 0,045 | 0,182 ± 0,017 | 0,564 |
| UNSW-NB15 | **1** ✓ | **0,466 ± 0,005** | **0,316 ± 0,006** | **0,212 ± 0,007** | **0,565** |
| UNSW-NB15 | 2 | 0,444 ± 0,005 | 0,243 ± 0,023 | 0,165 ± 0,018 | 0,557 |
| UNSW-NB15 | 5 | 0,442 ± 0,009 | 0,262 ± 0,022 | 0,174 ± 0,010 | 0,552 |

UNSW-NB15'te doğrulama ve test aynı γ'yı gösteriyor. **NSL-KDD'de göstermiyor:** testte en iyi
γ=0,5, doğrulamada ise en kötüsü. Sebep, NSL-KDD test setinin eğitim dağılımından bilerek farklı
tutulmuş olması (yeni saldırı türleri). Eğitimden ayrılan bir doğrulama seti bu kaymayı göremez.
Burada testte en iyi görünen γ'yı seçmek, test setine göre ayar yapmak olurdu. Bunu yapmadık.

### Neden bazı nadir sınıflar yakalanamıyor? Etiket çakışması

`scripts/label_overlap.py`, her sınıfın eğitim örneklerinden kaçının **birebir aynı öznitelik
vektörüyle başka bir sınıfa da etiketlendiğini** hesaplar (`results/label_overlap.csv`):

| UNSW-NB15 sınıfı | Eğitimde çakışan pay | Test recall (Focal γ=1) |
|---|---|---|
| Analysis | %72,1 | 0,00 |
| Backdoor | %76,7 | 0,05 |
| DoS | %79,5 | 0,06 |
| Exploits | %39,8 | 0,93 |
| Worms | %10,0 | 0,47 |
| Shellcode | %0,6 | 0,75 |

NSL-KDD'de bu oran tüm sınıflar için %2'nin altında. Aynı girdiye birden fazla etiket verilmişse,
hangi kayıp fonksiyonu kullanılırsa kullanılsın model bu sınıfları ayıramaz. Karışıklık matrisinde
Analysis, Backdoor ve DoS'un neredeyse tamamı **Exploits** sütununa düşüyor:

![Karışıklık matrisi — Focal](results/figures/confusion_focal.png)

### NSL-KDD: bilinen ve yeni saldırı türleri

ONNX modelleri (tohum 0) ile, test setindeki nadir saldırılar eğitimde görülen ve görülmeyen alt türlere ayrıldı (`results/nslkdd_novel_attacks.csv`):

| Sınıf | Alt küme | n | CE recall | Focal recall |
|---|---|---|---|---|
| R2L | eğitimde görülen | 2199 | 0,178 | 0,162 |
| R2L | yeni | 688 | 0,000 | 0,001 |
| U2R | eğitimde görülen | 37 | 0,054 | **0,405** |
| U2R | yeni | 30 | 0,000 | **0,167** |

Focal Loss, U2R'de hem bilinen hem de yeni türlerde belirgin fark yaratıyor. R2L'de ise
eğitimde görülen türler bile (`guess_passwd`, `warezmaster`) testte eğitimdekinden çok farklı
göründüğü için düşük kalıyor. NSL-KDD literatüründe bu bilinen bir durum.

### ONNX hattında izleme (burst senaryosu)

| Veri seti | Model | Akışta nadir recall | Kampanya pencerelerinde alarm | Sessiz pencerede yanlış alarm (sabit eşik) | Sessiz pencerede yanlış alarm (uyarlamalı) | p99 gecikme / 1000 kayıt |
|---|---|---|---|---|---|---|
| NSL-KDD | CE | 0,133 | %100 | %0 | %0 | 3,1 ms |
| NSL-KDD | Focal γ=2 | 0,128 | %100 | %0 | %0 | 3,0 ms |
| UNSW-NB15 | CE | 0,166 | %100 | **%94** | **%0** (eşik 13,6) | 3,0 ms |
| UNSW-NB15 | Focal γ=1 | 0,196 | %100 | **%99** | **%1,6** (eşik 14,7) | 3,1 ms |

![İzleme zaman çizelgesi](results/figures/monitor_timeline.png)

Gri çubuklar penceredeki gerçek nadir saldırı sayısını, çizgiler ise monitörün **etiket
görmeden** ürettiği nadir sınıf alarm sayısını gösteriyor. UNSW'de model, saldırı olmayan her
pencerede de 5-15 civarında "nadir" tahmin üretiyor (etiket çakışmasının yan etkisi). Sabit
eşik (≥3) bu yüzden sürekli çalıyor. Uyarlamalı eşik, bu taban gürültüsünü öğrenip yalnızca
kampanyalarda alarm veriyor. Tahmin dağılımı kayması (PSI > 0,25) UNSW'de 81 pencerenin
21-26'sında görülüyor. Bunun nedeni, test setindeki sınıf oranlarının eğitimden farklı
olması (test %45 Normal, eğitim %32).

> Not: Akış simülasyonunda dışa aktarılan **tek bir modelin** (tohum 0) sonucu raporlanır.
> NSL-KDD'de focal modelin tohum-0 sonucu, 3 tohum ortalamasının altında kalıyor
> (bkz. yukarıdaki std değerleri). NSL-KDD'deki varyans yüksek, çünkü doğrulama setinde
> yalnızca 8 U2R örneği var.

---

## Kurulum ve çalıştırma

Python 3.10+ önerilir.

**Windows (PowerShell):**

```powershell
git clone https://github.com/sametkapan/ids-focal-onnx.git
cd ids-focal-onnx
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python scripts/download_data.py
```

**Linux / macOS:**

```bash
git clone https://github.com/sametkapan/ids-focal-onnx.git && cd ids-focal-onnx
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python scripts/download_data.py
```

### Hazır ONNX modelini kullanmak (eğitim gerekmez)

```bash
python -m ids.infer   --onnx artifacts/unsw_focal.onnx --n 10
python -m ids.monitor --onnx artifacts/unsw_focal.onnx --scenario burst
```

Kendi kodunuzda:

```python
from ids.infer import OnnxIDS
ids = OnnxIDS("artifacts/unsw_focal.onnx")
probs, label = ids.predict(df)          # df: ham UNSW-NB15 sütunları
print([ids.classes[i] for i in label])
```

### Tek bir model eğitmek

```bash
python -m ids.train --dataset unsw --loss focal --gamma 1 --seed 0
python -m ids.export_onnx --run runs/unsw/focal_seed0 --out artifacts/my_model.onnx
```

### Tüm deneyleri yeniden üretmek

```bash
python scripts/run_experiments.py          # 42 eğitim + ONNX + izleme + grafikler (CPU'da ~25 dk)
python scripts/label_overlap.py
pytest -q tests
```

Aşamalar ayrı ayrı da çalıştırılabilir: `--stage train | ablation | aggregate | export | monitor | novel | figures`.

Raporun Word ve PDF sürümleri `RAPOR.md` dosyasından üretilir (pandoc ve LibreOffice gerekir):

```bash
python rapor/build_report.py
```

---

## Sınırlılıklar ve sonraki adımlar

* NSL-KDD'de doğrulama seti test dağılımını temsil etmiyor. Saldırı türüne göre
  ayrılmış bir doğrulama seti (leave-attack-type-out) γ ve model seçimini iyileştirebilir.
* UNSW-NB15'teki etiket çakışması bir veri sorunu. Çakışan kayıtları temizlemek ya da
  hiyerarşik sınıflandırma kullanmak (önce saldırı/normal, sonra alt tür) denenebilir.
* Sınıf başına olasılık eşiği kalibrasyonu (ör. nadir sınıflar için ayrı τ) ve
  temperature scaling eklenebilir.
* ONNX tarafında `onnxruntime.quantization` ile INT8 dinamik nicemleme yapılıp
  doğruluk/gecikme karşılaştırması eklenebilir.
* Monitör şu an kayıtlı veri setini oynatıyor. Canlı trafik için akış öznitelikleri
  CICFlowMeter veya Zeek ile çıkarılıp aynı `OnnxIDS` arayüzüne verilebilir.

## Kaynaklar

* T.-Y. Lin, P. Goyal, R. Girshick, K. He, P. Dollár. *Focal Loss for Dense Object Detection.* ICCV 2017.
* Y. Cui, M. Jia, T.-Y. Lin, Y. Song, S. Belongie. *Class-Balanced Loss Based on Effective Number of Samples.* CVPR 2019.
* M. Tavallaee, E. Bagheri, W. Lu, A. Ghorbani. *A Detailed Analysis of the KDD CUP 99 Data Set.* IEEE CISDA 2009.
* N. Moustafa, J. Slay. *UNSW-NB15: A Comprehensive Data Set for Network Intrusion Detection Systems.* MilCIS 2015.

## Lisans

MIT. Veri setleri kendi lisanslarına tabidir ve bu depoda yer almaz.
