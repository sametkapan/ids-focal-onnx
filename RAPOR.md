<!-- cover-start -->
# Sınıf Dengesizliği Altında Nadir Ağ Saldırılarının ONNX Hattında İzlenmesi

**Focal Loss ile Eğitilmiş MLP Tabanlı Saldırı Tespit Sistemi — Proje Raporu**

| | |
|---|---|
| **Hazırlayan** | Samet Kapan |
| **Bölüm** | Bilgisayar Mühendisliği, Kastamonu Üniversitesi |
| **Ders** | Ağ ve Bilgi Güvenliği |
| **Öğretim Üyesi** | Dr. Öğr. Üyesi Ahmet Nusret Özalp |
| **Tarih** | Aralık 2026 |
| **Kaynak kod** | https://github.com/sametkapan/ids-focal-onnx |
<!-- cover-end -->

## Özet

Ağ tabanlı saldırı tespit sistemlerinde (IDS) en tehlikeli saldırı türleri çoğu zaman en az
görülenlerdir. NSL-KDD veri setinde U2R (yetki yükseltme) saldırıları eğitim verisinin
%0,04'ünü, UNSW-NB15'te Worms saldırıları %0,07'sini oluşturur. Standart çapraz entropi
(Cross-Entropy, CE) ile eğitilen sınıflandırıcılar bu dengesizlikte çoğunluk sınıflarına kayar
ve nadir saldırıları kaçırır. Bu çalışmada, nadir saldırıların tespitini iyileştirmek için
**Focal Loss** ile eğitilen çok katmanlı bir algılayıcı (MLP) geliştirilmiş ve model,
ön işleme adımlarıyla birlikte tek bir **ONNX** dosyası olarak dışa aktarılmıştır. ONNX
Runtime üzerinde çalışan bir akış simülasyonu ile nadir saldırı kampanyalarının izlenmesi
değerlendirilmiştir. Standart CE, sınıf dengeli ağırlıklı CE ve dört farklı odaklama
parametresi (γ ∈ {0,5; 1; 2; 5}) ile Focal Loss, iki veri setinde üçer rastgele tohumla
(toplam 42 eğitim) karşılaştırılmıştır. UNSW-NB15'te doğrulama setiyle seçilen γ=1, nadir
sınıf recall değerini 0,213'ten 0,316'ya, macro-F1'i 0,450'den 0,466'ya yükseltmiştir.
NSL-KDD'de U2R recall değeri 0,204'ten 0,388'e çıkmıştır. Etiket çakışması analizi,
UNSW-NB15'te Analysis ve Backdoor örneklerinin %72–77'sinin başka sınıflarla birebir aynı
öznitelik vektörüne sahip olduğunu, dolayısıyla bu sınıfların kayıp fonksiyonundan bağımsız
olarak ayırt edilemediğini göstermiştir. ONNX modeli PyTorch ile 10⁻⁶ hassasiyetinde aynı
çıktıyı vermiş, 1000 kayıtlık pencereyi 3 ms'nin altında işlemiştir. Etiket kullanmayan
uyarlamalı alarm eşiği, sessiz pencerelerdeki yanlış alarm oranını %94–99'dan %0–2'ye
düşürmüştür.

**Anahtar kelimeler:** saldırı tespit sistemi, sınıf dengesizliği, focal loss, ONNX, NSL-KDD, UNSW-NB15

## Abstract

The most dangerous attack types in network intrusion detection are often the rarest. We train
a multilayer perceptron with **Focal Loss** to improve the detection of rare attacks on
NSL-KDD and UNSW-NB15, and export it, with its preprocessing embedded, as a single **ONNX**
model monitored in an ONNX Runtime streaming simulation. Across 42 training runs (three seeds
per configuration), Focal Loss with a validation-selected focusing parameter (γ=1) raised the
rare-class recall on UNSW-NB15 from 0.213 to 0.316 and the U2R recall on NSL-KDD from 0.204
to 0.388, compared with plain cross-entropy. A label-overlap analysis shows that 72–77% of
the Analysis and Backdoor training records in UNSW-NB15 share identical feature vectors with
other classes, which bounds what any loss function can achieve. The ONNX model matches
PyTorch to within 10⁻⁶ and scores a 1000-record window in under 3 ms; an unsupervised
adaptive alarm threshold cuts false alarms in attack-free windows from 94–99% to 0–2%.

<!-- pagebreak -->

## 1. Giriş

### 1.1 Problem tanımı

Saldırı tespit sistemleri, ağ trafiğini izleyerek kötü niyetli etkinlikleri belirlemeyi
amaçlar. İmza tabanlı sistemler bilinen saldırıları güvenilir biçimde yakalar, ancak yeni ya
da değişmiş saldırılara karşı zayıftır. Bu nedenle makine öğrenmesi tabanlı, anomali ve
davranış odaklı yaklaşımlar yaygın olarak araştırılmaktadır [5].

Gerçek ağ trafiğinde ve onu temsil eden veri setlerinde sınıf dağılımı son derece
dengesizdir. Normal trafik ve hizmet engelleme (DoS) gibi hacimli saldırılar verinin büyük
kısmını oluştururken, sisteme sızma ve yetki yükseltme gibi daha tehlikeli saldırılar çok az
örnekle temsil edilir. NSL-KDD eğitim setinde en büyük sınıf (normal) ile en küçük sınıf
(U2R) arasındaki oran yaklaşık **1295:1**, UNSW-NB15'te (Normal ile Worms arasında)
yaklaşık **431:1**'dir. Ortalama kaybı en aza indiren bir sınıflandırıcı için nadir
sınıfları tamamen görmezden gelmek bile düşük bir hata oranı demektir. Yüksek doğruluk
değeri bu yüzden yanıltıcıdır.

İkinci bir sorun dağıtımdır. Araştırma ortamında eğitilen bir model; ölçekleyici, kategorik
kodlayıcı ve sınıf listesi gibi yardımcı bileşenlerle birlikte üretim ortamına taşınmalıdır.
Bu bileşenlerin eğitim ve çıkarım tarafında farklı uygulanması (training–serving skew),
sessizce hatalı tahminlere yol açabilir.

### 1.2 Amaç ve araştırma soruları

Bu projenin amacı, sınıf dengesizliği altında nadir saldırıları daha iyi tespit eden,
taşınabilir ve izlenebilir bir saldırı tespit hattı geliştirmektir. Çalışma üç araştırma
sorusu etrafında kurgulanmıştır:

- **AS1:** Focal Loss, standart ve ağırlıklı çapraz entropiye kıyasla nadir saldırı sınıflarının tespitini iyileştirir mi? Odaklama parametresi γ sonucu nasıl etkiler?
- **AS2:** Model, ön işleme adımlarıyla birlikte tek bir ONNX dosyası olarak, sayısal doğruluk kaybı olmadan dağıtılabilir mi?
- **AS3:** ONNX Runtime üzerinde çalışan model, bir trafik akışında nadir saldırı kampanyalarını alarm yorgunluğu yaratmadan izleyebilir mi?

### 1.3 Katkılar

- Ön işlemeyi (signed log1p dönüşümü ve standardizasyon) hesaplama grafiğinin içine gömen, ham öznitelikleri doğrudan kabul eden bir MLP mimarisi.
- İki veri setinde, dört kayıp yapılandırması ve dört γ değeri için üçer tohumlu, test setinin model seçiminde kullanılmadığı sistematik bir karşılaştırma.
- Nadir sınıf başarısının veri kaynaklı üst sınırını ortaya koyan bir **etiket çakışması** analizi ve NSL-KDD'de eğitimde görülmeyen saldırı türlerine ayrıştırılmış değerlendirme.
- Meta verisi gömülü ONNX modelleri, PyTorch–ONNX eşlik doğrulaması ve etiket gerektirmeyen **uyarlamalı alarm eşiği** içeren bir izleme modülü.
- Tüm deneyleri tek komutla yeniden üreten, birim testleri ve sürekli entegrasyonu (CI) bulunan açık kaynak bir depo.

## 2. Kuramsal Arka Plan ve İlgili Çalışmalar

### 2.1 Makine öğrenmesi tabanlı saldırı tespiti

Buczak ve Güven [5], siber güvenlikte saldırı tespiti için kullanılan veri madenciliği ve
makine öğrenmesi yöntemlerini kapsamlı biçimde incelemiş; karar ağaçları, destek vektör
makineleri, yapay sinir ağları ve topluluk yöntemlerinin yaygın olduğunu, ancak
değerlendirmelerin büyük ölçüde eski ve dengesiz veri setlerine dayandığını vurgulamıştır.
Sommer ve Paxson [6], makine öğrenmesinin saldırı tespitinde neden diğer alanlardaki kadar
başarılı olamadığını tartışmış; yüksek yanlış alarm maliyetini, eğitim ve gerçek trafik
arasındaki dağılım farkını ve değerlendirme zorluklarını temel engeller olarak belirtmiştir.
Bu çalışmadaki yanlış alarm oranı ölçümü, uyarlamalı eşik ve dağılım kayması (PSI) takibi
doğrudan bu eleştirilerden hareketle tasarlanmıştır.

### 2.2 Sınıf dengesizliğiyle başa çıkma

Dengesizlik problemine yönelik yaklaşımlar iki grupta toplanabilir:

- **Veri düzeyi yöntemler:** Azınlık sınıfını çoğaltma veya çoğunluk sınıfını seyreltme. SMOTE [7], azınlık örnekleri arasında sentetik örnekler üretir. Bu yöntemler eğitim verisinin dağılımını değiştirir ve nadir sınıfta yalnızca birkaç düzine örnek varken aşırı öğrenmeye yol açabilir.
- **Algoritma düzeyi yöntemler:** Kayıp fonksiyonunu sınıf ağırlıkları veya örnek zorluğuna göre değiştirme. Ters frekans ağırlıklandırma basit bir maliyet duyarlı öğrenme biçimidir, ancak çok küçük sınıflara aşırı büyük ağırlık verir. Cui ve arkadaşları [2], bir sınıfın *etkin örnek sayısını* kullanan sınıf dengeli (class-balanced, CB) ağırlıklar önermiştir. Lin ve arkadaşları [1] ise yoğun nesne tespitindeki aşırı ön plan–arka plan dengesizliği için **Focal Loss**'u geliştirmiştir. Focal Loss, modelin zaten doğru sınıflandırdığı kolay örneklerin katkısını azaltır.

Bu çalışma algoritma düzeyi yaklaşımlara odaklanır. Veri dağılımı değiştirilmez, böylece
izleme aşamasındaki tahmin dağılımı eğitim dağılımıyla doğrudan karşılaştırılabilir.

### 2.3 Model dağıtımı ve ONNX

ONNX (Open Neural Network Exchange), farklı derin öğrenme çerçevelerinde eğitilen modellerin
ortak bir hesaplama grafiği biçiminde saklanmasını sağlayan açık bir standarttır [8]. ONNX
Runtime, bu grafikleri CPU, GPU ve gömülü donanımlarda çalıştırabilir. Bir IDS için bu, aynı
modelin Python dışındaki ortamlarda (ör. C++ veya C# ile yazılmış bir ağ sensöründe)
çalıştırılabilmesi anlamına gelir.

## 3. Veri Setleri

### 3.1 NSL-KDD

NSL-KDD [3], KDD Cup 99 veri setindeki tekrarlanan kayıtların temizlenmesiyle oluşturulmuştur.
Her kayıt bir ağ bağlantısını temsil eder ve 41 öznitelikten oluşur: 38 sayısal ve 3 kategorik
(protocol_type, service, flag). Eğitim setindeki 22 ve test setindeki 37 saldırı türü
standart dört kategoriye eşlenmiştir: DoS, Probe, R2L (uzaktan yerel erişim) ve U2R
(kullanıcıdan köke yetki yükseltme). Test setinde, eğitimde hiç bulunmayan **17 saldırı
türü** vardır (ör. snmpguess, snmpgetattack, mscan, apache2). Bu, test setinin bilerek eğitim
dağılımından farklı tutulduğunu gösterir.

**Tablo 1.** NSL-KDD sınıf dağılımı

| Sınıf | Eğitim | Eğitim payı | Test | Test payı |
|---|---:|---:|---:|---:|
| normal | 67.343 | %53,46 | 9.711 | %43,08 |
| DoS | 45.927 | %36,46 | 7.458 | %33,08 |
| Probe | 11.656 | %9,25 | 2.421 | %10,74 |
| **R2L** (nadir) | 995 | %0,79 | 2.887 | %12,81 |
| **U2R** (nadir) | 52 | %0,04 | 67 | %0,30 |
| **Toplam** | 125.973 | | 22.544 | |

R2L sınıfının eğitimde %0,79 iken testte %12,81 olması dikkat çekicidir. Eğitim setindeki
R2L örneklerinin 890'ı (%89) *warezclient* türündedir ve bu tür testte hiç yoktur. Testteki
R2L örneklerinin çoğu ise eğitimde çok az görülen *guess_passwd* (eğitimde 53, testte 1.231)
ve *warezmaster* (eğitimde 20, testte 944) türlerinden gelir.

### 3.2 UNSW-NB15

UNSW-NB15 [4], gerçek normal trafik ile sentetik saldırı trafiğinin karıştırılmasıyla
oluşturulmuştur. Bu çalışmada veri setinin yazarlarınca sağlanan resmi eğitim/test bölümlemesi
kullanılmıştır. Kimlik (id) ve ikili etiket (label) sütunları çıkarıldıktan sonra 39 sayısal
ve 3 kategorik (proto, service, state) öznitelik kalır. Hedef değişken, 10 sınıflı
`attack_cat` sütunudur.

**Tablo 2.** UNSW-NB15 sınıf dağılımı

| Sınıf | Eğitim | Eğitim payı | Test | Test payı |
|---|---:|---:|---:|---:|
| Normal | 56.000 | %31,94 | 37.000 | %44,94 |
| Generic | 40.000 | %22,81 | 18.871 | %22,92 |
| Exploits | 33.393 | %19,04 | 11.132 | %13,52 |
| Fuzzers | 18.184 | %10,37 | 6.062 | %7,36 |
| DoS | 12.264 | %6,99 | 4.089 | %4,97 |
| Reconnaissance | 10.491 | %5,98 | 3.496 | %4,25 |
| **Analysis** (nadir) | 2.000 | %1,14 | 677 | %0,82 |
| **Backdoor** (nadir) | 1.746 | %1,00 | 583 | %0,71 |
| **Shellcode** (nadir) | 1.133 | %0,65 | 378 | %0,46 |
| **Worms** (nadir) | 130 | %0,07 | 44 | %0,05 |
| **Toplam** | 175.341 | | 82.332 | |

### 3.3 Nadir sınıf tanımı ve veri bölümlemesi

Eğitim setindeki payı **%2'nin altında** olan sınıflar nadir sınıf olarak tanımlanmıştır. Bu
tanım otomatik uygulanır ve NSL-KDD'de R2L ile U2R'yi, UNSW-NB15'te Analysis, Backdoor,
Shellcode ve Worms'u seçer. Her deneyde eğitim setinin %15'i, sınıf oranları korunarak
(stratified) doğrulama setine ayrılmıştır. Ön işleme parametreleri yalnızca kalan %85'lik
eğitim kısmından öğrenilir. **Test seti; erken durdurma, γ seçimi ve eşik ayarı dahil hiçbir
model seçimi kararında kullanılmamıştır.**

## 4. Yöntem

### 4.1 Hesaplama grafiğine gömülü ön işleme

Ağ trafiği öznitelikleri (bayt sayıları, süreler, paket oranları) birkaç büyüklük mertebesine
yayılan, ağır kuyruklu dağılımlara sahiptir. Her sayısal öznitelik $x$ için önce işaret
korunarak logaritmik sıkıştırma, ardından standardizasyon uygulanır:

$$\tilde{x} = \frac{\operatorname{sign}(x)\,\log(1+|x|) - \mu}{\sigma}$$

Burada $\mu$ ve $\sigma$, dönüştürülmüş değerlerin eğitim setindeki ortalaması ve standart
sapmasıdır. Sabit sütunlarda (ör. NSL-KDD'deki num_outbound_cmds) $\sigma$ 1'e eşitlenir.
Bu parametreler modelin içinde sabit tensör (buffer) olarak saklanır ve dönüşüm, ileri
yayılımın ilk adımı olarak çalışır. Böylece eğitimde ve ONNX ile çıkarımda **birebir aynı**
dönüşüm uygulanır. Modelin dışında kalan tek işlem, kategorik metinlerin tamsayı indekslere
çevrilmesidir. Eğitimde görülmeyen kategoriler 0 indeksine (`<UNK>`) eşlenir.

### 4.2 Model mimarisi

Kategorik öznitelikler, her biri için ayrı bir gömme (embedding) katmanıyla yoğun vektörlere
dönüştürülür. Gömme boyutu $\min(16, \lceil k/2 \rceil)$ olarak seçilmiştir; burada $k$
kategori sayısıdır. Sayısal ve gömülü öznitelikler birleştirilerek iki gizli katmanlı bir
MLP'ye verilir.

**Tablo 3.** Model mimarisi

| Katman | NSL-KDD | UNSW-NB15 |
|---|---|---|
| Sayısal girdi (ön işleme grafikte) | 38 | 39 |
| Kategorik gömmeler (kategori → boyut) | 4→2, 70→16, 12→6 | 133→16, 14→7, 8→4 |
| Gizli katman 1 | Linear(62→256) + BatchNorm + ReLU + Dropout(0,2) | Linear(66→256) + BatchNorm + ReLU + Dropout(0,2) |
| Gizli katman 2 | Linear(256→128) + BatchNorm + ReLU + Dropout(0,2) | Linear(256→128) + BatchNorm + ReLU + Dropout(0,2) |
| Çıkış | Linear(128→5) | Linear(128→10) |
| Eğitilebilir parametre | 51.637 | 54.364 |

Çıkış katmanının yanlılık (bias) değerleri, Focal Loss makalesindeki öneriye [1] benzer
şekilde, sınıfların eğitimdeki önsel olasılıklarının logaritmasıyla başlatılmıştır:
$b_c = \log \pi_c$. Böylece model eğitime gerçekçi bir sınıf dağılımıyla başlar ve ilk
adımlarda kayıp değerinde ani sıçramalar oluşmaz.

### 4.3 Kayıp fonksiyonları

$C$ sınıflı bir problemde $p_t$, modelin doğru sınıfa verdiği softmax olasılığını göstersin.

**Çapraz entropi (CE):**

$$\mathcal{L}_{CE} = -\log p_t$$

**Sınıf dengeli ağırlıklı çapraz entropi (WCE):** Cui ve arkadaşlarının [2] etkin örnek sayısı
kavramına göre, $n_c$ örneği olan bir sınıfın ağırlığı

$$w_c \propto \frac{1-\beta}{1-\beta^{\,n_c}}, \qquad \beta = 0{,}999$$

olarak hesaplanır ve ağırlıkların ortalaması 1 olacak şekilde normalize edilir. Ters frekans
ağırlıklandırmadan farklı olarak bu yöntem, çok büyük sınıflarda doyuma ulaşır ve 52 örnekli
bir sınıfa binlerce kat ağırlık vermez. Kayıp $\mathcal{L}_{WCE} = -w_t \log p_t$ olur.

**Focal Loss (FL):** Lin ve arkadaşlarının [1] tanımıyla

$$\mathcal{L}_{FL} = -\alpha_t\,(1-p_t)^{\gamma}\,\log p_t$$

$(1-p_t)^{\gamma}$ çarpanı, model bir örnekte doğru ve emin olduğunda ($p_t \to 1$) sıfıra
yaklaşır. Böylece eğitimin büyük kısmını oluşturan kolay çoğunluk örneklerinin kayba katkısı
bastırılır, gradyanlar zor ve nadir örneklere yönelir. $\alpha_t$ sınıf ağırlığıdır; bu
çalışmada $\alpha_t = w_t$ (sınıf dengeli ağırlık) alınmıştır. $\gamma = 0$ ve
$\alpha_t = 1$ için Focal Loss, standart çapraz entropiye indirgenir; bu özellik birim
testleriyle doğrulanmıştır.

Karşılaştırılan yapılandırmalar şunlardır: **CE**, **WCE (CB)**, **Focal (γ=2, α yok)** ve
**Focal (α=CB)**. Son yapılandırma için γ ∈ {0,5; 1; 2; 5} değerleri denenmiştir.

### 4.4 Eğitim ve model seçimi

**Tablo 4.** Eğitim hiperparametreleri

| Parametre | Değer |
|---|---|
| Optimizasyon | AdamW, öğrenme oranı 2×10⁻³, ağırlık azaltma 10⁻⁴ |
| Öğrenme oranı planı | Kosinüs azalma (40 epoch) |
| Grup (batch) boyutu | 1024 |
| En fazla epoch | 40 |
| Erken durdurma | Doğrulama macro-F1, sabır 8 epoch |
| Seçilen ağırlıklar | En yüksek doğrulama macro-F1 değerine ulaşılan epoch |
| Rastgele tohumlar | 0, 1, 2 |
| γ seçimi | Doğrulama macro-F1'in 3 tohum ortalaması |

Her yapılandırma üç farklı tohumla eğitilmiş ve sonuçlar ortalama ± standart sapma olarak
raporlanmıştır. Tohum, hem ağırlık başlatmayı hem de eğitim/doğrulama bölümlemesini etkiler.

### 4.5 Değerlendirme metrikleri

Dengesiz veride doğruluk (accuracy) yanıltıcı olduğundan şu metrikler kullanılmıştır:

- **Macro-F1:** Tüm sınıfların F1 skorlarının ağırlıksız ortalaması. Her sınıf eşit önemdedir.
- **Nadir recall / nadir F1:** Yalnızca nadir sınıfların recall ve F1 değerlerinin ortalaması. Bu çalışmanın birincil hedef metriğidir.
- **Nadir PR-AUC:** Her nadir sınıf için bire-karşı-hepsi (one-vs-rest) kesinlik–duyarlılık eğrisi altındaki alanın (average precision) ortalaması. Eşikten bağımsızdır.
- **Tespit oranı (DR):** Gerçek saldırıların, sınıfı fark etmeksizin "saldırı" olarak işaretlenme oranı.
- **Yanlış alarm oranı (FAR):** Normal trafiğin saldırı olarak işaretlenme oranı.

## 5. ONNX Hattı ve Nadir Saldırı İzleme

### 5.1 Dışa aktarım ve gömülü meta veri

Eğitilen model, softmax olasılıklarını ve en olası sınıf indeksini döndüren bir sarmalayıcıyla
ONNX biçimine (opset 17) aktarılmıştır. Grafik iki girdi alır: `num` (float32, ham sayısal
öznitelikler) ve `cat` (int64, kategorik indeksler). Çıktıları `probs` ve `label`dır. Grup
boyutu dinamiktir. Sınıf listesi, kategorik sözlükler, nadir sınıf listesi ve eğitimdeki sınıf
sayıları JSON olarak ONNX dosyasının `metadata_props` alanına gömülür. Böylece dağıtım için
**tek bir dosya** yeterlidir. Çıkarım sınıfı (`OnnxIDS`), bu meta veriyi dosyadan okuyarak ham
bir tablodan doğrudan tahmin üretir.

### 5.2 Eşlik doğrulaması

Dışa aktarma betiği, her model için 5000 test satırında PyTorch ve ONNX Runtime çıktılarını
karşılaştırır. Mutlak fark 10⁻⁴'ü aşarsa işlem hata verir.

**Tablo 5.** ONNX dışa aktarım sonuçları

| Model | Kaynak çalıştırma | Boyut | En büyük mutlak fark | Sınıf eşleşmesi |
|---|---|---:|---:|---:|
| nslkdd_ce.onnx | CE, tohum 0 | 212 KB | 6,3×10⁻⁷ | %100 |
| nslkdd_focal.onnx | Focal γ=2, α=CB, tohum 0 | 212 KB | 4,8×10⁻⁷ | %100 |
| unsw_ce.onnx | CE, tohum 0 | 223 KB | 8,3×10⁻⁷ | %100 |
| unsw_focal.onnx | Focal γ=1, α=CB, tohum 0 | 223 KB | 8,3×10⁻⁷ | %100 |

### 5.3 Akış simülasyonu

İzleme modülü, test setini 1000 kayıtlık pencerelerden oluşan bir trafik akışı olarak oynatır.
**Burst senaryosunda** nadir saldırı kayıtları akışın %20, %50 ve %80'indeki noktalarda,
her biri üç ardışık pencereye yayılan üç "kampanya" halinde yoğunlaştırılır. Diğer
pencerelerde hiç nadir saldırı bulunmaz. Bu düzen, gerçek bir saldırganın kısa süreli ve
yoğun girişimlerini taklit eder. Böylece hem kampanyanın yakalanması hem de sessiz
pencerelerdeki yanlış alarm ölçülebilir. Her pencere için ONNX Runtime çıkarım süresi, nadir
sınıf alarm sayısı, (etiket mevcutsa) doğru yakalanan nadir saldırı sayısı ve tahmin dağılımı
kaydedilir.

### 5.4 Alarm kuralları ve dağılım kayması

Bir kayıt, en olası sınıfı nadir bir sınıfsa ve bu sınıfa verilen olasılık $\tau = 0{,}5$ ya
da daha büyükse **nadir sınıf alarmı** sayılır. Pencere düzeyinde iki alarm kuralı
karşılaştırılmıştır:

- **Sabit eşik:** Pencerede en az 3 nadir sınıf alarmı varsa alarm verilir.
- **Uyarlamalı eşik:** Akışın ilk %10'luk kısmındaki pencerelerden, **etiket kullanmadan**, pencere başına nadir sınıf alarmı sayısının ortalaması $m$ ve standart sapması $s$ öğrenilir. Sonraki pencerelerde alarm için şu koşul aranır:

$$a_w > \max\left(3,\; m + 3s\right)$$

Burada $a_w$, $w$ penceresindeki nadir sınıf alarmı sayısıdır. Bu kural, modelin normal
trafikte ürettiği taban gürültüsünü öğrenir ve yalnızca bu tabanın belirgin biçimde üstüne
çıkıldığında alarm verir.

Tahmin dağılımındaki kayma, pencerenin tahmin edilen sınıf dağılımı $p$ ile eğitimdeki sınıf
dağılımı $q$ arasındaki **Popülasyon Kararlılık İndeksi (PSI)** ile izlenir:

$$\mathrm{PSI}(p, q) = \sum_{c=1}^{C} (p_c - q_c)\,\ln\frac{p_c}{q_c}$$

PSI > 0,25 değeri belirgin kayma olarak işaretlenir.

## 6. Deneysel Kurulum

Deneyler GPU bulunmayan, 2 çekirdekli bir Linux sunucuda yürütülmüştür. Kullanılan yazılım
sürümleri: Python 3.13, PyTorch 2.15, ONNX 1.23, ONNX Runtime 1.29, scikit-learn 1.9,
NumPy 2.5, pandas 3.0. Toplam 42 eğitim yapılmıştır: 2 veri seti × 4 kayıp yapılandırması × 3
tohum = 24 ana deney ve 2 veri seti × 3 ek γ değeri × 3 tohum = 18 γ duyarlılık deneyi. Bir
eğitim, erken durdurma sayesinde NSL-KDD'de ortalama 15–22 saniye, UNSW-NB15'te 28–44 saniye
sürmüştür. Tüm hat `python scripts/run_experiments.py` komutuyla yaklaşık 25 dakikada yeniden
üretilebilir.

## 7. Bulgular

Bu bölümdeki tüm değerler **test seti** üzerindedir ve aksi belirtilmedikçe **üç tohumun
ortalama ± standart sapmasıdır**.

### 7.1 Kayıp fonksiyonlarının karşılaştırılması

**Tablo 6.** NSL-KDD test sonuçları

| Kayıp | Macro-F1 | Nadir Recall | Nadir F1 | Nadir PR-AUC | DR | FAR |
|---|---|---|---|---|---:|---:|
| CE | 0,570 ± 0,036 | 0,167 ± 0,074 | 0,269 ± 0,107 | 0,494 ± 0,022 | 0,679 | 0,071 |
| WCE (CB) | 0,608 ± 0,008 | 0,245 ± 0,017 | 0,343 ± 0,021 | 0,475 ± 0,022 | 0,697 | 0,061 |
| Focal (γ=2) | 0,621 ± 0,007 | 0,231 ± 0,020 | 0,351 ± 0,017 | 0,534 ± 0,057 | 0,686 | 0,060 |
| **Focal (γ=2, α=CB)** ✓ | **0,621 ± 0,012** | **0,258 ± 0,055** | **0,363 ± 0,049** | **0,540 ± 0,031** | 0,661 | 0,062 |

**Tablo 7.** UNSW-NB15 test sonuçları

| Kayıp | Macro-F1 | Nadir Recall | Nadir F1 | Nadir PR-AUC | DR | FAR |
|---|---|---|---|---|---:|---:|
| CE | 0,450 ± 0,003 | 0,213 ± 0,002 | 0,174 ± 0,006 | 0,220 ± 0,009 | 0,976 | 0,242 |
| WCE (CB) | 0,458 ± 0,005 | 0,292 ± 0,025 | 0,188 ± 0,010 | 0,227 ± 0,013 | 0,980 | 0,242 |
| Focal (γ=2) | 0,446 ± 0,010 | 0,207 ± 0,010 | 0,168 ± 0,014 | 0,221 ± 0,010 | 0,975 | 0,236 |
| Focal (γ=2, α=CB) | 0,444 ± 0,005 | 0,243 ± 0,023 | 0,165 ± 0,018 | 0,206 ± 0,037 | 0,981 | 0,260 |
| **Focal (γ=1, α=CB)** ✓ | **0,466 ± 0,005** | **0,316 ± 0,006** | **0,212 ± 0,007** | **0,240 ± 0,004** | 0,977 | 0,229 |

✓ işareti, doğrulama setiyle seçilen yapılandırmayı gösterir.

NSL-KDD'de sınıf ağırlıklı ve odaklı kayıpların hepsi CE'den belirgin biçimde daha iyidir. En
yüksek nadir recall, F1 ve PR-AUC değerleri Focal (γ=2, α=CB) ile elde edilmiştir. CE'nin
standart sapmasının yüksek olması (macro-F1 için 0,036), CE ile eğitilen modelin nadir sınıflar
açısından tohuma çok duyarlı olduğunu gösterir. UNSW-NB15'te varsayılan γ=2 CE'yi geçememiş,
ancak doğrulama setiyle seçilen γ=1 tüm nadir sınıf metriklerinde en iyi sonucu vermiştir.
γ=1 modelinin standart sapmalarının çok düşük olması (nadir recall için 0,006) bu sonucun
tohuma bağlı olmadığını gösterir.

**Tablo 8.** Sınıf bazında test recall değerleri (3 tohum ortalaması)

| Veri seti | Sınıf | Test örneği | CE | WCE (CB) | Focal (γ=2) | Focal (γ=2, α=CB) | Focal (γ=1, α=CB) |
|---|---|---:|---:|---:|---:|---:|---:|
| NSL-KDD | R2L | 2.887 | 0,130 | 0,127 | 0,125 | 0,128 | – |
| NSL-KDD | U2R | 67 | 0,204 | 0,363 | 0,338 | **0,388** | – |
| UNSW-NB15 | Analysis | 677 | 0,000 | 0,000 | 0,000 | 0,000 | 0,000 |
| UNSW-NB15 | Backdoor | 583 | 0,040 | 0,041 | 0,039 | 0,038 | 0,045 |
| UNSW-NB15 | Shellcode | 378 | 0,661 | 0,741 | 0,646 | 0,720 | **0,749** |
| UNSW-NB15 | Worms | 44 | 0,152 | 0,386 | 0,144 | 0,212 | **0,470** |

![](results/figures/per_class_recall.png)

*Şekil 1. Sınıf bazında test recall değerleri (★ = nadir sınıf, 3 tohum ortalaması). Ana karşılaştırmadaki dört kayıp yapılandırması gösterilmiştir.*

Sınıf bazındaki sonuçlar, kazancın nereden geldiğini açıkça gösterir. NSL-KDD'de U2R recall
değeri CE'ye göre neredeyse iki katına çıkarken R2L'de hiçbir yöntem fark yaratmamıştır.
UNSW-NB15'te Worms (0,152 → 0,470) ve Shellcode (0,661 → 0,749) belirgin biçimde
iyileşmiş, Analysis ve Backdoor ise tüm yöntemlerde neredeyse hiç yakalanamamıştır. Bu iki
olgunun nedenleri Bölüm 7.3 ve 7.4'te incelenmiştir.

### 7.2 Odaklama parametresi γ'nın etkisi

**Tablo 9.** Focal (α=CB) için γ duyarlılığı

| Veri seti | γ | Test Macro-F1 | Test Nadir Recall | Test Nadir F1 | Doğrulama Macro-F1 |
|---|---|---|---|---|---:|
| NSL-KDD | 0,5 | 0,654 ± 0,025 | 0,329 ± 0,025 | 0,410 ± 0,023 | 0,914 |
| NSL-KDD | 1 | 0,620 ± 0,018 | 0,250 ± 0,038 | 0,367 ± 0,043 | 0,924 |
| NSL-KDD | **2** ✓ | 0,621 ± 0,012 | 0,258 ± 0,055 | 0,363 ± 0,049 | **0,924** |
| NSL-KDD | 5 | 0,626 ± 0,028 | 0,279 ± 0,082 | 0,366 ± 0,073 | 0,923 |
| UNSW-NB15 | 0,5 | 0,454 ± 0,010 | 0,283 ± 0,045 | 0,182 ± 0,017 | 0,564 |
| UNSW-NB15 | **1** ✓ | **0,466 ± 0,005** | **0,316 ± 0,006** | **0,212 ± 0,007** | **0,565** |
| UNSW-NB15 | 2 | 0,444 ± 0,005 | 0,243 ± 0,023 | 0,165 ± 0,018 | 0,557 |
| UNSW-NB15 | 5 | 0,442 ± 0,009 | 0,262 ± 0,022 | 0,174 ± 0,010 | 0,552 |

UNSW-NB15'te doğrulama ve test aynı γ değerini (1) işaret etmektedir. Bu da seçimin güvenilir
olduğunu gösterir. Orta düzeyde bir odaklama en iyi sonucu verirken çok güçlü odaklama (γ=5)
başarıyı düşürmüştür. Güçlü odaklamada kolay örneklerin katkısı o kadar bastırılır ki model,
çoğunluk sınıflarındaki genel yapıyı öğrenmekte zorlanır.

NSL-KDD'de ise tablo farklıdır. Test setinde en iyi değer γ=0,5 ile elde edilmiştir (macro-F1
0,654), ancak bu değer doğrulama setinde en kötü sonucu vermiştir. Doğrulama macro-F1
değerleri 0,91–0,93 aralığında birbirine çok yakındır ve test başarısını öngörmez. Bunun
nedeni, NSL-KDD test setinin eğitim dağılımından bilerek farklı tutulmuş olmasıdır (Bölüm 3.1).
Eğitim setinden ayrılan bir doğrulama seti bu kaymayı göremez. γ=0,5'i test sonucuna bakarak
seçmek test setine göre ayar yapmak (test-set tuning) anlamına geleceğinden, raporlanan model
doğrulama seçimi olan γ=2 ile sınırlı tutulmuştur.

### 7.3 Etiket çakışması: veri kaynaklı üst sınır

UNSW-NB15'te Analysis ve Backdoor sınıflarının hiçbir kayıp fonksiyonuyla öğrenilememesi,
sorunun modelde değil veride olabileceğini düşündürmüştür. Bu nedenle her sınıf için, eğitim
örneklerinden kaçının **birebir aynı öznitelik vektörüyle** eğitim setinde başka bir sınıfa da
etiketlendiği hesaplanmıştır. Bu karşılaştırmaya 39 sayısal ve 3 kategorik özniteliğin
tamamı dahil edilmiştir.

**Tablo 10.** UNSW-NB15 etiket çakışması ve test recall ilişkisi

| Sınıf | Eğitimde çakışan örnek payı | Test recall (Focal γ=1) |
|---|---:|---:|
| DoS | %79,5 | 0,062 |
| Backdoor | %76,7 | 0,045 |
| Analysis | %72,1 | 0,000 |
| Exploits | %39,8 | 0,926 |
| Reconnaissance | %18,0 | – |
| Fuzzers | %11,4 | – |
| Worms | %10,0 | 0,470 |
| Generic | %0,8 | – |
| Normal | %0,7 | – |
| Shellcode | %0,6 | 0,749 |

DoS, Backdoor ve Analysis örneklerinin dörtte üçünden fazlası, başka bir sınıfla
etiketlenmiş bir kayıtla tamamen aynıdır. Çakışan kayıtların çoğu aynı anda birden fazla
sınıfla eşleşir. Örneğin çakışan 1.441 Analysis kaydının 1.339'u Exploits, 1.351'i Fuzzers,
1.338'i Reconnaissance ve 1.334'ü DoS ile etiketlenmiş kayıtlarla aynıdır. Aynı girdiye farklı
etiketler verilmişse, hiçbir sınıflandırıcı bu örnekleri tutarlı biçimde ayıramaz. Model,
kaybı en aza indirmek için çakışan bölgede bu sınıfların en kalabalığını (Exploits) tahmin
etmeyi öğrenir. Exploits'in yüksek recall değeri (0,926)
de bunun sonucudur. Shellcode ise neredeyse hiç çakışma içermez ve 378 örnekle bile
%75 recall değerine ulaşır. NSL-KDD'de bu oran tüm sınıflar için %2'nin altındadır (en
yüksek: U2R, %1,9).

![](results/figures/confusion_focal.png)

*Şekil 2. Doğrulama setiyle seçilen Focal modellerin satır normalize karışıklık matrisleri (tohum 0). UNSW-NB15'te Analysis, Backdoor ve DoS sınıflarının neredeyse tamamı Exploits sütununa düşmektedir. NSL-KDD'de R2L örneklerinin %87'si normal trafik olarak sınıflandırılmıştır.*

Önemli bir nokta şudur: bu saldırıların alt türü yanlış tahmin edilse de saldırı oldukları
gözden kaçmaz. İzleme simülasyonunda UNSW-NB15'teki nadir saldırıların %99,5'i, sınıfı
fark etmeksizin "saldırı" olarak işaretlenmiştir (Bölüm 7.5). Kaybedilen bilgi, saldırının
türüdür.

### 7.4 NSL-KDD'de eğitimde görülmeyen saldırı türleri

NSL-KDD'de R2L başarısının düşüklüğünü açıklamak için test setindeki nadir saldırılar, alt
türleri eğitimde görülen ve görülmeyen olarak ikiye ayrılmıştır. Değerlendirme, dışa aktarılan
ONNX modelleri (tohum 0) üzerinden yapılmıştır.

**Tablo 11.** NSL-KDD nadir sınıflarında bilinen ve yeni saldırı türleri

| Sınıf | Alt küme | Örnek sayısı | CE recall | Focal recall |
|---|---|---:|---:|---:|
| R2L | Eğitimde görülen türler | 2.199 | 0,178 | 0,162 |
| R2L | Yeni türler | 688 | 0,000 | 0,001 |
| U2R | Eğitimde görülen türler | 37 | 0,054 | **0,405** |
| U2R | Yeni türler | 30 | 0,000 | **0,167** |

Focal Loss, U2R'de hem bilinen türlerde (0,054 → 0,405) hem de eğitimde hiç görülmeyen
türlerde (0,000 → 0,167) belirgin bir iyileşme sağlamıştır. R2L'de ise eğitimde görülen
türlerin recall değeri bile düşüktür. Bölüm 3.1'de belirtildiği gibi testteki R2L örneklerinin
büyük kısmı, eğitimde yalnızca birkaç düzine örnekle temsil edilen guess_passwd ve
warezmaster türlerinden gelir. Bu örneklerin öznitelikleri normal trafiğe çok benzediği için
karışıklık matrisinde R2L'nin %87'si normal sınıfa düşmektedir.

### 7.5 ONNX hattında izleme

**Tablo 12.** Burst senaryosunda izleme sonuçları (tohum 0 modelleri)

| Veri seti | Model | Pencere sayısı | Akışta nadir recall | Kampanya pencerelerinde alarm | Sessiz pencerede yanlış alarm (sabit) | Sessiz pencerede yanlış alarm (uyarlamalı) | Uyarlamalı eşik |
|---|---|---:|---:|---:|---:|---:|---:|
| NSL-KDD | CE | 20 | 0,133 | %100 | %0 | %0 | 3,0 |
| NSL-KDD | Focal γ=2 | 20 | 0,128 | %100 | %0 | %0 | 3,0 |
| UNSW-NB15 | CE | 81 | 0,166 | %100 | %94,4 | %0 | 13,6 |
| UNSW-NB15 | Focal γ=1 | 81 | 0,196 | %100 | %98,6 | %1,6 | 14,7 |

![](results/figures/monitor_timeline.png)

*Şekil 3. ONNX Runtime akış simülasyonu. Gri çubuklar penceredeki gerçek nadir saldırı sayısını, çizgiler monitörün etiket kullanmadan ürettiği nadir sınıf alarmı sayısını, kesikli çizgiler uyarlamalı eşikleri gösterir.*

İki veri setinde de üç kampanyanın tüm pencerelerinde alarm üretilmiştir. NSL-KDD'de model
sessiz pencerelerde neredeyse hiç nadir sınıf tahmini üretmediği için sabit eşik de yeterli
olmuştur. UNSW-NB15'te ise model, saldırı olmayan her pencerede 5–15 civarında nadir sınıf
tahmini üretmektedir. Bu, Bölüm 7.3'teki etiket çakışmasının doğal bir sonucudur. Sabit eşik
(≥3) bu yüzden sessiz pencerelerin %94–99'unda alarm vermiştir. Gerçek bir güvenlik operasyon
merkezinde bu durum, operatörlerin alarmları görmezden gelmesine yol açan **alarm
yorgunluğu** demektir. Uyarlamalı eşik, ilk 8 pencereden bu taban gürültüsünü etiketsiz
olarak öğrenmiş ve yanlış alarm oranını %0–1,6'ya düşürürken kampanya yakalama oranını
%100'de tutmuştur.

PSI ile ölçülen tahmin dağılımı kayması, UNSW-NB15'te 81 pencerenin 21'inde (CE) ve 26'sında
(Focal) eşiği aşmıştır. NSL-KDD'de hiçbir pencere eşiği aşmamıştır. UNSW-NB15'teki kaymanın
temel nedeni, test setindeki Normal trafik payının (%44,9) eğitimdekinden (%31,9) belirgin
biçimde yüksek olmasıdır.

**Gecikme:** Tek CPU iş parçacığında 1000 kayıtlık bir pencerenin ONNX Runtime ile işlenmesi
medyan 2,3 ms, 99. yüzdelikte 3,0–3,1 ms sürmüştür. Bu, saniyede yaklaşık 430–460 bin kayıtlık
bir işleme kapasitesine karşılık gelir.

## 8. Tartışma

### 8.1 Araştırma sorularının değerlendirilmesi

**AS1 — Focal Loss nadir saldırı tespitini iyileştirir mi?** Evet, ancak iki koşulla.
Birincisi, γ veri setine göre seçilmelidir. UNSW-NB15'te literatürde yaygın olan γ=2,
standart CE'den daha iyi değildir. Doğrulama ile seçilen γ=1 ise tüm nadir sınıf
metriklerinde en iyi sonucu vermiştir. İkincisi, sınıf ağırlığı (α) ile birlikte
kullanıldığında daha etkilidir. α'sız Focal (γ=2) UNSW-NB15'te CE'yle aynı düzeyde
kalmıştır. Sınıf dengeli ağırlıklı CE de güçlü bir rakiptir; UNSW-NB15'te Worms için tek
başına en yüksek ikinci sonucu vermiştir. Bu nedenle Focal Loss'un katkısı, sınıf
ağırlıklandırmanın üzerine eklenen bir iyileştirme olarak yorumlanmalıdır.

**AS2 — Model tek bir ONNX dosyası olarak doğruluk kaybı olmadan dağıtılabilir mi?** Evet.
Ön işlemenin grafiğe gömülmesi sayesinde ONNX modeli ham öznitelikleri doğrudan kabul eder.
PyTorch ile çıktılar arasındaki en büyük fark 10⁻⁶ mertebesinde kalmış, sınıf tahminleri
%100 eşleşmiştir. Gömülü meta veri sayesinde dağıtımda ek bir dosyaya ihtiyaç yoktur.

**AS3 — Nadir saldırı kampanyaları alarm yorgunluğu olmadan izlenebilir mi?** Evet, ancak
sabit eşikle değil. Modelin taban gürültüsü veri setine göre çok farklıdır (NSL-KDD'de
neredeyse sıfır, UNSW-NB15'te pencere başına 5–15). Etiket gerektirmeyen uyarlamalı eşik bu
farkı kendiliğinden öğrenmiş ve her iki veri setinde de kampanyaların tamamını, neredeyse
hiç yanlış alarm üretmeden yakalamıştır.

### 8.2 Sınırlılıklar ve geçerlilik tehditleri

- **Veri seti sınırlılıkları:** Her iki veri seti de yaşlıdır ve gerçek trafiği tam temsil etmez. UNSW-NB15'teki etiket çakışması, bazı sınıflar için ulaşılabilecek başarıya kesin bir üst sınır koyar. Bu sınıflardaki düşük başarı, yöntemin değil verinin bir özelliği olarak yorumlanmalıdır.
- **Doğrulama setinin temsil gücü:** NSL-KDD'de eğitimden ayrılan doğrulama seti, test setindeki dağılım kaymasını yansıtmaz. Bu, model ve γ seçimini zayıflatır. Doğrulama setinde yalnızca 8 U2R örneği bulunması da seçim gürültüsünü artırır.
- **Tohum sayısı:** Üç tohum, ortalama ve yayılımı göstermek için yeterli olsa da NSL-KDD'deki yüksek varyans (ör. nadir recall için ±0,055) nedeniyle küçük farkların istatistiksel anlamlılığı iddia edilmemiştir.
- **İzleme simülasyonu:** Akış, kayıtlı test verisinin yeniden düzenlenmesiyle oluşturulmuştur. Burst senaryosu gerçekçi bir saldırı zaman çizelgesini değil, kontrollü bir yoğunlaşmayı temsil eder. İzleme sonuçları tek bir modele (tohum 0) aittir.
- **Uyarlamalı eşiğin varsayımı:** Kalibrasyon penceresinde nadir saldırı kampanyası olmadığı varsayılır. Kalibrasyon sırasında bir saldırı yaşanırsa eşik yükselir ve sonraki kampanyalar kaçırılabilir.

## 9. Sonuç ve Gelecek Çalışmalar

Bu çalışmada, sınıf dengesizliği altında nadir ağ saldırılarını tespit etmek için Focal Loss
ile eğitilen bir MLP geliştirilmiş ve model, ön işlemesiyle birlikte tek bir ONNX dosyası
olarak izleme hattına yerleştirilmiştir. Doğrulama setiyle ayarlanan Focal Loss, nadir
sınıflarda standart çapraz entropiye göre tutarlı kazançlar sağlamıştır: UNSW-NB15'te nadir
recall %48, NSL-KDD'de U2R recall %90 oranında artmıştır. Çalışmanın belki de en önemli
bulgusu, nadir sınıf başarısının sınırlarının çoğu zaman modelden değil veriden geldiğidir.
UNSW-NB15'teki etiket çakışması ve NSL-KDD'deki dağılım kayması, kayıp fonksiyonu ne olursa
olsun bazı sınıfların öğrenilemeyeceğini göstermiştir. Bu nedenle bir IDS değerlendirmesinde
tek bir özet metrik yerine sınıf bazında ve veri kalitesi analiziyle birlikte raporlama
yapılmalıdır.

Gelecek çalışmalar için şu yönler önerilmektedir:

- Etiket çakışması olan kayıtları temizleyerek veya hiyerarşik sınıflandırma (önce saldırı/normal, sonra alt tür) kullanarak UNSW-NB15'teki üst sınırın aşılması.
- NSL-KDD'de saldırı türüne göre ayrılmış (leave-attack-type-out) bir doğrulama şeması ile model seçiminin dağılım kaymasına karşı güçlendirilmesi.
- Nadir sınıflar için ayrı olasılık eşikleri ve sıcaklık ölçekleme (temperature scaling) ile kalibrasyon.
- ONNX Runtime nicemleme (INT8) ile model boyutu ve gecikmenin daha da azaltılması.
- CICFlowMeter veya Zeek ile canlı trafikten akış özniteliklerinin çıkarılarak modelin gerçek zamanlı bir sensöre entegre edilmesi ve CIC-IDS2017 gibi daha güncel veri setlerinde doğrulanması.

## Kaynaklar

[1] T.-Y. Lin, P. Goyal, R. Girshick, K. He ve P. Dollár, "Focal Loss for Dense Object Detection," *Proc. IEEE International Conference on Computer Vision (ICCV)*, 2017, s. 2980–2988.

[2] Y. Cui, M. Jia, T.-Y. Lin, Y. Song ve S. Belongie, "Class-Balanced Loss Based on Effective Number of Samples," *Proc. IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2019, s. 9268–9277.

[3] M. Tavallaee, E. Bagheri, W. Lu ve A. A. Ghorbani, "A Detailed Analysis of the KDD CUP 99 Data Set," *Proc. IEEE Symposium on Computational Intelligence for Security and Defense Applications (CISDA)*, 2009.

[4] N. Moustafa ve J. Slay, "UNSW-NB15: A Comprehensive Data Set for Network Intrusion Detection Systems (UNSW-NB15 Network Data Set)," *Military Communications and Information Systems Conference (MilCIS)*, 2015.

[5] A. L. Buczak ve E. Guven, "A Survey of Data Mining and Machine Learning Methods for Cyber Security Intrusion Detection," *IEEE Communications Surveys & Tutorials*, c. 18, sy. 2, s. 1153–1176, 2016.

[6] R. Sommer ve V. Paxson, "Outside the Closed World: On Using Machine Learning for Network Intrusion Detection," *Proc. IEEE Symposium on Security and Privacy*, 2010, s. 305–316.

[7] N. V. Chawla, K. W. Bowyer, L. O. Hall ve W. P. Kegelmeyer, "SMOTE: Synthetic Minority Over-sampling Technique," *Journal of Artificial Intelligence Research*, c. 16, s. 321–357, 2002.

[8] ONNX Project, "Open Neural Network Exchange (ONNX)," https://onnx.ai

## Ek A. Depo yapısı ve yeniden üretim

Kaynak kod, eğitilmiş ONNX modelleri, tüm deney sonuçları ve bu rapor
https://github.com/sametkapan/ids-focal-onnx adresinde yer almaktadır.

| Dizin / dosya | İçerik |
|---|---|
| `ids/data.py` | Veri yükleme, saldırı türü → kategori eşlemesi, ön işleme sınıfı |
| `ids/losses.py` | Focal Loss ve sınıf dengeli ağırlıklar |
| `ids/model.py` | Ön işlemesi gömülü MLP ve ONNX sarmalayıcısı |
| `ids/train.py` | Eğitim komut satırı arayüzü |
| `ids/export_onnx.py` | ONNX dışa aktarım ve eşlik doğrulaması |
| `ids/infer.py` | ONNX Runtime çıkarım sınıfı (`OnnxIDS`) |
| `ids/monitor.py` | Akış simülasyonu, alarm kuralları, PSI ve gecikme ölçümü |
| `scripts/run_experiments.py` | Tüm deney hattı |
| `scripts/label_overlap.py` | Etiket çakışması analizi |
| `artifacts/` | Dağıtıma hazır dört ONNX modeli |
| `results/` | Tablolar, JSON özetleri ve şekiller |
| `tests/` | Birim testleri (Focal Loss, ONNX eşliği, akış oluşturma, PSI) |

Yeniden üretim:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python scripts/download_data.py
python scripts/run_experiments.py
python scripts/label_overlap.py
pytest -q tests
```
