# 2 · Modeller ve eğitim — `models.ipynb`

> **Bu notebook ne yapar?** 8 sinir ağı yapılandırmasını ve bir klasik makine öğrenmesi modelini tanımlar, hepsini
> aynı kayıt bazlı bölme üzerinde aynı kurallarla eğitir ve aynı test kümesinde ölçer.
>
> **Cevapladığı soru:** Aynı radar segmentini farklı biçimlerde (spektrum, spektrogram, ham sinyal, öznitelik)
> göstermek ve farklı mimariler kullanmak sonucu ne kadar değiştiriyor?

**Girdi:** `data/processed/` (1. notebook'un çıktısı) · **Çıktı:** `fmcw/checkpoints/*.pt` (eğitilmiş ağırlıklar),
`fmcw/results/` (skorlar, öğrenme eğrileri, test tahminleri) · **Süre:** yaklaşık 20 dakika (RTX 4060; ResNet-20 tek başına 12 dk)

Hücre numaraları yalnızca **kod hücrelerini** sayar.

---

## Önce kısa bir harita

| Model | Girdi | Gördüğü şey | Fikir |
|---|---|---|---|
| `hgb_features` | 8 öznitelik | İnsanın tanımladığı 8 sayı | Klasik makine öğrenmesi referansı |
| `mlp_features` | 8 öznitelik | Aynı 8 sayı | En basit sinir ağı referansı |
| `cnn1d_doppler` | Doppler spektrumu (2 × 256) | "Hangi hızda ne kadar enerji var?" | FFT hazır verilir, model yalnızca deseni öğrenir |
| `cnn1d_iq` | Ham I/Q (10 × 256) | FFT'siz, ham sinyal | Model FFT'nin işini kendisi öğrenebilir mi? |
| `cnn2d_stft` | Spektrogram (64 × 49) | Hızın zamanla değişimi | Görüntü gibi işlenen hız-zaman haritası |
| `resnet20_stft` | Spektrogram (64 × 49) | Aynı | Daha derin ağ daha iyi mi? |
| `cnn2d_rd` | Range-Doppler (5 × 256) | 5 menzil hücresinin her birinin spektrumu | Komşu hücreler de bilgi taşıyor mu? |
| `bilstm_sweeps` | I/Q dizisi (256 adım × 10) | Sweep'leri tek tek, sırayla okur | Zaman dizisi modeli fazı takip edebilir mi? |
| `bilstm_scans` | 8 taramanın Doppler'i (8 adım × 256) | 0,8 saniyelik izleme | Tek bakış yerine kısa bir izleme daha iyi mi? |

---

## Kurulum

### Hücre 1 — Kütüphaneler

PyTorch (sinir ağları), scikit-learn (gradient boosting ve metrikler), pandas, seaborn ve `radar_utils` (`ru`)
içeri alınır. Kök klasörü bulma mantığı 1. notebook'takiyle aynı.

### Hücre 2 — Klasörler, tohum ve cihaz

```python
CKPT_DIR = ROOT / "fmcw" / "checkpoints"      # trained weights, one .pt file per model
RESULTS_DIR = ROOT / "fmcw" / "results"       # metrics, learning curves, test predictions
SEED = 42
torch.manual_seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_CLASSES = 4          # Drone, Bird, Human, CR (set to 3 to leave the calibration target CR out)
```

- `checkpoints/`: her modelin en iyi ağırlıkları buraya yazılır. 3. ve 4. notebook modelleri yeniden eğitmeden
  buradan yükler.
- `torch.manual_seed`: ağırlıkların rastgele başlangıç değerleri her çalıştırmada aynı olsun diye.
- `DEVICE`: ekran kartı (CUDA) varsa onu kullan, yoksa işlemciyi. Çıktı: `torch 2.6.0+cu124 | device: cuda`.
- `N_CLASSES = 4`: CR aslında bir kalibrasyon hedefi (radarı ayarlamak için kullanılan metal yansıtıcı), gerçek
  bir tehdit sınıfı değil. Bu sayı 3 yapılırsa CR veriden çıkar ve notebook değişmeden 3 sınıflı problem olarak
  çalışır.

---

## Model girdileri (markdown tablosu)

Notebook önce her modelin hangi girdiyi, hangi şekilde okuduğunu bir tabloda toplar. Burada iki ayrıntı önemli:

- **Şekiller örnek başınadır.** Bir batch başa bir boyut ekler: `(B, 2, 256)` gibi.
- **"z-scored":** `(x − ortalama) / std`. Ortalama ve std yalnızca train kümesinden hesaplandı (1. notebook,
  hücre 15). Böylece her girdi 0 civarında ve ±1 ölçeğinde olur. Sinir ağları bu ölçekte daha kararlı öğrenir.

---

## Yapı taşları

### Hücre 3 — Tekrar kullanılan üç blok

```python
def conv1d_block(c_in, c_out, kernel=5):
    """Conv1d -> BatchNorm -> ReLU -> halve the length."""
    return nn.Sequential(
        nn.Conv1d(c_in, c_out, kernel, padding=kernel // 2, bias=False),
        nn.BatchNorm1d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool1d(2),
    )
```

Bir evrişim (*convolution*) bloğunun dört adımı vardır:

1. **Conv:** girdinin üzerinde küçük bir filtre (burada 5 kutu genişliğinde) kaydırılır. Filtre "şu desen burada
   var mı?" sorusunu her konumda sorar. Örneğin bir filtre "ortada keskin bir tepe, iki yanı boş" desenine
   (CR'nin imzası) tepki vermeyi öğrenebilir. `c_out` kadar farklı filtre öğrenilir.
2. **BatchNorm:** her filtrenin çıktısını batch içinde 0 ortalama, 1 std'ye getirir. Bu, derin ağlarda eğitimi
   hızlandırır ve kararlı tutar. BatchNorm kendi kaydırma terimine sahip olduğu için conv'daki `bias=False`
   (fazladan parametre olmasın).
3. **ReLU:** negatif değerleri sıfırlar. Ağa doğrusal olmayan bir davranış kazandırır. Bu olmasa 10 katman üst üste
   konsa bile tek bir doğrusal işlem gibi davranırdı.
4. **MaxPool(2):** her iki komşu değerden büyük olanı tutar ve uzunluğu yarıya indirir. Sonraki filtreler bu
   sayede daha geniş bir bölgeyi "görür".

`conv2d_block` aynı şeyin iki boyutlu hâli (3 × 3 filtre). Tek fark `ceil_mode=True`: yarıya bölerken yukarı
yuvarlar. **Neden?** Range-Doppler haritasında yalnızca 5 satır var. Aşağı yuvarlasaydı 5 → 2 → 1 → 0 olur ve
ağ çökerdi; yukarı yuvarlayınca 5 → 3 → 2 → 1 olur.

`classifier_head`: son katman. Öznitelik haritasını düzleştirir, **dropout** uygular (eğitim sırasında
nöronların %30'unu rastgele kapatır; model tek bir ipucuna fazla bel bağlamasın diye) ve her sınıf için bir puan
(*logit*) üretir. En yüksek puan, modelin tahminidir.

---

## Baseline: 8 fiziksel öznitelik üzerinde MLP

### Hücre 4 — MLP

```python
self.net = nn.Sequential(
    nn.Linear(n_in, hidden), nn.BatchNorm1d(hidden), nn.ReLU(inplace=True), nn.Dropout(dropout),
    nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden), nn.ReLU(inplace=True), nn.Dropout(dropout),
    nn.Linear(hidden, n_classes),
)
```

8 sayı → 64 nöron → 64 nöron → 4 sınıf puanı. Her `Linear` katmanı, bütün girdilerin ağırlıklı toplamını alır.

**Parametre sayısı:** 8·64 + 64 (birinci katman) + 64·64 + 64 (ikinci) + 64·4 + 4 (çıkış) + 4·64 (iki BatchNorm)
= **5.252**. Bu, projedeki en küçük model.

> **Neden var?** Bir referans noktası. Ham sinyali gören karmaşık modeller, "insanın seçtiği 8 sayıya bakan basit
> bir ağı" geçemiyorsa karmaşıklık boşa gider.

---

## 1D-CNN

### Hücre 5 — CNN1D

```python
class CNN1D(nn.Module):
    """Four conv blocks along the 256-sample axis: 256 -> 128 -> 64 -> 32 -> 16 positions."""
    def __init__(self, in_channels=2, n_classes=N_CLASSES, widths=(32, 64, 128, 128), dropout=0.3):
        ...
        self.pool = nn.AdaptiveAvgPool1d(8)
        self.head = classifier_head(widths[-1] * 8, n_classes, dropout)
```

Dört blok, 256 uzunluğundaki ekseni 16'ya indirir. Kanal sayısı ise 2 → 32 → 64 → 128 → 128'e çıkar. Ağ
derinleştikçe "nerede" bilgisi azalır, "ne" bilgisi artar.

```text
Doppler spektrumu   (2, 256)    ham hız ekseni
blok 1           →  (32, 128)   küçük yerel desenler: tepe kenarı, düz bölge
blok 2           →  (64, 64)
blok 3           →  (128, 32)
blok 4           →  (128, 16)   geniş desenler: "tepenin iki yanında geniş omuz var"
AdaptiveAvgPool  →  (128, 8)    eksen 8 bölgeye özetlenir
head             →  4 puan
```

**`AdaptiveAvgPool1d(8)` neden 1 değil de 8?** Tamamen ortalama alınsaydı (1 konum), model bir desenin *nerede*
olduğunu unuturdu. Ama Doppler spektrumunun mutlak kanalında konum, hızın kendisi demek: CR'nin tepesi tam
ortada (0 m/s), kuşunki kenara yakın. 8 bölge bu kaba konum bilgisini korur.

Aynı sınıf iki girdiyle kullanılır:

- **`doppler` (2 kanal):** mutlak ve tepeye hizalanmış spektrum. FFT önceden yapılmış.
- **`iq` (10 kanal):** 5 menzil hücresinin gerçek ve sanal kısımları, zaman ekseninde. FFT yok; model frekansı ham
  dalga biçiminden kendisi çıkarmak zorunda.

**Parametre sayısı (doppler):** 138.244. Bunun 81.920'si yalnızca son conv katmanında (128 · 128 · 5).

---

## 2D-CNN

### Hücre 6 — CNN2D

```python
class CNN2D(nn.Module):
    """Three conv blocks: STFT 64x49 -> 8x7, range-Doppler 5x256 -> 1x32, then pooled to 4x4."""
    def __init__(self, in_channels=1, n_classes=N_CLASSES, widths=(16, 32, 64), dropout=0.3):
```

Spektrogramı (hız × zaman) ya da range-Doppler haritasını (menzil × hız) **küçük bir görüntü** gibi ele alır.
Üç blok, kanal sayıları 16 → 32 → 64. Son havuzlama her girdiyi 4 × 4'e sıkıştırır.

**Parametre sayısı:** 27.508. CNN1D'den 5 kat küçük: 3 × 3 filtreler küçük ve kanal sayıları düşük.

> **Aynı ağ iki farklı girdiye nasıl uyuyor?** `AdaptiveAvgPool2d((4, 4))` girdinin boyutu ne olursa olsun çıkışı
> 4 × 4'e getirir. Spektrogramda 8 × 7'lik haritayı 4 × 4'e küçültür. Range-Doppler'da ise 1 × 32'lik haritanın
> tek satırını 4 satıra kopyalar. Böylece sınıflandırıcı katmanı her iki durumda da aynı boyutta girdi alır.

---

## ResNet-20

### Hücre 7 — BasicBlock: kısayol bağlantısı

```python
def forward(self, x):
    return self.relu(self.body(x) + self.shortcut(x))
```

**Fikir:** çok derin bir ağda her katman girdiyi baştan dönüştürmek zorunda kalırsa, eğitim sinyali (gradyan)
katmanlar arasında zayıflar ve ağ öğrenemez. ResNet bloğu girdiyi olduğu gibi çıkışa da ekler. Böylece blok
yalnızca bir **düzeltme** `F(x)` öğrenir: `çıkış = x + F(x)`. Düzeltmeye gerek yoksa `F(x) ≈ 0` öğrenmek
kolaydır ve blok "geçirgen" olur.

Boyut değiştiğinde (kanal sayısı arttığında ya da harita yarıya indiğinde) `x` doğrudan eklenemez. O zaman
kısayol 1 × 1'lik bir conv ile `x`'i yeni boyuta getirir.

### Hücre 8 — ResNet20

```python
for stage, c_out in enumerate(widths):
    for b in range(blocks):
        layers.append(BasicBlock(c_in, c_out, stride=2 if stage > 0 and b == 0 else 1))
```

3 aşama × 3 blok × 2 conv = 18 conv, + başlangıç conv'u + son doğrusal katman = **20 katman**. 2. ve 3. aşamanın
ilk bloğu haritayı yarıya indirir (`stride=2`). MSTAR aşamasındaki ResNet-20 ile aynı yapı.

**Parametre sayısı:** 271.796, yani CNN2D'nin 10 katı.

> **Neden bu kadar yavaş (11,9 dakika)?** CNN2D her conv'dan sonra haritayı küçültür. ResNet'in ilk aşaması ise
> 64 × 49'luk tam çözünürlükte 7 conv yapar. Parametre sayısından çok, bu büyük haritalar üzerindeki işlem
> miktarı süreyi belirler.

---

## BiLSTM

### Hücre 9 — BiLSTM

```python
self.lstm = nn.LSTM(input_size, hidden, num_layers=layers, batch_first=True, bidirectional=True, dropout=dropout)
...
_, (h, _) = self.lstm(x)   # h: (layers * 2, B, hidden)
return self.head(torch.cat([h[-2], h[-1]], dim=1))
```

- **LSTM:** diziyi adım adım okuyan, her adımda bir "hafıza" (gizli durum, 64 sayı) güncelleyen ağ. Neyi
  hatırlayıp neyi unutacağını kapılarla (*gate*) kendisi öğrenir.
- **Bidirectional:** dizi bir kez baştan sona, bir kez sondan başa okunur. Böylece her iki yönün özeti elde edilir.
- **İki katman:** ikinci LSTM, birincinin çıktı dizisini okur.
- **`h[-2]`, `h[-1]`:** son katmanın ileri yöndeki son durumu ile geri yöndeki son durumu. İkisi yan yana konur
  (128 sayı) ve sınıflandırıcıya verilir.

İki farklı kullanım:

| | `bilstm_sweeps` | `bilstm_scans` |
|---|---|---|
| Dizi | Tek segmentin 256 sweep'i | Aynı kayıttan ardışık 8 segment |
| Her adım | 10 sayı (5 hücrenin gerçek + sanal kısmı) | 256 sayı (bir Doppler spektrumu) |
| Süre | 15 ms | ~0,8 saniye |
| Parametre | 138.756 | 264.708 |

---

## Model listesi ve şekil kontrolü

### Hücre 10 — `INPUT_SHAPES` ve `MODELS`

```python
MODELS = {                       # model name: (builder, input name)
    "mlp_features":  (lambda: MLP(n_in=8),            "features"),
    "cnn1d_doppler": (lambda: CNN1D(in_channels=2),   "doppler"),
    ...
}
```

Eğitilecek her yapılandırmanın adı, modeli kuran fonksiyon ve okuduğu girdi tek bir sözlükte toplanır.
**Neden `lambda`?** Model sözlüğe yazılırken kurulmaz; ihtiyaç olduğunda `build()` ile sıfırdan kurulur. Böylece
her eğitim temiz, eğitilmemiş bir modelle başlar.

> Bu sözlük ve sınıflar sonradan `fmcw/radar_models.py` içine kopyalandı. 3. ve 4. notebook modelleri
> `rm.MODELS` üzerinden kurup kayıtlı ağırlıkları yüklüyor.

### Hücre 11 — Rastgele bir batch ile şekil kontrolü

```python
x = torch.randn(4, *shape, device=DEVICE)          # random batch of 4 samples
with torch.no_grad():
    y = model(x)
assert y.shape == (4, N_CLASSES)
```

Her modele rastgele 4 örnek verilir ve çıkışın `(4, 4)` olduğu kontrol edilir. Gerçek eğitim başlamadan önce
boyut hatalarını yakalamanın en ucuz yolu.

| Model | Batch şekli | Parametre |
|---|---|---:|
| mlp_features | (4, 8) | 5.252 |
| cnn1d_doppler | (4, 2, 256) | 138.244 |
| cnn1d_iq | (4, 10, 256) | 139.524 |
| cnn2d_stft | (4, 1, 64, 49) | 27.508 |
| resnet20_stft | (4, 1, 64, 49) | 271.796 |
| cnn2d_rd | (4, 1, 5, 256) | 27.508 |
| bilstm_sweeps | (4, 256, 10) | 138.756 |
| bilstm_scans | (4, 8, 256) | 264.708 |

> **Yorum:** Modellerin hepsi küçük. Karşılaştırma için: görüntü tanımada kullanılan ResNet-50 yaklaşık 25 milyon
> parametreye sahip. 42 bin eğitim örneği için küçük modeller hem yeterli hem de ezberlemeye daha az yatkın.

### Hücre 12 — Bir spektrogram 2D-CNN içinde nasıl küçülüyor?

```text
input:           (1, 1, 64, 49)    1 kanal, 64 hız kutusu × 49 zaman penceresi
after block 1:   (1, 16, 32, 25)
after block 2:   (1, 32, 16, 13)
after block 3:   (1, 64, 8, 7)
after pooling:   (1, 64, 4, 4)
output (logits): (1, 4)
```

Her blokta kanal sayısı ikiye katlanırken haritanın iki kenarı yarıya iniyor. 49 → 25 → 13 → 7: tek sayılar
`ceil_mode` yüzünden yukarı yuvarlanıyor. Sonunda 64 kanal × 16 konum = 1.024 sayı sınıflandırıcıya gidiyor.

---

## Veri

### Hücre 13 — Etiketler ve tarama pencereleri

```python
labels = meta["category"].map({c: i for i, c in enumerate(CLASSES)}).fillna(-1).to_numpy(np.int64)
windows = np.load(DATA_DIR / "windows8.npy")          # (W, 8) row numbers of 8 consecutive scans
window_labels, window_split = labels[windows[:, 0]], row_split[windows[:, 0]]
assert (labels[windows] == window_labels[:, None]).all() and (row_split[windows] == window_split[:, None]).all()
```

- Sınıf adları sayıya çevrilir: Drone 0, Bird 1, Human 2, CR 3. `N_CLASSES = 3` seçilirse CR'nin etiketi −1
  olur ve sonra atılır.
- Her pencere, ilk segmentinin etiketini ve kümesini alır. `assert` satırı, bir penceredeki 8 segmentin hepsinin
  aynı etiket ve aynı kümede olduğunu doğrular.

**Çıktı:** 75.744 segment, 8.816 pencere. Küme başına sınıf sayıları 1. notebook'takiyle aynı (train 32.354 /
4.669 / 3.259 / 2.279).

### Hücre 14 — Girdileri kuran fonksiyonlar

```python
def load(name):
    return np.load(DATA_DIR / f"{name}.npy", mmap_mode="r")

INPUT_BUILDERS = {
    "features":      lambda: zscore(load("features"), **FEATURE_NORM),
    "doppler":       lambda: zscore(load("doppler"), **NORM["doppler"]),
    "iq":            lambda: ru.apply_batched(ru.iq_channels, load("iq")),
    "iq_sequence":   lambda: ru.apply_batched(lambda b: ru.iq_channels(b).swapaxes(1, 2), load("iq")),
    "spectrogram":   lambda: zscore(load("spectrogram"), **NORM["spectrogram"])[:, None],
    "range_doppler": lambda: zscore(load("range_doppler"), **NORM["range_doppler"])[:, None],
    "scan_sequence": lambda: zscore(load("doppler")[:, 0], **NORM["doppler"])[windows],
}
```

- `mmap_mode="r"`: dosya belleğe kopyalanmaz, diskten gerektiği kadar okunur. 950 MB'lık spektrogram dosyası
  ancak gerçekten kullanıldığında belleğe girer.
- `[:, None]`: 2D-CNN'ler bir kanal boyutu bekler: `(N, 64, 49)` → `(N, 1, 64, 49)`.
- `swapaxes(1, 2)`: LSTM için `(N, 10, 256)` → `(N, 256, 10)`, yani 256 adım, her adımda 10 sayı.
- `scan_sequence`: Doppler dosyasının yalnızca mutlak kanalı alınır ve `[windows]` ile 8'li pencerelere dizilir:
  `(8.816, 8, 256)`.
- `iq` için z-score yok, çünkü `ru.iq_channels` her segmenti zaten kendi RMS seviyesine bölüyor.

### Hücre 15 — Kümelere ayırma ve GPU'ya taşıma

```python
def get_splits(input_name):
    ...
    for s in ru.SPLITS:
        keep = (split == s) & (y >= 0)
        out[s] = (x[keep], y[keep], rows[keep])
```

Her küme için `(x, y, rows)` üçlüsü döner. `rows`, her örneğin `segments.csv`'deki satır numarasıdır. Test
tahminleri kaydedilirken bu numara da yazılır; hata analizinde bir tahmini segmentin uzaklığına, kaydına ve alt
türüne bağlamak için gerekli.

`to_device`: bütün kümeyi tek bir tensör olarak GPU'ya taşır. En büyük girdi (spektrogram) bile 8 GB'lık kartta
yer bulduğu için her batch'te CPU'dan GPU'ya veri kopyalamaya gerek kalmaz; eğitim hızlanır.

### Hücre 16 — Girdi kontrolü

| Girdi | Train şekli | Ortalama | Std |
|---|---|---:|---:|
| features | (42.561, 8) | 0,000 | 1,000 |
| doppler | (42.561, 2, 256) | 0,000 | 1,000 |
| iq | (42.561, 10, 256) | 0,009 | **0,707** |
| spectrogram | (42.561, 1, 64, 49) | 0,000 | 1,000 |
| range_doppler | (42.561, 1, 5, 256) | 0,000 | 1,000 |
| scan_sequence | (4.889, 8, 256) | −0,035 | 1,003 |

> **`iq` neden 1 değil de 0,707?** RMS normalizasyonu karmaşık sayının **toplam** gücünü 1 yapar:
> gerçek² + sanal² ortalaması = 1. Bu güç gerçek ve sanal kısım arasında yarı yarıya paylaşılır, yani her birinin
> varyansı 0,5 olur. Std = √0,5 = 0,707. Beklenen sonuç bu; hata değil.
>
> **`scan_sequence` neden tam 0 / 1 değil?** Ortalama ve std, Doppler dosyasının iki kanalı birlikte kullanılarak
> hesaplandı. Burada yalnızca birinci kanal ve yalnızca pencerelere giren segmentler var. Fark çok küçük; önemli
> değil.

---

## Eğitim

### Eğitim kuralları (markdown hücresi)

- **Loss:** sınıf ağırlıklı cross-entropy. Bir CR hatası bir drone hatasından ~14 kat pahalı (ağırlıklar
  1. notebook'taki formülle aynı).
- **Optimizer:** AdamW. Validation macro-F1 iki epoch boyunca iyileşmezse öğrenme oranı yarıya iner.
- **Model seçimi:** her epoch sonunda validation macro-F1 ölçülür. En iyi ağırlıklar saklanır; `PATIENCE`
  epoch boyunca iyileşme olmazsa eğitim durur. **Test kümesi yalnızca en sonda, bir kez kullanılır.**

### Hücre 17 — Ayarlar

```python
EPOCHS = 40            # upper limit; early stopping usually ends sooner
PATIENCE = 6
BATCH_SIZE = 256
LR = 1e-3
WEIGHT_DECAY = 1e-4
```

Bütün modeller **aynı ayarlarla** eğitilir. Böylece sonuçlardaki farklar ayar şansından değil, girdiden ve
mimariden gelir.

### Hücre 18 — Batch üretimi ve tahmin

```python
def batches(x, y, batch_size=BATCH_SIZE):
    """Shuffled mini-batches. A last batch of 1 sample is skipped: BatchNorm needs at least 2."""
    order = torch.randperm(len(x), device=x.device)
    for i in range(0, len(x), batch_size):
        idx = order[i:i + batch_size]
        if len(idx) > 1:
            yield x[idx], y[idx]
```

- Her epoch'ta örneklerin sırası yeniden karıştırılır. Model hep aynı sırayı görseydi sıraya özgü desenler
  öğrenebilirdi.
- Tek örneklik bir son batch atlanır. BatchNorm tek örnekten std hesaplayamaz ve hata verir.
- `predict_proba`: modeli değerlendirme moduna alır (dropout kapanır, BatchNorm eğitimde öğrendiği sabit
  istatistikleri kullanır), puanları **softmax** ile olasılığa çevirir. Dört olasılığın toplamı 1'dir.
- `macro_f1`: en yüksek olasılıklı sınıfı tahmin kabul edip macro-F1 hesaplar.

### Hücre 19 — Bir epoch

```python
for xb, yb in batches(x, y):
    optimizer.zero_grad()
    loss = loss_fn(model(xb), yb)
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
    optimizer.step()
```

Sinir ağı eğitiminin kalbi bu beş satır:

1. `zero_grad`: önceki adımın gradyanlarını sil.
2. `model(xb)` → `loss_fn`: tahmin yap ve ne kadar yanıldığını ölç.
3. `backward`: her ağırlığın hataya ne kadar katkı yaptığını hesapla (gradyan).
4. `clip_grad_norm_`: gradyanın toplam büyüklüğü 5'i aşarsa 5'e küçült. LSTM'lerde gradyanlar bazen aniden
   patlar (*exploding gradients*) ve tek bir adım bütün öğrenmeyi bozar; bu sınır onu engeller.
5. `step`: ağırlıkları hatayı azaltacak yönde biraz değiştir.

### Hücre 20 — Erken durdurmalı eğitim

```python
counts = torch.bincount(y_tr, minlength=N_CLASSES).float()
loss_fn = nn.CrossEntropyLoss(weight=counts.sum() / (N_CLASSES * counts))
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

for epoch in range(1, EPOCHS + 1):
    loss = train_epoch(model, x_tr, y_tr, loss_fn, optimizer)
    val_f1 = macro_f1(model, x_va, y_va)
    scheduler.step(val_f1)
    if val_f1 > best_f1:
        best_f1, best_epoch = val_f1, epoch
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
    elif epoch - best_epoch >= PATIENCE:
        break
model.load_state_dict(best_state)
```

- **AdamW:** her ağırlık için ayrı, uyarlanabilir bir adım büyüklüğü kullanan optimizer. `weight_decay` her adımda
  ağırlıkları çok az küçültür; model az sayıda büyük ağırlığa yaslanmak yerine bilgiyi yaymak zorunda kalır
  (ezberlemeye karşı bir fren).
- **`ReduceLROnPlateau(mode="max")`:** "max", çünkü izlenen sayı (F1) büyüdükçe iyi. İyileşme durursa adımlar
  küçülür ve model ince ayara geçer.
- **`v.clone()`:** `state_dict()` ağırlıkların kendisine işaret eder. Kopyalanmasaydı sonraki epoch'lar "en iyi"
  kaydı da değiştirirdi.
- **En sonda** en iyi ağırlıklar geri yüklenir. Yani model, son epoch'taki değil, validation'da en iyi olduğu
  epoch'taki hâliyle kaydedilir.

> **Neden model seçimi loss'a değil de macro-F1'e göre?** Ölçmek istediğimiz şey macro-F1. Loss'u en düşük
> epoch, nadir sınıfları en iyi ayıran epoch olmayabilir.

---

## Değerlendirme

### Hücre 21 — `evaluate`

Her modelin test tahminleri `fmcw/results/pred_<model>.csv` dosyasına yazılır: satır numarası, gerçek sınıf,
tahmin ve dört sınıfın olasılıkları. Fonksiyon accuracy ve macro-F1 döndürür.

---

## Baseline: gradient boosting

### Hücre 22 — `HistGradientBoostingClassifier`

```python
hgb = HistGradientBoostingClassifier(class_weight="balanced", random_state=SEED).fit(x_tr, y_tr)
```

**Gradient boosting:** çok sayıda küçük karar ağacı sırayla kurulur ve her yeni ağaç, öncekilerin hata yaptığı
örneklere odaklanır. Tablo hâlindeki sayısal verilerde genelde en güçlü klasik yöntemdir. `class_weight="balanced"`
sinir ağlarındaki sınıf ağırlıklarının karşılığı.

| | Değer |
|---|---:|
| Ağaç (iterasyon) | 70 |
| Süre | 0,03 dk (2 saniye) |
| Validation macro-F1 | 0,866 |
| Test accuracy | 0,906 |
| **Test macro-F1** | **0,768** |

> **Dikkat:** Accuracy %90,6 ama macro-F1 0,768. Aradaki fark, çoğunluk sınıfının (Drone) zayıf bir sınıfı
> (burada CR) gizlemesinden kaynaklanıyor. Karmaşıklık matrisinde nedeni görülecek.

---

## Bütün modellerin eğitimi

### Hücre 23 — Ana döngü

```python
for name, (build, input_name) in MODELS.items():
    if input_name != loaded:                      # build each input once, free the previous one first
        data = gpu = None
        data = get_splits(input_name)
        gpu, loaded = to_device(data), input_name

    torch.manual_seed(SEED)
    model = build().to(DEVICE)
    histories[name] = train_model(model, gpu)
    torch.save(model.state_dict(), CKPT_DIR / f"{name}.pt")
```

- **Girdi yeniden kullanımı:** `cnn2d_stft` ve `resnet20_stft` aynı spektrogramı okur; ikinci modelde dosya
  yeniden yüklenmez.
- `data = gpu = None`: yeni girdiyi yüklemeden **önce** eskisi serbest bırakılır. Yoksa iki büyük dizi aynı anda
  bellekte durur.
- `torch.manual_seed(SEED)` her modelden hemen önce: modelin başlangıç ağırlıkları, listede kaçıncı sırada olduğundan
  bağımsız olarak hep aynıdır. Bir modeli tek başına yeniden eğitmek aynı sonucu verir (bu, sonradan `cnn2d_rd`
  yeniden eğitilerek doğrulandı: yine 0,986).

**Çıktı:**

```text
mlp_features   | 21 epochs | val F1 0.842 | test F1 0.758 | 0.1 min
cnn1d_doppler  | 13 epochs | val F1 0.965 | test F1 0.951 | 0.2 min
cnn1d_iq       | 11 epochs | val F1 0.879 | test F1 0.866 | 0.1 min
cnn2d_stft     | 18 epochs | val F1 0.971 | test F1 0.948 | 0.7 min
resnet20_stft  | 33 epochs | val F1 0.974 | test F1 0.964 | 11.9 min
cnn2d_rd       | 29 epochs | val F1 0.974 | test F1 0.986 | 0.5 min
bilstm_sweeps  | 22 epochs | val F1 0.704 | test F1 0.552 | 1.7 min
bilstm_scans   | 15 epochs | val F1 0.979 | test F1 0.965 | 0.0 min
```

"Epoch" sayısı, erken durdurmanın devreye girdiği yerdir. En iyi epoch bundan 6 önce: örneğin `cnn1d_doppler`
en iyi skoruna 7. epoch'ta ulaştı, 6 epoch daha bekledi ve 13'te durdu.

---

## Sonuçlar

### Hücre 24 — Özet tablo

| Model | Girdi | Val F1 | Test accuracy | **Test macro-F1** |
|---|---|---:|---:|---:|
| cnn2d_rd | range_doppler | 0,974 | 0,994 | **0,986** |
| bilstm_scans | scan_sequence | 0,979 | 0,987 | 0,965 |
| resnet20_stft | spectrogram | 0,974 | 0,986 | 0,964 |
| cnn1d_doppler | doppler | 0,965 | 0,975 | 0,951 |
| cnn2d_stft | spectrogram | 0,971 | 0,981 | 0,948 |
| cnn1d_iq | iq | 0,879 | 0,944 | 0,866 |
| hgb_features | features | 0,866 | 0,906 | 0,768 |
| mlp_features | features | 0,842 | 0,872 | 0,758 |
| bilstm_sweeps | iq_sequence | 0,704 | 0,682 | 0,552 |

Bu tablodan çıkan dersler:

1. **Spektral girdiler kazanıyor.** Doppler, spektrogram ya da range-Doppler gören beş modelin hepsi 0,95'in
   üstünde. Öznitelik modelleri 0,77'de kalıyor. 8 sayılık bir özet, tam spektrumdaki bilginin bir kısmını
   kaybediyor.
2. **FFT'yi hazır vermek fark yaratıyor.** `cnn1d_doppler` ile `cnn1d_iq` aynı mimari; tek fark girdide FFT'nin
   yapılmış olması. Sonuç 0,951'e karşı 0,866. Fizik bilgisini (FFT) girdiye koymak, modelin bunu veriden
   öğrenmeye çalışmasından daha etkili.
3. **Derinlik tek başına yetmiyor.** `resnet20_stft` (272 bin parametre, 11,9 dk), `cnn2d_stft`'yi (27 bin
   parametre, 0,7 dk) yalnızca 0,016 geçiyor. Bu küçük kazanç için 17 kat süre harcanıyor.
4. **Komşu menzil hücreleri bilgi taşıyor.** `cnn2d_rd` en iyisi. Hedefin yanındaki hücrelerde, hedefin
   uzunluğu ve hareketli parçaların yayılımı hakkında ek ipucu var.
5. **Ham sinyali sweep sweep okumak işe yaramıyor.** `bilstm_sweeps` 0,552 ile en kötüsü. Doppler bilgisini
   çıkarmak için 256 adım boyunca fazın dönme hızını takip etmesi gerekiyor; FFT bunu tek işlemde yapıyor. Büyük
   olasılıkla LSTM bu uzunlukta bir diziden frekansı güvenilir biçimde çıkaramıyor.
6. **Kısa bir izleme tek bakıştan güçlü.** `bilstm_scans` 0,965. Ancak dikkat: bu model 8 segmentlik pencerelerde
   ölçülüyor (1.891 test penceresi). Tek segmentlik modellerle doğrudan karşılaştırılırken bu fark akılda
   tutulmalı.

> **Val ve test neden farklı?** Örneğin `cnn2d_rd` validation'da 0,974, testte 0,986. Nadir sınıfların her
> kümede yalnızca 2–3 kaydı var. Hangi kayıtların hangi kümeye düştüğü skoru ±0,01–0,02 oynatabiliyor. Modeller
> arasında 0,01'lik farklar bu yüzden güçlü bir kanıt sayılmamalı.

### Hücre 25 — Öğrenme eğrileri

![Eğitim loss'u ve validation macro-F1](../figures/learning_curves.png)

**Sol: eğitim loss'u.** CNN'lerin hepsi birkaç epoch içinde 0,05'in altına iniyor. `mlp_features` 0,26'da,
`bilstm_sweeps` 0,24'te takılıyor. Bu iki model eğitim verisini bile tam öğrenemiyor; sorun ezber değil, girdinin
ya da mimarinin yetersizliği.

**Sağ: validation macro-F1.**

- `cnn1d_doppler` daha **ilk epoch'ta** 0,937'ye ulaşıyor. Doppler spektrumu sınıfları neredeyse doğrudan ayırıyor.
- `resnet20_stft` 6. epoch'ta 0,943'e çıkıp 9. epoch'ta 0,757'ye **düşüyor**, sonra toparlanıyor. Üç epoch iyileşme
  olmayınca öğrenme oranı yarıya indi; 10. epoch'ta 0,923'e, 11.'de 0,944'e döndü. Derin ağlar yüksek öğrenme
  oranında böyle dalgalanabilir. Erken durdurma ve öğrenme oranı düşürme birlikte bunu tolere ediyor.
- `bilstm_sweeps` 0,23'ten başlayıp yavaşça 0,70'e tırmanıyor, ama orada kalıyor.
- `bilstm_scans` dalgalı ama 9. epoch'ta 0,979'a ulaşıyor. Eğitim kümesi küçük (4.889 pencere), bu yüzden
  epoch'tan epoch'a oynama daha fazla.

### Hücre 26 — Sınıf bazında precision, recall ve F1

| Model | Drone R | Bird R | Human R | **CR R** | **Bird P** | Bird F1 | CR F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| hgb_features | 0,92 | 0,89 | 0,93 | **0,37** | **0,59** | 0,71 | 0,54 |
| mlp_features | 0,88 | 0,88 | 0,92 | **0,50** | **0,47** | 0,62 | 0,65 |
| cnn1d_doppler | 0,98 | 0,94 | 0,97 | 0,93 | 0,82 | 0,88 | 0,97 |
| cnn1d_iq | 0,96 | 0,92 | 0,97 | 0,65 | 0,74 | 0,82 | 0,73 |
| cnn2d_stft | 0,99 | 0,96 | 0,98 | 0,84 | 0,89 | 0,92 | 0,91 |
| resnet20_stft | 1,00 | 0,94 | 0,96 | 0,92 | 0,93 | 0,94 | 0,96 |
| cnn2d_rd | 1,00 | 0,97 | 0,99 | 0,99 | 0,97 | 0,97 | 1,00 |
| bilstm_sweeps | 0,64 | 0,86 | 0,96 | 0,35 | 0,27 | 0,41 | 0,30 |
| bilstm_scans | 0,99 | 0,97 | 1,00 | 0,96 | 0,83 | 0,89 | 0,98 |

(R = recall, P = precision)

> **Bird precision'ı neden bu kadar düşük?** HGB'de Bird recall'u 0,89 ama precision'ı 0,59. Hesap şöyle:
> - Testteki 1.377 kuşun %89'u doğru bulunuyor: yaklaşık 1.225 doğru "Bird" tahmini.
> - Ama 12.855 drone'un yalnızca %6'sı "Bird" diye etiketlense bu yaklaşık 770 yanlış "Bird" tahmini demek.
> - Sonuç: 1.225 / (1.225 + 770 + birkaç insan) ≈ 0,59.
>
> **Ders:** Büyük bir sınıfın küçük bir hata oranı, küçük bir sınıfın precision'ını çökertebilir. Dengesiz veride
> yalnızca recall'a ya da accuracy'ye bakmak yanıltır.

### Hücre 27 — Karmaşıklık matrisleri

![9 modelin test karmaşıklık matrisleri](../figures/confusion_clean.png)

**Nasıl okunur?** Satır gerçek sınıf, sütun tahmin. Her satır kendi örnek sayısına bölündüğü için köşegen o
sınıfın recall'u; köşegen dışındaki hücre "bu sınıfın yüzde kaçı nereye gönderildi?" sorusunun cevabı.

- **CR → Drone en büyük hata:** HGB'de CR'lerin %61'i, MLP'de %47'si, `cnn1d_iq`'da %33'ü, `bilstm_sweeps`'te
  %62'si Drone olarak tahmin ediliyor. Sebebi 1. notebook'ta görülmüştü: havada asılı duran bir drone'un gövde hızı
  da 0'a yakın. 8 öznitelik bu iki durumu ayırmaya yetmiyor. Kontrol edildiğinde HGB'nin, 172,6 m'deki CR
  kaydının (kayıt 123) segmentlerinin %93,4'ünü Drone dediği görüldü: uzak ve zayıf bir CR, öznitelik uzayında
  drone'a benziyor.
- **Spektral modellerde** matris neredeyse tamamen köşegen. `cnn2d_rd`'nin en büyük hatası %2.
- **`bilstm_sweeps`** drone'ların %26'sını Bird diyor. Sınıfları ayıracak ipucunu ham fazdan çıkaramıyor.

### Hücre 28 — Alt tür (ham etiket) bazında doğruluk

| Ham etiket | Test sayısı | HGB | MLP | cnn1d_doppler | cnn1d_iq | cnn2d_stft | resnet20 | cnn2d_rd | bilstm_sweeps | bilstm_scans |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CR | 469 | 0,37 | 0,50 | 0,93 | 0,65 | 0,84 | 0,92 | 0,99 | 0,35 | 0,96 |
| D1 | 1.249 | 1,00 | 1,00 | 1,00 | 0,96 | 1,00 | 1,00 | 1,00 | 0,74 | 1,00 |
| D2 | 2.414 | 1,00 | 0,99 | 1,00 | 1,00 | 1,00 | 1,00 | 1,00 | 0,98 | 1,00 |
| D3 | 2.469 | 0,95 | 0,78 | 0,98 | 0,95 | 1,00 | 1,00 | 1,00 | **0,24** | 1,00 |
| D4 | 2.350 | 0,85 | 0,83 | 0,95 | 0,94 | 0,94 | 0,98 | 0,99 | 0,72 | 0,95 |
| D5 | 2.590 | 0,92 | 0,89 | 0,99 | 0,92 | 0,99 | 1,00 | 1,00 | 0,48 | 0,98 |
| D6 | 1.783 | 0,85 | 0,83 | 0,97 | 0,97 | 1,00 | 1,00 | 1,00 | 0,82 | 1,00 |
| black-headed gull | 899 | 0,90 | 0,91 | 0,97 | 0,89 | 0,98 | 0,97 | 0,99 | 0,90 | 0,97 |
| heron | 68 | 0,97 | 0,96 | **0,78** | 1,00 | 0,96 | 0,87 | 1,00 | 1,00 | 1,00 |
| human_run | 357 | 0,91 | 0,91 | 0,97 | 0,95 | 0,98 | 0,95 | 0,99 | 0,97 | 1,00 |
| human_walk | 992 | 0,94 | 0,93 | 0,97 | 0,97 | 0,98 | 0,97 | 0,98 | 0,96 | 1,00 |
| seagull | 388 | 0,85 | 0,81 | 0,92 | 0,98 | 0,93 | 0,90 | 0,90 | 0,75 | 0,97 |

> **Yorum:**
> - **D4 ve D6** öznitelik modelleri için en zor drone'lar (0,85). Spektral modeller bunları da %95+ doğru
>   buluyor.
> - **Heron (balıkçıl):** yalnızca 68 test segmenti ve tek bir kayıt. `cnn1d_doppler`'ın 0,78'i 15 hataya karşılık
>   geliyor. Bu kadar küçük bir grupta skor çok oynak; bir modelin "heron'da kötü" olduğu sonucu çıkarılamaz.
> - **Seagull (martı):** en iyi modellerde bile 0,90 civarı. Olası bir açıklama: martılar sık sık süzülür (kanat
>   çırpmadan uçar). O anlarda mikro-Doppler imzası zayıflar ve kuş, hareket eden basit bir noktaya benzer.
> - **`bilstm_sweeps`** D3'ün yalnızca %24'ünü buluyor. Model belirli drone tiplerinde tamamen çöküyor; ortalama
>   skor bu çöküşü kısmen gizliyor.
> - `bilstm_scans`'te "seagull and black-headed gull" satırı boş: bu 22 segmentlik test kaydından hiç 8'li pencere
>   çıkmadı, yani bu model o kayıtta ölçülmedi.

---

## Bu notebook'tan çıkanlar

1. Temiz veride en iyi sonuç **range-Doppler + 2D-CNN** (macro-F1 0,986). Bu küçük model (27 bin parametre)
   yarım dakikada eğitiliyor.
2. **Girdi seçimi mimari seçiminden daha önemli.** Aynı 1D-CNN, FFT'li girdiyle 0,951, ham sinyalle 0,866
   alıyor. ResNet'in derinliği ise yalnızca küçük bir kazanç sağlıyor.
3. Öznitelik modelleri accuracy'de iyi görünüyor (%90) ama **CR'yi drone'dan ayıramıyor**. Accuracy bu zaafı
   gizliyor, macro-F1 gösteriyor.
4. **Sıradaki soru:** bu modeller temiz test verisinde mükemmele yakın. Peki sinyal biraz gürültülü olsa ne olur?
   Gerçek bir radar her zaman bu kadar temiz ölçüm almaz. 3. notebook bunu ölçüyor ve beklenmedik bir sonuç
   buluyor.

## Sorulabilecek sorular

**Neden her modele ayrı ayar (öğrenme oranı vb.) aranmadı?** Amaç girdilerin ve mimarilerin karşılaştırılması.
Her modele ayrı ayar aranırsa farkın ne kadarının ayardan geldiği bilinemez. Ayrıca test kümesi küçük; çok sayıda
ayar denemek, validation'a aşırı uyum riskini artırırdı.

**`cnn2d_rd` 0,986 ile en iyisi; neden ana model olarak o seçilmiyor?** Temiz veride en iyi. Ama 3. notebook'ta
gürültüye en hassas modelin de o olduğu görülecek. "En iyi model" sorusunun cevabı, modelin nerede kullanılacağına
bağlı.

**`bilstm_scans` neden bu kadar hızlı (0,0 dk)?** Yalnızca 4.889 eğitim penceresi var ve her dizi 8 adım. Diğer
modeller 42.561 örnek görüyor; `bilstm_sweeps` ise her örnekte 256 adım okuyor.

**Neden test tahminleri dosyaya yazılıyor?** Hata analizi için. Her tahmin satır numarasıyla birlikte
saklandığından, yanlış tahminler `segments.csv` ile birleştirilip uzaklığa, sinyal seviyesine ve kayda göre
incelenebilir.
