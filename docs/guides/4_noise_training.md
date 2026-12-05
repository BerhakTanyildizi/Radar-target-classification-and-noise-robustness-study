# 4 · Gürültüyle eğitim — `noise_training.ipynb`

> **Bu notebook ne yapar?** 3. notebook'ta bulunan kısayolu kırmak için dört modeli sıfırdan yeniden eğitir. Bu kez
> her epoch'ta eğitim segmentlerine **yeni, rastgele seviyede** gürültü eklenir. Sonra temiz veriyle eğitilmiş ve
> gürültüyle eğitilmiş sürümler aynı gürültülü test verisinde karşılaştırılır.
>
> **Ana sonuç:** 20 dB'de `cnn2d_rd`'nin macro-F1'i 0,441'den 0,946'ya çıkıyor. Bedeli, temiz veride en fazla
> 0,04'lük bir kayıp.

**Girdi:** `data/processed/`, `fmcw/checkpoints/<model>.pt` · **Çıktı:** `fmcw/checkpoints/<model>_noisy.pt`,
`fmcw/results/noise_training_*.csv` · **Süre:** yaklaşık 7 dakika (eğitim 5,5 dk)

Hücre numaraları yalnızca **kod hücrelerini** sayar.

---

## Fikir: modeli kısayoldan mahrum bırakmak

3. notebook'taki sorun şuydu: temiz eğitim verisinde gürültü tabanının yüksekliği sınıfı ele veriyordu (yüksek
taban = kuş). Model bu kolay ipucunu öğrendi.

Çözüm, eğitim verisini öyle değiştirmek ki **bu ipucu artık işe yaramasın**. Eğitimde her sınıf, her taban
yüksekliğinde görünürse, taban yüksekliği sınıf hakkında hiçbir şey söylemez. Model loss'u düşürmek için gerçek
ipuçlarına (gövde hızı, mikro-Doppler omuzları, tepenin şekli) yönelmek zorunda kalır.

Buna **veri artırma** (*data augmentation*) denir. Görüntü tanımada fotoğrafları döndürmek ya da parlaklığını
değiştirmek gibi, burada da her segmentin gürültülü kopyaları üretiliyor.

```text
Temiz eğitim:      Drone (taban −42)   Bird (taban −29)   Human (taban −47)   CR (taban −65)
                   → "taban yüksekse kuş" kuralı loss'u düşürür

Gürültülü eğitim:  Drone (taban −20 … −42)   Bird (−20 … −29)   Human (−20 … −47)   CR (−20 … −65)
                   → taban her sınıfta her yerde olabilir; kural işe yaramaz
```

---

## Kurulum

### Hücre 1 — Kütüphaneler

3. notebook'takiyle aynı; modeller `radar_models.py`'den (`rm`) geliyor.

### Hücre 2 — Hangi modeller, hangi gürültü?

```python
NOISY_MODELS = ["cnn1d_doppler", "cnn2d_stft", "cnn2d_rd", "bilstm_scans"]   # models to train again with noise
SNR_RANGE = (-5, 30)     # training noise: SNR drawn uniformly from this range [dB] ...
P_CLEAN = 0.25           # ... except for this share of the samples, which stay clean
```

- **Hangi modeller?** Her girdi türünden en iyi olanlar: 1D spektrum (`cnn1d_doppler`), spektrogram
  (`cnn2d_stft`), range-Doppler (`cnn2d_rd`) ve tarama dizisi (`bilstm_scans`). ResNet-20 çıkarıldı; aynı
  spektrogramı okuyor ve 17 kat daha yavaş.
- **`SNR_RANGE = (-5, 30)`:** her segmentin SNR'ı −5 ile 30 dB arasında **eşit olasılıkla** seçilir. Bu aralık,
  test seviyelerinin hepsini kapsıyor.
- **`P_CLEAN = 0.25`:** segmentlerin dörtte biri hiç gürültü almaz. **Neden?** Model yalnızca gürültülü veri
  görseydi temiz veride kötüleşebilirdi. Temiz örnekler, temiz veri performansını korumak için tutuluyor.

---

## 1. Veri

### Hücre 3 — Dosyaları açmak

Etiketler, küme bilgisi, ham I/Q dosyası (`mmap_mode="r"`, yani henüz belleğe alınmadan) ve tarama pencereleri
yükleniyor.

### Hücre 4 — Her küme için ham sinyal, etiket ve pencereler

```python
def split_data(split):
    rows = np.flatnonzero((row_split == split) & (labels >= 0))
    position = np.full(len(meta), -1)
    position[rows] = np.arange(len(rows))
    first = windows[:, 0]
    win = position[windows[(row_split[first] == split) & (labels[first] >= 0)]]
    assert (win >= 0).all()
    return {"x": iq[rows], "y": labels[rows], "windows": win, "y_windows": labels[rows][win[:, 0]]}
```

**Neden ham sinyal belleğe alınıyor?** 2. notebook hazır spektrumları (`doppler.npy` vb.) okuyordu. Ama burada
gürültü, gerçek bir alıcıdaki gibi FFT'den **önce** eklenmeli ve her epoch'ta yeni gürültü gerekiyor. Bu yüzden
her epoch'ta girdiler ham sinyalden yeniden hesaplanıyor. Üç kümenin ham sinyali toplam ~0,8 GB.

`position` dizisi, 3. notebook'taki çeviri tablosunun aynısı: pencerelerin bütün veri setindeki satır numaralarını
o kümenin kendi dizisindeki konumlara çevirir.

| | train | val | test |
|---|---:|---:|---:|
| Segment | 42.561 | 17.133 | 16.050 |
| Pencere | 4.889 | 2.036 | 1.891 |

---

## 2. Rastgele gürültülü girdiler

### Hücre 5 — Segmentten model girdisine

```python
SEGMENT_INPUTS = {       # input name: complex segments (n, 5, 256) -> model input, scaled as in training
    "doppler":       lambda b: zscore(ru.doppler_profile(b), **NORM["doppler"]),
    "spectrogram":   lambda b: zscore(ru.spectrogram(b), **NORM["spectrogram"])[:, None],
    "range_doppler": lambda b: zscore(ru.range_doppler(b), **NORM["range_doppler"])[:, None],
    "scan_sequence": lambda b: zscore(ru.doppler_profile(b)[:, 0], **NORM["doppler"]),   # one scan per segment
    ...
}
```

Her girdi türü için "karmaşık segment → ölçeklenmiş model girdisi" fonksiyonu. 1. notebook'taki dışa aktarma ve
2. notebook'taki z-score adımları tek fonksiyonda birleşiyor. `scan_sequence` için burada yalnızca segment başına
bir Doppler profili hesaplanıyor; 8'li pencerelere dizme bir sonraki hücrede yapılıyor.

> **Normalizasyon istatistikleri değişmiyor:** gürültüyle eğitimde bile z-score için 1. notebook'ta **temiz**
> train verisinden hesaplanan ortalama ve std kullanılıyor. Böylece temiz ve gürültülü modeller aynı ölçeği
> görüyor ve test girdileri her iki sürüm için de birebir aynı.

### Hücre 6 — Gürültü ekleyip girdi üretmek

```python
def noisy_input(input_name, data, rng, batch_size=4096):
    per_window = input_name == "scan_sequence"
    n = len(data["windows"]) if per_window else len(data["x"])
    snr = rng.uniform(*SNR_RANGE, size=n)
    snr[rng.random(n) < P_CLEAN] = np.inf                   # inf dB = no noise added
    if per_window:                                          # spread each window's SNR over its 8 segments
        snr_segments = np.full(len(data["x"]), np.inf)
        snr_segments[data["windows"]] = snr[:, None]
        snr = snr_segments
    noisy = np.empty_like(data["x"])
    for i in range(0, len(noisy), batch_size):
        noisy[i:i + batch_size] = ru.add_awgn(data["x"][i:i + batch_size], snr[i:i + batch_size, None, None], rng)
    return make_input(input_name, data, noisy)
```

Satır satır:

1. `rng.uniform(-5, 30)`: her örneğe kendi SNR'ı. Bir batch'te 2 dB'lik bir drone ile 27 dB'lik bir kuş yan
   yana olabilir.
2. **`np.inf` hilesi:** örneklerin %25'ine SNR = sonsuz verilir. `add_awgn` içinde gürültünün std'si
   `√(güç / 10^(SNR/10) / 2)`. SNR sonsuz olunca payda sonsuz, std **tam 0** olur ve sinyale hiçbir şey eklenmez.
   Böylece "temiz kalsın" durumu için ayrı bir `if` yazmaya gerek kalmıyor; aynı kod her iki durumu da işliyor.
3. **Pencere başına tek SNR:** `bilstm_scans` için SNR segment başına değil **pencere başına** seçilir ve
   penceredeki 8 segmentin hepsine aynı değer yazılır (`snr[:, None]` her pencerenin SNR'ını 8 konuma yayar).
   **Neden?** Gerçekte ardışık 8 tarama aynı hedeften, aynı uzaklıktan, 0,8 saniye içinde gelir; SNR'ları da
   benzerdir. Her taramaya ayrı SNR verilseydi model "8 taramadan en temizine bak" gibi gerçekte olmayan bir taktik
   öğrenebilirdi.
4. `snr[..., None, None]`: SNR dizisini `(n,)` → `(n, 1, 1)` yapar. `add_awgn` bunu `(n, 5, 256)`'lık sinyalle
   eşleştirip (*broadcasting*) her segmente kendi seviyesini uygular.
5. **4.096'lık parçalar:** 42.561 segmentin hepsi için aynı anda rastgele sayı üretmek birkaç GB geçici bellek
   isterdi. Parça parça çalışmak belleği sınırlı tutuyor.
6. `make_input`: gürültülü segmentlerden model girdisini kurar. `scan_sequence` için pencereleri de dizer.

---

## 3. Eğitim

### Eğitim kuralları (markdown hücresi)

2. notebook'taki eğitimle aynı (sınıf ağırlıklı loss, AdamW, öğrenme oranı düşürme, erken durdurma). İki fark var:

- **Train kümesi her epoch'ta yeni gürültü alır.** Model aynı gürültülü örneği hiç iki kez görmez; gürültü
  desenini ezberleyemez.
- **Validation kümesi bir kez gürültülenir ve sabit kalır.** Validation skoru epoch'tan epoch'a yalnızca model
  değiştiği için değişsin, "bu sefer gürültü daha kolay geldi" şansından değil.

### Hücre 7 — Ayarlar

```python
EPOCHS = 50
PATIENCE = 8
```

2. notebook'a göre biraz daha uzun (40 → 50) ve sabırlı (6 → 8). Her epoch yeni gürültü getirdiği için
validation skoru daha dalgalı; erken durdurmanın tek kötü epoch'a aldanmaması için daha fazla bekleme payı
gerekiyor.

### Hücre 8 — Batch'ler CPU'dan GPU'ya

```python
def batches(x, y, batch_size=BATCH_SIZE):
    order = torch.randperm(len(x)).numpy()
    for i in range(0, len(x), batch_size):
        idx = order[i:i + batch_size]
        if len(idx) > 1:
            yield torch.from_numpy(x[idx]).to(DEVICE), torch.from_numpy(y[idx]).to(DEVICE)
```

2. notebook'ta bütün küme bir kez GPU'ya taşınıyordu. Burada veri **CPU'da** (numpy) duruyor ve her batch ayrı
ayrı GPU'ya gönderiliyor. **Neden?** Eğitim verisi her epoch'ta CPU'da yeniden hesaplanıyor; her seferinde
bütün kümeyi GPU'ya kopyalamak hem gereksiz hem de bellek riskli. 3. notebook'taki bellek sorunundan çıkan ders de
bu yöndeydi.

### Hücre 9 — Bir epoch ve ağırlıklı loss

`train_epoch` 2. notebook'takinin aynısı. `weighted_loss`, sınıf ağırlıklarını train etiketlerinden aynı formülle
(`N / (K · N_sınıf)`) hesaplıyor. `bilstm_scans` için pencere etiketleri kullanılıyor, çünkü o model pencere
sayıyor (4.889 pencere: 3.860 / 360 / 392 / 277).

### Hücre 10 — `train_with_noise`

```python
rng = np.random.default_rng(SEED)
x_va, y_va = noisy_input(input_name, DATA["val"], np.random.default_rng(SEED + 1))   # fixed noisy val split
torch.manual_seed(SEED)
model = build().to(DEVICE)
...
for epoch in range(1, EPOCHS + 1):
    x_tr, y_tr = noisy_input(input_name, DATA["train"], rng)          # new noise every epoch
    loss = train_epoch(model, x_tr, y_tr, loss_fn, optimizer)
    val_f1 = f1_score(y_va, predict(model, x_va), average="macro")
```

- **İki ayrı rastgele üreteç:** `rng` (SEED) eğitim gürültüsünü, `SEED + 1` validation gürültüsünü üretir.
  Validation bir kez, döngüden **önce** gürültülenir.
- `rng` döngü boyunca kullanılmaya devam eder; her çağrıda kaldığı yerden devam ettiği için her epoch farklı
  gürültü alır. Ama her çalıştırmada aynı sıra tekrarlandığı için sonuç yeniden üretilebilir.
- `torch.manual_seed(SEED)`: başlangıç ağırlıkları 2. notebook'taki temiz modelle **aynı**. İki sürüm arasındaki
  tek fark eğitim verisi.
- Model **sıfırdan** eğitiliyor; temiz modelden devam edilmiyor. Böylece kısayolu baştan hiç öğrenmemiş oluyor.

---

## 4. Eğitim

### Hücre 11 — Dört modeli eğitmek

```python
torch.save(noisy_models[name].state_dict(), CKPT_DIR / f"{name}_noisy.pt")
```

Her model, temiz sürümün yanına `_noisy.pt` ekiyle kaydediliyor; temiz ağırlıklar silinmiyor.

```text
cnn1d_doppler  | 19 epochs | best noisy-val macro-F1 0.875 | 1.3 min
cnn2d_stft     | 12 epochs | best noisy-val macro-F1 0.837 | 2.2 min
cnn2d_rd       | 16 epochs | best noisy-val macro-F1 0.850 | 1.2 min
bilstm_scans   | 14 epochs | best noisy-val macro-F1 0.903 | 0.8 min
```

> **Validation skorları neden 0,97'den 0,85–0,90'a düştü?** Artık validation kümesi gürültülü: örneklerin önemli
> bir kısmı 0 dB'nin altında ve bunların bir kısmını hiçbir model ayıramaz. Bu skorlar −5 ile 30 dB arasındaki
> bütün seviyelerin ortalaması gibi; 2. notebook'taki temiz validation skorlarıyla doğrudan karşılaştırılamaz.
>
> **Neden daha yavaş?** `cnn1d_doppler` temizken 0,2 dakikada eğitiliyordu, şimdi 1,3. Sürenin çoğu, her epoch'ta
> 42.561 segmente gürültü ekleyip FFT'leri yeniden hesaplamaya gidiyor.

### Hücre 12 — Öğrenme eğrileri

![Gürültüyle eğitimde loss ve gürültülü validation macro-F1](../figures/noise_training_curves.png)

- **Loss sıfıra inmiyor** (0,13–0,23'te kalıyor). Temiz eğitimde 0,01–0,04'e iniyordu. Bunun iki sebebi var:
  model aynı örneği iki kez görmediği için ezberleyemiyor, ve çok gürültülü örneklerin bir kısmı gerçekten
  ayırt edilemez. Bu, sağlıklı bir işaret.
- **Validation eğrileri daha dalgalı.** `bilstm_scans` 6. epoch'ta 0,903'e sıçrayıp 7.'de 0,736'ya düşüyor.
  Validation kümesi küçük (2.036 pencere), bu yüzden oynama fazla.
- **`cnn2d_stft`'nin en iyi epoch'u 4.** Sonraki 8 epoch'ta bu skor geçilemedi ve eğitim 12. epoch'ta bitti.
  Eğri hâlâ yükseliyordu (12. epoch'ta 0,831). Olası bir açıklama: 4. epoch'taki 0,837 şanslı bir zirveydi ve model
  erken bir hâlinde seçildi. Bu, aşağıda `cnn2d_stft`'nin temiz veride neden en çok kaybettiğini kısmen açıklayabilir.

---

## 5. Temiz eğitilmiş ve gürültüyle eğitilmiş sürümlerin karşılaştırılması

### Hücre 13 — Temiz modelleri yüklemek

```python
VERSIONS = {"clean": clean_models, "with noise": noisy_models}   # training data: models
```

Dört modelin 2. notebook'ta eğitilmiş temiz sürümleri yükleniyor. `VERSIONS` sözlüğünün anahtarları **eğitim
verisini** anlatıyor: "clean" = temiz veriyle eğitilmiş, "with noise" = gürültüyle eğitilmiş.

### Hücre 14 — Test taraması

```python
for snr, level in zip(SNR_LEVELS, LEVEL_NAMES):
    x = test["x"] if snr is None else ru.add_awgn(test["x"], snr, np.random.default_rng(SEED))
    for name in NOISY_MODELS:
        x_in, y = make_input(rm.MODELS[name][1], test, x)
        for training, models in VERSIONS.items():
            pred = predict(models[name], x_in)
```

Her seviyede test sinyaline gürültü **bir kez** ekleniyor; her model için girdi **bir kez** üretiliyor ve iki sürüm
**aynı girdiyi** görüyor. Gürültü 3. notebook'takiyle birebir aynı şekilde üretiliyor (aynı tohum, bütün test dizisi
tek seferde).

### Hücre 15 — Kontrol

```python
assert np.allclose(earlier.loc[here.index], here, atol=0.005), "noise or inputs differ from noise_robustness.ipynb"
```

**Çıktı:** `clean-trained scores match noise_robustness.ipynb`

Temiz eğitilmiş modellerin burada aldığı skorlar, 3. notebook'taki skorlarla bütün seviyelerde aynı. Bu, test
gürültüsünün ve girdi üretiminin iki notebook'ta birebir aynı olduğunu kanıtlıyor. Dolayısıyla aşağıdaki farkların
tamamı **eğitim yönteminden** geliyor.

---

### Hücre 16 — Önce ve sonra: macro-F1

| Model | Eğitim | clean | 30 dB | 20 dB | 10 dB | 5 dB | 0 dB | −5 dB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| cnn1d_doppler | temiz | 0,951 | 0,934 | 0,675 | 0,501 | 0,424 | 0,332 | 0,307 |
| | **gürültülü** | **0,958** | **0,956** | **0,953** | **0,899** | **0,804** | **0,696** | **0,562** |
| cnn2d_rd | temiz | **0,986** | 0,824 | 0,441 | 0,375 | 0,309 | 0,214 | 0,119 |
| | **gürültülü** | 0,955 | **0,954** | **0,946** | **0,859** | **0,756** | **0,650** | **0,492** |
| cnn2d_stft | temiz | **0,948** | 0,844 | 0,541 | 0,383 | 0,303 | 0,261 | 0,250 |
| | **gürültülü** | 0,907 | **0,906** | **0,898** | **0,825** | **0,749** | **0,659** | **0,394** |
| bilstm_scans | temiz | 0,965 | 0,968 | 0,927 | 0,597 | 0,299 | 0,284 | 0,265 |
| | **gürültülü** | 0,963 | 0,963 | **0,957** | **0,894** | **0,847** | **0,657** | **0,405** |

**Kazanç (gürültülü − temiz), macro-F1 puanı olarak:**

| Model | clean | 20 dB | 10 dB | 0 dB |
|---|---:|---:|---:|---:|
| cnn1d_doppler | +0,007 | +0,278 | +0,398 | +0,364 |
| cnn2d_rd | −0,031 | **+0,505** | **+0,484** | **+0,436** |
| cnn2d_stft | −0,041 | +0,357 | +0,442 | +0,398 |
| bilstm_scans | −0,002 | +0,030 | +0,297 | +0,373 |

### Hücre 17 — Grafik

![Temiz ve gürültüyle eğitilmiş sürümler, seviye seviye](../figures/noise_training.png)

Her panel bir model. **Mavi:** temiz veriyle eğitilmiş sürüm, **turuncu:** gürültüyle eğitilmiş sürüm. İki eğri
arasındaki açıklık, gürültüyle eğitimin kazancı.

> **Yorum:**
> - **Büyük resim:** Temiz eğitilmiş modellerin uçurumdan düşer gibi çöktüğü 20 dB, gürültüyle eğitilmiş
>   modellerde neredeyse temiz veri kadar iyi. 10 dB'de bile dört model de 0,82–0,90 arasında.
> - **En büyük kurtarış `cnn2d_rd`'de:** 20 dB'de 0,441 → 0,946. 3. notebook'ta en hassas model oydu; demek ki
>   kırılganlığı mimarisinden değil, öğrendiği kısayoldan geliyordu.
> - **En dengeli model `cnn1d_doppler`:** temiz veride hiç kaybetmiyor, hatta biraz kazanıyor (0,951 → 0,958) ve
>   her gürültü seviyesinde en iyi ya da en iyiye yakın. Burada gürültü ayrıca bir düzenlileştirici
>   (*regularizer*) gibi çalışıyor: model ayrıntılara değil sağlam desenlere yaslanmayı öğreniyor.
> - **Bedel:** `cnn2d_rd` ve `cnn2d_stft` temiz veride 0,03–0,04 kaybediyor. Temiz veride ilk sıradaki
>   `cnn2d_rd` artık ilk sırada değil. Bu, kısayolun temiz veride gerçekten "işe yarayan" bir bilgi olduğunu
>   gösteriyor; o bilgiden vazgeçmenin bir maliyeti var.
> - **Fiziksel sınır:** −5 dB'de en iyi model bile 0,56'da. Mikro-Doppler omuzları tabanın altında kaldığında
>   hiçbir eğitim yöntemi kaybolan bilgiyi geri getiremez.

### Hücre 18 — Sınıf bazında recall

Asıl soru: gürültüyle eğitilen modeller Human ve CR'yi Bird'e göndermeyi bıraktı mı?

**20 dB'de recall, temiz eğitilmiş → gürültüyle eğitilmiş:**

| Model | Drone | Bird | Human | CR |
|---|---|---|---|---|
| cnn1d_doppler | 0,97 → 0,98 | 0,94 → 0,92 | 0,76 → **0,99** | 0,10 → **0,99** |
| cnn2d_rd | 1,00 → 0,99 | 0,99 → 0,91 | 0,08 → **0,94** | 0,00 → **0,99** |
| cnn2d_stft | 0,99 → 0,96 | 0,98 → 0,83 | 0,35 → **0,98** | 0,01 → **0,94** |
| bilstm_scans | 0,99 → 0,99 | 0,97 → 0,90 | 1,00 → 0,99 | 0,72 → **1,00** |

Evet: 20 dB'de neredeyse hiç bulunamayan CR ve Human, artık %94–99 oranında bulunuyor.

**Ama bir bedel var: Bird recall'u temiz veride bile düşüyor.**

| Model | Temiz veride Bird recall (temiz eğitim → gürültülü eğitim) |
|---|---|
| cnn2d_rd | 0,97 → 0,90 |
| cnn2d_stft | 0,96 → 0,83 |
| bilstm_scans | 0,97 → 0,90 |
| cnn1d_doppler | 0,94 → 0,92 |

> **Neden?** Kuşları tanımanın en kolay yolu "yüksek taban" ipucuydu. Gürültüyle eğitim bu ipucunu geçersiz
> kıldı. Artık model kuşu sinyalin kendisinden (belirli bir hızda giden gövde çizgisi, zayıf kanat modülasyonu)
> tanımak zorunda. Ama kuş zaten zayıf bir hedef ve mikro-Doppler'ının büyük kısmı gürültüye gömülü. Kısayol
> olmadan kuş, gerçekte olduğu kadar zor bir sınıf.
>
> Bu aslında modelin **daha dürüst** hâle geldiğinin işareti: temiz eğitilmiş modelin Bird recall'u kısmen
> "kuşu tanımaktan" değil, "zayıf sinyali tanımaktan" geliyordu.

**0 dB'de dikkat çeken bir istisna:** gürültüyle eğitilmiş `bilstm_scans`'in macro-F1'i 0,657 ama Bird recall'u
0,39, CR recall'u 0,28. Ortalama iyi görünse de bu model çok gürültülü ortamda iki sınıfta zayıf. Macro-F1'in tek
başına yetmediği, sınıf bazında bakmanın gerektiği bir örnek.

### Hücre 19 — Karmaşıklık matrisleri: `cnn2d_rd`

```python
CM_MODEL = "cnn2d_rd" if "cnn2d_rd" in NOISY_MODELS else NOISY_MODELS[0]
```

`CM_MODEL` başka bir modelle değiştirilebilir; `cnn2d_rd` listede yoksa ilk model seçilir.

![cnn2d_rd: temiz eğitilmiş (üst) ve gürültüyle eğitilmiş (alt), üç seviyede](../figures/confusion_cnn2d_rd.png)

**Üst sıra (temiz eğitim):** 10 dB'de Bird sütunu doluyor (Bird, Human ve CR'nin %96–99'u → Bird). 0 dB'de
drone'ların bile yarısından fazlası Bird.

**Alt sıra (gürültülü eğitim):**

| | Drone | Bird | Human | CR |
|---|---:|---:|---:|---:|
| 10 dB köşegeni | 0,96 | 0,86 | 0,87 | 0,99 |
| 0 dB köşegeni | 0,85 | 0,70 | 0,71 | 0,86 |

> **Hataların doğası değişti.** 0 dB'de bile köşegen belirgin. Kalan hatalar artık tek bir sütuna yığılmıyor,
> fiziksel olarak **benzer** sınıflar arasında dağılıyor: Human → Bird %21, Bird → Drone %17, Bird → Human %11.
> Yavaş hareket eden, zayıf ve kol-kanat gibi parçaları olan hedefler birbirine karışıyor. Bu, bir insanın da
> yapabileceği türden "makul" hatalar. Kısayolun gittiğinin en açık kanıtı bu tablo.

---

## Sonraki adımlar (markdown hücresi)

- **Hata analizi:** `predictions[model, eğitim, seviye]` her test örneğinin gerçek ve tahmin edilen sınıfını
  tutuyor. Bunu `segments.csv` ile birleştirip düşük SNR'da hâlâ hangi alt türlerin ve uzaklıkların başarısız
  olduğuna bakılabilir.
- **Demo:** bir `_noisy.pt` modelini yükleyip bir test segmenti seçmek, bir kaydırıcıyla gürültü ekleyip
  spektrogramı ve sınıf olasılıklarını canlı göstermek.

---

## Bu notebook'tan çıkanlar

1. **Kısayol eğitimle kırılabiliyor.** Eğitim verisine rastgele seviyede gürültü eklemek, taban yüksekliğini
   sınıftan bağımsız hâle getiriyor ve model gerçek sinyal özelliklerine yöneliyor.
2. **Kazanç çok büyük, bedel küçük:** 20 dB'de üç modelde +0,28 ile +0,51 macro-F1 (`bilstm_scans` 20 dB'de
   zaten dayanıklıydı: +0,03; onun kazancı 10 dB'den sonra geliyor). Temiz veride kayıp en fazla −0,04.
3. **En iyi denge `cnn1d_doppler`'da:** küçük, hızlı, temiz veride kayıpsız ve her seviyede en iyilerden.
4. **Bird bu yöntemin en çok zorladığı sınıf:** kısayol gidince, kuşun zayıf bir hedef olduğu gerçeği ortaya çıkıyor.
5. **Çok yüksek gürültüde (−5 dB) fiziksel bir sınır var.** Kaybolan mikro-Doppler'ı hiçbir eğitim geri getiremez.

## Sınırlamalar

- **Eğitim ve test gürültüsü aynı türden:** ikisi de beyaz Gauss gürültüsü ve test seviyeleri eğitim aralığının
  içinde. Gerçek dünyadaki bozucular (yağmur yankısı, diğer radarlardan girişim, çok yollu yansıma) beyaz değildir.
  Bu sonuçlar o tür bozuculara karşı dayanıklılığı garanti etmez.
- **Az sayıda test kaydı:** Human ve CR için testte ikişer kayıt var; sınıf bazındaki recall değerleri birkaç
  uçuşa dayanıyor.
- **Tek bir eğitim çalıştırması:** her model bir kez (tek tohumla) eğitildi. Farklı tohumlarla tekrarlanırsa
  0,01–0,03'lük farkların bir kısmı değişebilir.

## Sorulabilecek sorular

**Neden temiz modelden devam edilmedi (*fine-tuning*), sıfırdan eğitildi?** Temiz model kısayolu zaten öğrenmiş
durumda. Devam etmek daha hızlı olabilirdi, ama sonucun kısayolun kırılmasından mı yoksa başlangıç noktasından
mı geldiği karışırdı. Sıfırdan eğitince iki sürüm arasındaki tek fark eğitim verisi oluyor.

**Gürültüyü neden her epoch'ta yeniden ekliyoruz, bir kez ekleyip saklamıyoruz?** Bir kez eklenen gürültü
sabit bir veri setine dönüşür ve model o gürültü desenini de ezberleyebilir. Her epoch yeni gürültü, modeli
sinyalin kendisine odaklanmaya zorlar. Ayrıca her epoch'ta her segment yeni bir SNR alır: 19 epoch'luk bir eğitimde
bir segment ortalama 14 kez farklı gürültü seviyelerinde, 5 kez de temiz olarak görülür.

**`P_CLEAN = 0,25` ve `(−5, 30)` nasıl seçildi?** Deneme yanılmayla değil, mantıkla: aralık test seviyelerinin
hepsini kapsıyor, temiz payı da temiz performansı korumaya yetecek kadar. Bu değerler üzerinde bir arama
yapılmadı; farklı değerlerle (ör. daha dar bir aralık, daha fazla temiz örnek) Bird kaybı azaltılabilir mi, açık
bir soru.

**Gerçek bir sistemde hangi model kullanılmalı?** Bu deneylere göre gürültüyle eğitilmiş `cnn1d_doppler`: 138 bin
parametre, temiz veride 0,958, 10 dB'de 0,899. Hedefi birkaç tarama boyunca izleme imkânı varsa gürültüyle
eğitilmiş `bilstm_scans` de güçlü bir aday (10 dB'de 0,894, 5 dB'de 0,847).
