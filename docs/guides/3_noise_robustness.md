# 3 · Gürültü dayanıklılığı — `noise_robustness.ipynb`

> **Bu notebook ne yapar?** Test segmentlerine artan seviyelerde beyaz gürültü ekler, her model girdisini bu
> gürültülü sinyalden yeniden üretir ve 2. notebook'ta eğitilen modelleri **hiç yeniden eğitmeden** ölçer.
>
> **Ana bulgu:** Temiz veride 0,95–0,99 alan modeller, 20 dB gibi hâlâ "temiz" sayılabilecek bir seviyede yarı
> yarıya çöküyor ve hemen her şeye **"Bird"** demeye başlıyor. Sebebi, modellerin eğitim sırasında farkında
> olmadan bir **kısayol** öğrenmiş olması: spektrumun gürültü tabanının yüksekliği.

**Girdi:** `data/processed/`, `fmcw/checkpoints/` · **Çıktı:** `fmcw/results/noise_results.csv`,
`noise_macro_f1.csv` · **Süre:** yaklaşık 1 dakika

Hücre numaraları yalnızca **kod hücrelerini** sayar.

---

## Neden gürültü testi?

2. notebook'taki test segmentleri, laboratuvar koşullarına yakın kayıtlardan geliyor: hedefler çoğunlukla
yakın ve sinyal güçlü. Gerçek kullanımda hedef daha uzakta, hava yağmurlu ya da hedef daha küçük olabilir.
Bu durumların ortak sonucu, alınan yankının alıcı gürültüsüne göre zayıflamasıdır. Burada bu durum yapay olarak
canlandırılıyor: sinyale bilinen miktarda gürültü eklenip modelin ne zaman ve **nasıl** bozulduğuna bakılıyor.

**SNR seviyeleri ne demek?**

| Seviye | Gürültü gücü, segment gücüne göre | Sezgisel karşılığı |
|---|---|---|
| clean | hiç gürültü eklenmez | Orijinal kayıt |
| 30 dB | 1.000 kat zayıf | Neredeyse fark edilmez |
| 20 dB | 100 kat zayıf | Hafif gürültü |
| 10 dB | 10 kat zayıf | Belirgin gürültü |
| 5 dB | ~3 kat zayıf | Ağır gürültü |
| 0 dB | eşit | Gürültü sinyal kadar güçlü |
| −5 dB | ~3 kat **güçlü** | Sinyal gürültünün altında |

---

## Kurulum

### Hücre 1 — Kütüphaneler

2. notebook'tan farklı olarak model sınıfları burada yeniden yazılmıyor, `radar_models.py` dosyasından
`rm` adıyla içeri alınıyor. Böylece eğitimde kullanılan mimariyle birebir aynı kod kullanılıyor.

### Hücre 2 — Gürültü seviyeleri

```python
SNR_LEVELS = [None, 30, 20, 10, 5, 0, -5]          # None = clean (nothing added); the others in dB
LEVEL_NAMES = ["clean" if s is None else f"{s} dB" for s in SNR_LEVELS]
```

`None`, "gürültü ekleme" anlamına geliyor. Bu temiz seviye bir kontrol noktası: sonuçlar 2. notebook'takilerle
birebir aynı çıkmalı (hücre 10).

---

## 1. Test verisi

### Hücre 3 — Yalnızca test segmentleri

```python
test_rows = np.flatnonzero((row_split == "test") & (labels >= 0))
iq_test = np.load(DATA_DIR / "iq.npy", mmap_mode="r")[test_rows]      # (n, 5, 256) complex64, read into RAM
y_test = labels[test_rows]
```

Yalnızca test kümesinin ham karmaşık sinyali (16.050 segment) belleğe alınır. **Neden spektrogram ya da
Doppler dosyaları değil de ham sinyal?** Gürültü, gerçek bir alıcıda olduğu gibi FFT'den **önce** eklenmeli.
Hazır spektrogramın üzerine gürültü eklemek fiziksel olarak anlamsız olurdu.

### Hücre 4 — Tarama pencerelerini yeni numaralara çevirmek

```python
position = np.full(len(meta), -1)
position[test_rows] = np.arange(len(test_rows))
test_windows = position[windows[in_test]]
assert (test_windows >= 0).all()
```

**Sorun:** `windows8.npy`, segmentlerin bütün veri setindeki satır numaralarını tutuyor (0–75.743). Ama
`iq_test` yalnızca test segmentlerini içeriyor ve onları 0'dan 16.049'a yeniden numaralıyor.

**Çözüm:** `position` bir çeviri tablosu. Örneğin 50.000. satır test kümesinin 7.000. elemanıysa
`position[50000] = 7000`. Test dışındaki satırlar −1 kalır. `assert` satırı, test pencerelerinin hiçbirinin test
dışı bir segmente işaret etmediğini doğrular.

**Çıktı:** 1.891 test penceresi (2. notebook'takiyle aynı).

---

## 2. Eğitilmiş modeller

### Hücre 5 — Ağırlıkları yüklemek

```python
for name, (build, input_name) in rm.MODELS.items():
    model = build().to(DEVICE)
    model.load_state_dict(torch.load(CKPT_DIR / f"{name}.pt", map_location=DEVICE))
    nets[name] = model.eval()
```

Her model önce boş olarak kurulur, sonra `checkpoints/` içindeki eğitilmiş ağırlıklar yüklenir. `.eval()`
dropout'u kapatır ve BatchNorm'un eğitimde öğrendiği istatistikleri kullanmasını sağlar. **Burada hiçbir model
eğitilmez**; yalnızca ölçülür.

### Hücre 6 — Gradient boosting'i yeniden kurmak

```python
hgb = HistGradientBoostingClassifier(class_weight="balanced", random_state=SEED)
hgb.fit(zscore(features[train], **FEATURE_NORM), labels[train])
RUNS = {"hgb_features": (hgb, "features")}
RUNS.update({name: (nets[name], input_name) for name, (_, input_name) in rm.MODELS.items()})
```

HGB 2. notebook'ta dosyaya kaydedilmemişti. Aynı veri ve aynı `random_state` ile yeniden eğitilince **aynı model**
çıkar (2 saniye sürüyor). Hücre 10'daki kontrol bunu doğruluyor. `RUNS`, ölçülecek 9 modeli ve okudukları girdiyi
tek bir sözlükte topluyor.

---

## 3. Gürültülü sinyalden girdiler

### Hücre 7 — `build_inputs`

```python
def build_inputs(x):
    doppler = ru.apply_batched(ru.doppler_profile, x)
    iq = ru.apply_batched(ru.iq_channels, x)
    return {
        "features":      zscore(ru.apply_batched(ru.physical_features, x), **FEATURE_NORM),
        "doppler":       zscore(doppler, **NORM["doppler"]),
        "iq":            iq,
        ...
        "scan_sequence": zscore(doppler[:, 0], **NORM["doppler"])[test_windows],
    }
```

Bu fonksiyon, 1. notebook'un dışa aktarma adımını küçük ölçekte tekrarlar: aynı `ru` fonksiyonları, aynı train
ortalaması ve std'si. Sinyalin gidişatı:

```text
ham I/Q  ──►  + gürültü  ──►  RMS normalizasyonu  ──►  FFT  ──►  dB  ──►  z-score (train ist.)  ──►  model
```

**Önemli ayrıntı:** z-score için **eğitimdeki** ortalama ve std kullanılıyor; gürültülü verinin kendi
istatistikleri değil. Gerçek kullanımda da model yalnızca eğitimde öğrendiği ölçeği bilir. Gürültülü veriye göre
yeniden ölçeklemek, gürültünün etkisini yapay olarak gizlerdi.

> Her model aynı gürültülü sinyalden üretilmiş girdiyi görüyor. Yani öznitelik modeli ile range-Doppler modeli
> **aynı** bozulmuş ölçümle sınanıyor; karşılaştırma adil.

### Hücre 8 — Tahmin ve skorlama

```python
@torch.no_grad()
def predict(model, x, batch_size=256):
    if not isinstance(model, nn.Module):                # the gradient-boosting baseline
        return model.predict(x)
    batches = (torch.from_numpy(x[i:i + batch_size]).to(DEVICE) for i in range(0, len(x), batch_size))
    return torch.cat([model(xb).argmax(1).cpu() for xb in batches]).numpy()
```

- `isinstance(...)`: model bir sinir ağı değilse (HGB) scikit-learn'ün kendi `predict` fonksiyonu kullanılır.
- **Batch'ler GPU'ya tek tek gönderilir.** İlk denemede bütün test kümesi tek seferde GPU'ya taşınıyordu ve
  bellek yetmedi: açık kalan başka bir notebook çekirdeği ekran kartında 5,7 GB tutuyordu. Batch batch çalışmak
  bellek kullanımını küçük ve sabit tutuyor.
- `score_all`: her model için macro-F1, accuracy ve her sınıfın recall'unu hesaplar. Tahminler
  `predictions[model, seviye]` sözlüğünde saklanır; karmaşıklık matrisleri bunlardan çizilecek.

---

## 4. Gürültü taraması

### Gürültü nasıl ekleniyor? (markdown hücresi)

```python
def add_awgn(x, snr_db, rng):
    p_signal = np.mean(np.abs(x) ** 2, axis=(-2, -1), keepdims=True)    # her segmentin kendi gücü
    sigma = np.sqrt(p_signal / 10 ** (snr_db / 10) / 2)
    noise = rng.standard_normal(x.shape) + 1j * rng.standard_normal(x.shape)
    return (x + sigma * noise).astype(np.complex64)
```

- Gürültü **her segmentin kendi gücüne göre** ayarlanır. Güçlü bir CR ile zayıf bir kuş, aynı seviyede aynı oranda
  bozulur. Böylece "zayıf hedef zaten zor" etkisi karışmaz; yalnızca gürültünün etkisi ölçülür.
- `/ 2`: karmaşık gürültünün gücü gerçek ve sanal kısım arasında eşit paylaşılır.

İki uyarı:

- Kayıtlar zaten bir miktar alıcı gürültüsü içeriyor; gerçek SNR, yazılan seviyeden biraz düşük.
- Segment gücü 5 hücrenin ortalaması. Hedef çoğunlukla merkez hücrede olduğu için o hücredeki SNR biraz daha
  yüksek, kenar hücrelerdeki çok daha düşük. Bu ayrıntı, aşağıda `cnn2d_rd`'nin neden en hassas model olduğunu
  açıklıyor.

### Hücre 9 — Tarama döngüsü

```python
for snr, level in zip(SNR_LEVELS, LEVEL_NAMES):
    x = iq_test if snr is None else ru.add_awgn(iq_test, snr, np.random.default_rng(SEED))
    records += score_all(build_inputs(x), level)
```

**`np.random.default_rng(SEED)` neden her seviyede yeniden kuruluyor?** Her seviyede rastgele sayı üreteci aynı
yerden başlar ve **aynı gürültü desenini** üretir; değişen yalnızca desenin büyüklüğüdür. Böylece 10 dB ile 5 dB
arasındaki fark "başka rastgele sayılar çıktı" şansından değil, yalnızca gürültü seviyesinden gelir. Ayrıca 9 modelin
hepsi aynı gürültülü örneklerle sınanır.

**Çıktı:**

```text
 clean | best: cnn2d_rd (0.986)      | worst: 0.552
 30 dB | best: bilstm_scans (0.968)  | worst: 0.554
 20 dB | best: bilstm_scans (0.927)  | worst: 0.441
 10 dB | best: bilstm_scans (0.597)  | worst: 0.292
  5 dB | best: cnn1d_doppler (0.424) | worst: 0.159
  0 dB | best: cnn1d_doppler (0.332) | worst: 0.065
 -5 dB | best: cnn1d_doppler (0.307) | worst: 0.041
```

Temizken en iyi olan `cnn2d_rd`, 30 dB'den itibaren liderliği kaybediyor. 10 dB'de en iyi model bile 0,60'ın
altında.

### Hücre 10 — Kontrol: temiz seviye 2. notebook'u tekrarlıyor mu?

| Model | models.ipynb | burada yeniden |
|---|---:|---:|
| hgb_features | 0,7678 | 0,7678 |
| cnn1d_doppler | 0,9509 | 0,9509 |
| cnn2d_rd | 0,9860 | 0,9860 |
| … (9 modelin hepsi) | | **birebir aynı** |

> **Bu kontrol neden bu kadar önemli?** Gürültüsüz seviyede sonuçlar eğitimdekiyle aynı çıkıyorsa, girdi üretimi,
> ağırlık yükleme ve ölçeklemede hiçbir hata yok demektir. O zaman diğer seviyelerdeki **her düşüş yalnızca
> gürültüden** kaynaklanıyor. Bu kontrol olmasaydı, örneğin "normalizasyon yanlış yapıldı" ihtimali hiçbir zaman
> dışlanamazdı. `assert` satırı, fark 0,005'i aşarsa notebook'u durdurur.

---

## 5. Sonuçlar

### Hücre 11 — Seviye başına macro-F1

| Model | clean | 30 dB | 20 dB | 10 dB | 5 dB | 0 dB | −5 dB |
|---|---:|---:|---:|---:|---:|---:|---:|
| cnn2d_rd | **0,986** | 0,824 | 0,441 | 0,375 | 0,309 | 0,214 | 0,119 |
| bilstm_scans | 0,965 | **0,968** | **0,927** | **0,597** | 0,299 | 0,284 | 0,265 |
| resnet20_stft | 0,964 | 0,891 | 0,526 | 0,359 | 0,274 | 0,203 | 0,176 |
| cnn1d_doppler | 0,951 | 0,934 | 0,675 | 0,501 | **0,424** | **0,332** | **0,307** |
| cnn2d_stft | 0,948 | 0,844 | 0,541 | 0,383 | 0,303 | 0,261 | 0,250 |
| cnn1d_iq | 0,866 | 0,865 | 0,710 | 0,320 | 0,233 | 0,115 | 0,047 |
| hgb_features | 0,768 | 0,771 | 0,726 | 0,497 | 0,362 | 0,232 | 0,244 |
| mlp_features | 0,758 | 0,745 | 0,693 | 0,419 | 0,249 | 0,183 | 0,258 |
| bilstm_sweeps | 0,552 | 0,554 | 0,539 | 0,292 | 0,159 | 0,065 | 0,041 |

**Bu sayıları neyle karşılaştırmalı?** Bu test kümesinde hiçbir şey öğrenmemiş iki "model":

- Her segmente rastgele bir sınıf diyen model: macro-F1 ≈ **0,17**.
- Her segmente "Drone" diyen model: macro-F1 ≈ **0,22**.

0 dB'de modellerin çoğu bu seviyelere inmiş durumda.

### Hücre 12 — Macro-F1 grafiği

![Gürültü altında test macro-F1](../figures/noise_sweep.png)

Grafikten okunanlar:

1. **Çöküş erken başlıyor.** 20 dB'de gürültü sinyalden 100 kat zayıf; insan gözüyle spektrogramda neredeyse
   fark edilmiyor (1. notebook, 9. bölüm). Yine de 2D modellerin skoru 0,44–0,54'e iniyor.
2. **Sıralama tersine dönüyor.** Temiz veride en kötü olanlar (öznitelik modelleri, `cnn1d_iq`) 20 dB'de
   2D-CNN'lerin hepsini geçiyor. Temiz veride en iyi olan `cnn2d_rd` ise 20 dB'de en kötülerden biri.
3. **İki görece dayanıklı model var:** `bilstm_scans` 20 dB'ye kadar neredeyse hiç kaybetmiyor (8 tarama
   boyunca kanıt topluyor), `cnn1d_doppler` ise yüksek gürültüde en az kötü olan.

### Hücre 13 — Önce hangi sınıf bozuluyor?

![Her sınıfın recall'u, gürültü seviyesine göre](../figures/noise_recall.png)

Dört panel, dört sınıfın recall'unu gösteriyor. Hikâye panellerde net:

- **Human** ve **CR** (alt sıra) çok hızlı çöküyor. 10 dB'de neredeyse bütün modellerde 0'a yakın. `cnn2d_rd`'de
  Human recall'u daha 30 dB'de 0,53, 20 dB'de 0,09.
- **Bird** (sağ üst) hiç bozulmuyor; tam tersine **artıyor**, bazı modellerde 1,00'e çıkıyor.
- **Drone** (sol üst) yavaş yavaş düşüyor.

> **Bird recall'u neden artıyor?** Gürültü bir sınıfı tanımayı kolaylaştırmaz. Recall'un artmasının tek açıklaması
> şu: model her şeye "Bird" demeye başlıyor. Bütün sınıflara Bird denince gerçek kuşların hepsi de "bulunmuş"
> oluyor. Yani artan Bird recall'u başarı değil, çöküşün belirtisi.
>
> İlginç bir istisna: `cnn1d_doppler` −5 dB'de ters yöne kayıyor; Drone recall'u 0,96'ya çıkarken Bird recall'u
> 0,34'e düşüyor. Bu model en yüksek gürültüde tahminlerini Bird yerine Drone'a yığıyor.

### Hücre 14 — Karmaşıklık matrisleri

```python
CM_MODELS = ["hgb_features", "cnn1d_doppler", "cnn2d_rd", "resnet20_stft"]
CM_LEVELS = ["clean", "10 dB", "0 dB"]
```

Bu iki liste değiştirilerek başka model ve seviyelere de bakılabilir. `squeeze=False`, tek bir model ya da tek bir
seviye seçilse bile çizimin hata vermemesini sağlıyor.

![4 model × 3 seviye karmaşıklık matrisleri](../figures/noise_confusion.png)

**Okunuşu:** Soldan sağa gürültü artıyor. Köşegen boşalırken **Bird sütunu doluyor**.

| Model | 10 dB'de | 0 dB'de |
|---|---|---|
| hgb_features | Human'ın %38'i, CR'nin %77'si → Bird | Human'ın %99'u → Bird |
| cnn1d_doppler | Human'ın %62'si, CR'nin %90'ı → Bird | Drone'ların %89'u hâlâ doğru |
| cnn2d_rd | Bird, Human ve CR'nin %96–99'u → Bird | Drone'ların bile %55'i → Bird |
| resnet20_stft | Human'ın %96'sı, CR'nin %99'u → Bird | Neredeyse her şey → Bird |

> **Yorum:** Hata rastgele değil, **sistematik**. Gürültü yalnızca modeli kararsız yapsaydı tahminler bütün
> sınıflara dağılırdı. Oysa hepsi aynı sınıfa akıyor. Bu, modellerin gürültüyü belirli bir sınıfın işareti olarak
> yorumladığını gösteriyor. Bir sonraki hücre bunun nedenini açıklıyor.

---

## Neden? Gürültü tabanı yükseliyor

### Hücre 15 — Gürültü altında medyan Doppler spektrumları

```python
for ax, (i, name) in zip(axes, enumerate(CLASSES)):
    x = iq_test[np.flatnonzero(y_test == i)[:2000]]
    for k, (snr, level) in enumerate(zip(SNR_LEVELS, LEVEL_NAMES)):
        noisy = x if snr is None else ru.add_awgn(x, snr, np.random.default_rng(SEED))
        aligned = ru.apply_batched(ru.doppler_profile, noisy)[:, 1]
        median = np.median(aligned - aligned.max(-1, keepdims=True), axis=0)
```

Her sınıftan en fazla 2.000 test segmentinin tepeye hizalanmış Doppler spektrumu (1D-CNN'in gördüğü şey) her
gürültü seviyesinde hesaplanır. Her eğri o seviyedeki medyan spektrum. Renk koyudan (temiz) sarıya (−5 dB)
gidiyor.

![Her sınıfın medyan Doppler spektrumu, artan gürültüyle](../figures/noise_floor.png)

**Adım adım okuyalım.**

**1. Temizken tabanlar çok farklı** (en koyu eğriler, tepenin altında):

| | Bird | Drone | Human | CR |
|---|---:|---:|---:|---:|
| Temiz taban | **−29 dB** | −42 dB | −47 dB | −49 dB |

Bird'ün tabanı açık ara en yüksekte. 1. notebook'ta görüldüğü gibi kuşlar zayıf hedefler; spektrumlarının büyük
kısmını alıcı gürültüsü dolduruyor.

> CR'nin tabanı burada 1. notebook'taki −65 dB'den yüksek. Sebebi, test kümesindeki iki CR kaydının ikisinin de
> çok uzakta olması: 143 m ve 173 m. Tepe/taban oranlarının medyanı 48 dB; eğitimdeki CR kayıtlarında bu değer
> 66 dB. Yani modeller testte, eğitimde gördüklerinden belirgin biçimde daha zayıf CR'lerle sınanıyor. Bölme
> algoritması kayıtları uzaklığa göre değil, büyüklüğe göre dağıttığı için bu bir tesadüf.

**2. Gürültü eklendikçe tabanlar yükseliyor** ve belli bir kurala uyuyor:

> **Taban, tepenin yaklaşık (SNR + 24) dB altına yerleşir.**
>
> 24 dB nereden geliyor? FFT, 256 sweep boyunca hedefin enerjisini tek bir hız kutusunda toplar; gürültü ise
> 256 kutuya eşit dağılır. Bu fark 10·log₁₀(256) ≈ 24 dB'dir (1. notebook'taki "işlem kazancı").
>
> Kontrol (Drone): 10 dB'de beklenen taban −34 dB, ölçülen −34,5 dB. 0 dB'de beklenen −24, ölçülen −25 dB.

Bu kural sınıftan bağımsız. Yani yeterince gürültü eklenince **dört sınıfın tabanı da aynı yere** geliyor.

**3. Kısayol burada ortaya çıkıyor.**

Eğitim verisinde "tabanı yüksek spektrum" neredeyse her zaman bir kuştu. Modeller bu ipucunu öğrendi, çünkü işe
yarıyordu ve öğrenmesi kolaydı. Ama bu ipucu kuşun kendisiyle (kanat, uçuş hızı) değil, kuşun zayıf bir hedef
olmasıyla ilgili.

- **10 dB'de** bütün sınıfların tabanı ≈ −34 dB'ye çıkıyor. Bu, Human'ın (−47) ya da CR'nin (−49) temiz
  tabanından çok, Bird'ün (−29) tabanına yakın. Model "taban yüksek → kuş" kuralını uyguluyor.
- **0 dB'de** taban ≈ −24 dB, yani kuşun temiz tabanından bile yüksek. Her şey kuş.

**4. Bilgi de kayboluyor.** Drone panelinde, tepenin iki yanındaki pervane omuzları (temizken tepenin 25–38 dB
altında) 10 dB'de yükselen tabanın altında kalıyor. Human'ın ±3 m/s'deki kol-bacak omuzları da aynı şekilde
kayboluyor. CR'nin tek keskin tepesi ise en uzun süre görünür kalıyor; ama tabanı yükselince CR de "kuşa" benziyor.

> **Özetle iki ayrı mekanizma var:**
> 1. **Kısayol:** taban yüksekliği sınıfı belirleyen bir ipucu olarak öğrenilmiş. Gürültü bu ipucunu bütün
>    sınıflarda "kuş" yönüne kaydırıyor. Bu, eğitimle düzeltilebilir.
> 2. **Gerçek bilgi kaybı:** zayıf mikro-Doppler ayrıntıları tabanın altında kalıyor. Bu fiziksel bir sınır;
>    çok yüksek gürültüde hiçbir model ayıramaz.

**`cnn2d_rd` neden en hassas model?** Muhtemel açıklama şu: range-Doppler haritası 5 menzil hücresinin hepsini
gösteriyor. Hedef çoğunlukla merkez hücrede; kenar hücrelerde temizken neredeyse hiçbir şey yok, yani çok derin bir
taban var. Eklenen gürültü ise beş hücreye **eşit** dağılıyor. Merkez hücre için 30 dB hafif bir gürültüyken, kenar
hücreler için çok daha ağır. Temiz veride "kenarlar ne kadar boş?" bilgisi bu modelin en güçlü ipuçlarından biri
olduğu için, en hızlı bozulan model de o.

---

## Sonraki adımlar (markdown hücresi)

Notebook iki öneriyle bitiyor:

1. **Gürültüyle eğitim:** en iyi modelleri, eğitim segmentlerine rastgele gürültü ekleyerek yeniden eğitmek.
   Model eğitimde her taban yüksekliğinde her sınıfı görürse, taban artık sınıfı ele veren bir ipucu olmaz.
   → 4. notebook bunu yapıyor.
2. **Hata analizi:** `predictions[model, seviye]` içindeki tahminleri `segments.csv` ile birleştirip hangi kayıtların
   ve uzaklıkların önce bozulduğuna bakmak.

---

## Bu notebook'tan çıkanlar

1. **Temiz test skoru yanıltıcı olabilir.** 0,986 alan model, gürültü sinyalden 100 kat zayıfken 0,441'e
   düşüyor.
2. Çöküş rastgele değil: hemen bütün sınıflar **Bird**'e gidiyor.
3. Sebep bir **kısayol**: temiz eğitim verisinde gürültü tabanının yüksekliği sınıfla ilişkiliydi (kuşlar zayıf
   hedefler). Model bu kolay ipucunu öğrendi. Gürültü her sınıfın tabanını aynı yere taşıyınca ipucu yanıltıcı
   hâle geldi.
4. Temizken en iyi olan model gürültüde en kötülerden biri olabiliyor. **Model seçimi, kullanılacağı koşullarda
   yapılmalı.**

## Sorulabilecek sorular

**Gürültü neden her segmentin kendi gücüne göre ekleniyor, sabit bir seviyede değil?** Sabit seviyede eklenseydi
güçlü CR hiç etkilenmez, zayıf kuş tamamen kaybolurdu. O zaman "sınıf zor mu, gürültü mü etkili?" sorusu
ayrıştırılamazdı. Segment gücüne göre eklemek, her sınıfı aynı oranda zorlar.

**Gerçek bir radarda gürültü bu şekilde mi artar?** Alıcı gürültüsü gerçekten beyaz Gauss gürültüsüne yakındır ve
hedef uzaklaştıkça SNR düşer. Ama yağmur yankısı (*clutter*) ya da başka radarlardan girişim gibi gerçek bozucular
beyaz değildir; bu test onları kapsamıyor.

**Modeller neden kısayolu öğrendi? Hata mı yapıldı?** Hayır. Model, eğitim verisinde loss'u en çok düşüren ipucunu
öğrenir; bir ipucunun "fiziksel olarak anlamlı" olup olmadığını bilemez. Temiz veride taban yüksekliği gerçekten
de kuşları ayırıyordu. Sorun ancak veri dağılımı değişince (gürültü eklenince) ortaya çıkıyor. Bu tür testlerin
amacı da tam olarak bunu yakalamak.

**HGB ve MLP 20 dB'de neden 2D-CNN'lerden iyi?** Olası bir açıklama: öznitelikler zaten özet sayılar ve
bazıları (gövde hızı, merkez enerji payı) tabandan pek etkilenmiyor. CNN'ler ise spektrumun her pikselini görüyor
ve tabanın kendisine daha çok yaslanabiliyor. Ama 10 dB'de öznitelik modelleri de çöküyor; tabana bağlı
öznitelikler (`far_sideband_db` gibi) onları da aynı yöne itiyor.
