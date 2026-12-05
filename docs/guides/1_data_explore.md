# 1 · Veri keşfi ve hazırlık — `data_explore.ipynb`

> **Bu notebook ne yapar?** Ham radar dosyasını açar, veriyi denetler, bozuk ve tekrarlı örnekleri atar, sızıntısız
> bir train/val/test bölmesi kurar, sinyallerin neye benzediğine bakar ve modellerin okuyacağı dosyaları
> `data/processed/` klasörüne yazar.
>
> **Neden önemli?** Sonraki üç notebook'taki her sonuç buradaki kararlara dayanır. Özellikle bölme yanlış olsaydı
> bütün test skorları olduğundan yüksek çıkardı.

**Girdi:** `data/data_SAAB_SIRS_77GHz_FMCW.npy` (1,55 GB) · **Çıktı:** `data/processed/` (yaklaşık 2,3 GB) ·
**Süre:** birkaç dakika

Hücre numaraları yalnızca **kod hücrelerini** sayar; notebook'taki markdown başlıkları burada bölüm başlığı oldu.

---

## Başlarken: bir segment nedir?

Radar anteni mekanik olarak döner ve hedefin üzerinden saniyede 10 kez geçer. Her geçişte hüzme hedefi yaklaşık
15 ms boyunca aydınlatır. Bu 15 ms içinde radar **256 sweep** yapar. Her sweep'ten hedefin bulunduğu menzil
hücresi ile iki yanındaki ikişer hücre, yani toplam **5 menzil hücresi** saklanır. Sonuç, karmaşık sayılardan
oluşan **5 × 256'lık bir tablo**dur: bu bir *segment*tir, yani modelin göreceği tek örnek.

```text
              sweep 0   sweep 1   sweep 2   ...   sweep 255     (yavaş zaman: 15 ms)
hücre 0  →    a+bj      ...                                     (hedefin 2 hücre önü)
hücre 1  →    ...
hücre 2  →    ...       ← hedef burada
hücre 3  →    ...
hücre 4  →    ...                                               (hedefin 2 hücre arkası)
```

Hedef radara yaklaşıyor ya da uzaklaşıyorsa yankının fazı her sweep'te biraz daha döner. 256 sweep boyunca bu
dönüşün hızı ölçülürse hedefin radyal hızı bulunur (Doppler). Pervaneler, kanatlar ve kol-bacaklar gövdeden farklı
hızlarda hareket ettiği için ek hız bileşenleri üretir. Sınıflandırmanın dayandığı bilgi budur.

---

## Kurulum

### Hücre 1 — Kütüphaneler ve dosya yolları

```python
ROOT = Path.cwd().resolve()
ROOT = ROOT.parent if ROOT.name == "fmcw" else ROOT
sys.path.insert(0, str(ROOT / "fmcw"))
import radar_utils as ru

RAW_PATH = ROOT / "data" / "data_SAAB_SIRS_77GHz_FMCW.npy"
OUT_DIR = ROOT / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SEED = 42
```

- **Ne oluyor?** Notebook'un proje kökünü bulması sağlanıyor. VS Code notebook'u `fmcw/` içinden çalıştırırsa
  `Path.cwd()` `fmcw` klasörünü verir; o zaman bir üst klasöre çıkılır.
- `sys.path.insert` Python'a "`fmcw/` klasörüne de bak" der. Böylece `radar_utils.py` bir kütüphane gibi
  `ru` adıyla içeri alınabilir.
- **Neden?** Sinyal işleme fonksiyonlarının hepsi `radar_utils.py` içinde. Dört notebook aynı fonksiyonları
  kullandığı için kod tek yerde duruyor; bir düzeltme hepsine aynı anda yansıyor.
- `SEED = 42`: rastgele seçimler (örnek seçimi, gürültü) her çalıştırmada aynı sonucu versin diye sabitlenen
  başlangıç sayısı.

### Hücre 2 — Çizim ayarları ve radar parametreleri

```python
def show_db_image(ax, img, extent=None, span_db=50, cmap="viridis"):
    """Show a dB image, clipped to `span_db` below its maximum."""
    ax.imshow(img, aspect="auto", origin="lower", cmap=cmap, extent=extent, vmin=img.max() - span_db)
```

- `PALETTE`: her sınıfa sabit bir renk verir (Drone yeşil, Bird turuncu, Human mavi, CR pembe). Bütün
  grafiklerde aynı renk aynı sınıfı gösterir.
- `show_db_image`: dB görüntülerini çizerken renk ölçeğini "en parlak noktanın 50 dB altına kadar" sınırlar.
  **Neden?** dB görüntülerinde değerler çok geniş bir aralığa yayılır. Ölçek sınırlanmazsa birkaç çok koyu
  piksel bütün renk aralığını kaplar ve asıl yapı görünmez olur.

Hücrenin çıktısı, radarın fiziğinden hesaplanan beş temel sayıdır:

| Büyüklük | Değer | Formül | Anlamı |
|---|---|---|---|
| Dalga boyu | 3,893 mm | λ = c / f | 77 GHz'in dalga boyu; Doppler hesaplarının temeli |
| Menzil çözünürlüğü | 0,937 m | ΔR = c / (2B) | Bir menzil hücresinin derinliği (B = 160 MHz) |
| Segment süresi | 15,06 ms | 256 / PRF | Bir segmentin kaç ms sürdüğü (PRF = 17 kHz) |
| Maksimum hız | ±16,55 m/s | λ·PRF / 4 | Bundan hızlı hareketler spektrumda "katlanır" (aliasing) |
| Hız çözünürlüğü | 0,129 m/s | λ / (2 · 15 ms) | Doppler spektrumunda bir kutunun genişliği |

> **Yorum:** Hız çözünürlüğü 0,13 m/s, yani yürüyen bir insan (≈1,5 m/s) ile duran bir hedef arasında 12 kutu
> fark var; ayırmak kolay. Buna karşılık pervane uçları saniyede onlarca metre hızla döner ve ±16,5 m/s sınırını
> aşar. Bu yüzden pervane izleri spektrumun öbür ucundan geri girer (aliasing). Drone'ların spektrumunun geniş ve
> "dağınık" görünmesinin bir sebebi budur.

---

## 1. Yükleme ve indeksleme

### Hücre 3 — Ham dosyayı açmak ve her segmente bir kimlik vermek

```python
raw = np.load(RAW_PATH, allow_pickle=True)

for m, (label, X, ranges, times, splits, edges) in enumerate(raw):
    all_finite &= bool(np.isfinite(X).all())
    tables.append(pd.DataFrame({
        "meas_id": m, "seg_idx": np.arange(X.shape[1]), "raw_label": str(label[0]),
        "range_m": ranges.ravel(), "time_s": times.ravel(), "orig_split": splits.ravel(),
        "is_edge": edges.ravel().astype(bool),
        "hash": [hash(col.tobytes()) for col in np.ascontiguousarray(X.T)],
    }))
```

- **Dosyanın yapısı:** 130 satır × 6 sütunluk bir nesne dizisi. Her satır bir kayıttır (bir uçuş, bir yürüyüş).
  Sütunlar: etiket, sinyal matrisi `(1280, N)`, her segmentin menzili, zamanı, orijinal bölmesi ve kenar bayrağı.
- `allow_pickle=True`: dizi Python nesneleri içerdiği için gerekli. Pickle dosyaları kod çalıştırabilir, o yüzden
  yalnızca güvenilir kaynaktan gelen dosyalarda açılmalıdır. Burada kaynak, makalenin resmî veri yayını.
- Döngü her kaydı açar ve **her segment için bir satır** içeren `meta` tablosu kurar. Sinyalin kendisi henüz
  kopyalanmaz; bellekte iki kez yer kaplamasın diye `raw` içinde bekler.
- `np.isfinite`: sinyalde bozuk değer (NaN, sonsuz) var mı diye bakar.
- `hash(col.tobytes())`: her segmentin byte'larından bir "parmak izi" sayısı üretir. İki segmentin parmak izi
  aynıysa içerikleri birebir aynıdır. Bir sonraki bölümde tekrarlı kayıtlar böyle bulunuyor.
- `meta["category"]`: 15 ham etiket `ru.to_category` ile 4 ana sınıfa çevrilir. `D` ile başlayanlar Drone,
  `human` ile başlayanlar Human, `CR` köşe yansıtıcı, geri kalanların hepsi Bird olur.

**Çıktı:** `recordings: 130 | segments: 75,868 | all values finite: True`

İlk satırlarda bir ayrıntı göze çarpıyor:

| meas_id | seg_idx | raw_label | range_m | time_s | orig_split |
|---:|---:|---|---:|---:|---:|
| 0 | 0 | D1 | 62,26 | 0,042 | **2** |
| 0 | 1 | D1 | 62,26 | 0,143 | **3** |
| 0 | 2 | D1 | 62,26 | 0,240 | **1** |
| 0 | 3 | D1 | 62,26 | 0,341 | **3** |

> **Yorum:** Aynı drone'un 0,1 saniye arayla alınmış ardışık segmentleri orijinal bölmede validation (2), test (3)
> ve train (1) kümelerine dağılmış. Bu, ilk tablodan görülen **veri sızıntısı** işareti; 4. bölümde ayrıntılı
> inceleniyor.

---

## 2. Veri kalitesi

### Hücre 4 — Tekrarlı segmentleri bulmak

```python
first_seen = meta.drop_duplicates("hash").set_index("hash")["meas_id"]
meta["dup_of"] = meta["hash"].map(first_seen)    # bu sinyalin ilk görüldüğü kayıt
meta["is_dup"] = meta.duplicated("hash")         # ilk kopya hariç bütün kopyalar True
```

- `first_seen`: her parmak izinin **ilk** göründüğü kayıt.
- `dup_of`: her segment için "bu sinyal ilk olarak hangi kayıtta görüldü?". Sinyal tekse kendi kaydıdır.
- `is_dup`: ilk kopya `False`, sonraki bütün kopyalar `True`.

**Çıktı:** 57 tekrarlı segment, 67 kenar segmenti.

| İlk görüldüğü kayıt | Tekrarın kaydı | Tekrar sayısı | İlk etiket | Tekrarın etiketi | Kaydın boyu |
|---:|---:|---:|---|---|---:|
| 88 | 98 | 33 | seagull | black-headed gull | 33 |
| 104 | 105 | 6 | black-headed gull | black-headed gull | 137 |
| 112 | 112 | 2 | CR | CR | 95 |
| 115 | 115 | 4 | CR | CR | 97 |
| 118 | 118 | 2 | CR | CR | 95 |
| 125 | 125 | 10 | CR | CR | 293 |

> **Yorum:** En çarpıcı satır ilki. **Kayıt 98, kayıt 88'in byte byte aynısı** (33 segmentin 33'ü), ama farklı bir
> kuş türü etiketiyle kaydedilmiş. Aynı sinyale iki farklı tür adı verilmiş; ikisinden biri yanlış. İkisi de `Bird`
> sınıfına girdiği için bizim 4 sınıflı problemimizi bozmaz, ama kopya veride kalsaydı aynı örnek iki kez sayılırdı.
> Hatta biri train'e, diğeri test'e düşseydi model testte ezberlediği bir örneği görmüş olurdu. CR kayıtlarının
> içindeki tekrarlar, sabit duran yansıtıcının aynı veri bloğunun kayıt sırasında birden fazla yazılmasından
> kaynaklanıyor olabilir.

### Temizleme kuralları (markdown hücresi)

- Kenar segmentleri atılır. Hedef görüş alanının kenarına denk geldiği için 256 sweep'in bir kısmı yapay gürültüyle
  doldurulmuş; o segmentler yarım bilgi taşır.
- Tekrarlar atılır, ilk kopya tutulur. Kayıt 98 bu yüzden tamamen kaybolur.
- Ortak segmenti olan kayıtlar (104 ve 105) tek bir **grup** sayılır ve her zaman aynı kümeye gider.

### Hücre 5 — Temizlik ve sinyali sıkıştırarak belleğe almak

```python
clean = meta[~meta["is_edge"] & ~meta["is_dup"]].reset_index(drop=True)

group_of = {m: m for m in clean["meas_id"].unique()}
links = dups.loc[dups["dup_of"] != dups["meas_id"], ["dup_of", "meas_id"]].drop_duplicates()
for src, dst in links.itertuples(index=False):
    if dst in group_of:
        group_of[dst] = group_of[src]
clean["group_id"] = clean["meas_id"].map(group_of)

iq = np.empty((len(clean), ru.N_CELLS, ru.N_PULSES), dtype=np.complex64)
for m, g in clean.groupby("meas_id"):
    iq[g.index.to_numpy()] = ru.get_segments(raw, m)[g["seg_idx"].to_numpy()]
del raw
```

- `clean`: kenar olmayan **ve** tekrar olmayan segmentler. `~` işareti "değil" demek.
- **Gruplama:** başta her kayıt kendi grubudur. Sonra farklı kayıtlar arasındaki kopya ilişkileri (`links`)
  dolaşılır: 88→98 ve 104→105. Kayıt 98 artık `clean` içinde olmadığı için atlanır; 105'in grubu 104 yapılır.
  Bölme kayıtlara değil **gruplara** yapılacağı için 104 ile 105 asla farklı kümelere düşmez.
- **Sinyalin yerleşimi:** ham dosyada her segment 1280 uzunluğunda bir sütundur (5 hücre × 256 sweep, hücreler
  arka arkaya). `ru.get_segments` bu sütunları satıra çevirip `(segment, 5, 256)` şekline getirir.
- `complex64`: ham veri `complex128` (sayı başına 16 byte). Yarı hassasiyet sinyal için fazlasıyla yeterli ve
  belleği yarıya indirir: 1,55 GB yerine 0,78 GB.
- `del raw` ve `gc.collect()`: ham dosyanın kapladığı 1,5 GB'ı hemen serbest bırakır. 14 GB RAM'li bir makinede bu
  fark eder.

**Çıktı:** `clean segments: 75,744 (removed 124) | iq: (75744, 5, 256) complex64, 0.78 GB`

124 = 57 tekrar + 67 kenar segmenti. Toplamın yalnızca %0,16'sı atıldı; veri seti büyük ölçüde temiz.

---

## 3. Sınıflar

### Hücre 6 — Hangi sınıftan ne kadar veri var?

```python
classes = (clean.groupby(["category", "raw_label"])
               .agg(recordings=("meas_id", "nunique"), segments=("seg_idx", "size"),
                    median_range_m=("range_m", "median")) ...)
share = clean["category"].value_counts(normalize=True)...
```

Her ham etiket için kayıt sayısı, segment sayısı ve medyan uzaklık hesaplanıp çizilir.

![Ham etiket başına segment sayısı](../figures/classes.png)

| Sınıf | Pay | Dikkat çeken ayrıntılar |
|---|---:|---|
| Drone | %77,6 | 6 model, her biri 7–12 bin segment. D6, 15 kayıtla medyan 16 m'de, en yakından ölçülen drone. |
| Bird | %10,2 | Çoğu martı. `pigeon` (28 segment) ve `raven` (17 segment) birer kayıttan ibaret. |
| Human | %8,0 | 7 yürüme ve 4 koşma kaydı. |
| CR | %4,3 | 19 kayıt, medyan 72,6 m: en uzaktan ölçülen sınıf. |

> **Yorum:** Veri çok dengesiz: her 4 örnekten 3'ü drone. Bu iki önemli sonuç doğurur.
> - "Her şeye drone diyen" aptal bir model bile %77,6 doğruluk (accuracy) alır. Bu yüzden ana ölçüt accuracy
>   değil **macro-F1** olacak.
> - Eğitimde nadir sınıfların hatası daha pahalı sayılmalı. Bunun için 10. bölümde sınıf ağırlıkları hesaplanıyor.

---

## 4. Train / validation / test bölmesi

### Hücre 7 — Orijinal bölme neden kullanılamaz?

```python
mixed = clean.groupby("meas_id")["orig_split"].nunique().eq(3).sum()
example = clean[clean["meas_id"] == 0].head(100)
ax.scatter(example["time_s"], example["orig_split"], ...)
```

**Çıktı:** `recordings that contain train, val and test: 126 / 129`

![Bir kaydın ilk 10 saniyesinde orijinal bölme](../figures/split_leakage.png)

Grafikte D1 drone'unun ilk 10 saniyesi var. Her nokta bir segment, yükseklik o segmentin orijinal kümesi
(1 = train, 2 = val, 3 = test). Noktalar üç küme arasında rastgele serpiştirilmiş.

> **Neden sorun?** Aynı drone'un 0,1 saniye arayla alınmış iki segmenti birbirine çok benzer: aynı mesafe, aynı arka
> plan, aynı pervane durumu. Biri train'de, diğeri test'te olunca model testte aslında ezberlediği bir anı tekrar
> görür. Bu, sınavda ödevdeki soruların aynısını sormaya benzer: alınan not öğrenmeyi değil ezberi ölçer.
> 129 kaydın 126'sı bu durumda.
>
> **Çözüm:** Bölme **kayıt (grup) bazında** yapılır. Bir uçuşun bütün segmentleri ya tamamen train'de, ya tamamen
> validation'da, ya da tamamen test'tedir. Model testte hiç görmediği uçuşlarla sınanır.

### Hücre 8 — Kayıt bazlı, alt türe göre dengeli bölme

```python
groups = (clean.groupby("group_id")
               .agg(raw_label=("raw_label", "first"), n_segments=("seg_idx", "size"))
               .reset_index())
clean["split"] = clean["group_id"].map(ru.recording_split(groups))
assert clean.groupby("group_id")["split"].nunique().max() == 1
```

`ru.recording_split` algoritması şöyle çalışır:

1. Her **ham etiket** ayrı ele alınır (D1, D2, …, seagull, heron, human_walk, …). Böylece her alt tür üç kümede
   de temsil edilir.
2. Bir etiketin 3'ten az grubu varsa (pigeon, raven) hepsi train'e gider; üç kümeye bölünecek kadar kayıt yok.
3. Gruplar büyükten küçüğe sıralanır. Her grup, hedef payının (%70 / %15 / %15) **en çok gerisinde kalan**
   kümeye konur.
4. Her kümenin en az bir grup alması garanti edilir.

`assert` satırı bir güvenlik kontrolü: herhangi bir grup iki farklı kümeye düşmüşse notebook burada hata verip
durur.

**Çıktı (segment sayıları):**

| Sınıf | train | val | test | toplam |
|---|---:|---:|---:|---:|
| Drone | 32.354 | 13.548 | 12.855 | 58.757 |
| Bird | 4.669 | 1.651 | 1.377 | 7.697 |
| Human | 3.259 | 1.420 | 1.349 | 6.028 |
| CR | 2.279 | 514 | 469 | 3.262 |
| **Toplam** | **42.561** | **17.133** | **16.050** | **75.744** |

İkinci tablo, her alt türün kaç kaydının hangi kümeye gittiğini gösterir. Örneğin CR 14/3/2, D3 2/1/1,
human_walk 5/1/1.

> **Yorum:** Gerçekleşen oran %56 / %23 / %21; hedef %70 / %15 / %15'ti. Sapmanın sebebi kayıtların az ve büyük
> olması. D3'ün yalnızca 4 kaydı var; 2/1/1 dağıtılınca test payı ister istemez %25 civarına çıkıyor. Kayıtları
> bölmek yasak olduğu için bu kabul edilen bir bedel.
>
> **Dikkat:** Test kümesinde Human için 2 kayıt (bir yürüyüş, bir koşu) ve CR için 2 kayıt var. Bu sınıfların test
> skorları aslında iki uçuşa dayanıyor; sonuçları yorumlarken akılda tutulmalı.

---

## 5. Sinyal seviyesi ve uzaklık

### Hücre 9 — Güç uzaklıkla nasıl değişiyor?

```python
clean["center_power_db"] = ru.to_db(np.mean(np.abs(iq[:, ru.CENTER]) ** 2, axis=-1))
clean["snr_db"] = ru.apply_batched(ru.peak_to_floor_db, iq)
ref = (sample["center_power_db"] + 40 * np.log10(sample["range_m"])).median()
```

- `center_power_db`: hedefin bulunduğu hücredeki ortalama güç, dB cinsinden.
- `snr_db`: Doppler spektrumundaki en yüksek tepenin, spektrumun medyan seviyesine oranı. Kabaca "hedef gürültünün
  ne kadar üstünde?" sorusunun cevabı.
- `ru.apply_batched`: fonksiyonu 75 bin segmente 2048'lik parçalar hâlinde uygular, belleği taşırmamak için.
- `ref` ve kesikli çizgi: radar denklemine göre alınan güç uzaklığın dördüncü kuvvetiyle düşer (∝ 1/R⁴). Kesikli
  çizgi bu eğimi verinin ortasından geçirir.

![Güç-uzaklık ilişkisi, sınıfların uzaklık dağılımı ve tepe/taban oranı](../figures/power_vs_range.png)

> **Sol grafik:** Her sınıf kendi güç bandında duruyor (CR en üstte, Bird en altta) ve hepsi uzaklık arttıkça
> 1/R⁴ eğimine yakın biçimde düşüyor. Güç farkları çok büyük: medyan merkez hücre gücü Bird'de 0,5, Drone'da 10,
> Human'da 177, CR'de 7.095. Aradaki fark 40 dB'den fazla, yani 10.000 kattan büyük.
>
> **Orta grafik:** Sınıflar farklı uzaklıklarda kaydedilmiş. CR en uzakta (medyan 73 m, 190 m'ye kadar), drone'lar
> en yakında.
>
> **Sağ grafik:** Tepe/taban oranı da sınıfa göre çok farklı: Bird ≈29 dB, Drone ≈35 dB, Human ≈46 dB,
> CR ≈65 dB.

**Bu bölümden çıkan iki karar:**

1. **Her segment kendi gücüne bölünür** (`ru.normalize_rms`, birim güce ölçekleme). Model ham gücü görseydi
   "güçlüyse CR, zayıfsa kuş" kuralını öğrenirdi. Bu kural hedefin hareketiyle değil, büyüklüğü ve uzaklığıyla
   ilgilidir; başka bir uzaklıkta çöker.
2. **Uzaklık asla modele girdi olarak verilmez.** Sınıflar farklı uzaklıklarda kaydedildiği için uzaklık da sınıfı
   ele veren yapay bir ipucu olurdu.

> **İleriye not:** Sağ grafikteki tepe/taban farkı normalizasyonla silinmez, çünkü bu bir oran. 3. notebook'ta bu
> farkın modeller için bir **kısayola** dönüştüğü ve gürültü altında çöküşün sebebi olduğu görülecek.

---

## 6. Bir segmentin görünüşü

### Hücre 10 — Her sınıftan bir örnek, üç farklı gözle

```python
examples = {cat: (g["snr_db"] - g["snr_db"].quantile(0.9)).abs().idxmin() for cat, g in clean.groupby("category")}
...
rd, sg = ru.range_doppler(iq[i]), ru.spectrogram(iq[i])
```

- **Örnek seçimi:** her sınıftan, tepe/taban oranı kendi sınıfının en iyi %10'unun sınırına (90. yüzdelik) en
  yakın olan segment. Yani net ama sınıfı için tipik bir örnek; aşırı uç bir örnek değil.
- Üç sütun aynı segmentin üç farklı temsilidir. Bu temsiller ilerde farklı modellerin girdisi olacak.

![Her sınıftan bir segment: genlik, range-Doppler haritası ve spektrogram](../figures/examples.png)

**Sol sütun: merkez hücrenin genliği (zaman ekseni).** Ortadaki tümsek, dönen antenin hüzmesinin hedefin üzerinden
geçmesidir. Hüzme yaklaşırken sinyal artar, tam üstündeyken en yüksektir, uzaklaşırken düşer.

- **CR:** pürüzsüz, simetrik bir çan. Sabit, tek noktalı bir yansıtıcı olduğu için gördüğümüz şey neredeyse
  saf anten hüzmesinin şekli.
- **Human:** düzensiz iniş çıkışlar; kol ve bacaklar farklı yönlerde sallanıyor.
- **Bird:** iki tepeli ve gürültülü; zayıf hedef, kanat çırpması.
- **Drone:** tepedeki ani çentikler; dönen pervanelerin yansımaları birbirini bir güçlendirip bir söndürüyor.

**Orta sütun: range-Doppler haritası.** Yatay eksen hız, dikey eksen menzil hücresi; parlaklık o hız ve uzaklıktaki
güç (dB).

- **CR:** 0 m/s'de tek, keskin bir çizgi; tamamen hareketsiz.
- **Human:** +1,5 m/s civarında genişçe bir çizgi; gövde ilerliyor, kol-bacaklar çizgiyi genişletiyor.
- **Bird:** +5 m/s'de belirgin bir çizgi (uçuş hızı). Arka planın gürültülü görünmesi hedefin zayıf olmasından.
- **Drone:** 0 m/s'de gövde çizgisi (havada asılı duruyor) ve onun yanında −5 ile 0 m/s arasında yayılan bir bulut.
  Bu bulut pervane yansımalarıdır, yani mikro-Doppler.

**Sağ sütun: spektrogram (STFT).** Yatay eksen zaman, dikey eksen hız. 64 sweep'lik (3,8 ms) kayan pencerelerle
hız içeriğinin zamanla nasıl değiştiğini gösterir. Drone'da gövde çizgisinin altındaki yeşil leke, hüzme hedefin
tam üzerindeyken (6–9 ms) beliren pervane enerjisidir.

> **Yorum:** Gözle bakıldığında bile dört sınıfın imzası farklı. Ama bu net örnekler seçildi; zayıf ve uzak
> segmentlerde bu farklar gürültünün içinde kayboluyor. Modellerin işini zorlaştıran da bu.

---

## 7. Sınıfların Doppler imzası

### Hücre 11 — Ortalama Doppler spektrumları

```python
rows = rng.choice(np.flatnonzero(clean["category"] == cat), 1000, replace=False)
aligned = ru.doppler_profile(iq[rows])[:, 1]
ax.plot(ru.VELOCITY_AXIS, np.median(aligned - aligned.max(-1, keepdims=True), axis=0), ...)
```

- Her sınıftan rastgele 1000 segment alınır.
- `ru.doppler_profile(...)[:, 1]`: **tepeye hizalanmış** Doppler spektrumu. Her segmentin en güçlü hız çizgisi
  (gövde) ortaya, 0 m/s'ye kaydırılır. Böylece farklı hızlarda giden hedefler üst üste konabilir.
- `aligned - aligned.max(...)`: her spektrum kendi tepesine göre ifade edilir (tepe = 0 dB).
- `np.median(..., axis=0)`: 1000 spektrumun her hız için medyanı alınır. Böylece "tipik" spektrum elde edilir.

![Sınıfların medyan, tepeye hizalanmış Doppler spektrumu](../figures/doppler_signatures.png)

> **Grafiği okumak:** Ortadaki tepe gövdedir. Tepenin yanlarındaki her şey ya hareketli parçalardan (mikro-Doppler)
> ya da gürültüden gelir.
>
> - **Drone (yeşil):** tepenin iki yanında ±10 m/s'ye kadar yavaşça alçalan geniş "omuzlar" var, tepenin 25–38 dB
>   altında. Bunlar pervane yansımaları. Drone'u tanıtan asıl imza bu.
> - **Human (mavi):** ±3 m/s'ye kadar uzanan daha dar omuzlar: kol ve bacakların salınımı.
> - **Bird (turuncu):** belirgin omuz yok; taban her yerde −30 dB'de dümdüz. Kuş zayıf bir hedef olduğu için
>   spektrumu gürültü tabanı doldurmuş.
> - **CR (pembe):** çok dar bir tepe ve −65 dB'de çok derin bir taban; hiçbir hareketli parça yok. ±4,7 ve ±9,5 m/s'deki
>   küçük düzenli tepeler hedeften değil, büyük olasılıkla radar sisteminin kendisinden gelen zayıf bir girişim.
>   CR çok temiz bir hedef olduğu için ancak onda görünür hale geliyor.

**Bu grafikten çıkan iki önemli sonuç:**

1. **Neden dB ölçeği?** Pervane omuzları tepenin 25–38 dB, yani 300 ile 6.000 kat altında. Doğrusal ölçekte bu
   omuzlar sıfırdan ayırt edilemezdi ve drone, duran bir hedef gibi görünürdü. dB ölçeği bu zayıf ama belirleyici
   ayrıntıları görünür kılar. Bu yüzden bütün spektral girdiler dB cinsindendir.
2. **Taban derinlikleri çok farklı:** Bird −30, Drone −38, Human −48, CR −65 dB. Bu, 5. bölümdeki tepe/taban
   farkının spektrumdaki karşılığı. 3. notebook'un ana bulgusu bu çizgilere dayanıyor: modeller "taban yüksekse
   kuştur" kuralını öğrenecek.

---

## 8. Fiziksel öznitelikler

### Hücre 12 — Her segmenti 8 sayıyla özetlemek

```python
features = ru.apply_batched(ru.physical_features, iq)
feat_df = pd.DataFrame(features, columns=ru.FEATURE_NAMES).assign(category=clean["category"])
```

Sinir ağları ham spektrumlardan kendi özniteliklerini öğrenir. Klasik makine öğrenmesi ise insanın tanımladığı
sayılarla çalışır. Bu 8 öznitelik hem **baseline** modellerin (gradient boosting, MLP) girdisidir, hem de hata
analizinde "bu segment neden yanlış sınıflandırıldı?" sorusuna fiziksel cevap verir.

![8 özniteliğin sınıflara göre dağılımı](../figures/features.png)

| Öznitelik | Ne ölçer? | Drone | Bird | Human | CR | Yorum |
|---|---|---:|---:|---:|---:|---|
| `center_energy` | Enerjinin merkez hücredeki payı | 0,59 | **0,47** | 0,59 | 0,62 | Kuş zayıf; gürültü enerjiyi 5 hücreye eşit yayıyor |
| `body_velocity` | En güçlü çizginin hızı (m/s) | 0,26 | **2,84** | 1,68 | **0,00** | Drone havada asılı, insan yürüyor, kuş uçuyor, CR duruyor |
| `spectral_entropy` | Spektrumun dağınıklığı (0 = tek çizgi, 1 = düz) | 0,37 | 0,46 | 0,36 | **0,24** | CR en "düzenli" spektrum |
| `sideband_ratio` | Gövde çizgisinin (±0,4 m/s) dışındaki enerji payı | 0,11 | 0,22 | 0,11 | **0,00** | CR'nin hiç yan bandı yok |
| `bandwidth_20db` | Tepenin 20 dB altına kadar uzanan genişlik (m/s) | 1,42 | 1,81 | 1,81 | **0,65** | CR çok dar |
| `far_sideband_db` | Gövdeden 2,5 m/s'den uzak bölgenin seviyesi (dB) | −35,6 | **−29,6** | −46,9 | **−65,4** | Pratikte gürültü tabanının derinliği |
| `flash_score` | Gövde silinince kalan sinyalin "sivriliği" | **2,61** | 1,89 | 1,93 | 1,96 | Pervane flaşları yalnız drone'da |
| `crest_factor` | Genliğin tepe / ortalama oranı | 2,48 | 2,48 | 2,38 | **1,87** | CR'nin genliği pürüzsüz bir çan |

**`flash_score` neden 2 civarında?** Gövde çizgisi spektrumdan silinir ve kalan sinyalin anlık gücü zamanda
incelenir. Kalan şey yalnızca gürültüyse, gücün dağılımı matematiksel olarak "ortalamasının karesinin 2 katı" kadar
yayılır. Ölçülen oran da bu yüzden ≈2 çıkar (Bird, Human, CR). Drone'da pervane kanatları hüzmeye dik geldiği
anlarda kısa, güçlü flaşlar üretir; bu sivri anlar oranı 2,6'ya çıkarır. Yani `flash_score > 2`, "burada gürültüden
fazlası var" demektir.

> **Yorum:** Öznitelikler sınıfları kısmen ayırıyor ama hiçbiri tek başına yeterli değil. Bir örnek: CR'yi en iyi
> ayıran öznitelik `body_velocity = 0`, ama havada asılı duran bir drone'un gövde hızı da 0'a çok yakın (medyan
> 0,26). Bu yüzden 2. notebook'ta özniteliklerle çalışan model, 172 m'deki sabit CR kaydının %93'ünü "Drone" diye
> sınıflandırıyor. Sinir ağları ise tam spektrumu gördüğü için bu ayrımı yapabiliyor.

---

## 9. Gürültü ekleme

### Hücre 13 — Gürültü fonksiyonunu doğrulamak

```python
noisy = ru.add_awgn(x, snr, np.random.default_rng(SEED + snr))
...
"measured_snr_db": ru.to_db(np.mean(np.abs(x) ** 2) / np.mean(np.abs(noisy - x) ** 2)),
"doppler_corr": np.corrcoef(clean_dp, ru.doppler_profile(noisy)[1])[0, 1],
"stft_corr": np.corrcoef(clean_sg.ravel(), sg.ravel())[0, 1],
```

`ru.add_awgn` her segmente karmaşık beyaz Gauss gürültüsü ekler. Gürültünün gücü segmentin kendi gücüne göre
ayarlanır: `gürültü gücü = segment gücü / 10^(SNR/10)`. Gürültü, **hiçbir işlemden önce**, ham karmaşık sinyale
eklenir; gerçek bir alıcıda da gürültü tam bu noktada sinyale karışır. Sonra bütün girdiler (spektrum, spektrogram,
öznitelikler) gürültülü sinyalden yeniden hesaplanır.

Bu hücrede 6. bölümdeki drone örneğine 6 farklı seviyede gürültü eklenip iki şey kontrol ediliyor:

![Aynı drone segmentinin spektrogramı, artan gürültüyle](../figures/noise_injection_example.png)

| Hedef SNR | Ölçülen SNR | Doppler benzerliği | Spektrogram benzerliği |
|---:|---:|---:|---:|
| 30 dB | 29,995 dB | 0,994 | 0,991 |
| 20 dB | 20,057 dB | 0,955 | 0,940 |
| 10 dB | 10,002 dB | 0,828 | 0,848 |
| 5 dB | 5,052 dB | 0,647 | 0,765 |
| 0 dB | −0,058 dB | 0,624 | 0,661 |
| −5 dB | −5,056 dB | 0,455 | 0,531 |

> **Yorum:**
> - **Fonksiyon doğru çalışıyor:** ölçülen SNR her seviyede hedefle neredeyse aynı.
> - **Benzerlik** (korelasyon; 1 = aynı, 0 = ilgisiz) gürültü arttıkça düşüyor. 10 dB'de temiz girdiye hâlâ %83–85
>   benziyor, −5 dB'de yarı yarıya.
> - **Görselde:** taban seviyesi her adımda aydınlanıyor. Gövdenin altındaki pervane lekesi 10 dB civarında
>   kayboluyor. Gövde çizgisi ise −5 dB'de bile görülebiliyor.
> - **Gürültü sinyalden güçlüyken gövde nasıl görünebiliyor?** FFT, 256 sweep boyunca hedefin enerjisini tek bir hız
>   kutusunda toplar; gürültü ise 256 kutuya eşit dağılır. Bu "işlem kazancı" yaklaşık 10·log₁₀(256) ≈ 24 dB'dir.
>   Bu yüzden −5 dB'lik bir sinyal bile spektrumda tabanın yaklaşık 19 dB üstünde bir tepe bırakır.

---

## 10. Modellere hazır verinin dışa aktarılması

### Hücre 14 — Dosyaları yazmak

```python
clean.drop(columns=["hash", "dup_of", "is_dup", "is_edge"]).to_csv(OUT_DIR / "segments.csv", index_label="row")
np.save(OUT_DIR / "iq.npy", iq)
np.save(OUT_DIR / "features.npy", features)
REPRESENTATIONS = {"doppler": ru.doppler_profile, "range_doppler": ru.range_doppler, "spectrogram": ru.spectrogram}
arrays = {name: ru.save_batched(OUT_DIR / f"{name}.npy", fn, iq) for name, fn in REPRESENTATIONS.items()}
windows = ru.scan_windows(clean, length=8)
```

- **`segments.csv`:** her segmentin kimlik kartı. Etiket, kayıt, grup, küme, uzaklık, zaman ve `snr_db` burada
  duruyor. Yardımcı sütunlar (hash vb.) atılıyor. Bütün `.npy` dosyalarının satır sırası bu tablonun `row`
  sütunuyla aynı: 1234. satırın spektrumu `spectrogram.npy[1234]`'te.
- **`iq.npy`:** temizlenmiş ham sinyal. Ham I/Q modelleri ve gürültü deneyleri bunu kullanır.
- **`ru.save_batched`:** 950 MB'lık spektrogram dosyasını tek seferde bellekte kurmak yerine 2048'lik parçalar
  hâlinde hesaplayıp doğrudan diske yazar.
- **Temsiller ve hangi modele gittikleri:**

| Dosya | Şekil (segment başına) | İçerik | Model |
|---|---|---|---|
| `doppler.npy` | 2 × 256 | Doppler spektrumu, dB: [mutlak, tepeye hizalı] | 1D-CNN |
| `range_doppler.npy` | 5 × 256 | Her menzil hücresinin Doppler spektrumu, dB | 2D-CNN |
| `spectrogram.npy` | 64 × 49 | STFT: 64 hız kutusu × 49 zaman penceresi, dB | 2D-CNN, ResNet-20 |
| `features.npy` | 8 | Fiziksel öznitelikler | Gradient boosting, MLP |

  **Doppler dosyasında neden iki kanal var?** Mutlak spektrum gövdenin hızını korur: CR 0'da, kuş 5 m/s'de.
  Hizalı spektrum ise hızdan bağımsız olarak hareketli parçaların şeklini verir. Hareketli bir platformdaki CR'nin
  gövde hızı 0 değildir ama hizalı spektrumunda yine hiçbir yan bant yoktur; iki kanal birlikte bu iki bilgiyi
  ayrı ayrı taşır.
- **`windows8.npy` (`ru.scan_windows`):** aynı kayıttan, zamanca ardışık 8 segmentin satır numaraları. Anten her
  0,1 saniyede bir geçtiği için 8 segment yaklaşık 0,8 saniyelik bir izlemeye karşılık gelir. Aralarında 0,15
  saniyeden uzun boşluk olan segmentler aynı pencereye konmaz; pencereler çakışmaz. Sonuç 8.816 pencere; tarama
  dizisini okuyan BiLSTM modelinin girdisi bunlardan kurulur.

### Hücre 15 — Normalizasyon istatistikleri ve sınıf ağırlıkları

```python
train = clean.index[clean["split"] == "train"].to_numpy()
counts = clean.loc[train, "category"].value_counts().reindex(ru.CATEGORIES)
"class_weights": (counts.sum() / (len(counts) * counts)).round(4).to_dict(),
"norm": {name: {"mean": float(a[train].mean(dtype=np.float64)), "std": float(a[train].std(dtype=np.float64))} ...},
```

**Sınıf ağırlıkları** `N / (K · N_sınıf)` formülüyle hesaplanır (N: toplam örnek, K: sınıf sayısı):

| Drone | Bird | Human | CR |
|---:|---:|---:|---:|
| 0,329 | 2,279 | 3,265 | 4,669 |

Bir CR hatası, bir drone hatasından yaklaşık **14 kat** pahalı sayılır. Böylece her sınıfın loss'a toplam katkısı
eşitlenir; model nadir sınıfları görmezden gelemez.

**Normalizasyon istatistikleri:** doppler (8,133 / 11,944), range_doppler (3,750 / 12,725), spectrogram
(0,442 / 12,111). Her özniteliğin de ayrı ortalaması ve std'si var.

> **Neden yalnızca train?** Ortalama ve std test verisinden de hesaplansaydı, test hakkında bilgi (seviyesi,
> yayılımı) eğitime sızmış olurdu. Bu, küçük ama gerçek bir veri sızıntısıdır. Kural basit: **eğitimde kullanılan
> her sayı yalnızca train'den gelir**, validation ve test'e olduğu gibi uygulanır.
>
> `dtype=np.float64`: 2 milyar sayının ortalaması alınırken `float32` toplama hatası birikebilir. Hesap bu yüzden
> daha hassas tiple yapılıyor.

Hepsi `dataset_info.json` dosyasına yazılır ve diğer üç notebook bu dosyayı okur.

### Hücre 16 — Son kontrol

```python
assert len(saved) == len(spec) == len(iq) and np.allclose(spec[123], ru.spectrogram(iq[123]))
assert (saved.loc[windows[:, 0], "split"].to_numpy() == saved.loc[windows[:, -1], "split"].to_numpy()).all()
```

- Dosyalar diskten geri okunur ve satır sayılarının tuttuğu doğrulanır.
- Rastgele bir satırın (123) kaydedilmiş spektrogramı yeniden hesaplanır ve ikisinin aynı olduğu kontrol edilir.
  Yani diske yazma sırasında satırlar kaymamış.
- Her pencerenin ilk ve son segmenti aynı kümede olmalı; pencereler kümeler arasında bölünmemeli.

**Çıktı (dosya boyutları):** spectrogram 950 MB, iq 776 MB, range_doppler 388 MB, doppler 155 MB, segments.csv
6,7 MB, features 2,4 MB, windows8 0,6 MB.

---

## Bu notebook'tan çıkanlar

1. Veri setinin resmî bölmesi **sızıntılı**. Kayıt bazlı yeni bölmeyle her test sonucu hiç görülmemiş uçuşlar
   üzerinde ölçülüyor.
2. Veri **dengesiz** (%78 drone). Ana ölçüt macro-F1 ve eğitimde sınıf ağırlıkları kullanılıyor.
3. Sınıflar arasında **40 dB'den büyük güç farkı** var ve güç uzaklığa bağlı. Her segment kendi gücüne bölünüyor,
   uzaklık hiçbir modele verilmiyor.
4. Ayırt edici bilgi, gövde çizgisinin **25–40 dB altındaki** mikro-Doppler'da duruyor. Bu yüzden bütün
   spektrumlar dB ölçeğinde.
5. Sınıfların **gürültü tabanı derinliği** çok farklı (Bird −30, CR −65 dB). Bu tek başına zararsız görünen ayrıntı,
   3. notebook'taki ana bulgunun kaynağı.

## Sorulabilecek sorular

**Neden resmî train/val/test sütunu kullanılmadı?** Çünkü aynı uçuşun 0,1 s arayla alınmış segmentlerini farklı
kümelere dağıtıyor. Model testte ezberlediği anları görür, skor şişer. 129 kaydın 126'sı bu durumda.

**Neden uzaklık modele verilmiyor? Gerçek bir radar uzaklığı bilir.** Bu veri setinde sınıflar farklı uzaklıklarda
kaydedildi (CR en uzakta). Uzaklık verilseydi model "uzaktaysa CR'dir" gibi bu veri setine özgü bir kural
öğrenebilirdi; başka bir sahada bu kural çöker.

**Kenar segmentlerini atmak bilgi kaybı değil mi?** 67 segment, verinin %0,09'u. Bu segmentlerin bir kısmı yapay
gürültüyle doldurulmuş; modele gerçek olmayan bir desen öğretmektense atmak daha güvenli.

**Neden complex64?** Ham veri complex128. Radar ölçümünün kendi hassasiyeti zaten complex64'ün sunduğundan çok
daha düşük olduğu için bilgi kaybı olmaz; bellek yarıya iner.
