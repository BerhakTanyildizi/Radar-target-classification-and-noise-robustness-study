# Notebook Rehberleri

Bu klasör, `fmcw/` içindeki dört notebook'u **hücre hücre** anlatır. Her hücre için üç soru cevaplanır:
**ne yapılıyor**, **neden yapılıyor** ve **çıkan sonuç ne anlatıyor**. Rehberlerdeki sayılar ve görseller
notebook'ların gerçek çıktılarından alındı.

## Okuma sırası

Notebook'lar bir zincir oluşturur; her biri bir öncekinin ürettiği dosyaları kullanır:

```text
data_explore.ipynb  ──►  models.ipynb  ──►  noise_robustness.ipynb  ──►  noise_training.ipynb
 veriyi temizle,          9 modeli temiz      eğitilen modelleri         4 modeli gürültüyle
 böl, girdileri üret      veriyle eğit         gürültü altında test et    yeniden eğit, karşılaştır
```

| # | Rehber | Notebook'un cevapladığı soru |
|---|---|---|
| 1 | [Veri keşfi ve hazırlık](1_data_explore.md) | Veri seti neye benziyor, hangi sorunları var, modellere nasıl bir girdi verilmeli? |
| 2 | [Modeller ve eğitim](2_models.md) | Hangi model hangi girdiyle ne kadar başarılı? |
| 3 | [Gürültü dayanıklılığı](3_noise_robustness.md) | Sinyal gürültülenince modellere ne oluyor, neden? |
| 4 | [Gürültüyle eğitim](4_noise_training.md) | Modeller gürültüye dayanıklı hâle getirilebilir mi, bedeli ne? |

Ortak kod iki dosyada durur ve rehberlerde sık sık geçer:

- [`fmcw/radar_utils.py`](../../fmcw/radar_utils.py) (`ru.`): sinyal işleme. Doppler spektrumu, spektrogram,
  öznitelikler, gürültü ekleme ve kayıt bazlı bölme.
- [`fmcw/radar_models.py`](../../fmcw/radar_models.py) (`rm.`): model mimarileri ve model listesi.

## Kısa kavram sözlüğü

Rehberlerde geçen temel kavramlar. Her biri ilk geçtiği yerde ayrıca açıklanır; burası hızlı bakmak içindir.

### Radar ve sinyal

| Kavram | Kısaca |
|---|---|
| **FMCW radar** | Frekansı sürekli artan kısa dalgalar (*sweep*) gönderen radar. Yankının gecikmesinden uzaklık, sweep'ten sweep'e değişen fazından hız ölçülür. |
| **Sweep** | Radarın tek bir frekans taraması. Bu radar saniyede 17.000 sweep yapar. |
| **Menzil hücresi** (*range cell*) | Uzaklık ekseninde 0,94 m'lik bir dilim. Her segmentte hedef ortadaki hücrededir (5 hücreden 2 numaralı). |
| **Segment** | Bir örnek: 5 menzil hücresi × 256 ardışık sweep = 15 ms'lik kayıt. |
| **I/Q (karmaşık sinyal)** | Her ölçüm bir karmaşık sayıdır: büyüklüğü yankının gücünü, açısı (faz) yankının o anki konumunu taşır. |
| **Doppler etkisi** | Hareket eden bir hedefin yankısının fazı her sweep'te biraz daha döner. Dönme hızı, hedefin radara yaklaşma/uzaklaşma hızıyla orantılıdır. |
| **FFT** | Bir sinyali içerdiği frekanslara ayıran işlem. 256 sweep'e uygulanınca "hangi hızda ne kadar enerji var" sorusunun cevabını, yani Doppler spektrumunu verir. |
| **Mikro-Doppler** | Gövdenin dışındaki hareketli parçaların (pervane, kanat, kol-bacak) ürettiği ek Doppler bileşenleri. Hedefin "parmak izi"dir. |
| **Spektrogram (STFT)** | FFT'yi kısa, kayan pencerelerde tekrar tekrar almak. Sonuç, hız içeriğinin zamanla nasıl değiştiğini gösteren bir görüntüdür. |
| **Range-Doppler haritası** | Her menzil hücresinin Doppler spektrumunu alt alta koymak: uzaklık × hız görüntüsü. |
| **dB (desibel)** | Güç oranlarının logaritmik ölçüsü: 10 dB = 10 kat, 20 dB = 100 kat, 30 dB = 1000 kat. Çok zayıf ve çok güçlü bileşenleri aynı grafikte görmeyi sağlar. |
| **SNR** | Sinyal gücü / gürültü gücü, dB cinsinden. 10 dB: sinyal gürültüden 10 kat güçlü; 0 dB: eşit; −5 dB: gürültü yaklaşık 3 kat güçlü. |
| **Gürültü tabanı** (*noise floor*) | Spektrumda hedefin olmadığı hızlardaki taban seviyesi. Hedef zayıfsa taban tepeye yakın, güçlüyse çok aşağıdadır. |
| **AWGN** | Toplanır beyaz Gauss gürültüsü: her frekansa eşit dağılan, alıcı elektroniğinin ürettiği türden rastgele gürültü. |

### Makine öğrenmesi

| Kavram | Kısaca |
|---|---|
| **Train / validation / test** | Model train ile öğrenir, validation ile ayarlanır (en iyi epoch seçilir), test ile **bir kez** ölçülür. |
| **Veri sızıntısı** (*data leakage*) | Test verisinin bir parçasının eğitime sızması. Model ezberler, test skoru olduğundan yüksek çıkar. |
| **z-score** | `(x − ortalama) / std`. Değerleri 0 civarına ve ±1 ölçeğine getirir; istatistikler yalnız train'den alınır. |
| **Epoch / batch** | Epoch: eğitim verisinin tamamının bir kez görülmesi. Batch: her adımda işlenen küçük paket (burada 256 örnek). |
| **Loss** | Modelin ne kadar yanıldığını ölçen sayı. Eğitim bu sayıyı küçültmeye çalışır. |
| **Sınıf ağırlığı** | Nadir sınıflardaki hatayı daha pahalı sayan katsayı; dengesiz veride model "her şeye çoğunluk sınıfı de" kolaycılığına kaçmasın diye kullanılır. |
| **Erken durdurma** | Doğrulama skoru belirli sayıda epoch boyunca iyileşmezse eğitimi durdurmak ve en iyi ağırlıklara dönmek. |
| **Checkpoint** | Kaydedilmiş model ağırlıkları (`.pt` dosyası). |
| **Precision / recall / F1** | Precision: "X dediklerimin kaçı gerçekten X?". Recall: "Gerçek X'lerin kaçını buldum?". F1: ikisinin dengesi. |
| **Macro-F1** | Sınıfların F1 skorlarının düz ortalaması. Nadir sınıflar da çoğunluk sınıfı kadar sayılır; bu projenin ana ölçütü. |
| **Karmaşıklık matrisi** | Satırı gerçek sınıf, sütunu tahmin olan tablo. Köşegen doğru tahminleri, köşegen dışı hangi sınıfın neye karıştırıldığını gösterir. |
| **Kısayol öğrenme** (*shortcut learning*) | Modelin asıl özelliği değil, eğitim verisinde tesadüfen sınıfla birlikte görünen kolay bir ipucunu öğrenmesi. |
| **Veri artırma** (*data augmentation*) | Eğitim örneklerini kontrollü biçimde değiştirerek (burada gürültü ekleyerek) çoğaltmak. |
