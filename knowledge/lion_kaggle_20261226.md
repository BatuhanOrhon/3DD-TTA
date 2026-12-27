# LION geliştirme deneyi · Kaggle

**[Run] 27 Aralık 2026 · [Tamamlanan ölçümler](lion_kaggle_results_20261227.md)** · İki T4 işçisi başarıyla çıktı, Kaggle sürüm 1 kapandı ve 672 blok doğrulandı. Aşağıdaki kuyruk ve çalışma kayıtları tarihseldir. Bu deney için yeni oturum gerekmedi.

## 26 Aralık 2026 · 11.58 UTC · Kapsam ve kapasite

[User report/Code] Kullanıcı Kaggle CLI üzerinden iki GPU’yu verimli kullanarak [sabit N5 ve N8 deneylerini](lion_paper_protocol_20261226.md) başlatmamızı istedi. Ayrı Colab oturumuna müdahale edilmeyecek. Kullanıcının kendi Kaggle alanında yalnız özel betik, özel girdi ve özel çıktı. `research/lion-paper-20261226`, temel `afb7bdabe811a9f4357634b80858bd7737570b66`. Hazırlık dizini `result/preparation/lion_paper_20261226/kaggle/`. Başlangıçta 60 GPU saati kaldı. Kaggle CLI 2.2.6.

[Code] Önce kısa, verisiz donanım kontrolü. `kaggle kernels push -p "$K/probe" --accelerator NvidiaTeslaT4 --timeout 600`. Özel `batuhanorhon1/lion-t4-check-20261226`. Betik SHA-256 `05e9058928dcb53105c83528493235d77cefc1b6dd8917979ce35cca7f69067d`. İki cihazda ileri ve geri geçiş, CUDA ve derleyici sürümleri, kayıtlı genel LION ağırlığının SHA-256 kontrolü. Eksik cihaz, bellek, sayısal geçersizlik veya yanlış varlıkta bilimsel koşu yok. Doğrulanmayan indirme kullanılmaz.

[Code] Hedef her GPU’ya bir veri kümesini ayrı süreçle bağlamak. Kollar, ilk 80 + 80 eğitim nesnesi, 15 tür şiddet 5 ve temiz, çıkarım tohumları 0/1/2, iki başlık ve zaman paneli [r2 kaynak ve kimliklerine](evidence/lion_paper_20261226/uniform_snapshot.json) bağlı. Süreler Kaggle içinde yeniden ölçülecek. B1 ve B16 ayrı. Önce donanım ve gerçek modelle bellek kalibrasyonu. Tahmin kurulum ve doğrulama 10–50 dk, iki T4 eşzamanlı bilimsel hesap 5–11 saat, doğrulama ve aktarım 15–40 dk. Ücretli kaynak yok. Tek bilimsel iş için en çok 11 sa 30 dk, bu aşamanın toplam etkin bütçesi ilk tahminde 18 Kaggle GPU kota saati, kalan kota ve gerçek hızla yeniden değerlendirilecek. Durum, sürüm, kütük ve kapanmış sonuçlar izlenecek. Hata sonrası tekrar öncesi sunucu durumu ve mevcut birimler denetlenecek. Ham kayıtlar ve SHA doğrulanmadan başarı ya da hız savı yok.

## 12.10 UTC · İki GPU için çalıştırma kaydı

[Run] Önceden yapılan üç kısa GPU isteğinin ilk sürümleri CPU verdi. Kullanıcı GPU seçiminin açıldığını bildirdikten sonra 12.05 UTC'de `lion-gpu-preflight-20261226/2` isteği yapıldı, 12.10.27 UTC'de hâlâ kuyruktaydı. Hiçbir kısaltılmış bilimsel kol CPU'da çalıştırılmadı. [Run] Özel girdi `batuhanorhon1/lion-dev-inputs-20261226` sürüm 1 hazır, listelenen altı boyut yerelle eşleşti. Yerelde paket açılışı, eğitim etiketlerinin hariç tutulması, iki panel, tüm girdiler, sıkı model yüklemeleri ve dört durum özeti/küme geçti. Yerelde CUDA çağrıları ve yerel uzantı yüklemesi yalnız bu yükleme kontrolünde taklit edildi. Gerçek ileri/geri geçiş için GPU gerekir.

[Code] Özel çevrimdışı `batuhanorhon1/lion-t4-uniform-20261226` v1. `kaggle kernels push -p "$K/science" --accelerator NvidiaTeslaT4 --timeout 41400`. İlk kaynak ZIP SHA-256 `56707da7904bdee6b6880c076035f79916d8275b647b2a668e2d20cda8ceeb98`, betik `9941c04be797e500551a2437aa48f0696a02d3e3898f245899c121e3a995001d`. İki kart ve derleyici, altı SHA, JIT ve iki kartta yerel operatör sınaması bu işin içinde de zorunlu. İş başından 39.600 s sonra yeni blok yok. T4 başına bir görünür kart ve tek işçi. 0 ModelNet40-C, 1 ScanObjectNN-C. Yerel `/kaggle/working/<küme>/lion-dev-20261226-t4/` altında her blok için atomik ham çıktı ve özetli makbuz. B1/16 ısınma, B16 bellek denetimi, önce 240 eşli blok, ardından 48+48 süre bloğu. Ölçüm sırasında 10 saniyede bir GPU telemetrisi. Kota sınırı ilk kayıttaki gibi. Durdurma veya işçi hatasında `exit.json` ve kapanmış blokları al, kısmi sonucu tam sayma. Hizmet kesintisinde kalıcı çıktı garantisi yok. Aynı kaynak, koşul, ortam ve makbuzlar doğrulanamıyorsa farklı denemeleri birleştirme.

## Çalıştırma ve tekrar

[Code/Run] `research/lion-paper-20261226@6a07f72`. Yerel konum `3DD-TTA-worktrees/lion-paper-20261226`. [Çalıştırıcı](../scripts/run_lion_paper.py), [Kaggle ortamı ve işçiler](../scripts/kaggle_lion_paper.py), [paketleme](../scripts/pack_lion_kaggle.py), [özel girdilerin kimlikleri](evidence/lion_paper_20261226/kaggle_inputs.json). Scan için önceden alınan `inputs.zip` tesliminin 139 parçası, toplam SHA, ana bölme ve 19 üye denetlendi. Kaggle'a bu arşiv yüklenmedi. Sadece iki eğitim paneli, üç ağırlık ve iki DGCNN ağırlığıyla kaynaklarını içeren paket gitti. Geliştirme sınıfları yerelde tutulur. Özel veri kümesinin listeleme satırı boyut 0 bildirdiği için tek tek altı dosyanın bayt sayılarını da denetledik. İçerik denetimi için işin altı `INPUT_OK` satırı ayrıca gerekli.

[Code] Sabit r2 ZIP'indeki 60 üyeden yalnız `scripts/run_lion_paper.py` ve `models/lion.py` değişir. İlkinde çalışma kökü, alan kontrolü, günlük ve aşama sırası değişti. Colab için Drive kontrolü korunur. İkincisinde yalnız SHA ile doğrulanan dosya tanıtıcısından eski ağırlık okuması kullanılır. Kaggle paketine eksik yerel modüller, CUDA kaynakları ve sabitlenmiş paketler eklenir. T4 hedefi sm75, EMD tensör seçenekleri güncel API ile, deney kaydedicileri kapalı, eğitime özgü kayıp katmanı olmadan aynı Point-MAE. LION, iki sınıflandırıcı ve yerel/genel prior durumları aynı SHA denetimine tabidir. Yeni paket ortamı eski A100 süresiyle birleştirilmez. Her veri kümesinde karşılaştırma kendi kartında yapılır.

```sh
P=result/preparation/lion_paper_20261226
K=$P/kaggle
ID=batuhanorhon1/lion-t4-uniform-20261226
# Çalışan sürümü oku. Sorgulamak için yeni sürüm gönderme.
kaggle kernels status "$ID/1"
kaggle kernels logs "$ID/1" -f
kaggle quota
# Yeni ve boş hedeflere, sona ermiş sürüm için
kaggle kernels pull -m "$ID/1" -p "$K/replay1"
cmp "$K/replay1/lion-t4-uniform-20261226.py" "$K/science/lion.py"
kaggle kernels output "$ID/1" -p "$K/raw1" --page-size 200
```

[Code] Yeniden paketleme için `$P/r2/source.zip` [sabit kaynak açıklamasına](evidence/lion_paper_20261226/README.md) göre, `$K/assets` klasöründeki dosyalar yukarıdaki kimliklerle hazırlanır. PyPI kaynakları `loguru-0.7.3-py3-none-any.whl` ve `calmsize-0.1.3.tar.gz` aynı `$K` klasöründe. KNN wheel yolu ayrıca verilir. Temiz kopyada `python scripts/pack_lion_kaggle.py "$K" ~/Downloads/KNN_CUDA-0.2-py3-none-any.whl`. Betik SHA kontrolüyle üretilir. İlk sürümde 197 üye, 447.875 bayt ZIP. Kaggle CLI 2.2.6 `pull -m` ile sunucudan alınan kod, tekrar paketlendikten sonra da aynı baytları verdi. Özel, interneti kapalı betik, tek özel girdi ve `NvidiaTeslaT4` seçimi doğrulandı. 12.10.56 UTC'de sürüm 1 kuyruğa girdi.

[Run] `$K/tests.log` içinde [önceki kapsamla](evidence/lion_paper_20261226/README.md) 135 test, 59 alt test geçti. Eski [yeniden kodlama önbelleği](../tests/test_lion_reencode_depth.py) 102 çalışma ağacının hiçbirinde beklenen yerde yok, 1 test atlandı. Yeni test iç içe Kaggle dizinini, aynı boyutlu bozuk girdinin reddini ve dolu dizine yazmayı engellemeyi denetledi. `$K/local_load.log` gerçek ağırlıkların yerel durum denetimi. Bu aşama CUDA sonucunu veya üstünlüğü kanıtlamaz.

[Open] İki `NATIVE_OK`, iki `LOADED` ve iki işçinin B16 kalibrasyonu ile gerçek ilerlemesi ayrı izlenir. Sonuç için `exit.json` içinde iki sıfır, iki `LION_GRID_COMPLETE` ve `BOTH_COMPLETE` gerekir. CLI dosya sayfalamasını bitir. Her kümede `source.zip`, `config.json` ve 336 farklı makbuz ile karşılık gelen yükleri bekle. Kampanyayı `sha(canonical(cfg))` ile ve makbuzları `load_units` ile denetle. Yalnız servis durumu veya yalnız süre çıktısı başarı sayılmaz. [r2 karar ve çürütme ölçütleri](lion_paper_protocol_20261226.md) geçerli.

## 12.17 UTC · Kaggle içinde girdi doğrulaması

[Run] [İstekler ve SHA kayıtları](evidence/lion_paper_20261226/kaggle_submission.json). Özel ve internetsiz `lion-input-audit-20261226/1` işi yalnız girdi doğrulaması için CPU'da çalıştırıldı. Altı `INPUT_OK`, her iki panelin üye kimlikleri, DDIM100 adımları, iki ham LION durum özeti, her küme için Point-MAE ve DGCNN sıkı yüklemesi ve iki başlık durumu geçti. `ALL_INPUTS_OK` ve `COMPLETE`. `$K/raw-audit1/verified.json` SHA-256 `b3d01dbbe07f58fa29371625626b9b24ee63a0dfa0021f1b7f17026020eb4157`, çıktıdaki sekiz özet [panelle](evidence/lion_paper_20261226/panel.json) aynı. Sürümün kaynak ve metaverisi `$K/audit-pull` altında, kod yerel kaynakla bayt düzeyinde aynı. Listelemedeki toplam boyut alanı girdi erişimini engellemedi. CPU denetiminde hiçbir doğruluk veya süre ölçülmedi.

## 12.32 UTC · İzleme ve kabul

[Run/Open] Saat 12.32 UTC'de iki T4 isteği de `QUEUED`. CLI kullanım 0,00, kalan 60,00 GPU saati. API hata alanı boş. [Kaggle'ın kapasite açıklamasına](https://www.kaggle.com/discussions/product-feedback/766456) göre API işinin kuyruk süresi uzayabilir. Bu hesap için kesin sıra ve başlangıç zamanı bilinmiyor. [Donanım sınaması](https://www.kaggle.com/code/batuhanorhon1/lion-gpu-preflight-20261226) v2 ve [bilimsel iş](https://www.kaggle.com/code/batuhanorhon1/lion-t4-uniform-20261226) v1 sonuçları bekleniyor. Bilimsel işi yeniden göndermeden önce durum ve mevcut sonuçları kontrol et.

[Code/Run] `fb9baf3` ile [çıktı doğrulayıcısı](../scripts/check_lion_kaggle.py) ve [gönderim kaydı](evidence/lion_paper_20261226/kaggle_submission.json). İki test ilavesi ile son dar kapsam 136 test ve 59 alt test geçti, 1 eski arşiv testi atlandı. `$K/tests2.log`. Yerel geçici sentetik 672 blokluk teslimde tüm makbuzlar kabul edildi, aynı testte tek bir bozuk payload reddedildi. `$K/test_grid.py`, `$K/gridtest.log`. Sentetik sayılar araştırma sonucu değildir.

[Run] `$K/collect.py` SHA-256 `057228bfc958c4a9608d62dc8c847636646820cb5df213612e42811a3f68a030`. 12.28.04 UTC, süreç 47038. Yerel, tek seferlik ve salt okunur izleyici. İki sürümün durumunu `$K/collect.log` içinde 90 saniyede bir tutar. Sürüm sona erdiğinde kod ve metaveriyi denetler, başarılı hizmet durumunda ham sonucu indirir ve kabul denetimi yapar. Yeni GPU isteği, sürüm oluşturma veya oturum kapatma yeteneği yok. Yerel süreç kapanırsa, 36 saat dolarsa veya aynı işte altı sorgu/aktarım hatasına ulaşırsa otomatik takip kesilebilir. Sunucudaki gönderim bundan bağımsızdır. Hedefler `$K/delivery-preflight` ve `$K/delivery-submission`, her birinde `pull/` ve tamamlandıysa `raw/`. Devam için önce işlem numarasını, günlüğü ve Kaggle durumunu denetle.

```sh
tail -n 8 "$K/collect.log"
python scripts/check_lion_kaggle.py "$K/delivery-submission/raw"
```

[Code] Çıktı denetimi, işçi oturumu boyunca on saniyelik örneklerde her kartın ortalama kullanımını ve aynı anda iki kartın etkin olduğu örneklerin yüzdesini verir. Yükleme, ısınma ve iki işçinin farklı bitiş anları bu özette bulunur. Süre ve verim sonuçları ayrıca ayrıştırılmalıdır. Programın başarılı dönmesi ağırlıkla ilgili veya istatistiksel bir üstünlük savı oluşturmaz.

## 16.30.55 UTC · Her iki T4'te eşzamanlı ölçüm

[Run] Önceki kuyruk kaydı bu an itibarıyla tarihsel. Kısa kontrol v2 tamamlandı, `$K/delivery-preflight/raw/probe.json`. Ana iş `lion-t4-uniform-20261226/1` çalışıyor. İki `NATIVE_OK`, iki `LOADED` ve her kartta B1 ve B16'da 14'er ısınma. İşçi 408, GPU 0, ModelNet40-C. İşçi 409, GPU 1, ScanObjectNN-C. İkisinde de tohum 0 ile 0–43 numaralı 44/240 eşli blok kayda geçti. Henüz bağımsız 48+48 süre bloğuna gelinmedi. Her iki kartın ilk bloğu bitirdikten sonraki 15.12.29–16.30.55 UTC aralığında dakikada bir alınan 79 ölçümün tamamında ikisinin de kullanımı sıfırın üstündeydi. Ortalama GPU kullanımı sırasıyla %98,89 ve %98,99. Son bellek kullanımı 9.955 ve 9.953 MiB, kapasite kart başına 15.360 MiB. Kaynak `$K/progress-163055Z.log`, 97.735 bayt, SHA-256 `f961a4ef307736845e8a14be88db3b3f7c917865bf8cff39ee1eb41bdd9d1f41`. Bunlar dakika başına bir canlı örnek. Tüm oturumun on saniyelik telemetrisi ve bilimsel sonuçlar kabul aşamasında incelenecek.

[Run/Open] Yerel ilk izleyici 15.04.24 UTC'de art arda altı durum sorgusu hatasıyla durdu. Hata nedeninin ayrıntısı kaydedilmedi. Kaggle'daki iş sürdü. 16.30.31 UTC'de süreç 61151 ile yalnız ana sürüm için takip tekrar kuruldu. `$K/collect_resume.py`, SHA-256 `aa231478b5d5a73a393e225d04fc64d7403c6b14c006706377752c4c7cbf2c16`. İlk izleyicinin bitiş sınırı korundu. Geçici durum sorgusu hataları teslim denemesi sayılmaz. Yeni GPU işi gönderilmedi.

## 16.40 UTC · Yerel puanlama planı

[Code/Run] `research/lion-paper-20261226@bf69d7f`. [Yerel analiz](../scripts/report_lion_kaggle.py) r2 kararlarını hesaplar. Kaggle betiği, yörüngeler ve nominal karşılaştırmalar değişmedi. Kaynak `$K/delivery-submission/raw` yalnız indirilen ham çıktılardır. Puanlayıcı, kabul denetimini yeniden çalıştırır ve iki eğitim etiket dosyasının SHA-256 özetini, nesne sırasını ve bölmeyi doğrular. Dosyalar yereldir. Aşağıdaki komut yalnız doğrulanmış tam teslim için yeni dizine yazar.

```sh
K=result/preparation/lion_paper_20261226/kaggle
D=$K/delivery-submission
python scripts/report_lion_kaggle.py "$D/raw" "$D/recount"
```

[Code] `scores.csv` ve `conditions.csv` sırası dört son FPS, üç ara tekil okuma, tek terminal, PM ve LM. Dört son FPS ile PM aynı terminali paylaşır. `readouts.csv` içindeki `cheap` için PM eksi FPS4, `effects.csv` içindeki N8 mekanizma satırıyla aynı karşılaştırmadır. Bir kez sayılır. N5'te `P5_PM` eksi `T5_PM` son kararı ana uygulama sorusu. N8'de `gradient` ve `cheap` sırasıyla ayarlanmış gradyanlı SCD ve proksimal SCD. Her bütçede iki faktörün ana etkileri diğer faktörün iki düzeyinde ortalama farktır. Etkileşim proksimal PM kazanımı eksi gradyanlı PM kazanımı. Bu üç doğrusal farkta düzelen/bozulan hücreleri tanımsız bırakılır. Birebir kararlar için sayılar ve bozulma bazında `condition_effects.csv` korunur. `repair` ve `harm` karar sayılarıdır. Güven aralığı için örnekleme birimi nesnedir. Tohumlar aynı nesnelerle birlikte taşınır. Eşli 10.000 örnekleme, tohum 20261226. Bütün kümeler ve başlıklar ayrı.

[Code] `timing_blocks.csv`, `timing.csv` yalnızca taze kodlamalı Point-MAE panelini içerir. B1 ve B16'da her tekrar için 15 türün ortalama ms/girdisi, üç tekrarın ortalaması ve örnek standart sapması. B16 süresi 16'ya bölünür. Temiz satırlar ayrı. `audit.csv` ilk blok tekrarları ve son okuma, `parity.csv` aynı ayarlı iki gradyan uygulaması ve stil sabit iki yol, `shadow.csv` proksimal yörünge üzerinde sabit eşleşmede çokluk ve adım farkları. Aynı eşleşmeli adım farkı doğrudan doğruluk farkı değildir. `report.json` kampanyaları, GPU telemetrisini ve türetilmiş tablo özetlerini kaydeder.

[Run/Open] Yerel yapay 672 blokta giriş, puanlama ve bütünlük kontrolü geçti. Bir blok değiştirildiğinde kabul reddedildi. 138 test ve 59 alt test geçti, önceki Git dışı arşiv testi atlandı. `$K/synthetic_reporting2.log`, `$K/report_tests2.log`. `$K/score_on_delivery.py` süreç 62393, 16.40.35 UTC'de başladı. Çalışan izleyicinin ürettiği `acceptance.json` sonrası on tablonun içerik ve satır sayısı kontrolü, `$D/analysis/` ve `$K/analysis.log`. İlk izleyicinin 36 saatlik yerel süresine bağlı. Gerçek sonuç kabul edilmeden deney iddiası yok.

## 27 Aralık 2026 · Oturumun sonu

[User report/Run] Kullanıcı, son gerekli GPU ölçümünden sonra ayrıca izin almadan bu çalışmanın oturumunu kapatma talimatı verdi. Betiğin son işlemi iki işçiyi bekleyip çıkışlarını yazmaktı. Kaggle'da kiralanmış bir etkileşimli oturum bırakılmadı. 27 Aralık UTC ile son B16 blokları GPU 0 için 00.36.53, GPU 1 için 00.39.46. İki çıkış kodu da 0. Kaggle CLI ana sürüm için 00.40.40'ta `COMPLETE` bildirdi. Kısa kontrolün ikinci sürümü de kapalı. Sahip olunan çalışma bittiği için iptal, yeniden gönderim veya başka bir oturuma müdahale gerekmedi. `kaggle quota` 9,69/60 GPU saati kullanılmış ve 50,31 saat kalmış gösterdi. Hesaptaki sıradaki yenileme 2 Ocak 2027, 00.00 UTC. Kota hesabın tamamına ait. Kaynaklar `$K/gpu-exit.log`, `$K/collect.log` ve `$K/delivery-submission/raw/{gpu.csv,exit.json,lion-t4-uniform-20261226.log}`.

[Run] Aşağıdaki oranlar `nvidia-smi` örnekleridir. Ortak zaman aralıkları her evrede daha geç biten ilk bloktan daha erken biten son bloğa kadar alınmıştır. Oturum satırı hazırlık, kalibrasyon ve ilk işçinin bitişinden sonra ikinci işçinin kalan süresini de içerir. Derlemeden sonra, işçiler açıldığında ölçüm başladı. Her iki kartta en yüksek bellek kullanımı 9.955/15.360 MiB. Bu ölçüm tek yöntemin tahsis ettiği tensör belleğinden farklıdır.

| Aralık, UTC | Çift örnek | GPU 0 ModelNet40-C | GPU 1 ScanObjectNN-C | İkisi de etkin |
|---|---:|---:|---:|---:|
| İşçiler, 26 Aralık 15.05.27 – 27 Aralık 00.39.41 | 3.427 | %98,25 | %98,73 | %99,42 |
| Ortak eşli bölüm, 15.11.55 – 22.27.33 | 2.599 | %99,11 | %99,08 | %100 |
| Ortak B1, 22.30.47 – 22.40.32 | 59 | %84,68 | %86,63 | %100 |
| Ortak B16, 22.46.10 – 00.36.53 | 661 | %99,38 | %99,25 | %100 |

### Yerel kabul

[Run] Kaggle CLI, yedi sayfada 1.350 dosya ve ayrıca çalışma günlüğünü getirdi. 00.51.55 UTC'de 672 blok kabul edildi. İki işçi için ayrı ayrı 240 eşli, 48 tek girdi ve 48 toplu süre bloğu. Altı girdi özeti, iki yerel CUDA kontrolü, kaynak, durum, panel, nesne, makbuz ve satır sayıları doğrulandı. Çıktıların listesi `$D/remote_paths.txt`. Özel betik, sunucu imajı, 109.958.485 baytlık teslim ve iki kayıpsız yerel kopyanın [arşiv kimlikleri](evidence/lion_paper_20261226/t4_20261227/archives.json). Kaynak ZIP'in her iki nüshası da `$K/runtime.zip` ile aynı.

[Run] 00.52.45 UTC'de [puanlama raporu](evidence/lion_paper_20261226/t4_20261227/report.json) ve on CSV doğrulandı. `$D/recount` ile `$D/analysis` aynı. `$D/independent.py` ayrı CPU yönteminde iki öncelikli fark için 16 karşılaştırmayı doğruladı. `$D/archive_local.py` ham dosyaları kopyaladı, ortak günlüğü korudu ve yerel ZIP'lerde CRC ile üye içeriğini asıllarıyla karşılaştırdı. [Sonuçlar, karar ve yeniden sayım](lion_kaggle_results_20261227.md).
