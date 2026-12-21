# İki veri kümesinde üç aday ve üç kontrol

[User report/Plan, 20 Aralık 2026 18.12 UTC] Kullanıcı [DGCNN hız çalışmasından](dgcnn_gate_20261220.md) sonraki altı kollu değerlendirmeyi ve seçilecek ikinci bir kaynak ağı onayladı. Bu işi yürüten Codex, research/paired-final-20261220, 3DD-TTA-worktrees/paired-final-20261220, başlangıç 705d586. Önceki ve bu görev için atanmış aynı hazır tta-scan-preserve-l4-20261220-r1, gpu-l4-s-ass1a0-uqbj3fv12f51. d099084c-b5b4-4be1-af98-3660fac13adb, iki boş çekirdek 2a408db82ef6 ve 67cedb888945. 377,21 CU, 2,73 CU/saat. Oturum kapatma izni yok. Yalnız salt okunur durum, dosya kimlikleri, Drive makbuzu ve kaynak kontrolü. result/preparation/paired_final_20261220/preflight.py, colab exec -s tta-scan-preserve-l4-20261220-r1 -f preflight.py --timeout 180. Yeni GPU işi başlamadan önce kimlik ve kapsam kaydedilecek.

[Run/Plan, 18.16 UTC] İlk salt okunur CLI preflight bağlantısı kayboldu. Atama ve boş çekirdekler doğrulandı, istemci 38087 yerelde sonlandırıldı. preflight_2.log aynı VM, CUDA boş, a458cd46 ve 211 GB boş disk doğruladı. receipts.py ile ModelNet40-C 17 dosyanın SHA-256 ve boyutu [ModelNet kaydı](evidence/modelnet_trajectory_20261025/asset_provenance.json) ile eşleşti. scan_check.py envanterinde görülen eski Drive üretim ZIP'i değerlendirme girdisi olamaz. Scan için yalnız kabul edilmiş [teslim makbuzu](evidence/cloudfixer_scan_20261128/preparation.json) ve 52d7c480 kaynak paketindeki scan_input_delivery.json kullanılacak. Aynı atamaya colab exec -s tta-scan-preserve-l4-20261220-r1 -f admit.py --timeout 900 ile Drive'daki 139 parça ve ZIP, 17 dizi, kaynak ve eğitim deneyi arşivi denetlenir. Herhangi bir uyuşmazlık Scan çalışmasını durdurur. ModelNet40 CurveNet checkpoint kimliği 1288beba. [Varlıklar](evidence/paired_final_20261220/assets.json) GSDTTA Scan DGCNN ve CurveNet yanında ModelNet40 SVWA DGCNN ve CurveNet için geçerlidir. Test sonucu okunmadı.

## Ön kayıt

[Run/Plan, 18.23 UTC] İlk atama ve boş durum tekrar doğrulandı. Tek L4, 376,75 CU, tarife 2,73 CU/saat. admit.log tam 139/139 parça, birleştirme SHA-256 35509cfa7fa3750830991db5fca85a6eb9dc7b6d20073e5e87218bc9e43d81a4, VM üzerinden 17/17 dizi. Hiçbir eski geçersiz üretim makbuzu ile yükleme yok. cli_setup_verification.json ve önceki aynı VM kurulum kaydı [önceki pilot](dgcnn_gate_20261220.md) ile aynı. Öncelikle ScanObjectNN-C main_split 581, ardından ModelNet40-C 2.468 test satırı, orijinal sırada tüm kimlikler. 15 tür şiddet 5, temiz ayrıca. 48.784 farklı girdi, 585.408 sınıflandırma kararı. Test geçmişi [denetimde](scan_publication_audit_20261219.md) yer alıyor. Bu faz yöntem veya eşik aramaz.

[Plan] Birincil yöntem koşullu XYZ t0 + LION G, birincil sınıflandırıcı DGCNN. CurveNet aynı koşullarda ikinci sınama. İki kümede ve her ağda sonuçlar ayrı. Karşılaştırma yerel tek oylu CF30. Ham kaynak, rastgele D ile eşlenmiş sıfır XYZ PM ve t0 da kaydedilecek. D ve sıfır XYZ aynı gözlem, ortak önişleme, t50 yüzey kontrollü PCA, N8/K80, SCD τ=0,1 %95, PM 20/10/0. D rastgele başlangıçlı kontrol, farklı girdi işlemleri kullanan eski D sonuçlarına doğrudan eşit olduğu ileri sürülmeyecek. XYZ t0 PM ile aynı gidişte son geometriyi tek sınıflandırmayla okur. Koşullu kural eşlenmiş kaynak ve t0 farklıysa ortalama posteriorlu LION G kullanır. G kaynağı doğrularsa kaynağı, aksi halde t0'ı seçer. Scan için GSDTTA'nın 15 sınıflı yazar ağırlıkları, ModelNet için doğrulanmış SVWA 40 sınıf. Her ikisinde CurveNet'in iki tekil boyut onarımını çoklu örnek çıktısı üzerinden doğrula.

[Plan] Tohum 0, nesne anahtarı tür sırası × küme boyutu + satır. B1, ağlar arasında etiketsiz aynı geometri. Tam doğruluk için aynı girişin CF30, D ve sıfır başlangıç işlemlerini bir kere hesapla. Koşullu yöntemde LION'u yalnız anlaşmazlık olan başlık için değerlendir. [Protokol](evidence/paired_final_20261220/protocol.py) 20261226 ile test sonucundan bağımsız önceden 16 farklı nesne seçer, bunların 16 koşulunda iki mimari ve altı yöntem için 6.144 tamamen ayrı zamanlı yürütme yapar. İkinci CF30 kararlarını ve bütün bağımsız tekrarların farkını sakla. Girişten karara duvar saati, ms, ısınma ve disk hariç, ortalama ve p95. Karşılaştırmalar 20261227 ile 10.000 eşli bütün nesne tekrarı. İki kümede ayrı olarak CF30'a karşı %95 alt sınır bozuk doğrulukta >0, temizde >−1 puan ve ortalama hız oranı >1 aranacak. Bir mimaride gösterilen sonuç diğerine mal edilmeyecek. Test sıralaması birincil yöntemi değiştirmeyecek. Tek tohumun ve aynı tohum tekrar farklarının sınırlarını raporla.

[Plan] 20261220T182000Z_paired_final. İlk deneme r1, yerel result/preparation/paired_final_20261220/ içinden colab exec -s tta-scan-preserve-l4-20261220-r1 -f exec_r1.py --timeout 270000. Kayıt ve gözetim aynı birincil süreçten. Önceki pilotlar ve paylaşılan hesap üzerinden tüm faz için yaklaşık 34–60 L4 saati, 93–164 CU. İlk gerçek bloklarla yenile. Tüm girişimler 23 Aralık 18.30 UTC (72 saat civarı), 210 CU, 3,1 CU/saat ve en az %20 boş bellekle sınırlı. Sabit tek nesne, en büyük 2048 nokta ve temiz ısınma. Atama, Drive, makbuz, dizi, ağırlık, CUDA, sonluluk, zaman, OOM veya bütünlük hatasında dur. Uzun süre için VM süre garantisi yok. Kesinti olursa sunucu, PID, çekirdek ve Drive doğrulanmadan yeni çalışma başlatma. Aynı VM kurtarılamazsa yalnız proje yönergesindeki yeni on hücreli kurulumdan ve yeni GPU/Drive doğrulamasından sonra aynı planla boş bloklardan sürdür. Etkin işi çoğaltma ve eski kanıtı değiştirme. Oturumu kapatma izni yok.

[Plan] Drive MyDrive/thesis/result/paired_final_20261220/20261220T182000Z_paired_final/ altında ortak sabit ayarlar, kurtarma dosyaları, attempts/r1/ altında tam kaynak, kurulum, ortam, komut, günlük, PID ve durum, blocks/ altında 32 nesnelik çift doğrulanmış 1.552 blok. Her 16 koşul ve iki küme için archives/ altına ayrı tam ZIP, tablo ve ham skorlar. Sonunda tables/ altına tüm küme hesapları. result/{scanobjectnn_c,modelnet40_c}/paired_final_20261220/ altında CLI ile iki kopya denetiminden sonra arşivleri doğrula. Bir koşulun bitmesi tam sonuç değildir. İlk 7 yerel test geçti.

[Code/Plan] r1 için exec_r1.py, SHA-256 kimlikleri. SOURCE a31e6794b6e755ea6a109984da99e20d917df48b CFG e9950b75292f334ca5f1caf41aeb38019bf8f16d8c955212f3d66dea7be58866 PACKAGE b8270388540ea9d2370f091e484c29873f4b281ae95d9b47b210246e1f7f5400 LAUNCH a5ffecdeffd1adf87b7c0f6cc4f50cd679833c358eacd69a0f00f78024546e22 CELL 7c4265b1890461a3d104075e95b8d1cd663f4b2403b7912338e14e757d7af1d4

[Run, 18.24 UTC] r1 başlangıcı 18.23.57, CLI 39149, yerel kabuk 39132, log result/preparation/paired_final_20261220/run_r1.log. Uzak /content/20261220T182000Z_paired_final_r1, timeout 128991, Python 129376. SOURCES_AND_WEIGHTS_VERIFIED ve BENCHMARK_INPUTS_VERIFIED 17 17 geçti. Aynı VM'deki yerel sıraları CLI ile iki etiket dosyasından denetle, SHA-256 e54a3886 ve 97b6e660 eşleşti. 18.25 UTC iki CurveNet çoklu/tekil eksen kontrolü, 2048 nokta 17,626 sn ve temiz 7,031 sn başlangıç ısınmaları geçti. Bu sayılar birden fazla yolu içerir, yöntemlerin tekil gecikmesi değildir. 2048 nokta 1.177.904.640 bayt tepe ayrılmış GPU belleği, 22.161.784.832/23.659.151.360 bayt boş. Kaynak, kişisel kopyadan yalıtılmış ve dondurulmuş. Tam sonuç bekleniyor.

## Devam kaydı

[Run, 18.30 UTC] İlk 32 ScanObjectNN-C temiz nesnesinin tam skor bloğu Drive'dan CLI ile ilk kez result/preparation/paired_final_20261220/first_block_0000.npz konumuna indirildi. SHA-256 ca7e06903542f4570d7752c06c7b0900f5d69f31c3e258ef38a1d29bc3d7df73. Bağımsız [doğrulayıcı](evidence/paired_final_20261220/verify.py) iki etiket dosyasını, bu bloğun kimliklerini, tohumlarını, çağrılarını, zamanlama alt grubunu, her birinin iki mimaride altı kararını ve ham skorların yeniden sayımını onayladı. İlk 3 blokta süreler 84,38, 76,40, 75,79 sn. 96/48.784 toplam giriş. Yalnız temiz örneklerdeki 2,46 sn/girdi hızını doğrusal uygularsak 33,4 saat. Bozulma maliyeti, tekrar ve kesintiler nedeniyle ön kayıt aralığını koru. 91 yerel test, 52 alt test geçti, eski üreticide beş uyarı. Tamlık ve tüm tablolar henüz açık.

[Code/Run] [Arşiv aktarım süreci](evidence/paired_final_20261220/collect.py) 18.29.16 UTC yerel PID 39595. Sadece CLI dosya aktarımı, bütünlük ve sayım yapar. Çekirdekte hücre başlatmaz. Hazırlık klasörü result/preparation/paired_final_20261220/ içinde progress_r1.json, run_r1.log, collector_r1.log, plan_r1.json ve iki etiket dosyası. Her arşiv için Drive ve VM kopyası, denetim ve iki farklı küme için hazırlık altında recount/ dizini. Uzak komut zaman aşımı, kota veya atama kaybı olursa toplayıcı kendiliğinden GPU isteyemez. Yalnız CLI zaman aşımı/bağlantı kaybı durumunda çalışan hesaplamayı kesme. Kernel, Drive günlükleri, çıkış kaydı ve en son blok SHA-256 kontrolünü yap. İlk adım colab sessions ve colab usage ile süreçlerin ve günlüklerin durumunu ayrı kontrol etmek. Bu çalışmanın sahibi bu Codex görevidir. Başka bir çalışma bu oturumu kullanmamalı.

[Plan] R1 bitmeden başka değerlendirme açma. Aktarım süreci durur ve aynı r1 tahsisi çalışıyorsa, yerel ağ/çıktı hatasını düzeltip depo kökünde python -B -u knowledge/evidence/paired_final_20261220/collect.py r1 ile tekrar denetle. Aynı atama yoksa yeni VM'nin 10 hücreli kurulumunu, interaktif Drive iznini, aynı L4 ortam ve veri doğrulamasını tamamla. Önce arşivleri eski oturumun Drive klasöründen kurtar. Yeni deneme kimliğiyle build.py kullan, önceki sabit CFG özetinin aynı olduğunu doğrula. Kaybolan VM'nin eski arşivleri için iki farklı VM indirmesi bekleme, daha önce kaydedilen makbuz ve güncel Drive kopyası ile gerçek durumu ayrıca belgele. Önceki tamamlanmış bloklar yeniden hesaplanmaz. Kısmi dosyanın veya yanlış SHA'nın üzerine yazma. Yeni ajan veya kullanıcı yeni karar vermedikçe test sonuçlarına göre ayar değiştirme.

## ScanObjectNN-C temiz test bölümü

[Run, 20 Aralık 2026 18.49 UTC] [Temiz doğruluk ve farklar](evidence/paired_final_20261220/scan_clean.csv) · [Makbuz](evidence/paired_final_20261220/scan_clean_receipt.json). 19/19 blok, 581 ayrı test taraması, 6.972 ana sınıflandırma kararı. VM ve Drive'dan iki ayrı indirme, 1.730.033 bayt ve SHA-256 35bfe23277a62405497e89e21ad072cee74c63f905b2e43426512b3790224dd7 aynı. Ham arşiv result/scanobjectnn_c/paired_final_20261220/20261220T182000Z_paired_final_scan_original.zip. Blok hesap süreleri toplamı 1380,4 sn, soğuk başlatma ve arşiv hariç. İki mimari ve altı yöntem ile zamanlı bağımsız tekrarlar bu süreye dahil.

| Temiz test, % | DGCNN | CurveNet |
|---|---:|---:|
| Kaynak | 77,28 | 78,83 |
| CF30 | 75,04 | 75,22 |
| Eşlenmiş D | 70,57 | 72,12 |
| Sıfır XYZ PM | 74,01 | 75,22 |
| Sıfır XYZ t0 | 75,22 | 75,73 |
| Koşullu XYZ t0 + LION G | 77,97 | 77,11 |

[Run/Inference] Koşullu yöntem eksi CF30, DGCNN +2,93 [+0,34, +5,51] ve CurveNet +1,89 [−0,52, +4,48] puan. Her ikisi de bu bölümde önceden seçilmiş −1 puan temiz alt sınırını karşılıyor. CurveNet'te aralık sıfırı içeriyor. Kaynağa göre DGCNN +0,69 ve CurveNet −1,72 puan. Karşılaştırmalar [rapor kodunda](evidence/paired_final_20261220/report.py) aynı 581 kimlik üstünde 10.000 nesne tekrarı, 20261227 seçimi, tek çıkarım tohumu. 384 eğitim taramasındaki temiz yüzdeler bu test satırlarının doğruluğu değildi. Bu tek bölümle bozulmalarda veya ModelNet40-C üzerinde bir sonuç çıkarılamaz.

[Run/Open, 18.51 UTC] İlk bozuk koşul Uniform devam ediyor. Tam koşullar doğrulandıkça result/preparation/paired_final_20261220/report_r1.md güncelleniyor. Yalnız yerel dosyaları okuyan raporlama PID 40218, CLI 39149 ve yerel toplayıcı 39595. Tek seferlik bu yardımcılar aktif görevle sınırlı. Tam test karşılaştırması sonuçlanmadı. Yeni bir eşik, aday veya yöntem seçilmedi.

### LION'un ek katkısı ve sürelerin sınırı

[Run, 18.55 UTC] Aynı arşivde DGCNN için 581 girdide 92 anlaşmazlık oluştu. LION bunların 35'inde t0 kararını değiştirdi. 22 yanlış düzeldi, 6 doğru bozuldu, diğer 7 tarama iki kararda da yanlış. CurveNet'te 94 anlaşmazlık, 40 değişim, 18 düzeltme, 10 kayıp ve 12 yanlışın başka bir yanlışa dönüşmesi var. Böylece t0'a göre net artış 16 ve 8 doğru. Bu, öncelikle karar kuralının katkısını gösterir. LION tek başına denenmedi. Koşula giren eşlenmiş kaynak kararı, ham sınıflandırıcıdan DGCNN'de 2, CurveNet'te 8 nesnede ayrıldı.

[Run/Inference] B1 için önceden çekilen **16 temiz nesnenin hiçbirinde LION çağrılmadı**. Koşullu ve CF30 ortalama süreleri DGCNN'de 225,41 ve 722,05 ms, CurveNet'te 478,13 ve 846,91 ms. Bu küçük örnek, koşullu yöntemin temiz kümenin tamamındaki LION maliyetini temsil etmiyor. Örnek seçimini değiştirmeden, bozuk 240 ölçümde de çağrı oranını tam küme ile karşılaştır. Bu süreleri genel hız kazancı diye kullanma.

[Run/Code] Tekrarlarda DGCNN için 96 kararın tamamı ve CurveNet için 93/96 karar aynı. CurveNet CF30 ikinci geçişinde 31. kimlikte başka bir yanlış, 128'de doğru yerine yanlış, 379'da yanlış yerine doğru üretildi. Her iki geçiş 13/16 doğru. Nesne anahtarı ve NumPy/Torch tohumu [CF30 yolunda](evidence/scan_preserve_20261220/latency.py) yeniden kuruluyor. [Önceki kontrollü tekrar](scan_preserve_20261220.md) aynı rastgele durumla gradyan farklılıkları göstermişti. Bu koşuda ara gradyanlar saklanmadı, kesin sebep saptanmadı. Ana doğruluğa yalnız ilk karar girer. Eşli aralıklar aynı girdi ikinci kez işlendiğinde oluşabilecek oynaklığı kapsamaz.

### Önceki arşivlerin doğrulanması

[Code, 18.58 UTC] Yerel yeniden başlatma denetiminde eski toplayıcının PRIOR_ARCHIVE satırını atladığı görüldü. Bu, kesinti sonrası zaten tamamlanmış koşulları son toplamdan eksiltip yerel sonuç hesabını bekletebilirdi. [Toplayıcı](evidence/paired_final_20261220/collect.py) artık bu satırları ayrıca sayar. [Doğrulayıcı](evidence/paired_final_20261220/verify.py) kayıtlı plan_r1.json ile eski arşivi, yeni planla ortak çalışma kimliğini, dosya konumunu, paket ve durum özetlerini, son saati ve tüm bilimsel ayarları denetler. İkinci VM kopyası alınamayan kurtarma ayrı işaretlenir. Önceki yerel plan dosyalarını sakla. Her yeni bilimsel koşul için normal VM ve Drive çift kontrolü sürer.

[Code/Run] Gerçek temiz ZIP üzerinde ağsız ve geçici r2 kimliğiyle 581/581 nesne doğrulandı. Değiştirilmiş paket, son saat, önceki sıra ve farklı tohum reddedildi. Yalnız Drive kopyası kalması durumu geçici klasörde iki kez denendi. Gerçek bir VM kesintisi ya da r2 başlatması olmadı. Çalışan GPU kodu, parametreler ve r1 izleyicisi aynı.

## ScanObjectNN-C Uniform, şiddet 5

[Run, 20 Aralık 2026 19.17 UTC] [12 sonuç ve eşli farklar](evidence/paired_final_20261220/scan_uniform.csv) · [Arşiv kaydı](evidence/paired_final_20261220/scan_uniform_receipt.json). İkinci tamamlanan koşul. result/scanobjectnn_c/paired_final_20261220/20261220T182000Z_paired_final_scan_uniform.zip, 1.785.793 bayt, SHA-256 948ec0063b6d371758c51656b38bb25e982d99de460d541733a5b4751323503c. VM ve Drive kopyaları birebir. Blokların hesap süresi 1583,67 sn, 19/19 blok, 581 nesne.

| Yöntem | DGCNN % | CurveNet % | DGCNN ort. ms | CurveNet ort. ms |
|---|---:|---:|---:|---:|
| Ham kaynak | 49,57 | 44,75 | 5,09 | 130,44 |
| CF30 | 69,02 | 67,81 | 723,40 | 850,61 |
| Eşlenmiş D | 57,49 | 54,56 | 225,63 | 345,60 |
| Sıfır XYZ PM | 71,77 | 71,26 | 225,15 | 343,54 |
| Sıfır XYZ t0 | 69,36 | 71,08 | 212,66 | 340,71 |
| Koşullu XYZ t0 + LION G | 64,72 | 67,47 | 566,28 | 990,69 |

[Run/Inference] Sıfır XYZ PM eksi CF30 farkı DGCNN'de +2,75 [−0,17, +5,68], CurveNet'te +3,44 [+0,52, +6,20] puan. Koşullu eksi CF30 aynı sırayla −4,30 [−7,40, −1,38] ve −0,34 [−3,10, +2,41]. Bu aralıklar yalnız bu tür için açıklayıcıdır. 10.000 tekrarda 581 kimliğin eşli farkları kullanıldı. Çoklu karşılaştırma düzeltmesi uygulanmadı. Ana sınama bozuk 15 koşulu birlikte ele alacak.

[Run] Eşlenmiş kaynakla t0 uyuşmadığında LION G, DGCNN'de 239/581 kez çağrıldı. 84 t0 kararı değişti. 10 yanlış düzeldi, 37 doğru bozuldu. CurveNet'te LION 250/581 kez çağrıldı, 57 değişiklikte 7 düzeltme ve 28 kayıp var. Böylece t0'a göre net −27 ve −21 doğru. Temiz koşulun tersine, kaynağı tekrar seçmek bu bozulmada zararlıydı. Bu gözlem tek başına VAE'nin geometrik başarısını ölçmez.

[Run] 16 zamanlı örnekte LION 6 ve 8 kez çağrıldı. PM'nin CF30'a göre ortalama hız oranları 3,21× ve 2,48×, koşullu yöntemin 1,28× ve 0,86×. İki mimaride de CF30 ikinci geçişinde bir doğru kaybedildi. Kalan yöntemlerin zamanlı tekrarlarında sınıf değişmedi. Koşullu p95 DGCNN 1151,45 ms, CurveNet 1529,20 ms. CF30 p95 sırasıyla 737,56 ve 870,30 ms. Süre örneği küçük.

[Open] Gaussian ilk bloğu geçti. İki koşul 1.162 girdi ve 13.944 ana karar içeriyor. İki koşulun ortalama hesap maliyeti 2,55 sn/girdi. Tüm girdiler bu hızda olsaydı 34,6 saat gerekirdi. Nokta sayısı, LION çağrıları ve ikinci kümenin farklı olması nedeniyle 34–60 saatlik aralık korunuyor. Ne birincil yöntem değişti ne de nihai baseline kararı verildi.

## Dört gürültü türünde genelleme

[Run, 20 Aralık 2026 21.41 UTC, Türkiye 21 Aralık 00.41] [Ara sonuçlar](evidence/paired_final_20261220/scan_noise4.csv) · [Dört arşiv ve kimlikleri](evidence/paired_final_20261220/scan_noise4_receipts.json). Uniform, Gaussian, Impulse ve Upsampling kümesi [önceki analizdeki](evidence/scan_mean_20261220/analysis.py) noise4. Her koşulda 581 aynı test nesnesi, toplam 2.324 karar/yöntem/ağ, hız için 16 kimliğin dörder görünümü. 76 blok, 4 ZIP, iki kopya doğrulandı. Ham veri result/scanobjectnn_c/paired_final_20261220/ altında. Tek çıkarım tohumu. Dört görünümü birlikte tutarak 581 nesne üzerinde 10.000 eşli bootstrap çekimi (20261227). Bozuk 15 türün birincil sonuç tablosu bekleniyor.

| Yöntem | DGCNN % | CurveNet % | DGCNN ms | CurveNet ms |
|---|---:|---:|---:|---:|
| Ham kaynak | 53,18 | 43,50 | 5,92 | 198,01 |
| Yerel CF30 | 68,98 | 68,50 | 1011,42 | 1206,09 |
| Eşlenmiş D | 58,73 | 55,98 | 321,20 | 509,53 |
| Sıfır XYZ PM | 70,31 | 70,74 | 322,64 | 508,06 |
| Sıfır XYZ t0 | 68,80 | 69,58 | 305,15 | 497,99 |
| Koşullu XYZ t0 + LION G | 65,62 | 66,14 | 588,44 | 1204,95 |

[Run/Inference] Aynı PM okumasında rastgele ek başlangıcı kaldırmanın D'ye göre farkı DGCNN +11,57 [9,25, 13,86] ve CurveNet +14,76 [12,22, 17,21] puan. Yerel CF30'a karşı PM +1,33 [−0,22, +2,97] ve +2,24 [+0,30, +4,17] puan. PM hız oranları 3,13× ve 2,37×. Temizde PM eksi CF30 alt sınırları −3,79 ve −2,75. Dolayısıyla önceden seçilmiş −1 puanın üstünde kalmayı gösteremedi. Hız ve doğruluk hedeflerini karşılayan nihai aday henüz yok.

[Run/Inference] Koşullu eksi CF30 −3,36 [−5,16, −1,59] ve −2,37 [−4,35, −0,43] puan. DGCNN'de 885 LION çağrısında t0'a göre 47 düzeltme ve 121 kayıp, CurveNet'te 1.049 çağrıda 39 düzeltme ve 119 kayıp. Zaman ölçümlerinde 19/64 ve 29/64 çağrı. CF30 ikinci geçişte 4/64 ve 5/64 farklı karar verdi. Diğer kolların tüm tekrarlı kararları aynı.

[Inference] [Önceki 384 eğitim nesnesinde](evidence/scan_preserve_20261220/cf_estimates.csv) aynı dört türde PM'nin yerel CF30'a farkı sırasıyla +1,41 ve +0,76 puandı. PM'nin iki ağdaki yönü teste taşındı. Önceki koşullu yöntemin farkı bu dört türde −1,27 ve −4,29, kalan 11 türde ise +3,31 ve +2,93 puandı. Eğitim paneli tabakalı ağırlık ve farklı yürütme düzeni kullandı. Sonuçlar bağımsız tekrar veya nedensel aktarım kanıtı sayılmaz. Tüm bozulmalar ve ModelNet40-C tamamlanmadan seçim yapılmayacak.

[User report/Open] Kullanıcı ModelNet40-C kapsamını teyit etti ve aynı planla devam edilmesini istedi. Tek L4 çalışmasında Scan tamamlanınca ModelNet40-C 2.468 × 16 giriş otomatik sırada. Aynı altı yöntem ve iki ağ, veri kümesine özgü dondurulmuş 40 sınıflı ağırlıklar. Background çalışıyor.

## ScanObjectNN-C tamamlandı

[Run, 21 Aralık 2026 03.11 UTC] [Özet](evidence/paired_final_20261220/scan_summary.csv) · [Türler](evidence/paired_final_20261220/scan_per_corruption.csv) · [Eşli farklar](evidence/paired_final_20261220/scan_paired.csv) · [Süre duyarlılığı](evidence/paired_final_20261220/scan_timing.csv) · [16 arşiv makbuzu](evidence/paired_final_20261220/scan_receipts.json). 304 blok, 581 test taramasının her birinde 15 bozulma ve temiz, 9.296 girdi, 111.552 ana karar, 3.072 ayrı B1 zamanlaması. Tüm ZIP'ler result/scanobjectnn_c/paired_final_20261220/ içinde. Toplam 28.457.819 bayt, her birinin SHA-256 özeti VM ve Drive ile aynı. 30.725,24 sn blok hesap süresi, en yüksek ayrılmış GPU belleği 1.178.052.096 bayt. DATASET_VERIFIED scan 9296 ve DATASET_RECOUNT_VERIFIED scan 304. Drive tabloları yerel hesapla uyuştu. Tek tohum, sınıflandırıcı ve nesne eşlemeli yerel CF30, önceki test erişimleri ve seçilen üç aday için çoklu karşılaştırma sınırlamaları geçerli.

| Yöntem | DGCNN bozuk % | Temiz % | B1 ms | CurveNet bozuk % | Temiz % | B1 ms |
|---|---:|---:|---:|---:|---:|---:|
| Ham kaynak | 55,07 | 77,28 | 5,24 | 53,08 | 78,83 | 216,76 |
| CF30 | 57,51 | 75,04 | 815,09 | 57,84 | 75,22 | 1029,03 |
| Eşlenmiş D | 52,04 | 70,57 | 262,24 | 51,43 | 72,12 | 469,31 |
| Sıfır XYZ PM | 58,28 | 74,01 | 262,26 | 58,55 | 75,22 | 467,81 |
| Sıfır XYZ t0 | 57,91 | 75,22 | 250,73 | 58,67 | 75,73 | 463,74 |
| Koşullu XYZ t0 + LION G | **58,57** | **77,97** | 514,95 | **59,12** | 77,11 | 1014,76 |

[Run] **Önceden belirlenen karşılaştırma.** Her nesne tüm 15 türüyle birlikte 10.000 kez eşli yeniden örneklendi. Koşullu eksi CF30, DGCNN +1,06 [+0,09, +2,05] ve CurveNet +1,27 [+0,23, +2,32] puan. 8.715 karar içinde 637 düzeltme ve 545 kayıp ile 663 düzeltme ve 552 kayıp. Temizde +2,93 [+0,34, +5,51] ve +1,89 [−0,52, +4,48]. İki ağ da temiz koruma ölçütünü karşılıyor. Ham kaynağa göre temizde +0,69 ve −1,72 puan. Bozulmuş girdilerde ham kaynağa göre +3,50 ve +6,04 puan.

[Run/Inference] Aynı PM okumasında rastgele ek başlangıcın kaldırılması eşlenmiş D'ye göre DGCNN'de +6,24 [+4,75, +7,75], CurveNet'te +7,13 [+5,61, +8,62] puan getirdi. Sıfır XYZ PM ve sıfır XYZ t0 için CF30'a karşı bozuk doğruluk aralıkları iki ağda da sıfırı içeriyor. Koşullu ile PM arası farklar +0,29 [−0,49, +1,08] ve +0,56 [−0,20, +1,34]. Koşullu ile t0 arası +0,65 [0,00, +1,30] ve +0,45 [−0,15, +1,06]. İlk alt sınırdaki yaklaşık 1,7 × 10⁻¹⁶ sayısal yuvarlamayı sıfır değerlendir. Koşullu en yüksek gözlenen doğruluğu sağlıyor. Bu sonuç tek başına LION eklemenin sıfır XYZ kollarını kesin geçtiğini göstermiyor.

![15 bozulma ve temiz testte doğruluk farkları](evidence/paired_final_20261220/scan_difference.png)

[Run/Inference] İlk dört gürültü türünde koşullu kural, t0'a göre 74 ve 80 doğru kaybetti. Kalan 11 türde DGCNN 259 düzeltme ve 128 kayıp, CurveNet 246 düzeltme ve 127 kayıp. Bu grupta koşullu eksi CF30 +2,66 ve +2,60 puan. Geçerli 15 tür toplamında t0'a göre net +57 ve +39 doğru. Density'de CF30 karşısında +8,95 ve +8,61 puan kazanırken Background'da −5,68 ve −7,06 puan kaybediyor. Occlusion ve LiDAR'da tüm yöntemlerin doğruluğu %13'ün altında. Koşullu kural, bozulma türünü kullanmadı. Ayrıntılar kaybı anlamak için, testte tür bazında bir yöntem seçilmeyecek.

[Run] CF30 tekrarlarında her iki ağda da 17/240 karar değişti. DGCNN net +1, CurveNet net −3 doğru. Diğer yöntemlerde değişiklik yok. Bozukta koşullu LION çağrısı DGCNN 2.807/8.715, CurveNet 2.939/8.715. Zamanlananlarda oranlar 67/240 ve 69/240. LION çağrılarının zaman örnekleminde daha seyrek olması hız tahminini iyimser yapabilir.

[Run/Inference] Ortalama B1 hız oranı DGCNN 1,58× ve CurveNet 1,014×. Koşullu yöntem sırasıyla 175/240 ve 171/240 ölçümde hızlı. p95, DGCNN 1857,23 → 1206,53 ve CurveNet 2262,22 → 2321,04 ms. Ek duyarlılık kontrolünde zamanlanan 16 nesneyi, her nesnenin 15 türünü koruyarak 10.000 kez eşli yeniden örnekledik. Tohum 20261227. Oranların %95 aralığı 1,34–1,91 ve 0,94–1,09. Saf XYZ kolları her iki ağda 240/240 ölçümde CF30'dan hızlı. PM 3,11× ve 2,20×, t0 3,25× ve 2,22×. Zaman güven aralıkları açıklayıcı, ön kayıtta karar eşiği olarak yalnız ortalama vardı.

[Decision/Open] **Koşullu yöntem ScanObjectNN-C'de üç ön ölçütü de iki mimaride sayısal olarak geçti.** CurveNet'te hız artışı belirsiz ve p95 daha yüksek. DGCNN'de ölçülen hız avantajı daha güvenilir. Genelleme kazanımı bu Scan protokolünde var. Tek tohum, belirli sınıflandırıcı ağırlıkları ve 16 nesnelik süre örneği bütün gerçek tarama alanlarına genelleme iddiasını sınırlar. ModelNet40-C tarafı aynı r1 içinde 03.11 UTC öncesinde ısınma ve ilk bloğu geçti. Son karar için orada da aynı ölçütleri uygula. Yerel tek oylu CF30'un tüm CloudFixer raporlarıyla eşdeğer olduğu varsayılmayacak.

[Code] [Arşiv denetimi](evidence/paired_final_20261220/audit.py) özgün deneme planı ve etiketler, doğrulanmış ZIP ve recount/ sonuçları yerindeyken yeniden çalıştırılabilir. Grafik doğrulanmış CSV'lerden üretilir.

```sh
python -B knowledge/evidence/paired_final_20261220/audit.py scan r1
python -B -m knowledge.evidence.paired_final_20261220.plot scan
```

## ModelNet40-C temiz test bölümü

[Run, 21 Aralık 2026 04.45 UTC] [Temiz farklar](evidence/paired_final_20261220/modelnet_clean.csv) · [Arşiv makbuzu](evidence/paired_final_20261220/modelnet_clean_receipt.json). 78/78 blok, 2.468 nesne, 29.616 karar. Ham result/modelnet40_c/paired_final_20261220/20261220T182000Z_paired_final_modelnet_original.zip, 8.007.868 bayt, SHA-256 d8c8238ef8e1ca8e784d572f052a8d524d114827e5ff0b93b61b3422452b9bd5. VM ve Drive kopyaları doğrulandı. Blok süreleri toplamı 5.418,49 sn. r1 348,31 CU ve 2,73 CU/saat. Uniform başladı.

| Temiz test, % | DGCNN | CurveNet |
|---|---:|---:|
| Ham kaynak | 89,87 | 89,95 |
| CF30 | 89,26 | 89,55 |
| Eşlenmiş D | 89,18 | 89,10 |
| Sıfır XYZ PM | 88,98 | 88,65 |
| Sıfır XYZ t0 | 88,53 | 88,53 |
| Koşullu XYZ t0 + LION G | 89,87 | 89,87 |

[Run/Inference] Koşullu eksi CF30 +0,61 [−0,12, +1,38] ve +0,32 [−0,49, +1,13] puan. İkisi de önceden seçilen −1 puan alt sınırını geçti. Aralıklar sıfırı içeriyor. Kaynağa göre DGCNN ile aynı doğru sayısı, CurveNet'te iki doğru daha az. LION çağrıları 192 ve 214, t0'a göre net +33 ve +33 doğru. Zaman örneklerinde 5 ve 4 çağrı. CF30 16 ek tekrarın 2'sinde DGCNN kararı farklı. Kalan kararlar aynı. Sıfır XYZ PM ve t0 için CF30 fark alt sınırı her iki mimaride −1'in altında. 15 bozulma ve hız sonuçları açık.

## CLI bağlantı kaybı ve aynı oturumdan izleme

[Run, 21 Aralık 2026 08.07 UTC] tta-scan-preserve-l4-20261220-r1, gpu-l4-s-ass1a0-uqbj3fv12f51 ve iki çekirdek aynı. 339,22 CU, 2,73 CU/saat. Yerel CLI 39149 çıkış 1, Connection was lost. run_r1.log son doğrulaması ModelNet40-C Impulse başlangıç 96, 542 blok. CLI durum bilgisi IDLE gösterse de asıl çekirdek 2a408db82ef6 meşgul. Aynı oturuma CLI üzerinden attempts/r1/pid.txt ve stdout.log indirmeleri 08.07.24 ve 08.08.46 UTC'de sabit PID 128991 ile 543 ve 544 blok verdi. Uzak çalışmanın sürdüğü doğrulandı. Yeni çalışma, GPU veya hücre açılmadı. Yerel incelemeler result/preparation/paired_final_20261220/inspect_r1_20261221T080724Z/ ve inspect_r1_20261221T080846Z/.

[Code/Run] Yerel CLI günlüğü yinelenen durum satırlarıyla 256.661 bayt, daha ilerideki Drive günlüğü 89.212 bayt. Yedek kopyayı dosya uzunluğuyla seçmek ilerlemeyi gizliyordu. [Toplayıcı](evidence/paired_final_20261220/collect.py) artık çalışma anahtarı ve blok/koşul kimliğiyle birleştiriyor. 542+543 kayıttan 543 farklı blok ve 19 arşiv doğrulandı. Yalnız bu görevdeki yerel dosya toplayıcı 39595, 08.08 UTC'de yenisiyle değiştirildi. Yeni PID 59068. Aynı günlük ve kilitle python -B -u knowledge/evidence/paired_final_20261220/collect.py r1. Yerel raporlama 40218 sürüyor. Son durum için remote_*.log içindeki en yeni uzak günlük görüntüsüne ve progress_r1.json dosyasına bak. Aktarım üç yüz saniyeden biraz uzun aralıklarla yapılıyor. Bir VM kesintisi veya yeni atama olmadı.

[Run/Open] 19 arşivde 16 Scan koşulu, ModelNet temiz ve Uniform 34b910d2 ile Gaussian c621264d doğrulandı. ModelNet Uniform'da DGCNN ve CurveNet için PM %88,98 ve %89,47, CF30 %87,84 ve %88,65. Gaussian'da PM %90,03 ve %89,67, CF30 %88,05 ve %87,93. Impulse sürüyor. Kalan koşulları tamamlamadan birincil karşılaştırmayı yorumlama.

## r1 kaybı ve r2 kurtarma

[Run/Open, 21 Aralık 2026 09.12 UTC] Son okunur anlık uzak günlük result/preparation/paired_final_20261220/remote_1797843989.log, Impulse son blok 1440–1471, 584/1552 blok ve 18.172 girdi. 19 ZIP çift doğrulandı. CLI dosya aktarımı üç denemede sonuç vermedi, 59068 çıktı. Üç envanter kontrolü atama olmadığını gösterdi. 336,26 CU, 0 CU/saat. Oturum kendiliğinden kayboldu. Sebep doğrulanmadı. Oturum kapatma izni yok, herhangi bir durdurma komutu kullanılmadı. r1 başına göre harcama yaklaşık 40,26 CU. Uzakta ek tamamlanmış blok bulunabilir. Yerel rapor r1 son kaydı temsil eder.

[User report/Plan, 09.13 UTC] Kullanıcının her iki kümede tam değerlendirmeye devam talimatı ve ön kayıt içindeki kurtarma. Sahip bu Codex görevi, research/paired-final-20261220 @ 6efaaab, paired-final-20261220 çalışma alanı. Yeni benzersiz oturum tta-paired-final-l4-20261221-r2, colab new -s tta-paired-final-l4-20261221-r2 --gpu L4. Yalnız L4, boş envanter, en çok 3,1 CU/saat. Kurulum 35–65 dakika, toplam kalan 30.612 girdiyle yaklaşık 27–43 saat ve 74–118 CU. Tüm girişimlerde 23 Aralık 18.30 UTC ve 210 CU sınırı korunuyor. En az 166,75 CU bırak. Oturum, bütçe, Drive, CUDA, varlıklar, önceki makbuzlar veya kaynak uyuşmazlığında dur. Verimli son bloktan devam et. Yerel result/preparation/paired_final_20261220/setup_r2/ altında 10 hücre, hücre 1 özel Conda ayrımı, aynı VM doğrulaması, kullanıcı Drive izni, 2–10 sıralı ve yerel işaretle doğrulanmış kurulum. Devamında aynı çalışma ve Drive klasöründe attempts/r2/, eski arşivleri koru, hiçbir eşik ya da yöntem değişmeyecek.

[Run/Plan, 09.14 UTC] r2 ilk L4 tahsisi Colab HTTP 503 verdi. Atama oluşmadı, iki doğrulama boş. Standart L4'te aynı benzersiz r2 adıyla yalnız envanter boşken sırayla yeniden dene. Belirsiz yanıt, farklı aygıt veya görünür makinede dur. Hücre kaynakları, 10 L4 sarmalayıcı ve notebook f60db956, 0.8.1 CLI ve dev a458cd46 doğrulandı. Kurulumda Conda 0.1.9 kısıtı ve hücre 8'de ortam kitaplığını geçici öne alma daha önce doğrulananla aynı.

[Run/Plan, 09.18 UTC] İkinci colab new CLI'nin üç kendi tekrarıyla 503 döndürdü. Etkin atama hâlâ sıfır, bakiye aynı. Tekrarlara 45/105/180/300/480 saniye aralarla, her denemenin önünde ve ardından envanter denetimiyle devam et. İlk görünür atamada veya 503 dışındaki yanıtta dur. Başka donanıma geçiş yok.

[Run/Plan, 21 Aralık 2026 09.25 UTC] r2 tta-paired-final-l4-20261221-r2, sunucu gpu-l4-s-ut-asso1c0-n2chn4479uc1, ücret 2,73, bakiye 336,26. Sıralı tahsis 09.25.10'da başarıyla durdu. Başka oturum ve bağlı çekirdek yok. Aynı görev ve çalışma alanı. result/preparation/paired_final_20261220/setup_r2/ içinde setup.sha256 dosyası b5ae277737d032f9da52ebc7a53c894a2800ef5feca1e7eae61bdf7ea4bf0931. Önceki onlu kurulumla kaynak ve sarmalayıcı özetleri eşleşti. python3 -B -u setup.py, CLI exec adımları 2400 sn sınırında, probe ve bağlantı 180 sn, ilk hücre 450 sn. Kurulumda Drive işlemi kullanıcının Terminal'inde bekleyecek. r1 raporu son doğrulamada donduruldu.

[Run, 09.27 UTC] r2 kurulum izleyicisi yerel 61117, tek NVIDIA L4 23034 MiB, boot b22e3477-f86b-4193-8281-fbf63a110164, çekirdek 519ff349d3a4. 09.25.37 hücre 1 tek başına yürütüldü. SETUP_WRAPPER_CELL_1_COMPLETED ve 09.26.05 yeniden bağlantıda SAME_VM_AFTER_CONDA görüldü. 09.26.12 hücre 2 yerel CLI 61173. Aynı VM'de sıralı kurulum devam ediyor. Eski salt yerel rapor 40218, r1 son doğrulama raporu saklanarak sonlandırıldı.

[Run/Open, 09.34 UTC] 09.33.28 hücre 2 tamamlandı. Yalnız bilinen fastrlock oluşturma hatası, Python 3.8 doğrulaması, SETUP_WRAPPER_CELL_2_COMPLETED ve mühür geçti. 09.33.31 üçüncü hücre, Terminal ve drive_consent_pending sinyali görüldü, kullanıcıya Google Drive izni bildirildi. İzin URL'si veya özel bilgi kayda alınmadı. Bu sırada yerel check_prior_r2.py hazırlandı. Eski 19 arşiv ve kalıcı günlüğün içerdiği 46 Impulse blok özetini kontrol edecek. Kurulum henüz tamamlanmadı. Yeni aday veya tohum yok.

[Code/Plan] r2 kimlikleri SOURCE ef0bab8d12fcbdc225c2bb4417a68546e3a5dd56 CFG e9950b75292f334ca5f1caf41aeb38019bf8f16d8c955212f3d66dea7be58866 PACKAGE b8270388540ea9d2370f091e484c29873f4b281ae95d9b47b210246e1f7f5400 LAUNCH a5ffecdeffd1adf87b7c0f6cc4f50cd679833c358eacd69a0f00f78024546e22 CELL bedba22f04463096bfb7560690ce53719b0d25105ce5b706c600d37da48da78c. Çalışma paketinin, tüm ayarların ve son saatin r1 ile aynı olduğu yerelde denetlendi.

[Run/Plan, 10.00 UTC] İlk Drive hücresi 09.58.35 UTC'de 25 dakikalık pencere sonrasında mount failed ile bitti. İki çekirdek boş ve 03_a11c34e6a877.failed doğrulandı. Yerel drive_failure_1.txt kanıtı saklandı. Kullanımda olmayan izin istemcisinin yerel PID 61610'u yalnız kimliği ve hata doğrulandıktan sonra sonlandırıldı. Kurulum süreci 61117 bu nedenle 1 ile çıktı. Sunucu korunuyor. Aynı VM ve aynı a11c34e6 sarmalayıcıyla yeni üçüncü hücre denemesi, ayrı _retry2 onay kaydı. setup_retry.py 5e5ec6db, drive2.command 443430e3. Tek fark yeni kayıt anahtarı ve Terminal'de kullanıcı hazır olduğunda izin penceresini başlatma. Hiçbir eski başarısız kaydın üzerine yazılmadı.

[Run/Open, 10.01 UTC] r2 yeni operatörü 62797, Terminal 62835. Hücre 2 eski onayını 10.00.52'de aynı makinede doğruladı. 10.00.54 yeni drive2.command açıldı. Kullanıcı Enter ile Drive izin akışını başlatıp Google onayından sonra tekrar Enter ile dönecek. Başarı için drive_exit 0, 03_a11c34e6a877_retry2.done, hücre 4–10 işaretleri ve canonical_verified.json birlikte gerekli. Oturum açık, ücret 2,73 CU/saat.

## ModelNet40-C ara sonuçları ve son durum

[Run/Open, 21 Aralık 2026 10.20 UTC] r2 ataması, üçüncü hücre izni beklenirken 10.19.39'da envanterden kayboldu. Yeniden yapılan üç kontrolde çalışan sunucu yok. Sebep doğrulanmadı. Son bakiye 333,85 CU, ücret 0 CU/saat. r2 açılışına göre yaklaşık 2,41 CU, r1 değerlendirme başından itibaren yaklaşık 42,67 CU. Kullanıcı oturum kapatma izni vermedi, oturumu kapatmadık. 62797 atama kontrolüyle sonlandı. Yalnız artık geçersiz olan yerel drive2.command istemi 62835 sonlandırıldı. Önceki r2 bağlantısı geçersiz. Kurulum 3–10 tamamlanmadı, r2 GPU değerlendirmesi başlatılmadı. Drive yetkilendirmesi için kullanıcının erişebileceği zaman bekleniyor.

[Run] [İki bozulmanın ortalamaları](evidence/paired_final_20261220/modelnet_first2.csv) · [İki ZIP](evidence/paired_final_20261220/modelnet_first2_receipts.json) · [Temiz](evidence/paired_final_20261220/modelnet_clean.csv). r1'de 2.468 nesnenin Uniform ve Gaussian girdileri, 156 blok ve 4.936 eşli karar/yöntem/ağ. Her nesnenin iki bozulması birlikte 10.000 tekrarda örneklendi, 20261227. B1 hız oranları 16 kimlik × 2 koşul, yerel CF30 referans. Kısmi Impulse hesaba katılmadı.

| Yöntem | DGCNN % | CurveNet % | DGCNN hız | CurveNet hız |
|---|---:|---:|---:|---:|
| Ham kaynak | 77,21 | 79,94 | 106,74× | 6,46× |
| Yerel CF30 | 87,95 | 88,29 | 1× | 1× |
| Eşlenmiş D | 88,21 | 88,55 | 3,23× | 2,46× |
| Sıfır XYZ PM | **89,51** | **89,57** | 3,20× | 2,46× |
| Sıfır XYZ t0 | 88,96 | 89,16 | 3,34× | 2,50× |
| Koşullu XYZ t0 + LION G | 87,58 | 88,96 | 1,68× | 1,15× |

[Run/Inference] İlk iki türde PM eksi CF30 +1,56 [+0,79, +2,31] ve +1,28 [+0,49, +2,07] puan. Koşullu eksi CF30 −0,36 [−1,11, +0,36] ve +0,67 [−0,02, +1,36] puan. Bu, bozulma türlerinin tamamını yansıtmayan betimsel sonuç. ScanObjectNN-C'de dört türün ve 15 türün sıralaması farklıydı. ModelNet40-C 15 tür ortalaması, ortak hız ve genelleme kararı hâlâ açık.

[Plan] r1'in doğrulanmış 19 ZIP'inden ve son kalıcı günlükte görülen 46 Impulse bloğundan ilerle. 18.172/48.784 girdi, 584/1.552 blok. Kullanıcı hesap iznine erişebildiğinde yeni atamada ilk iki hücre de yeniden çalışmalı. r3 için benzersiz oturum ve klasör kullan. setup_r2/ içindeki betiklerin yeni atama adına, boot ve endpoint değerlerine bağlandığını denetle. Aynı bilimsel özet e9950b75. check_prior_r2.py kontrolünün kimliğini yeni atamaya uyarla, Drive kayıtlarını ve arşivleri doğrula. Drive'da daha çok blok bulunabilir. Asıl kullanıcı bütçesi ve son süreyi hesaplayıp yeniden değerlendir. Önceki hazırlanmış sarmalayıcıyı yeni VM'ye aynen gönderme. Uzakta otomatik devam eden bir iş yok.
