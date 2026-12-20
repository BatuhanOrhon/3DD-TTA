# ScanObjectNN eğitim gruplarında ortak on bozulma

## 20 Aralık 2026 00.52 UTC · Kayıt

[User report/Plan] Kullanıcı planlanan takip çalışmalarının aynı A100'de kesintisiz sürmesini istedi. [Önsel karşılaştırmasında](scan_priors_20261220.md) 60 satırın ara sayımı ve 120 satırın Rotation ve temiz sayılarını gördük. İki grubun aynı 10 bozulmada karşılaştırılmasına karar verildi. 120 grubunun [önceden hazırlanmış arşivi](evidence/scan_development_20261219/repeat/development.json) bu koşulların tümünü içeriyor. Beş koşulun önceki L4 sonuçları biliniyor. Yeni ve bağımsız bir test iddiası yok. [Planın 3. maddesinde](plans/submission_20261218.md#sonraki-çalışma-için-başlangıç-talimatı) Background ve dönüşteki etkinin farklı eğitim satırlarında görülüp görülmediğini ele alıyor. Herhangi bir sınıfa, türe veya başlığa göre yöntem seçilmeyecek.

[Plan] Mevcut iş yerel ve Drive arşiv denetimiyle bittikten sonra aynı tta-scan-adapt-a100-20261219-r1, gpu-a100-s-usc1b0-2n0bcl189f5p, boot 6a32a600-3068-4ca9-a586-60a618a742aa. research/scan-pca-20261219. `20261220T005200Z_scan_shared`. Yalnız eksik beş türün 120 eğitim satırı. Background, Shear, Cutout, Density ve Density Increase. Araştırma kapsamı 600 yeni eşli karar. 32/32/32/24, 20 blok. Ayrıca başta 32 satırlık bir Rotation kontrolü. Kontrolü sonuçlara tekrar katma. Öncesinde ve sonrasında eski A100 kaynak ve XYZ skorları ile t50 kabulleri eşleşmeli. Önceki çoklu LION ölçümünde aynı kontrolün skorları, çekim kimlikleri ve kararları ile de karşılaştır. Geri kalan koşullarda önceki A100 karşılığı yok. Başlıkları, model özetlerini, gözlem sırasını, eğitim kimliklerini ve her bloğun bütünlüğünü doğrula. Girdi ZIP'i fb3fef67, H5 d334dd3e. Önceki fiziksel gözlem, N8, σ/α eşlemesi, τ 0,1, %95, t50 5–30°, üç posterior çekimi ve k + 100003 × (0,1,2) aynen geçerli. Aynı ortak FPS. Ek ilk adım sınırlaması yok.

[Plan] Birincil soru, ayrı 120 eğitim satırının eksik beş türünde CurveNet LION eksi XYZ farkının yönü. Tümü eşit ağırlıkta, nesne başına beş türü ve üç çekimi birlikte tut. 10.000 satır çekimi, tohum 20261220. %95 alt sınır pozitif ve kaybedilen kaynak doğrusu daha az ise bu beş koşulda koruma lehine destek. Başka türlü bu iddiayı kurma. Rotation'ı ekleyince gürültü dışı altı koşul, önceden çalışmış dört gürültüyü de ekleyince ortak on koşul. 60 ve 120 için ayrı ayrı göster. İkincil Background, Rotation, temiz, dört gürültü, diğer iki sınıflandırıcı, olağan kaynak, ortak kaynak, XYZ, ara değerleme, VAE ve LION. Diğer 11 türdeki ilk kararı değiştirme. Etiketler yalnız eşlik ve son sayım için. Yeni veri seçimi, eğitim veya 581 testinde sınıflandırma yok.

[Plan] 21 blok, en ağır 2.048 nokta ısınması ve arşivler için 28–38 dakika, 9,59 CU/saatte 4,5–6,1 CU. Son faz en çok 48 dakika veya 7,68 CU. Başlatmadan önce 430,21 CU ve 48 dakika kalması şartıyla, tüm çalışmalar için ilk 460,53 CU'dan 38 CU, 02.45 UTC ve 10 CU/saat sınırları değişmiyor. %20 boş bellek. Tahsis, boot, veri, referans, model durumu, kimlik, sonluluk veya zaman uyuşmazlığında dur. Kesintide aynı VM, süreç, günlük ve SHA özetlerini incele. İkinci çalışan açma. Başarısız girişimi koru ve yalnız doğrulanmış eksikleri ayrı kayıtla tamamla. Yedi zorunlu çıktı, kaynak, ortam ve ham skorlar. Drive `MyDrive/thesis/result/scan_shared_20261220/` ve yerel `result/scanobjectnn_c/scan_shared_20261220/`. ZIP geri okuma, konum, SHA-256 ve çevrimdışı sayım yapılacak. Oturumu kapatma izni yok.

[Code/Run, 00.57 UTC] [Koşul listesi](evidence/scan_shared_20261220/shared.py), [eşli yürütme](evidence/scan_adapt_20261220/experiment.py) ve [sayım](evidence/scan_adapt_20261220/audit.py). Çalışacak sürüm `7276cc18259d30beeae5e21f84e94be1397e1d6f`. Paket `a4a8bba97b2947214654fa346f16ef0a04ff4c005a65600aa55343e947ed1aaf`, başlatıcı `210f318d3080aeab9e131681d13175e8e4eb2629595d93eab7b2b5329b99ece1`, giriş `86a4b49891474291b71a8bd0efc9c27bef0c5ef236db99116c75866741f391ec`. 49 test, eski hareket sınırı ve ilk yerel ağırlık arşivlerinin yeniden sayımı geçti. 120 satırda sırasıyla 1.075, 1.024, 724, 649 ve 1.024 noktalı beş koşul sonlu. Aynı anahtarı `slot × 2309 + H5 satırı` ile üret. Drive'da beş tür ve ayrı Rotation kontrolü için bloklar, özetler ve ilk iki önseldeki aynı girdi ZIP'leri. Yeni çıktılar ve önceki deneydeki tamamlayıcı satırlar birleştirilecek. Ölçüm sınırı başlangıçtan itibaren 2.880 saniye, ana işçi süresinde son paketleme için pay bırakıldı.

[Code] Bilim ZIP'inin Colab'a aktarımı ve geri okuması birebir eşit. CLI ile geri indirilen .py dosyası nbformat 4 içinde bir hücre olarak geldi. Bu yüzden doğrudan dosya karşılaştırması geçmedi. Hücre kaynağı son satır sonu eklenince eşit. `exec_shared.py` herhangi bir işlemden önce sunucudaki ham .py dosyasının tam SHA-256 değerini denetler. Komut `result/preparation/scan_adapt_20261220/` içinde `colab exec -s tta-scan-adapt-a100-20261219-r1 -f exec_shared.py --timeout 3600`. İkinci fazın çıkışı, ham ZIP ve yerel sayım, kalan süre, bakiye, boş çekirdek ve ortam doğrulanmadan başlatma.

[Run/Plan, 01.11 UTC] Bir önceki aşamanın 56 bloğu, 1.680 gözlemi, 115.920 vektörü ve arşivinin iki kopyası a157cb14 ile eşlendi. Beş tablo ve bağımsız 1.848 tür satırı, 672 eşli karşılaştırma ve birincil tam sayı aralığı doğrulandı. Aynı A100, 438,16 CU ve 9,59 CU/saat. Yeni kimlik ve yukarıdaki komutla 21 blokluk devam aşaması.

## 01.14 UTC · Tekrar denetimindeki uyuşmazlık

[Run/Open] 01.11.33 UTC, PID 95097/95108/56131/56516. Ham başlatıcı SHA-256, önceki ağırlıklar, veri ve ortam doğrulandı. Isınma 5.218,48 MiB, 31.974.686.720 bayt boş. Rotation tekrarının ilk 32 satırı 80,07 sn. Önceden belirlenen eski A100 kaynak ve XYZ referansları birebir geçti. Ek olarak arşiv a157cb14 ile yerel karşılaştırmada LION'un bit düzeyindeki eşliği başarısız. Önceki ölçümle ortak tek sonuç tablosuna geçiş durduruldu. Çalışan görev hâlâ ilk protokolü uyguluyor. Beş eksik koşulu kendi içinde say, ilk aşamadaki skorları üzerine yazma. `7276cc1` içindeki `joint_tables` eşlik denetiminin başarısızlığı korunacak. İki grubun ortak on koşulunu yalnız açıkça işaretli duyarlılık hesabı olarak ayrıca göster.

[Run] 32 gözlemde H5 kimlikleri, etiketler, anahtarlar, fiziksel girdi, gözlem ve ara değerleme çıktılarının özetleri aynı. İlk sekiz görünüm ve üç ara değerleme kontrolünün 1.056 skor vektörü birebir aynı. Üçer çekimin 96'sında da ilk ayrışma küresel gizil temsilde gözlendi. Yerel temsil, çözülmüş VAE ve geç noktaların özetleri de farklı. VAE'nin 288 sınıf kararının hepsi eşit. LION'un üç geç olasılığını ortalayan 288 son kararın beşi farklı. CurveNet üçüncü çekim 28 → 27, DGCNN ilk çekim 23 → 23, üçüncü 26 → 27 doğru. PointNeXt değişmedi. Başlık ve çekimler birlikte net fark sıfır olsa da kaymalar birbirini götürüyor. Dönüş kabulleri aynı, en büyük açı farkı 0,0411°. En büyük ham logit farkı 1,6539. Tekrar sapmasını farklı GPU'lara bağlamak için kanıt yok. [Sayısal tanı planı](scan_voxel_20261220.md).

[Code/Plan, 01.18 UTC] İlk ek koşulun son bloğu gelmeden analiz ayrıldı. Asıl beş türün 600 kararı aynı çalıştırmada üretildi. Birincil hesap yalnız bu kayıttan yapılacak. B ile ortak 10 tür hesabı eşlik koşulunu geçemedi. Varsayılan denetimde `joint_tables` aynı eşitliği aramaya devam eder. `--descriptive` ile önceki denetimin neden başarısız olduğu açıkça kaydedilir. Değişen LION kararları ve çekim özetleri, ayrı olarak betimsel duyarlılık hesabı, ilk beş tür için ise yalnız yeni puanlar verilir. Önceki kaynak, XYZ, ortak FPS ve ara değerleme eşliği zorunludur. İlk 32 Rotation satırını seçici olarak değiştirip ana bulgu üretme.

## 01.40 UTC · Beş koşulun sonucu

[Run] [Yeni beş koşulun eşli farkları](evidence/scan_shared_20261220/paired.csv) · [Türler](evidence/scan_shared_20261220/per_corruption.csv) · [Özet](evidence/scan_shared_20261220/summary.csv) · [Geometri](evidence/scan_shared_20261220/geometry.csv). Tek çalıştırmada 120 satır × 5 koşul. Ortak örneklemede yüzde doğruluk ve yüzde puan farkı. Çekimler doğruluk üzerinden ortalandı. Aralıklar aynı satırın beş koşulunu ve üç çekimini bir arada tutar. İlk 32 kontrol gözlemi bu tabloya girmedi.

| Başlık | Kaynak | Ortak kaynak | Ara değerleme | VAE | XYZ | LION | LION − XYZ, %95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| CurveNet | 82,83 | 82,17 | 83,50 | 83,50 | 82,17 | 82,06 | −0,11 [−2,00, +1,83] |
| DGCNN | 78,83 | 78,17 | 82,11 | 81,00 | 76,83 | 77,06 | +0,22 [−2,44, +3,11] |
| PointNeXt | 81,00 | 82,00 | 81,94 | 81,39 | 78,67 | 78,78 | +0,11 [−2,28, +2,61] |

[Run] Birincil CurveNet sonucunda XYZ ortak kaynağın 31 doğrusunu kaybetti ve 31 yanlışı düzeltti. LION ortalama 21,33 doğru kaybetti ve 20,67 yanlışı düzeltti. Üç çekimin farkı +0,50, −0,67 ve −0,17 puan. Düşük kaynak kaybı tek başına daha yüksek doğruluk getirmedi. Başarı koşulu karşılanmadı.

| CurveNet, her koşulda 120 karar | Ortak kaynak | XYZ | LION | LION − XYZ, puan |
|---|---:|---:|---:|---:|
| Background | 31 | 49 | 36,33 | −10,56 |
| Shear | 116 | 113 | 116,33 | +2,78 |
| Cutout | 115 | 111 | 113,33 | +1,94 |
| Density | 113 | 106 | 107,67 | +1,39 |
| Density Increase | 118 | 114 | 118,67 | +3,89 |

[Run/Inference] Background'da XYZ 24 düzeltme ve 6 kayıp, LION 12,33 düzeltme ve 7 kayıp verdi. Fark −10,56 [−17,50, −3,61] puan. Başlıca neden daha az yanlışın düzeltilmesi. Diğer dört türdeki 12 net doğru avantajı Background'daki ortalama 12,67 doğru farkını kapatmadı. LION eksi VAE beş türde CurveNet −1,44 [−3,22, +0,17], DGCNN −3,94 [−5,89, −2,06], PointNeXt −2,61 [−4,72, −0,61]. Son iki aralık ikincil. Çoklu karşılaştırma düzeltmesi yok.

### Ortak on koşulun duyarlılık hesabı

[Run/Open] [Tekrar farkları](evidence/scan_shared_20261220/control.json) · [Tek tek karar sayımları](evidence/scan_shared_20261220/control.csv) · [Betimsel tablo](evidence/scan_shared_20261220/sensitivity.csv). Bu özetin 60 satırı ilk önsel koşusundan. 120 satır için önceki Rotation ve dört gürültü koşuluna yalnız beş eksik tür eklendi. LION eşlik denetimi geçmediği için ikincisini yalnız duyarlılık hesabı olarak oku. Ortak kaynak, XYZ ve LION doğrulukları yüzde. Diğer altı türün farkı LION eksi XYZ, puan.

| Grup | Başlık | Ortak kaynak, 10 | XYZ, 10 | LION, 10 | Diğer 6, fark |
|---|---|---:|---:|---:|---:|
| 60 | CurveNet | 73,83 | 84,83 | 83,72 | +2,87 |
| 120 | CurveNet | 74,08 | 84,92 | 83,75 | +1,57 |
| 60 | DGCNN | 76,83 | 83,17 | 81,61 | −0,93 |
| 120 | DGCNN | 76,50 | 82,08 | 81,44 | +1,02 |
| 60 | PointNeXt | 65,67 | 78,00 | 76,11 | +1,67 |
| 120 | PointNeXt | 65,17 | 78,50 | 75,39 | +1,44 |

[Inference] Bu altı tür Rotation ve yukarıdaki beş koşul. Üç deformasyon, Occlusion ve LiDAR burada yok. İki grubun 10 tür sonuçları 15 tür testiyle veya birbirleriyle birleştirilmemeli. Üç başlıkta iki grupta da 10 tür ortalaması XYZ lehine. CurveNet'te ayrı 120 satırın altı türünde LION'un XYZ'ye avantajı +1,57 [−0,37, +3,61] puan. Rotation çıkarıldığında −0,11 puan. Bu yüzden dönüşe özgü daha iyi korumayı genel fayda sayma.

### Kanıt ve yeniden sayım

[Run] [Makbuz](evidence/scan_shared_20261220/receipt.json). 01.11.33–01.40.09 UTC, 28 dk 36 sn, yaklaşık 4,57 CU. Bakiye 438,16 → 433,35 CU. 20 ölçüm bloğu 1.578,68 sn, 41.400 skor vektörü. Kontrol 80,07 sn, 2.208 ayrı vektör. Ölçüm tepesi 3.046,78 MiB. Yedi çıktı, 65 girdi ve 29.673.148 bayt. SHA-256 `ba5506e6b3979a97e84b3568746e5f63bf7fe89d01c653667e995964e5df34b1`. Yerel `result/scanobjectnn_c/scan_shared_20261220/20261220T005200Z_scan_shared.zip`. Drive `MyDrive/thesis/result/scan_shared_20261220/archives/20261220T005200Z_scan_shared_ba5506e6b3979a97e84b3568746e5f63bf7fe89d01c653667e995964e5df34b1.zip`.

[Code/Run] Kökten bu arşiv, [önsel arşivi](evidence/scan_priors_20261220/receipt.json) ve [A100 referansı](evidence/scan_guard_20261220/receipt.json) ile `SCAN_DEV_PANEL=repeat python -m knowledge.evidence.scan_adapt_20261220.audit shared` ilk denetimde 576 izden 384'ü farklı olduğu için durur. Bu sonuç korunuyor. `SCAN_DEV_PANEL=repeat python -m knowledge.evidence.scan_adapt_20261220.audit shared --descriptive` ayrı beş türü, farkları ve duyarlılık hesabını yeniden üretir. Yedi türetilen kayıt birebir geçti. Ayrı SciPy sayımında 420 tür satırı, 144 birincil ve yardımcı karşılaştırma ile 720 betimsel satır, CurveNet için tam sayı aralıkları doğrulandı.

[Decision] Beş koşulda genel LION üstünlüğü desteklenmedi. Aynı çalıştırmanın içindeki B ve C karşılaştırmalarını ayrı raporla. [Aynı A100'de sayısal tanı](scan_voxel_20261220.md) çözülmeden arşivleri aynı gizil yörüngeyi verdiği varsayımıyla birleştirme. Bu kontrolün sonucu ne olursa olsun 120 satır dış doğrulama sayılmaz.

## 01.44 UTC · Aynı 120 eğitim satırı için L4 ve A100

[Run] [Doğrudan sınıf karşılaştırması](evidence/scan_shared_20261220/devices.py) · [Her koşul ve toplam](evidence/scan_shared_20261220/devices.csv) · [Önceki L4 kaydı](evidence/scan_development_20261219/repeat/receipt.json). Aynı kimlikler, nokta dizisi, etiketler, başlıklar, ilk dört durum özeti ve XYZ ayarlarıyla olağan kaynak ve sıfır başlangıç kararları karşılaştırıldı. Ortak FPS kontrolü ve LION bu hesapta yok. İki A100 koşusunun 32 satırlık kontrolünde de bu yollar birebir eşleşmişti. Temiz dahil edilmeden ortak on koşul. Başlık başına 1.200 karar.

| Sıfır başlangıç | L4 doğru | A100 doğru | Değişen sınıf | Kaybedilen doğru | Yeni doğru | A100 − L4, puan |
|---|---:|---:|---:|---:|---:|---:|
| CurveNet | 1.018 | 1.017 | 1 | 1 | 0 | −0,08 |
| DGCNN | 987 | 987 | 2 | 1 | 1 | 0,00 |
| PointNeXt | 938 | 936 | 3 | 2 | 0 | −0,17 |

[Run] Kaynağın 3.600 sınıf kararı birebir aynı, üç başlıkta 891, 920 ve 785 doğru. Sıfır başlangıçta CurveNet Density Increase, DGCNN Cutout, PointNeXt Upsampling ve Density Increase birer doğru kaybetti. DGCNN Uniform'da bir doğru kazandı. PointNeXt Rotation'da bir yanlış farklı bir yanlışa dönüştü. Temiz 120 × 3 satırda iki yöntem de cihazlar arasında aynı sınıfları verdi. Bütün değişen kararların özeti, son noktada sınıf tahminine ait. Ham skorların aynı olduğu çıkarılamaz.

[Inference] Bu gözlenen koşular arası fark düşük. Önceki çok puanlı tarihsel açığı tek başına açıklamaz. Çalıştırılan paket ve donanım da değiştiğinden salt GPU etkisi veya başka deneyler için üst sınır sayılmamalı. [Aynı A100'de sayısal tekrar](scan_voxel_20261220.md) ayrı bir kontrol.

[Code] Kökten `SCAN_DEV_PANEL=repeat python -m knowledge.evidence.scan_shared_20261220.devices --root . --legacy ../scan-development-20261219`. Son seçenek önceki L4 ağacını belirtir. 72 satırın yeniden sayımı `DEVICE_COUNTS_MATCH` verdi.
