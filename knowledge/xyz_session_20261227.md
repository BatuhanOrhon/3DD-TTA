# XYZ ve LION başlangıç deneyleri · 27 Aralık T4 oturumu

[Güncelleme, 28 Aralık] [Aynı filtreli L4 eşlemesi](xyz_l4_20261228.md) sonradan tamamlandı. Aşağıdaki sayılar T4 oturumuna ait.

## Oturum kararı

[Run/Decision, 28 Aralık 2026] **Ortak sistem hedefi henüz karşılanmadı.** En tutarlı bulgu, aynı 105 ScanObjectNN geliştirme nesnesinde ek gürültüyü kaldırmanın XYZ ve LION'da tam Gauss'a göre avantaj sağlaması. LION'da ilk üç kanalda sıfır eksi tam +3,68 [+1,59, +5,78] puan. ModelNet40'ta aynı fark −1,50 [−4,17, +1,08]. Temiz LION sonuçlarında kayıp var. [Tam eşli gürültü tablosu](#aynı-nesnelerde-ek-gürültü-etkisi).

[Run] DGCNN, şiddet 5, 15 bozulma ortalama top-1 yüzdesi. Aşağıdaki dört yöntem aynı 120 + 120 eğitim geliştirme nesnesine uygulandı. Eşit ön işlem ve tek son karar. Filtre kapalı. CF9/30 sonuçları eşleşen T4 arşivinden, başlık toplu. XYZ'de t60 sekiz güncelleme ve dokuz denoiser çağrısı. Ayrılmış nesneler, resmî test ve ShapeNet bu tabloda yok.

| Yöntem | ModelNet40 | ScanObjectNN |
|---|---:|---:|
| CF9 | 61,78 | 66,89 |
| CF30 | 69,61 | 71,39 |
| Sıfır t60 | 68,39 | 73,22 |
| Sıfır t60 ve yüzey onaylı PCA t52 | **69,44** | **73,11** |

[Inference] [Son satır](xyz_pose52_20261228.md#karar--kısa-zaman-ve-yüzey-onayı) keşif. CF9'a göre +7,67 / +6,22 puan. CF30'a göre −0,17 [−2,00, +1,67] / +1,72 [−0,56, +4,00]. İki farkın da belirsizliği sıfırı kapsıyor. T4 B1 yaklaşık 456 ms. Bu sonuçta eşdeğerlik ya da CF30'a üstünlük kanıtı yok.

| Onaylı soru | Ölçüm ve karar |
|---|---|
| [Karşılıklı komşu çiftleri](xyz_pairs_20261227.md#karar--eş-bütçeli-t4-geliştirme-pilotu) | 120 + 120 satırda ModelNet yarım sabitine göre −0,06 ve Scan sıfır sabitine göre −4,78 puan. Kovaryansı genişletme. |
| [Önsel yönü ve ön düzeltme](xyz_direction_20261227.md) | İlk tahmine yaklaşma iki bütçede de iki alanda kaybetti. [Ters yön](xyz_reverse_20261227.md) 80 + 105 satırda iyi on çağrılı sabite göre −1,42 / +1,08 puan. |
| [İlk guidance](xyz_direction_20261227.md) | SCD referansı sabitken dokuz çağrıda −4,17 / −4,44 ve on çağrıda −3,83 / −8,00 puan. |
| [Ayırt ediciyle zaman seçimi](xyz_time_20261227.md#karar--zaman-seçimi) | Eğitilen ek ağın nesneye özgü kararı, aynı histogramın karıştırma beklentisine göre +0,075 / −2,074 puan. [Kısa sabitlerin tekrarı](xyz_short_20261227.md#karar--kısa-zaman-tekrarı) sıfır t60'ın sıfır t80'e göre iki alanda artı verdiğini, ModelNet'te yarım t80'in gerisinde kaldığını gösterdi. |
| [Poz](xyz_pose_20261227.md#karar--poz-ve-yüzey-onayı) | Bir veya sekiz Adamax adımıyla 6B dönüş, iki alanda aynı anda yüzey onaylı PCA'yı geçmedi. T52'de ModelNet'e eklenen net 19 doğrunun 18'i Rotation'dan. Scan diğer 14 türde üç doğru kaybetti. |
| [LION aktarımı](xyz_lion_20261227.md#karar--lion-aktarımı) | Çift ve önsel yönü iki alanda kontrolleri aşmadı. [Genişletilmiş ölçümde](xyz_channels_20261228.md#karar--dördüncü-kanalı-ayıran-tekrar) Scan sıfır eksi tam etkisi dördüncü kanalın ek gürültüsü kapalıyken de +3,62 puan. |
| [Kilitli doğrulama](#tamamlayıcı-karşılaştırmadan-önce-karar-kuralı) | İki alanda birden ilk eşiği geçen aday çıkmadı. Ayrılmış 120'şer nesne açılmadı. İkinci sınıflandırıcı, şiddet 1–5, birden çok tohum, ikinci üretici ve daha geniş ShapeNet deneyi yapılmadı. |

[Decision] Sonraki araştırma sorusu, Scan'deki gürültü azaltma yararını temiz örnekler ile ModelNet'i koruyarak sürdürmek. Bir sonraki adayın yalnız tam Gauss'u geçmesi yetmez. Yarım ve sıfır gibi ucuz sabitlerle, aynı filtreli CF30 ile ve t60'ın dönüş kayıplarını azaltan t52 birleşimiyle eşli kıyas gerekir. İncelenmiş eğitim nesneleriyle seçim yapıldıktan sonra yeni bir iddia için ayrılmış nesneleri koru.

[User report/Plan] [Devir ve sıra](plans/xyz_noise_handoff_20261227.md) · [Çalışma penceresi](xyz_extension_20261227.md) · [Önceki ölçümler](xyz_karsilastirma_20261227.md). Amaç aynı müdahaleyi iki diffusion ailesinde sınamak. Sistem hedefi eşit ön işlemde her veri kümesinde CF30'dan en az iki puan yüksek doğruluk. Bozulma türü, şiddet, etiket ve bilinen kamera açısı yöntem girdisi olamaz.

## Tamamlayıcı karşılaştırmadan önce karar kuralı

[Plan, 27 Aralık 2026, 19.40 UTC] Ters işaretin ilk temiz blokları yürürken, bozuk tekrar kararları görülmeden. [Ters işaret](xyz_reverse_20261227.md), [LION aktarımı](xyz_lion_20261227.md) ve [sıfır t60](xyz_short_20261227.md) için kendi ön kayıtları geçerli. Bir tekrarın birincil hedefi, kilitli basit kontrollerini **iki alanın kalan eğitim nesnelerinde** de geçmek. Herhangi bir adayı ayrılmış nesnelere taşımadan önce tek sürümünü ve denetimlerini dondur. İkisi de geçerse iki alandaki en düşük CF30 farkı daha iyi olanı seç, eşitse ucuz olanı al. Ortak XYZ ve LION iddiası ayrıca her iki ailede de eşleşen kontrolleri geçmeyi gerektirir. Yalnız LION'da görülen bir yön farklı hipotezdir. Bir zaman ayarının kazanması yeni bir başlangıç mekanizması kanıtı sağlamaz.

- [Plan] Sonuç birleştirme yalnız betimsel. İlk 40 + 15 nesne ile geri kalan 80 + 105'te aynı ölçülen kolları [kimlik, etiket ve anahtara göre birleştir](evidence/xyz_session_20261227/pool.py). İlk pilotun seçime etkisi yüzünden bu 120'şer nesneyle doğrulama kararı verme. Bozuk 15 türde top-1 yüzdesi, Rotation, diğer 14, temiz. Farklar yüzde puan, 10.000 tekrar, tohum 20261227. Bir nesnenin bütün bozulmaları birlikte örneklenir. Bu deneylerin nominal %95 aralıkları çoklu taramayı, yeni çekimi veya yeni model eğitimini kapsamaz. Eski başlıkların toplu yürütülmesi B1 gecikme kıyasına girmez.
- [Code/Run] İlk pilotlar ile iki imzalı kontrol arşivinde yerel prova, `result/preparation/xyz_session_20261227/check.log`. 32 blokta farklı büyüklükteki iki parçadan 120 kimlik ve aynı logitler geri geldi. Çakışma kontrolü geçersiz girdiyi reddetti. Ana hesap, kök dizinden sırasıyla yön, ters işaret, zaman, kısa zaman, çift ve dış CF çalışma dizinleri ile boş hedef dizini alan `python -m knowledge.evidence.xyz_session_20261227.pool`. Her biri kendi arşiv SHA-256 değeriyle eşleşmeli. İlk dört giriş için doğrulanmış T4 makbuzu gerekir.
- [Plan] Doğrulamaya aday çıkarsa ModelNet ve Scan'de ayrılmış 120'şer eğitim nesnesiyle başla. İkinci başlık ve bağımsız bozulma üreticisi, şiddet 1–5, temiz kontrol, ortak tohumlar 0/1/2. ShapeNet-C'de keşif 64 dışından daha geniş sınıf dengeli aynı kimlikleri iki önselle ölç. Bu adımın koşusu öncesinde tam kimlik ve model imzaları sabitlenmeli. Başlıklarda, alanlarda, şiddetlerde veya tohumlarda sonradan en iyiyi seçme. Bir nesnede önce ortak tohumları ve şiddetleri, sonra 15 türü eşit ağırlıkla ortala. Eşli yeniden örneklemede bütün ölçümler nesneyle taşınır. Ana sistem iddiası DGCNN'de üç alanın **hepsinde** CF30 farkı en az +2 puan, nesne bazlı %95 aralığın alt ucu sıfır üstü, temiz doğruluk kaybı en çok 1 puan. Bu birleşik ölçütte tüm sınamaların birlikte geçmesi gerekir. Yöntem iddiası için aynı zincirde iyi sabit ve varsa eş normlu kontrol ayrı geçilmeli. Diğer başlık ve üretici genelleme kontrolleri. Alan veya kol bazında ayrı üstünlük ileri sürülecekse o iddianın bütün eşli kıyaslarında Holm düzeltmesi, aile hata olasılığı 0,05. Pilot aralıklarıyla bu iddiaları sınama.
- [Plan] Ön aşamaları geçmeyen adaylarla doğrulama verisinde yeni tarama yapma. Yalnız bu T4 üzerinde toplanmış sonuçları kullan. İş penceresi veya atama biterse yapılan ve yapılmayan ayrımını açık tut.

## İki parçayı birlikte okuma

[Run, 28 Aralık 00.41 UTC] [ModelNet](evidence/xyz_session_20261227/pooled/modelnet_paired.csv) · [Scan](evidence/xyz_session_20261227/pooled/scan_paired.csv). Önceden tanımlanan birleştirme ile her alanda 120 eğitim nesnesi × 15 tür. [İlk pilotlar](xyz_direction_20261227.md) ve [zaman seçim çalışması](xyz_time_20261227.md) bu satırlara **dahil**. Birleştirme sonrası ısrarla aynı bulguyu aramak ek doğrulama sağlamaz. Kaynak, CF9 ve CF30 önceki T4'te başlık toplu. Yeni sıfır t60 ve ters yön tam B1.

| Yöntem | ModelNet % | Scan % |
|---|---:|---:|
| Kaynak | 59,50 | 72,39 |
| CF9 | 61,78 | 66,89 |
| CF30 | 69,61 | 71,39 |
| Sıfır t80 | 67,72 | 70,89 |
| Yarım t80 | 68,50 | 69,50 |
| Tam t80 | 67,17 | 62,22 |
| Sıfır t60 | 68,39 | 73,22 |
| Tam t60 | 66,56 | 67,17 |
| Sıfır t40 | 67,11 | 74,06 |
| Tam t40 | 66,50 | 72,56 |
| Ters yön 1 + 9 | 67,39 | 73,44 |
| Eş norm rastgele 1 + 9 | 67,17 | 70,72 |
| Sıfır 10 | 67,22 | 72,28 |
| Yarım 10 | 67,72 | 69,83 |

[Run/Inference] Sıfır t60 eksi CF9 +6,61 [4,39, 8,94] ve +6,33 [3,61, 9,22] puan. CF30'a göre −1,22 [−3,00, +0,56] ve +1,83 [−0,33, +4,06]. Ters yön CF30'a göre −2,22 [−4,00, −0,44] ve +2,06 [−0,17, +4,39]. Yön ve zamanın asıl tekrar kararları [80 + 105 ters işaret](xyz_reverse_20261227.md#karar--ters-işaretin-tekrarı) ve [80 + 105 kısa zaman](xyz_short_20261227.md#karar--kısa-zaman-tekrarı) kayıtlarında. İki alanı birlikte geçen birincil aday çıkmadı.

## Aynı nesnelerde ek gürültü etkisi

[Run/Inference, 28 Aralık 02.40 UTC] [Ölçümler](evidence/xyz_session_20261227/amplitude.csv) · [kod](evidence/xyz_session_20261227/amplitude.py). İlk yön ve zaman pilotundaki 40 + 15 kimlik dışarıda. Her deney için 80 ModelNet ve 105 Scan eğitim nesnesinde aynı satır, etiket ve girdi anahtarı. T80'de bu 185 nesne daha önce gördüğümüz geliştirme panelinin parçası. XYZ t80, XYZ t60 ve LION N8 için kendi tam Gauss koluna karşı **sıfır ek gürültü**. LION'da yalnız ilk üç kanal etkileniyor. Dördüncüye tam gürültü ekleniyor. T80'in başlığı toplu, diğer ikisi B1. Her satırda hareket, PM ve filtre kapalı. Bütün karşılaştırmalar aynı aile içinde. Sonradan bir araya getirilen farklar için nominal %95 nesne aralıkları. Yalnız Scan'deki LION tekrarı bu üçlüde birincil genlik sınaması.

| Sıfır eksi tam, 15 tür | ModelNet puan [%95] | Düzelen / bozulan | Scan puan [%95] | Düzelen / bozulan | Temiz MN / Scan |
|---|---:|---:|---:|---:|---:|
| XYZ t80 | +0,50 [−1,67, +2,67] | 57 / 51 | +8,44 [+5,08, +11,87] | 217 / 84 | −1,25 / +2,86 |
| XYZ t60 | +1,83 [−0,25, +4,00] | 60 / 38 | +5,59 [+3,17, +8,19] | 159 / 71 | +1,25 / +3,81 |
| LION N8 | −1,50 [−4,17, +1,08] | 66 / 84 | +3,68 [+1,59, +5,78] | 132 / 74 | −3,75 / −1,90 |

[Inference] Scan'de iki ailede de tam gürültüyü azaltma yararı görüldü. T80 sıfır eksi tam ile t60 sıfır eksi tam farklı iki zamanın kendi içindeki etkileri. Göreli farkın daha büyük olması t80'in mutlak doğrulukta t60'ı geçtiği anlamına gelmez. ModelNet'te bu üç aralık da sıfırı içeriyor. Karşılaştırmalar CF30'a karşı doğrudan kazanım vermiyor. Özellikle LION'da temiz girdideki kayıp nedeniyle genel bir sıfır önerisi çıkarmıyoruz.

[Code/Run] Kökten `python -m knowledge.evidence.xyz_session_20261227.amplitude` sırasıyla çift, kısa zaman ve LION kanal çalışması dizinleri ile yeni bir CSV yolu alır. Her dizin kendi çalışma kimliğiyle, aynı klasördeki tam ZIP ile eşleşmeli. İlk yerel eşlemede okuma yordamı yalnız 27 Aralık dizinlerini arıyordu. Açık tarih desteği eklendi, önceki altı birleşik CSV yeniden üretilip bayt bayt aynı oldukları doğrulandı.

## Yeniden sayım

[Code] Doğrulanmış tam ZIP'ler çalışma ağacındaki `result/preparation/<çalışma>/<kimlik>_complete.zip` altında. Açılmış dizin ZIP ile yan yana. Drive yedeği `MyDrive/thesis/result/<çalışma>/<kimlik>/`. Ham dosyalar Git'e eklenmedi. İlk kontrol girdi arşivi `result/preparation/xyz_joint_classify_20261226/unpacked` ve aynı dizinin yanındaki `inputs.zip`. Dış CF arşivi `result/preparation/xyz_transfer_20261226/20261226T145104Z_xyz_modelnet_complete.zip`. Her koşunun çalışma notunda hücre, kaynak, boot, tohum, kapsam ve ilgili doğrulayıcı kayıtlı. Eski saklanmış sonuçlar yeniden çalıştırılmadan SHA-256 ile eşlenir.

[Code/Run] Yerel CPU araçları Python 3.11, NumPy 2.4.6, SciPy 1.17.1, Torch 2.15.0, h5py 3.16.0. Aşağıdaki komutlar ağaç kökünden bu ortamla çalışır. [Arşiv sayacı](evidence/xyz_session_20261227/check_runs.py) ZIP, hücre, kaynak ve 32'şer bloktan fiziksel çağrıları denetler. Her karar başına bir B1 çağrı varsaymaz. İlk geometri ve dış yöntemlerde başlık toplu. LION yönlerinde ön sorgu ortak. Kalibrasyonlar, ısınmalar ve CPU denemeleri fiziksel araştırma tablosundan ayrı. Ayırt edicinin eğitimi ve sorgu süresi [kendi notunda](xyz_time_20261227.md).

```sh
export PYTHONPATH="$PWD"
python -B -m knowledge.evidence.xyz_session_20261227.check_runs \
  knowledge/evidence/xyz_{pairs,direction,time,pose,reverse,lion,short}_20261227/t4/receipt.json \
  knowledge/evidence/xyz_time_20261227/source_receipt.json \
  knowledge/evidence/xyz_{channels,pose52,replay}_20261228/t4/receipt.json
python -B -m unittest \
  knowledge.evidence.xyz_pairs_20261227.{test_pairs,test_report} \
  knowledge.evidence.xyz_direction_20261227.{test_direction,test_report} \
  knowledge.evidence.xyz_time_20261227.{test_selector,test_table} \
  knowledge.evidence.xyz_pose_20261227.test_rotation \
  knowledge.evidence.xyz_reverse_20261227.test_control \
  knowledge.evidence.xyz_lion_20261227.test_latent \
  knowledge.evidence.xyz_channels_20261228.test_channels
```

[Run] [11 tam arşiv ve fiziksel çağrılar](evidence/xyz_session_20261227/runs.csv). Kaynak üretimi dahil bütün tam koşuların ZIP, kaynak ve hücre SHA-256 değerleri ve sınıflandırma bloklarının ham kayıtları yeniden kontrol edildi. 114.240 karar, 834.000 XYZ denoiser, 192.880 LION yerel önsel. Ayrıca ayırt ediciye kaynak üretiminde 48.096, bilinen açı ölçümünde 1.485 ve katsayı denetiminde 90 XYZ çağrısı. Karar sayısı tekrarlanan koşulları içeriyor. Toplam örneklem büyüklüğü 240 geliştirme nesnesi. Kalibrasyon ve ayırt edici eğitimi ayrı nesnelerle yapıldı. [İlk kısa zaman gönderiminin](xyz_short_20261227.md) sıfır karar üreten kısmi arşivi bu toplamın dışında, yerelde ve Drive'da korunuyor. 19 yerel test geçti.

[Run/Inference] [Aynı tohum kontrolünde](xyz_replay_20261228.md#karar--aynı-tohumla-sayısal-kararlılık) 256 gürültü imzası eşleşti. VAE çıktıları bit düzeyinde ayrıştı, 768 top-1 kararından 10'u değişti. İlk 15 Scan nesnesinde sıfır eksi tam +11,11 puandan +12,89'a geldi. Bu tekrar aynı 15 satırın ikinci ölçümü. Ayrı 105 Scan satırındaki +3,68 puan birincil bulgu.

[Run, 28 Aralık 2026, 03.20 UTC] 27 Aralık 15.22 UTC'den itibaren bakiye farkı 597,98 − 571,94 = 26,04 CU. Hesap bakiyesindeki değişim. Önceki gündüz aşamalarını kapsamaz. On bir tam işçinin toplam süresi 56.280 sn, 2,17 CU/saat üzerinden yaklaşık 33,92 CU. Bu ikinci hesap tüm tam koşuları kapsar, kurulum, aktarımlar ve koşular arası hazırlık dahil değildir. İki maliyet üst üste biner, toplama. `tta-xyz-pairs-t4-20261227-r1` açık, birincil çekirdek son kontrolde boş. Başka atama kullanılmadı. Kapatma talimatı yok. Çalışma dalı `research/xyz-contribution-audit-20261226`. Kayıtlar yerel. Üretim varsayılanlarını değiştirmedik.

## Ortak artış hangi karşılaştırmada var?

[Run/Inference, 28 Aralık 2026, 06.11 UTC] [ModelNet eşli kayıtları](evidence/xyz_session_20261227/pooled/modelnet_paired.csv), [Scan eşli kayıtları](evidence/xyz_session_20261227/pooled/scan_paired.csv), [t52 ModelNet](evidence/xyz_pose52_20261228/t4/modelnet_external_paired.csv) ve [t52 Scan](evidence/xyz_pose52_20261228/t4/scan_external_paired.csv) yeniden okundu. DGCNN, aynı 120'şer eğitim nesnesi, şiddet 5 ve 15 bozulma. Her sütun 1.800 karar. Temiz veriler ayrıca. Farklar yüzde puan, köşeli parantezler nominal %95 eşli nesne aralıkları. Tohum 20261227, 10.000 tekrar. Bozulmalar bağımsız nesneler sayılmadı. Ön işlem her eşleşmede aynı, filtre kapalı. Bu bölümde yeni model çalıştırılmadı.

| Aday eksi referans | ModelNet40 | ScanObjectNN | Ayrıştırılan etki |
|---|---:|---:|---|
| t60 sıfır − t60 tam | +1,83 [+0,28, +3,44] | +6,06 [+3,78, +8,50] | Ek gürültü |
| t60 sıfır − t80 sıfır | +0,67 [−0,56, +1,89] | +2,33 [+0,83, +3,94] | Çizelge |
| t60 sıfır − t80 yarım | −0,11 [−1,28, +1,00] | +3,72 [+1,94, +5,67] | İki ayar değişiyor |
| t60 sıfır − CF30 | −1,22 [−3,00, +0,56] | +1,83 [−0,33, +4,06] | Sistem |
| t60 sıfır + t52 yüzey onaylı PCA − CF9 | +7,67 [+5,28, +10,17] | +6,22 [+3,28, +9,28] | Dokuz denoiser çağrısı |
| t60 sıfır + t52 yüzey onaylı PCA − CF30 | −0,17 [−2,00, +1,67] | +1,72 [−0,56, +4,00] | Sistem |

[Run] **Evet, sabit t60'ta başlangıçta eklenen Gauss terimini kaldırmak iki alanda da artı verdi.** Ters zincir, zaman ölçeği ve SCD korunuyor. Poz kapalı. ModelNet'te 90 karar düzeldi ve 57 bozuldu, Scan'de 187 düzeldi ve 78 bozuldu. Temizde net +2 ve +5 doğru. İlk 40 + 15 nesne seçimde kullanıldı. [Geri kalan 80 + 105 nesnede](#aynı-nesnelerde-ek-gürültü-etkisi) farklar +1,83 ve +5,59 puan. ModelNet aralığı burada sıfırı kapsıyor. LION'ın aynı nesnelerdeki ModelNet farkı negatif. Sonuç, XYZ'de tam Gauss'a karşı geliştirme bulgusu.

[Inference] CF30'a karşı iki alanda da küçük bir artış [ilk 40 + 15 nesnede](xyz_short_20261227.md) t60 sıfır ile görüldü (+1,33 / +2,22). Kalan 80 + 105'te −2,50 / +1,78 oldu. İki panel beraber okunduğunda sıfır t60 da t52 birleşimi de aynı ön işlemli CF30'u iki alanda birden geçmedi. Daha eski [eşit filtreli PM](xyz_repair_20261226.md) de +0,11 / −0,17 verdi. Ayrılmış 120'şer nesneye geçilmedi.

## Aynı filtreyle kapanabilecek fark

[Run/Inference, 28 Aralık 2026] **Sonradan yapılan tanı.** Filtresiz t60 sıfır + t52 eksi filtresiz CF30 için net doğru sayıları ModelNet −3 ve Scan +31. Background'da net −16 (9 düzelen, 25 bozulan) ve −9 (4 düzelen, 13 bozulan). Background dışındaki 14 türün toplamı +13 ve +40. Bu hesapta Rotation dahil. Arşivdeki `other14` ise Rotation'ı dışarıda tutar. Bu iki alt kümeyi karıştırma. Background'ı ana ortalamadan çıkarma ve tür adını yönteme verme.

[Code/Run] [Hesap](evidence/xyz_session_20261227/filter_margin.py) · [t52 makbuzu](evidence/xyz_pose52_20261228/t4/receipt.json) · [eşit filtre makbuzu](evidence/xyz_repair_20261226/receipt_modelnet_equal.json). Yerel `1ac61c3` üzerindeki iki T4 arşivi, SHA-256, girdi imzası `60c5f4bd`, önsel `b06cec8f`, kimlik, etiket ve anahtarlar 32 blokta eşlendi. [Sınıflandırıcı imza biçimleri](evidence/xyz_transfer_20261226/verify.py) farklı. Filtre uygulanmayan satırlarda iki CF30 kolunun doğruluk kararları aynı. Temiz örneklerde maske boş. Yeni L4 için sayısal eşleşme ayrıca sınanmalı.

| Alan | Filtrenin değiştirdiği girdi | Bunlarda mevcut t52 doğrusu | Sabit kalan doğru | Filtreli CF30 doğru | Artıya geçmek için gereken doğru¹ | +2 puan için gereken doğru¹ | Üst sınır |
|---|---:|---:|---:|---:|---:|---:|---:|
| ModelNet40 | 92 | 30 | 1.220 | 1.295 | 76 | 111 | +0,94 puan |
| ScanObjectNN | 123 | 36 | 1.280 | 1.358 | 79 | 114 | +2,50 puan |

¹ Yalnız değişen girdilerde filtre sonrası gereken toplam doğru. Hesap, diğer bütün kararlarda eski t52 çıktısı korunursa geçerli. Örneğin ModelNet'te 1.220 + 76 = 1.296, filtreli CF30'un bir üstü. En iyi olasılıkta (1.220 + 92 − 1.295) / 1.800 × 100 = +0,94. **Filtreli t60 + t52 henüz ölçülmedi.** Bu sınır başka müdahalelere veya yeni nesnelere uygulanamaz. Aynı protokolde +2 için başka girdilerde de artış gerekir.

[Code] Kökten `python -B -m knowledge.evidence.xyz_session_20261227.filter_margin`. Ham girdiler `result/preparation/xyz_pose52_20261228/20261228T023515Z_xyz_pose52_complete.zip` ve `result/preparation/xyz_repair_20261226/20261227T013338Z_xyz_equal_modelnet_complete.zip`. Yeniden sayımda eski arşivler değiştirilmedi.

[User report/Open] [Yeni oturuma devir](plans/xyz_l4_handoff_20261228.md). Kullanıcı sonraki deneyleri ayrı bir ajan oturumuna bırakıyor. T4'ün açık olduğuna ilişkin 03.20 UTC kaydı tarihsel. 06.05 UTC envanterinde yalnız kullanıcının açtığı [L4](xyz_setup_20261228.md) görüldü. T4'ün kaybolma nedeni bilinmiyor. Kapatma işlemi yapılmadı.
