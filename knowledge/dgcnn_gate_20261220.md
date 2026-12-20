# DGCNN ile son değerlendirme öncesi hız kontrolü

**[Run/Decision, 20 Aralık 2026 18.02 UTC]** İki eğitim örnekleminde DGCNN ile üç aday da yerel CloudFixer'dan hızlı. 384 Scan taramasında koşullu yöntem doğrulukta önde, iki küçük hız örnekleminde üç aday da doğrulukta geride. D referans olarak kaldı. Öncelikli sınama önerisi koşullu yöntem. [Grafik](evidence/dgcnn_gate_20261220/speed.png) · [Eşli sayımlar](evidence/dgcnn_gate_20261220/scan_pairs.csv) · [Son değerlendirme önerisi](#karar-ve-tam-sınama-önerisi).

[User report/Plan, 20 Aralık 2026 17.29 UTC] Kullanıcı iki veri kümesinde sıfır XYZ PM, sıfır XYZ t0 ve koşullu XYZ + LION'u sınamayı, karşılaştırma öncesi gerekliyse kısa deneyleri ve LION/XYZ davranış incelemesini sordu. Bu devam işi için kurulu, açık L4'ü atadı. Oturumu kapatma izni yok. Önceki ajanın [iki arşivi ve bitiş kaydı](scan_preserve_20261220.md#cloudfixer-ile-eşli-sonuçlar) bütünleştirildi. Yeni görev sahibi bu çalışmayı yürüten Codex. research/dgcnn-gate-20261220, 3DD-TTA-worktrees/dgcnn-gate-20261220, taban 5ce3829. Ayrı çalışma alanı kullanılıyor.

[Run/Plan] 17.28–17.29 UTC. Colab CLI 0.8.1. Tek atama tta-scan-preserve-l4-20261220-r1, gpu-l4-s-ass1a0-uqbj3fv12f51. 2,73 CU/saat ve 378,58 CU. İki çekirdek boş, parmak izleri 2a408db82ef6 ve 67cedb888945. Son tamamlanan görev 9ced8c7. Yeni bir VM yok. Önce salt okunur kurulum, eğitim dosyası, yerel süreç ve donanım kontrolü. result/preparation/dgcnn_gate_20261220 içinde colab exec -s tta-scan-preserve-l4-20261220-r1 -f inspect_vm.py --timeout 120. Kimlik, çakışma, veri veya ortam sorunu varsa ölçüme geçme. Önceki çalışma alanı ve resmî testler korunacak.

## Önceden kaydedilen Scan ölçümü

[Run/Code] 17.30 UTC. Önceki L4, d099084c-b5b4-4be1-af98-3660fac13adb. İki boş çekirdek, GPU'da çalışan süreç yok, 22564/23034 MiB boş. 10 hücre için önceki makbuz, CUDA 12.1, FPS, KNN, Chamfer, EMD, 15 veri dizisi kontrolü. Uzak kök a458cd46. Yerel hazırlıkta inspect.log. Önceki arşivleri ve modeli kullan. Drive'da modelnet40_original.zip sıfır bayt. Bu, bozuk test dizileri veya kurulumun başarısız olduğu anlamına gelmez. ModelNet40 eğitim taraması için veri kökenini ayrıca doğrula.

[Plan, 17.31 UTC] 20261220T173200Z_dgcnn_scan. Bu faz bir hız pilotu. Aynı hazır modeller ve bellekteki noktalarla girişten karara kadar B1 ve senkronize zaman. Sorular, her iki XYZ yolunun ve anlaşmazlıkta LION çağıran kuralın DGCNN'de yerel 30 adımlı tek oylu CloudFixer'dan ortalamada daha hızlı olup olmadığı, yavaş %5 ve temiz davranışı. Aynı tohumla CF30 tekrar farkını ayrıca kaydet. Yön değişirse CurveNet hızlarını DGCNN'e taşıma. Süreye göre doğruluk eşiği seçme. Mevcut D değişmedi. Test açılmadı.

[Plan] Önceki L4 arşivinde zaman için kullanılan aynı 16 eğitim satırı. 384 satırlık [örneklem](evidence/scan_preserve_20261220/sample.json), seçim NumPy 20261222, tohum 0 ve koşul sırası × 2309 + H5 kimliği, ayrı karışık sıra. H5 d334dd3e, hazırlanan dosya 86a05bee. 15 tür şiddet 5, ayrıca temiz. Toplam 256 girdi. DGCNN 15 sınıf, yazar ağırlığı. [Aynı altı donmuş durum ve makine](evidence/scan_preserve_20261220/cf_receipt.json). N8/K80, SCD τ=0,1 %95, yüzey PCA t50, geç PM 20/10/0. XYZ ve koşullu ortalamalı LION'un ek gürültüsü sıfır. CF30 yerel tek oy, XYZ PM, XYZ t0, LION G, koşullu kural. Son yöntem XYZ t0 ile ortak örneklemeli kaynak uyuşmazsa LION G çağırır. Kaynak ile G aynıysa kaynak, yoksa XYZ t0. Kaynak ölçümü ve bütün çağrılar kuralın süresine dahildir. Tam karar eşliğini doğrula. Her türde bir adet ek CF30 aynı tohum tekrarı ana tablodan ayrı. Önce ısınma, özellikle 2048 nokta, ölçüm B1 olarak tanımlı. Bütün başlıklar veya tohumlar için doğruluk deneyi sayma. Tanımlayıcı doğruluklar 16 satırın ham oranları. Ana doğruluk 384 eğitim taramasından gelir.

[Plan] Önceki doğrulanmış kaynak paketi 52d7c480, kök a458cd46, L4. Bu ağaçta result/preparation/dgcnn_gate_20261220/ içinde colab exec -s tta-scan-preserve-l4-20261220-r1 -f exec_scan.py --timeout 3900. Yaklaşık 15–25 dk GPU ve 10–25 dk hazırlık/aktarım/teyit, 1,1–2,3 CU. Toplam bu fazda en geç 18.35 UTC, 3,1 CU veya tarife >3,1 CU/saat. Tek cihaz ve en az %20 boş alan. Kimlik, bellek, sonluluk, değişen veri, model, eksik yerel bileşen, zaman, Drive, çift çalıştırma veya koşullu karar uyuşmazlığında dur. CF30'un sabit anahtarlı ikinci kararı değişebilir. Zamanlanan yöntemlerin kendi üretimlerini paylaşma. Aynı boot ve kaynak durumunu koru. Bağlantı kaybında süreç ve Drive'daki kayıtları doğrula, çalışan iş varken yeniden başlatma. Yalnız eksikleri ayrı makbuzla kurtar. Hedef MyDrive/thesis/result/dgcnn_gate_20261220/ altında benzersiz çalışma kimliğiyle günlük, kod, ayarlar, ortam, ham kararlar, süreler, ayrı CSV, arşiv. Yerel result/scanobjectnn_c/dgcnn_gate_20261220/ altında ZIP. İki kopyanın boyut ve özetlerini doğrula, karar ve süreleri yeniden say.

[Code/Plan, 17.34 UTC] b9ce065bc60c67fdf9c3fa6ab992c96d65137883. İki yerel test geçti. Ölçüm 12f86133724b6d612fb466907d63f4abded082d002d69e55786771ff1da87568, başlatıcı 9eb4d5add827e63f7190817d2e5b57e97cd0404ee8db3104517ec7164e9edc9a, CLI girdisi 1604507424fdf22cfc42a1f2cc535990a4d0d8bf3165c9c736d18568f3292b1e. Süreç 18.31 UTC ile sınırlı, ardından arşivleme. 20261222 ile seçilen nesneler, yöntem sırası 20261223. Başlatmadan önce ikinci kez atama, tüketim ve boş çekirdek denetimi.

[Run, 17.34–17.41 UTC] Scan için yerel süreç 34694, CLI 34712, uzakta timeout 115196 ve Python 115581. Başlatıcının ham günlüğü result/preparation/dgcnn_gate_20261220/scan.log. Yükleme ve ısınma geçti, 128/256 girdi Drive'a kaydedildi. Bu sırada tek oturumda ikinci bir hücre açılmadı.

## ModelNet40 eğitim örneklemi

[Code/Run] [PointNet'in H5 kaynağı](https://github.com/charlesq34/pointnet/blob/master/provider.py) yanıt vermeyince [aynı adlı arşivin kopyasını](https://huggingface.co/datasets/Msun/modelnet40/blob/main/modelnet40_ply_hdf5_2048.zip) aldım. SHA-256 f01b8189281fae5790e39deb9f3eca86e446b771bdc665c6ad05f28d039b20e7 kopyanın yayımlanan değeriyle eşleşti. Birincil sunucudan bayt düzeyinde özdeşlik teyidi yok. H5 test bölümleri ve ModelNet40-C puanları kullanılmadı. 5 eğitim H5 dosyası, 9.840 ayrı nesne, 40 sınıf, ad/etiket eşlemesi. İlk yerel deneme ad eşleme JSON'unda eksik alt çizgi yüzünden H5 okumadan durdu (mn.err). Yol düzeltildikten sonra tüm kontroller geçti (mn2.err, mn2.json).

[Code/Plan] [Üretici](evidence/dgcnn_gate_20261220/modelnet_train.py) · [sürüm, kimlik ve girdi özetleri](evidence/dgcnn_gate_20261220/modelnet_sample.json). Herhangi bir tahmin almadan önce, 20261224 ile 40 sınıftan rastgele 16, her birinden rastgele bir eğitim nesnesi. 20261219 üretim tohumu, Scan eğitim deneyleriyle aynı 15 tür, şiddet 5, temiz ayrı. Özellikle occlusion ve lidar, H5 noktalarından Poisson ile oluşturulan yüzeylere dayanır. Bu örnekler resmî bozulmaların veya test başarısının karşılığı olamaz. Eğitim nesneleri sınıflandırıcıya veya XYZ önseline tanıdık olabilir. Python 3.11, PYTHONPATH üzerinde depo ve önceki doğrulanmış mathLab PyGeM v2.0.5. Arşivler yerel result/preparation/dgcnn_gate_20261220/ içinde. colab upload ile yalnızca seçilmiş nokta paneli mn_sample.zip (89434808) ve [manifestteki](../cfgs/confirm_dgcnn.json) beş dosya ile manifestten oluşan mn_assets.zip (85e3bfb9) aynı VM'ye aktarıldı. Her dosya ve ağırlık değeri çalıştırma öncesi tekrar denetlenecek.

[Plan, 17.41 UTC] 20261220T174300Z_dgcnn_mn. Scan fazındaki hipotez ve beş kol, 16 × 16 girdi, ortak anahtar 9840 × tür sırası + eğitim satırı. Her türde ilk girdide ayrı bir CF30 tekrarı. Her kolun kararı baştan sona ayrı ölçülür. ModelNet40 için [mevcut DGCNN önişlemesi](../scripts/run_publication_tests.py#L92) ile 1024 FPS ve dondurulmuş SVWA 40 sınıflı başlık 8cbefb80. Scan için 15 sınıflı yazar başlığı ve kendi giriş işlemi kullanıldı. Farklı veri kümeleri arasında ağırlıkları eşitleme veya hızları birleştirme yok. Karar kuralının örnek bazında yeniden doğrulanması ve koşullu çağrı sıklığı özellikle önemli. Her iki hız örnekleminde 20261225 ile 10.000 eşli nesne tekrarı, her nesnenin 15 bozulmasını beraber tut. Zaman aralığı örnek kompozisyonunu yansıtır, ayrı bilgisayarları veya tekrarlar arası belirsizliği kapsamaz.

[Plan] Kullanıcının aynı açık L4'te devam işi. Önceki komut tamamlandıktan ve işaretler denetlendikten sonra aynı CLI, VM, ortam, kaynak ve korumalar ile result/preparation/dgcnn_gate_20261220/ içinde colab exec -s tta-scan-preserve-l4-20261220-r1 -f exec_mn.py --timeout 3900. 15–25 dk GPU, 10–25 dk hazırlık/aktarım/teyit, 1,1–2,3 CU. ModelNet fazı en geç 18.48 UTC (işçi 18.44), 3,1 CU veya tarife >3,1 CU/saat. Her iki faz için toplam en çok 6,2 CU. Scan ile aynı hata, boş bellek, kimlik, kurtarma ve çift kopya kuralları. Aynı Drive üst klasörü ve yerelde result/modelnet40_c/dgcnn_gate_20261220/ altında özgün kimlik. Süreçlerin kapanması VM'yi kapatma izni vermiyor. Resmî testler ve yeni bir parametre taraması bu pilotun kapsamında yok.

[Code, 17.42 UTC] fad8fd7dd490385d3b7988511816038535ccd88a. ModelNet işçisi 63e7a69b1374607c0c741a5206b2dea22d95c427f1afe901ca53cfa97eb83123, başlatıcısı 364f23663ebc1619ee9fc2bcd6ab242d8c7440ad163945b56a48f75de9bb62a1, CLI girdisi e2f363a8ca88589edea877d8aa73f9aaaeffdc8652c92d9b9bf1ca133a42dd8a. Üç yerel test ve Python 3.8 sözdizimi geçti. Yüklemeler transfer.log içinde.

## DGCNN ile eşli doğruluk

[Run, 17.45 UTC] [Yeni karşılaştırma](evidence/dgcnn_gate_20261220/scan_pairs.csv) · [kod](evidence/dgcnn_gate_20261220/scan_pairs.py) · [yerel CloudFixer farkları](evidence/scan_preserve_20261220/cf_paired.csv). Önceki iki ham arşivin özetleri c47c107c ve 77e82445 yeniden doğrulandı. Aynı 384 OBJ_BG eğitim taraması, bozulma başına 384, 5.760 bozuk karar. Sayımlar ağırlıksızdır. Doğruluk ve %95 aralıklar 60 sınıf ve ön plan oranı tabakasıyla 2.309 eğitim nesnesine göre ağırlıklı, nesne içinde 15 tür birlikte, 10.000 eşli tekrar ve tohum 20261220. Aralıklar yöntem araması veya çoklu karşılaştırma için düzeltilmedi. Bu ek analiz keşifseldir. Aşağıdaki yüzde değerleri temiz test veya ScanObjectNN-C test doğruluğu değildir.

| Yöntem | Bozuk % | Yerel CF30 farkı, puan | Temiz % |
|---|---:|---:|---:|
| Ham kaynak | 75,04 | −0,53 | 99,73 |
| Yerel CloudFixer 30, tek oy | 75,57 | 0 | 97,89 |
| Sıfır XYZ PM | 76,30 | +0,73 [−0,14, +1,61] | 96,31 |
| Sıfır XYZ t0 | 76,08 | +0,52 [−0,37, +1,41] | 96,31 |
| LION G | 76,28 | +0,72 [−0,29, +1,77] | 98,96 |
| Koşullu XYZ t0 + LION G | 77,66 | +2,09 [+1,18, +3,03] | 98,69 |

[Run] Koşullu kural XYZ PM'ye göre 242 hatayı düzeltti, 166 doğruyu bozdu. Net +1,36 [+0,60, +2,15] puan. Temizde 10 düzeltme ve 1 kayıp, +2,38 [+0,99, +3,83]. Dört gürültüde −2,67 [−4,11, −1,22], diğer 11 türde +2,83 [+2,04, +3,63]. XYZ t0'a göre +1,57 [+0,93, +2,26], XYZ t0 eksi PM ise −0,22 [−0,65, +0,22]. [LION çağrıları](evidence/scan_preserve_20261220/lion_calls.csv) 1.202/5.760 ve 13/384. Temiz CF30 farkları PM için −1,58 [−3,14, −0,03], t0 için −1,59 [−2,91, −0,29], koşullu için +0,80 [−0,33, +1,97]. CF30'a göre en fazla 1 puan kayıp proje planının önerisidir. Ham kaynağa göre koruma ayrıca raporlanmalıdır.

## ScanObjectNN B1 sonucu ve yeniden sayım

[Run] 17.47.35 UTC. 13 dk 18 sn, işlem aralığına göre yaklaşık 0,61 CU. [Makbuz](evidence/dgcnn_gate_20261220/scan_receipt.json) · [özet](evidence/dgcnn_gate_20261220/scan_summary.csv) · [türler](evidence/dgcnn_gate_20261220/scan_per_corruption.csv). Tüm 16 blok, 256 girdi, her birinde beş bağımsız zamanlama. VM ve Drive'dan iki ayrı CLI indirmesi, 66.409.652 bayt ve SHA-256 02b5cf1676f609ddf03aca93bb018adea1b75a2aa3afb725b7eea87780546c98 eşleşti. 17.48.36 itibarıyla arşiv, iç paket, veri, ortam, komutlar, her blok ve her karar yerelde doğrulandı. Bu bölümde hız CF30'un 240 bozuk girdi üzerindeki ortalama süresinin yöntem ortalamasına oranıdır. Isınma, veri okuma ve yükleme hariç, bellekteki tek girdiden karara kadar senkronize duvar saati, ms.

| DGCNN 15 sınıf | Ortalama | Medyan | p95 | Hız oranı ve %95 aralık | Temiz ortalama |
|---|---:|---:|---:|---:|---:|
| Yerel CF30 | 819 | 730 | 1900 | 1,00 | 724 |
| Sıfır XYZ PM | 267 | 237 | 619 | 3,06 [3,04, 3,08] | 229 |
| Sıfır XYZ t0 | 255 | 225 | 573 | 3,21 [3,19, 3,23] | 217 |
| LION G | 904 | 902 | 931 | 0,91 [0,90, 0,91] | 908 |
| Koşullu | 460 | 236 | 1214 | 1,78 [1,61, 1,97] | 284 |

[Run] Koşullu kural için her girdide kaynak, XYZ t0 ve LION G ile yeniden kurulan son kararlar 256/256 eşit. Bozukta LION çağrısı 52/240, kaynak kararıyla XYZ t0'ın değiştirilmesi 20/240. Çağrısız ortalama 256 ms, çağrıda 1198 ms. Temizde 1/16 çağrı. PM ve t0 240/240, koşullu 194/240 girdide CF30'dan hızlı. LiDAR'da çağrı 13/16, ortalama 975 ms ve CF30 769 ms. Genel p95'i özellikle 2048 noktalı Upsampling etkiliyor. Örneğin Rotation'da koşullu ortalama daha düşük olsa da p95 daha yüksek, 1150 ve 737 ms.

[Run/Inference] [Önceki çalışmayla aynı 16 satır](evidence/dgcnn_gate_20261220/scan_sensitivity.csv). Temiz tüm kararlar eşleşti. 240 bozuk girdi için önceki toplu çalışma karşısında değişen karar ve net doğru sayısı CF30 15/+1, XYZ PM 0/0, XYZ t0 0/0, LION G 11/−1 ve koşullu 5/−3. Koşullu beş değişiklikte girdi ve XYZ t0 sabit, LION G değişti. Density 971, Density Increase 1098 ve ters RBF 1098 birer doğru kaybetti. LiDAR 103 ve 1064 iki çalışmada da yanlış. Önceki LION geometri partisi 16, sınıflandırma bloğu 32 idi. Yeni B1 ve daha kısa yürütme yolu birlikte değişti. Nedeni yalnızca parti boyutuna bağlayamayız. B1 içi CF30 aynı tohum tekrarında 16 ilk nesneden LiDAR'da bir fark var.

[Run/Inference] Küçük B1 panelinde ham doğruluklar CF30 187/240, PM 186, t0 180, koşullu 182. Önceki geniş paneldeki sıralama burada tekrarlanmadı. B1 değişikliklerinden önce de bu alt örneklemde koşullu 185, CF30 186 doğruydu. Bu alt kümede seçim ile yürütüm etkileri birlikte var. 384 nesnelik toplu doğruluğu ve 16 nesnelik B1 hızını tek bir resmî ölçüm gibi sunma. Son karşılaştırmada tüm yolların tek nesne kararı ve sürelerini aynı çalışmada kaydet.

[Run, 17.47–17.51 UTC] İkinci başlangıç öncesi aynı atama, iki boş çekirdek, 378,34 CU, 2,73 CU/saat. 17.47.45 UTC ModelNet başlatıcısı, yerel 36010, CLI 36027, uzakta timeout 119337, Python 119722. mn.log içinde girdiler, modeller, ısınma ve ilk kayıtlar doğrulandı. İki fazda da aynı VM. Yerel 88 test, 52 alt test geçti. Veri üreticisinde önceki kaçış karakteri uyarıları korundu.

## Yöntem farkı ve seçim için anlamı

[Run/Inference, 17.52 UTC] DGCNN'de koşullu eksi XYZ t0 [ilk 384 eğitim taramasına geriye dönük uygulandığında](evidence/scan_preserve_20261220/previous.csv) bozukta +2,41 [+1,70, +3,14], temizde +2,68. [İkinci 384'te](evidence/scan_preserve_20261220/changes.csv) +1,57 [+0,93, +2,26] ve +2,38. İlk panel kuralın geliştirilmesini etkiledi. Satırlar ayrık olsa da iki bağımsız resmî sınama yok. İlk panelde eşleştirilmiş CF30 bulunmuyor. Dört gürültüde her iki panelde yön ters, ilk fark −0,40 [−1,74, +0,93], ikinci −1,92 [−3,14, −0,69].

[Run/Inference] [İkinci panel](evidence/scan_preserve_20261220/estimates.csv) bir davranış analizi için yeterli başlangıç sağlıyor. DGCNN'de eşlenmiş kaynağa göre XYZ PM 437 hata düzeltiyor ve 339 doğruyu bozuyor. LION G için karşılıkları 336 ve 244. Neredeyse aynı ağırlıklı ortalama (%76,30 ve %76,28) farklı örneklerde farklı sonuçlar veriyor. Aynı girdilerde G ile PM karşılaştırmasında 306 düzeltme ve 312 kayıp var. Dört gürültüde G eksi PM −4,70 [−6,47, −2,93] puan, kalan 11 türde +1,69 [+0,76, +2,66]. Yalnız ortalama kullanan VAE rekonstrüksiyonu eksi yalnız interpolasyon +0,14 [−0,39, +0,68]. Bu bulgu VAE tek başına başarı getirdi iddiasını desteklemiyor.

[Code/Plan] XYZ PM, t20/10/0 sınıf olasılıklarını ortalar. LION'un posterior ortalaması ise VAE'de önce global μz, sonra bu değere koşullu yerel μh seçer. G ikisini de kullanır. Koşullu yöntem önce kaynak ve XYZ t0 kararlarını alır. Uyuşurlarsa biter. Uyuşmazlarsa LION G kaynağı doğruladığında kaynağa döner, aksi durumda t0'ı korur. Üçü ayrı sınıf dediğinde de sonuç t0'dır.

[Plan] Mimari incelemeyi ana karşılaştırmanın ardından, aynı kimliklerde ve yalnız anlaşmazlık alt kümesine düşmeden yap. Eşlenmiş girdi, interpolasyon, ortalamalı VAE yeniden üretimi, PCA'sız ve PCA'lı LION, t0 ve geç olasılık ortalaması, sıfır XYZ, CF30 ve rastgele başlangıçlı D ayrımını koru. Kayıtlarda eksik olan PCA'sız veya SCD'siz koşullar için ayrı katkı iddiasında bulunma. Doğrudan sınıf kararı, doğruyu bozma ve düzeltme sayıları ile başla. Gerekirse daha önce saklanan veya baştan seçilmiş dengeli bir küçük örneklemde geometri değişimini incele. [Önsel kökenleri](scan_priors_20261220.md) XYZ için ModelNet40, LION için ShapeNet all55. Eğitim verisi, temsil, ağ, örnekleme ve normalizasyon değişkenleri birlikte değişiyor. Mimari nedensellik iddiası için bunlara ayrı kontrol gerekir.

## ModelNet40 B1 sonucu

[Run, 18.01.33 UTC] [Makbuz](evidence/dgcnn_gate_20261220/modelnet_receipt.json) · [özet](evidence/dgcnn_gate_20261220/modelnet_summary.csv) · [türler](evidence/dgcnn_gate_20261220/modelnet_per_corruption.csv) · [iki kümede hız grafiği](evidence/dgcnn_gate_20261220/speed.png). Kayıtta 17.48.02–18.01.33 UTC, yaklaşık 13 dk 31 sn ve 0,62 CU. Çıkış 0, B1_VERIFIED 256, FINISHED, 16 blok, iki ayrı CLI indirmesi ve yeniden sayım geçti. 24.099.501 bayt, SHA-256 e847b22a86ff48e8ba31286be7ddc9a6f18f1dadf682735f687bbae8e5a9104d. 18.02.08 UTC tek L4 açık ve iki çekirdek boş, bakiye 377,66 CU. Aynı tarife 2,73 CU/saat. 17.28–18.02 için duvar saatinden yaklaşık 1,55 CU. Görünen 0,92 CU bakiye farkı ile bu tahmin örtüşmüyor, kesin fatura olarak kullanma. Oturum kapatılmadı.

| DGCNN 40 sınıf | Ortalama ms | Medyan | p95 | Hız oranı ve %95 aralık | Temiz ortalama |
|---|---:|---:|---:|---:|---:|
| Yerel CF30 | 824 | 734 | 1878 | 1,00 | 733 |
| Sıfır XYZ PM | 266 | 235 | 588 | 3,09 [3,08, 3,10] | 233 |
| Sıfır XYZ t0 | 255 | 223 | 565 | 3,23 [3,21, 3,25] | 221 |
| LION G | 899 | 898 | 922 | 0,92 [0,91, 0,92] | 903 |
| Koşullu | 513 | 242 | 1173 | 1,60 [1,34, 1,93] | 232 |

[Run] Koşullu yöntem ile her zaman iki önseli de kullanan aynı kuralın kararı 256/256 eşleşti. Bozukta 66/240 LION çağrısı, 16/240 t0 kararında değişim. Çağrısız 272 ms, çağrılı 1151 ms, temizde 0/16 çağrı. 175/240 girdide CF30'dan hızlı. Impulse 0,99× ve LiDAR 0,91×. Her iki XYZ kolu da 240/240 daha hızlı. CF30'un 16 ilk nesne tekrarında sınıf değişimi yok.

[Run] 240 bozuk kararda CF30 178 (%74,17), PM 175 (%72,92), t0 173 (%72,08), koşullu 172 (%71,67), G 166 (%69,17) ve eşlenmiş kaynak 155 (%64,58). Temizde bütün yöntemler ve kaynak 15/16. Koşullu CF30'a göre 8 hatayı düzeltip 14 doğruyu bozuyor. 16 eğitim nesnesinden yalnız birinde 15 türde toplam doğru sayısı artıyor, sekizinde azalıyor, yedisinde eşit. Özellikle background 4 net kayıp, density 3 net düzeltme. Kamera koşullarındaki 1/16 değerleri ve bu küçük örnekteki hatalar baştan seçilmiş 16 sınıf ile sentetik girdi sürecine koşullu.

[Run/Inference] Sonradan incelenen B1 eksi CF30 doğruluk farkları. Hızla aynı 20261225 tohumlu 10.000 çekimde her nesnenin 15 doğru göstergesinin eşli ortalama farkını alıp %2,5 ve %97,5 yüzdeliklerini hesapladım. Bunlar az sayıda eğitim nesnesinin örnekleme duyarlılığını anlatır. Koşullu yöntemde Scan için −2,08 [−6,67, +2,08], ModelNet'te −2,50 [−5,42, +1,25] puan. PM için −0,42 [−3,75, +2,92] ve −1,25 [−5,42, +2,92]. t0 için −2,92 [−7,50, +0,83] ve −2,08 [−5,42, +2,08]. Üç yöntem de iki küçük ölçümde sayısal olarak geride. Bu sonuçlar eşdeğerlik veya üstünlük göstermiyor. 240 satırın temelinde 16 nesne var.

## Karar ve tam sınama önerisi

[Inference/Decision] D tarihsel referans olarak korunuyor. Saat 16.34'teki CurveNet'e dayalı hız öncelikli PM önerisi [önceki notta](scan_preserve_20261220.md) duruyor. Bu aşamada tek nesnede ortalama hız, doğruluk ve temiz koruma birlikte aranıyor. DGCNN'de iki hız pilotu ve iki Scan eğitim paneli nedeniyle **koşullu XYZ t0 + LION G** birincil aday önerim. Temiz koruma ve 384 nesnede CF30'a göre fark bu öneriyi destekliyor. Hız sınaması geçildi, doğruluk açık. **Sıfır XYZ PM** hızlı tek önsel karşılaştırması, **t0** okuma kontrolü. t0 ortalamada PM'den 11–12 ms hızlı. Geniş Scan panelinde doğruluk farkı belirsiz. Nihai referans bu aşamada değiştirilmedi. ModelNet40'taki küçük örneklemin olumsuz yönü ve partiler arası karar farkları karşılaştırmada gizlenmemeli.

[Plan] Başka bir yöntem veya geniş tarama ekleme. Denoising adımlarına duyarlılık mutlaka incelenecekse onu seçimden önce, yalnız geliştirme örneklerinde yap. Son kod, nokta sırası, FPS, normalizasyon, sınıf sırası, ağırlıklar, ortak kart, tek nesne, şiddet 5, 15 tür ve temiz, tohumlar, tekrarlar ve birincil farkı değerlendirmeden önce kaydet. Ham kaynak, yerel tek oylu CF30, D ve üç aday birlikte raporlansın. Kayıtları ortak kimliklerle tut. t0 ve PM aynı XYZ izini paylaşabilir, hızda her yöntemi ayrı çalıştır. CF30 aynı tohum tekrarlarını ve imkân varsa 0/1/2 tohum duyarlılığını ayrı ver. Koşullu çağrı oranı ve p95'i raporla. Resmî testler bu pilotta çalıştırılmadı.

[Plan] Her kümede ayrı olmak üzere CF30'a karşı 15 türde eşli ortalama doğruluk farkının %95 alt sınırı pozitif, önerilen temiz fark alt sınırı −1 puanın üstünde ve ortalama B1 hızı yüksekse ortak üstünlük iddiasını değerlendir. Ham kaynakla kıyası ayrıca ver. Ölçütlerden biri sağlanmazsa sonucu hız/doğruluk dengesi olarak açıkla. İkincil yöntem testte daha yüksek çıkarsa gözlemi bildir, sonradan seçilen kazananın bağımsız doğrulaması olduğunu yazma. [Önceki test erişimi](scan_publication_audit_20261219.md) nedeniyle bağımsız aktarım iddiasını sınırla.

[Inference] Ölçek hesabı her veri kümesinde nesne sayısı × (15 × bozulmuş ortalama + temiz ortalama). Scan 581 ve ModelNet 2.468 nesnede 48.784 girdi. L4'te ayrı B1 geçişlerinde CF30 11,07, PM 3,58, t0 3,43 ve koşullu 6,60 saat. Bu dört kol bir tohum için yaklaşık 24,68 GPU saati ve 67,4 CU. Yalnız CF30 ve koşullu 17,67 saat ve 48,2 CU. Bunlar planlama tahmini. Ham kaynak, D, tekrarlar, ortam, doğrulama, aktarım ve gerçek testteki çağrı oranları maliyeti değiştirir. Tek kesintisiz oturum varsayma.

## Kanıtı yeniden denetleme

[Code] Ham ZIP'leri makbuzlardaki yerel yollarda tut. Aynı Drive klasöründeki ham dosya adları makbuzlarda. Değiştirilmemiş arşivlerde başlatıcı ve o fazda kullanılan işçi dosyası, bilimsel kaynak paketi, komutlar, girişler, ortam, veri özetleri, ham kararlar, süreler ve CSV'ler yer alıyor. Doğrulayıcı ZIP içeriğini çalıştırmaz. İlk iki komut için NumPy, üçüncüde eski deneyin Python bağımlılıkları ve önceki çalışma alanındaki iki ham arşivle sample.zip gerekli.

```sh
python -m knowledge.evidence.dgcnn_gate_20261220.verify result/scanobjectnn_c/dgcnn_gate_20261220/20261220T173200Z_dgcnn_scan.zip 02b5cf1676f609ddf03aca93bb018adea1b75a2aa3afb725b7eea87780546c98
python -m knowledge.evidence.dgcnn_gate_20261220.verify result/modelnet40_c/dgcnn_gate_20261220/20261220T174300Z_dgcnn_mn.zip e847b22a86ff48e8ba31286be7ddc9a6f18f1dadf682735f687bbae8e5a9104d
SCAN_DEV_PANEL=repeat python -m knowledge.evidence.dgcnn_gate_20261220.scan_pairs ../scan-pca-20261219
python -m knowledge.evidence.dgcnn_gate_20261220.plot
```
