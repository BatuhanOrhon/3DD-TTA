# SOR, dönüş ve girdiye göre örnekleme için kaynak denetimi

28 Aralık 2026 · [Deney planı](plans/xyz_next_experiments_20261228.md) · [Yeni sohbet](plans/xyz_next_handoff_20261228.md)

[Code/Run] İncelenen dal `research/xyz-contribution-audit-20261226`, taban `0b9b1fd`. [Paper] yayımlanmış çalışma veya belirtilen ön baskı, [Code] incelenen uygulama, [Run] kayıtlı ölçüm, [Inference] yorum, [Open] henüz ölçülmemiş soru. Aşağıdaki kaynaklar proje geçmişindeki esin kaynağı ile bugün fark edilen ilgili çalışmayı ayırır.

## 1. SOR2 nereden geldi?

[Code] `git log --reverse -S'sor2' -- knowledge` ve `git log --reverse -S'DUP-Net' -- knowledge` aynı ilk değişikliği gösteriyor. `6742bcb` hem [maskeleri](evidence/xyz_repair_20261226/stress.py#L39) hem de [PCL ve DUP-Net kaynak notunu](xyz_repair_20261226.md#L117) içeriyor. [Uygulama](evidence/xyz_repair_20261226/stress_eval.py#L50) ayrı bir kolda, seçilen ham noktaları doğrudan XYZ girişine verdi. Bu geçmişten belirli bir TTA makalesinden alındığı sonucu çıkmıyor. Taranan literatürde doğrudan böyle bir aktarım doğrulanmadı. Bu, başka hiçbir TTA çalışmasının SOR kullanmadığı anlamına gelmez.

| Kaynak | Tezde neyi destekliyor? |
|---|---|
| [Rusu vd., Robotics and Autonomous Systems, 2008](https://doi.org/10.1016/j.robot.2008.08.005) · [PCL sınıf belgesi, Detailed Description](https://pointcloudlibrary.gitlab.io/documentation/classpcl_1_1_statistical_outlier_removal.html) · [PCL kaynak kodu, satır 78–108](https://github.com/PointCloudLibrary/pcl/blob/master/filters/include/pcl/filters/impl/statistical_outlier_removal.hpp#L78-L108) | PCL'nin atıf verdiği klasik nokta bulutu kaynağı ve algoritma. Her noktanın k komşusuna ortalama Öklid uzaklığı alınır. Bulut ortalaması + katsayı × örnek standart sapması sınırı uygulanır. PCL örneği k=8 ve katsayı 1 kullanıyor. |
| [Zhou vd., DUP-Net, ICCV 2019, §3.1, eş. 6–9](https://arxiv.org/pdf/1812.11017#page=3) | Sınıflandırmada saldırılara karşı SOR ve öğrenilmiş örnek artırma. Ön işlem için yakın öncül. Eşitlik 8, varyansta n bölenini kullanır. Eşitlik 9, eşiğin tam üzerindeki noktayı dışarıda bırakır. Bizim örnek varyansı ve eşitlikte tutma kuralı PCL koduyla uyumlu. Bizim akışta DUP-Net'in örnek artırma ağı yok. |
| [Levi ve Gilboa, Robustifying Point Cloud Networks by Refocusing, ek, Şekil 8 ve s. 24](https://arxiv.org/pdf/2308.05525#page=23) | ModelNet-C Add-local üzerinde SOR eşiği ve aykırı nokta tespiti inceleniyor. Üretici değişimini ve gerçek nokta kaybını ölçme gerekçesi. Bu sonradan bulunan bir karşılaştırma. |
| [Yazdanpanah vd., Purge-Gate, ICCV 2025, yöntem ve Şekil 2](https://openaccess.thecvf.com/content/ICCV2025/papers/Yazdanpanah_Purge-Gate_Backpropagation-Free_Test-Time_Adaptation_for_Point_Clouds_Classification_via_Token_ICCV_2025_paper.pdf#page=4) | İlgili 3B TTA yaklaşımı Transformer'ın dikkat katmanı girişindeki token'ları süzüyor. Girdi XYZ komşuluklarında SOR2 kullandığımıza kaynak olarak gösterilmemeli. |

[Code] **SOR2** çalışma içi kısaltma. Aynı koordinatlı tekrarlı satırlar korunarak, kendisi hariç sekiz komşuya Öklid uzaklıklarının ortalaması \(d_i\) hesaplanır. \(d_i\leq\bar d+2s_d\) olanlar kalır, `ddof=1`. Koşullu k=8 ise tekilleştirmeden sonra sekizinci uzaklığın medyana oranı ile bulut düzeyinde eşikleri kullanır. İki filtreden yalnızca biri uygulanır. PCL ile sayısal bit eşitliği iddia edilmiyor. 2 katsayısı bizim önceden denediğimiz ayar, evrensel varsayılan olarak sunulamaz.

[Run] [Pilot](xyz_karsilastirma_20261227.md#L82) beş Background şiddetinde gradyanlı F ile koşullu k=8'e göre +19,00 / +8,00 / +19,38 puan verdi. [Temiz ve üç küme](xyz_karsilastirma_20261227.md#L267) net doğru farkları sırasıyla 0 / −1 / −1 ve −2 / −4 / −1. Alan sırası ModelNet40, ScanObjectNN, SHREC eğitim. [Yeni geliştirme girdilerinde yalnızca maske sayımı](xyz_l4_20261228.md#L224) temiz 272/272 bulutun noktalarının toplam %3,34'ünü etkiledi. Bu, t60/t52 doğruluğunun düştüğünü göstermez.

[Inference] Yöntem bölümünde Rusu/PCL ve DUP-Net atıflarını kullan. Refocusing'i ilgili karşılaştırma olarak ekle. Savunulabilir olası katkı, sabit bir SOR ön işleminin eş koşullarda ne zaman yararlı olduğunu ve XYZ zinciriyle etkileşimini göstermek. SOR'un icadı, genel geçerliliği veya tek başına yeni bir TTA yöntemi olduğu iddia edilmez.

## 2. CloudFixer dönüşü nasıl elde ediyor?

[Paper/Code] [Shim vd., CloudFixer, ECCV 2024, §4.2 ve Tablo 6](https://arxiv.org/html/2407.16193v1) · [sabitlenmiş yazar kodu](https://github.com/shimazing/CloudFixer/blob/f043e24414fcf4165fdc892abff21215c9989141/adapt.py#L97-L183) · [6 boyutlu gösterim, Zhou vd., CVPR 2019, §4.2](https://openaccess.thecvf.com/content_CVPR_2019/papers/Zhou_On_the_Continuity_of_Rotation_Representations_in_Neural_Networks_CVPR_2019_paper.pdf#page=4). Dondurulmuş ağ geometrik hedefi üretir. Her girdi için kimlikten başlayan altı serbest parametre ve nokta kaymaları Adamax ile birlikte optimize edilir. Ağda doğrudan dönüş vektörü üreten bir başlık yoktur. Her yinelemede zaman ve gürültü yeniden çekilir. Hedef gradyandan ayrılır. Kayıp, çift yönlü Chamfer ve komşuluk ağırlıklı kayma cezası içerir.

[Code] Makaledeki \(R^\top\) ve kodun satır vektörü düzeni karıştırılmamalı. Kodun `rot` çıktısı için işlem `(x + delta) @ rot`. Son `optim.step` sonrasında yeniden hesaplanan matrisi sakla. [Yükleyici](evidence/xyz_transfer_20261226/worker.py#L22) kaynağı özetle denetler. [Çağıran](evidence/xyz_repair_20261226/worker.py#L86) yalnız dönüştürülmüş bulut üzerinden sınıflandırıyor. Arşivlenmiş sınıf skorlarından tek başına \(R\) çıkarılamaz. Orijinal CF30 tekrarında gözlem kaydı gerekir. Buluta sonradan rijit dönüş uydurmak \(\Delta\) ile \(R\)'yi karıştırır.

[Run] [27 Aralık T4 denetimi](xyz_pose_20261227.md#L21), t80 başlangıç, t50 sabit hedef, filtresiz 40 + 15 geliştirme nesnesi. [Deney kodu](evidence/xyz_pose_20261227/rotation.py#L28) yazarın 6B gösterimini kullanıyor. Nokta kayması ve yeni gürültülü hedefler yok. Yedi kol aynı t50 tahminini görüyor.

| Kayıtlı ölçüt | Yüzey onaylı PCA | Tek 6B adımı, onaysız | Sekiz 6B adımı, onaysız |
|---|---:|---:|---:|
| 15 türde kapalıya göre puan, ModelNet / Scan | +1,00 / 0,00 | +0,50 / −1,78 | +0,33 / +0,89 |
| Rotation doğruluğu, % | 75 / 60 | 62,5 / 60 | 60 / 66,67 |
| Bağımsız 30° dönüş sonrası ortalama açı hatası | 24,86° / 23,49° | 29,40° / 29,02° | 29,74° / 29,89° |

[Run] [Hareket dökümü](evidence/xyz_pose_20261227/t4/movement.csv) ve [açı deneyi](evidence/xyz_pose_20261227/t4/recovery.csv). Tek adımdan sekize, önerilen ortalama açı yaklaşık 1,98°'den 0,47° / 0,45°'ye indi. Onaylı 6B tek adımda 4/600 ve 2/225, sekiz adımda 2/600 ve 0/225 bozuk girdide uygulandı. PCA'nın 30° denemesinde iki medyan da 30° kaldı. Küçük 10° dönüşte tek adım 9,05° / 9,02°, onaylı PCA 9,34° / 10,31°. [t60/t52 genişletmesinde](xyz_pose52_20261228.md#L17) ModelNet'teki 19 net doğrunun 18'i Rotation'dan geldi.

**Makaleye aktarılabilecek mevcut yorum.** Sabit tek bir temiz tahmine yapılan yerel hizalama, denenen örneklerde çoğunlukla küçük açılar üretti. Yüzey onaylı PCA daha büyük bazı yönelim hatalarını düzeltti. ModelNet pilotunda onaysız PCA'nın diğer 14 türde bozduğu 11 doğruyu yüzey kontrolü korudu. Scan'de ortalama üstünlük ve PCA'nın zorunluluğu gösterilemedi. Bu kontrol özgün CloudFixer'ın tüm optimizasyonunu kapsamıyor.

[Open] Tahminin bozuk girdiye fazla yakın kalması, komşu eşlemesinin yerel çözüme takılması, onayın iyi önerileri elemesi ve ortak kaymaların eksikliği ayrı açıklamalar. [Deney planında](plans/xyz_next_experiments_20261228.md) her biri için ayırıcı kontrol var. Yazarların Tablo 6'sı bizim PCA karşılaştırmamızın yerine geçmez.

## 3. Girdiye göre gürültü ve adım seçimi

| Kaynak | Kaynaktan alınan fikir | Bizim sorumuz |
|---|---|---|
| [Dastmalchi vd., 3DD-TTA, WACV 2025, §3.3, Alg. 1](https://openaccess.thecvf.com/content/WACV2025/papers/Dastmalchi_Test-Time_Adaptation_of_3D_Point_Clouds_via_Denoising_Diffusion_Models_WACV_2025_paper.pdf#page=5) | LION yerel latentlerine gürültü ve seçici Chamfer güdümü. | XYZ temiz tahmininin analitik gradyanıyla çalışan ayrı uygulamayı [eşle](xyz_l4_20261228.md#L238). |
| **[Wang vd., Adaptive and Iterative Point Cloud Denoising, §4.3, eş. 15–16, Alg. 2](https://arxiv.org/html/2509.14560v1#S4.SS3)** · [yayın](https://doi.org/10.1111/cgf.70149) | Eğitimli ağın nokta skorlarının norm varyansından gürültü kestiriyor, eğitim çizelgesine uygun başlangıç buluyor. Çalışmadaki ters adım sayısı \(L=5\) sabit. | Yeni taramada bulunan yakın 3B öncül. Bizde dondurulmuş önselin ilk tahmin artığı benzer bir sıralama verebilir mi? Ayrıca adım sayısı değişince doğruluk ve süre nasıl etkilenir? |
| [Li vd., DMID, §IV-B ve Şekil 4](https://arxiv.org/html/2307.03992#S4.SS2) | Görüntüde tahmin edilen gürültü düzeyine en yakın diffusion zamanını buluyor. | \(\sigma_t/\alpha_t\) ölçeğine göre sentetik kalibrasyon. Eksik yüzeyde veya dönüşte beyaz gürültü varsayımı güvenilir olmayabilir. |
| [Fabian vd., Adapt and Diffuse, §3.1–3.2](https://arxiv.org/html/2309.06642#S3.SS2) | Görüntü ters problemlerinde öğrenilmiş şiddet kodlayıcısı ile örneğe göre ters adım sayısını değiştiriyor. | Ek sınıflandırıcı veya hedefte eğitim olmadan dondurulmuş XYZ işareti yeterli mi? |
| [Olivato vd., Discriminator-Guided Adaptive Diffusion, §3.2–3.3](https://arxiv.org/html/2604.23636#S3.SS2) | Görüntü TTA'da ayırt edici güvenine göre ileri gürültüleme durduruluyor. | [Bizim önceki uyarlama](xyz_time_20261227.md#L53) sabitleri iki alanda aşamadı. Aynı seçiciyi yeniden taramayacağız. |

[Inference] Bu literatür, “ilk girdiye bağlı zaman seçimi” ya da “ilk uyarlanabilir 3B gürültü giderme” iddialarını desteklemiyor. Araştırılabilir katkı, tek bir donmuş XYZ zincirinde girişin dağınıklığı ve örnekleme düzensizliğini ayırıp **ek gürültünün genliğini**, **başlangıç zamanını** ve **gerçek ters adım sayısını** ayrı denetimlerle seçmek. Bu önerinin sınıflandırma başarısı henüz ölçülmedi. Kalibrasyonda temiz eğitim bulutları kullanılırsa kalibrasyon erişimini açıkça raporla. [Önceki geniş tarama ve sınırlar](xyz_initialization_literature_20261227.md#L70) geçerli.

## Geliştirme deneyi · 29 Aralık

[Run/Inference] [Aynı L4'te, aynı filtreyle iki sıra](xyz_next_20261228.md) · [Eşli ölçümler](evidence/xyz_next_20261228/20261229T025448Z_xyz_reverse5_filters.csv). Şiddet 5, pilot dışı 15 tür. Her satırda ham / koşullu k=8 / SOR2 doğru sayıları.

| Geliştirme | XYZ | CF30 ilk | CF30 ters |
|---|---|---|---|
| ModelNet40, 1.200 | 835 / 871 / 830 | 855 / 878 / 825 | 849 / 881 / 819 |
| Scan, 1.575 | 1.145 / 1.217 / 1.204 | 1.115 / 1.176 / 1.152 | 1.120 / 1.187 / 1.159 |

[Decision] SOR2 dağınık ek noktaların çoğunu sildi. [Üç kümede](evidence/xyz_next_20261228/stress.csv) ModelNet ve Scan'de ek noktaların yalnız %0,45 ve %0'ını sildi. XYZ, Background hariç iki alanda da ham kontrolün gerisinde. Yeni ön işlem iddiası desteklenmedi. ModelNet'te SOR2 ile XYZ'nin göreli konumu CF30'un daha çok kaybetmesiyle değişti.

[Run/Inference] [R0–R5, 880 sınıflandırma ve 275 bağımsız açı koşulu](xyz_next_20261228.md) · [Açı kaydı](evidence/xyz_next_20261228/20261229T050838Z_xyz_pose5_known.csv). Doğru düzeltmeye giden yolun başlangıcı, yarısı ve sonu arasında her seferinde t52 hedefiyle en küçük kayıp başlangıçtaydı. Sabit t52 ile sekiz adımla 30°'den kalan medyan 29,82° / 29,96°. Yazar CF30'unun son R'si 25,49° / 26,97°'ye indi. R'yi XYZ'ye taşımak 39 çağrı gerektiriyor. Geri beslemeli dokuz çağrılı R5, 30° için medyanı 25,76° / 24,33° yaptı. Onaylı PCA'ya göre ModelNet'te Rotation +4 doğruya karşı diğer türlerde −6. Scan'de 15 tür toplamı +4. Tam CF30, tek hedefe hizalama ve kademeli dönüş farklı mekanizmaları kullanıyor. Yeni Gauss çekiminin tekil etkisi ölçülmedi.

[Run/Inference] [Kalibrasyon](evidence/xyz_next_20261228/20261229T070722Z_xyz_adaptive5_calibration.csv) · [Kararlar](xyz_next_20261228.md). V üç yapay Gauss düzeyini sıraladı. Yalnız kesik yüzey ve dönüş de V'yi değiştiriyor. İki alanda da t60'ı geçebilen tekil politika bulunmadı. Kalibrasyon ayrı sensör doğrulaması sağlamıyor. Bu deneylerden ilgili makalelerin kendi koşullarındaki sonuçları hakkında çıkarım yapılmamalı.

## 30 Aralık eki

[Paper/Code/Run] [CloudFixer ve R5'in ortak ve ayrı işlemleri](xyz_r5_20261230.md#cloudfixer-ve-r5) · [Gürültü düzeyi, zaman ve adım sayısı](xyz_r5_20261230.md#başlangıç-ve-adım-sayısı). Skor normu varyansı ile başlangıç seçiminin, komşu düzlem artığının ve geçiş sürerken çağrı atlamanın literatürde farklı dayanakları var. [Yeni pilot](xyz_r5_20261230.md) ilk ikisinin sınırlamalarını ve yüzey destekli yön seçimini ayrıştırıyor. Çağrı atlama deney önerisi olarak kaldı.
