# Uyarlama öncesi Point-MAE · ScanObjectNN-C ve ShapeNet-C

28 Aralık 2026 · [Görev](plans/lion_handoff_20261228.md) · [Önceki denetim](lion_fork_audit_20261228.md) · [Dosya ve sınıf sayımları](evidence/lion_paper_20261226/source_20261228/data.json) · [Koşu kaydı](evidence/lion_paper_20261226/source_20261228/registration.json)

## Sonuç ve karar

[Run/Inference] **ShapeNet'teki pilot farkının büyük bölümü sınıf dağılımından geliyor. Scan'de ortak noktaları koruyarak giriş sayısını artırmak Gaussian açığını kapatmadı.** Yeni eşli LION doğrulamasına, aşağıdaki yerel Point-MAE koşullarında geçilebilir. Ölçüm 3DD-TTA'nın tablolarını yeniden üretmiyor.

| Dondurulmuş kaynak | Temiz | 15 bozulma, şiddet 5 | 3DD-TTA kaynağı | Yerel − yayın, puan |
|---|---:|---:|---:|---:|
| ScanObjectNN-C, BFTT3D `main_split` OBJ_BG | 408/581 · %70,22 | 2.970/8.715 · **%34,08** | [%61,5, Tablo 3](https://openaccess.thecvf.com/content/WACV2025/papers/Dastmalchi_Test-Time_Adaptation_of_3D_Point_Clouds_via_Denoising_Diffusion_Models_WACV_2025_paper.pdf#page=8) | −27,42 |
| ShapeNet-C, SMART-PC hazır paketi | 8.893/10.261 · %86,67 | 87.034/153.915 · **%56,55** | [%59,3, Tablo 1](https://openaccess.thecvf.com/content/WACV2025/papers/Dastmalchi_Test-Time_Adaptation_of_3D_Point_Clouds_via_Denoising_Diffusion_Models_WACV_2025_paper.pdf#page=6) | −2,75 |

[Run] [Yeni sonuçlar](evidence/lion_paper_20261226/source_20261228/per_corruption.csv) · [Eski Scan türleri](evidence/lion_scan_surface_pm_20261202/per_corruption.csv) · [Sayım denetimleri](evidence/lion_paper_20261226/source_20261228/report.json). Scan'in 15 türü daha önce saklanmış L4 tahminlerinden yeniden sayıldı. İki T4'te yeni çıkarım, Scan arşivinin temiz ve Gaussian girdileriyle 18 yeni kontrollü koşulu ve tüm ShapeNet'i kapsadı. Arşiv Gaussian 187/581 (%32,19), L4 ile T4'ün 581 kararı aynı. Tam kaynaklar tek giriş düzeninde uyarlamasız ölçüm. Üç tohum yalnız iç içe Scan kontrolünde kullanıldı. Temiz sonuçlar ortalamaya girmiyor.

### Scan'de nokta sayısı ve şiddet

[Run] [Eşli farklar](evidence/lion_paper_20261226/source_20261228/effects.csv). Her hücrede 581 nesne ve üç çekim. Aralıklar nesne düzeyinde, tek bir nesnenin üç kararı birlikte örneklendi. Düzelen ve bozulan sayıları nesne–çekim çiftlerini sayıyor.

| Girdi | 1.024, % | 2.048, % | 2.048 − 1.024 puan [%95] | Düzelen / bozulan |
|---|---:|---:|---:|---:|
| Temiz | 70,45 | 71,14 | +0,69 [−0,40, +1,78] | 41 / 29 |
| Gaussian 5 | 33,22 | 31,90 | −1,32 [−2,58, −0,06] | 40 / 63 |
| Gaussian 8 | 21,06 | 18,70 | −2,35 [−3,56, −1,15] | 24 / 65 |

[Inference] Gaussian 5 için üç fark 0,00, −1,72 ve −2,24. Eşli aralık sıfıra çok yakın, bir çekimde net fark yok. Daha fazla noktanın bu karşılaştırmada sağlayacağı büyük bir kazanç dışlandı. Genel bir zarar iddiası kurmuyoruz. Aynı gürültü çekiminde 5'ten 8'e geçiş 1.024 noktada −12,16 [−14,52, −9,98], 2.048 noktada −13,20 [−15,78, −10,67] puan. Arşivde ölçülen gürültü zaten şiddet 5 ile tutarlı. Bu bulgular diğer 14 türe genişletilemez.

[Paper/Run] [SMART-PC, Tablo 7](https://raw.githubusercontent.com/mlresearch/v267/main/assets/bahri25a/bahri25a.pdf#page=16) MATE-SO* ortalaması %34,5 ile yerel %34,08 yakın. Ancak bir ondalıkta yalnız Uniform ve Gaussian hücreleri eşleşiyor. Background +18,11, Density −8,60, Cutout −7,75 puan. Ortalama yakınlığı tek başına protokol eşliği sağlamaz.

### ShapeNet'te 64 satırdan tam kaynağa geçiş

[Run] Önceki pilotun bütün kararları iki cihazda da yeniden üretildi. Tam koşu içindeki ortak satırlarda pilot sırasıyla FPS indeksleri ve sınıf kararları da eşleşti. İlk kartın pilotuyla karşılaştırılan en büyük mutlak logit farkı 0. [Sınıf sayımları](evidence/lion_paper_20261226/source_20261228/classes.csv) ile frekans etkisi ayrıldı.

| Aynı 15 türe farklı örnek ağırlıkları | Doğruluk |
|---|---:|
| Eski 64 satır, 350/960 | %36,46 |
| Bütün satırların sınıf içi oranları, eski pilotun sınıf payları | %37,05 |
| Bütün satırlar, 55 sınıfa eşit pay | %37,17 |
| Bütün satırlar, her nesneye eşit pay | %56,55 |

[Inference] Pilot ile tam sonuç arasındaki 20,09 puanın 19,50'si, tam küme içindeki sınıf başarılarını sabit tutup yalnız sınıf paylarını değiştirince ortaya çıkıyor. Kalan 0,59 puan sınıf içindeki örnek farkı. Bu betimsel ayrım geçmiş pilotun LION başarısına uygulanamaz. Temizde 51/55 sınıfta en sık karar kendi sınıfı. Tek bir ortak sınıf permütasyonu altında en çok 8.934 temiz doğru ve bozuk veride yine 87.034 doğru elde edilebilir. Son beş satırı çıkarmak bozuk ortalamayı −0,001 puan değiştiriyor. Temizde varsayımsal B256 ile son 21'de 20 doğru, toplamda ağırlık kaydıyla uyumlu 8.907'den 14 eksik var. Satır düzeyinde CAD eşliği doğrulanmadı.

[Paper/Run] En güçlü dış kontrol [SMART-PC Tablo 6, MATE-SO*](https://raw.githubusercontent.com/mlresearch/v267/main/assets/bahri25a/bahri25a.pdf#page=15). **15/15 tür ve ortalama**, her biri tek ondalığa yuvarlandığında eşleşiyor. Bu sonuç yayınlanan yeniden ölçümle tutarlı. SMART-PC'nin paylaştığı veri kullanıldığından bağımsız veri doğrulaması sayılamaz.

[Paper/Inference] [3DD-TTA Tablo 1](https://openaccess.thecvf.com/content/WACV2025/papers/Dastmalchi_Test-Time_Adaptation_of_3D_Point_Clouds_via_Denoising_Diffusion_Models_WACV_2025_paper.pdf#page=6) hücre ortalaması %59,3267. Basılı başlıkla fark 2,75, hücre ortalamasıyla 2,78 puan. Yerel Background −12,93, Impulse −10,05, Density Increase −7,99. Bu üç fark ortalama açığın 2,06 puanını (%74) oluşturuyor. Yalnız Occlusion ve LiDAR yayımlanan hücrelerle değiştirilse 0,17 puan kazanılır. Bunlar aritmetik ayrıştırmalar. Bozulma üretimini tek başına neden olarak göstermiyor.

### Deney kararı

[Inference/Open] Yerel protokolde BFTT3D OBJ_BG ve SMART-PC ShapeNet-C kaynaklarını ayrı tut. Eşli pilotta ModelNet ve Scan için eğitimden üretilen doğrulama girişleri, ShapeNet için önceden ayrılan 128 test satırı kullanılır. **Başarı kıyası aynı girdide yerel N5 son ve G8 PM**. Yayın sonuçları eşli referans olarak kullanılamaz. Orijinal dizi ve satır listesi, eğitim/çıkarım ağırlık özeti, şiddet üretimi ve toplama yolu gelirse önce tam kaynakları tekrar karşılaştır. Ancak karşılık sağlanırsa FPS ve logits, ortak latent ve gürültü, ardından ilk DDIM adımıyla ayrışmayı izle. Bu kontrolde LION ağırlığı yüklenmedi.

## Çıkarım öncesi kayıt

[User report/Code] Kullanıcının LION makalesi görevi. Aynı çalışma ağacı ve `research/lion-paper-20261226@ed2103d08d5316c377d85252824c0ed5b3a3e511`. İlk soru, aynı taramada FPS'den önceki nokta sayısının Scan'de yayımlanan Gaussian sonucuyla farkı açıklayıp açıklayamadığı. İkinci soru, ShapeNet'in önceki sınıf dengeli pilotu yerine tüm nesneler sayıldığında kaynak farkının ne kadar kaldığı. Yazarların [Tablo 1](https://openaccess.thecvf.com/content/WACV2025/papers/Dastmalchi_Test-Time_Adaptation_of_3D_Point_Clouds_via_Denoising_Diffusion_Models_WACV_2025_paper.pdf#page=6) ve [Tablo 3](https://openaccess.thecvf.com/content/WACV2025/papers/Dastmalchi_Test-Time_Adaptation_of_3D_Point_Clouds_via_Denoising_Diffusion_Models_WACV_2025_paper.pdf#page=8) kaynakları sırasıyla %59,3 ve %61,5. Scan Gaussian %59,0. Bu sayılar deney ayarı seçmez.

[Code] [Hazırlama](evidence/lion_paper_20261226/source_20261228/prepare.py) ve [ayrılmış kimlikler](evidence/lion_paper_20261226/source_20261228/reserved.json). Tam kaynak tahminlerinden önce her kümede 128 yeni satır, uygun havuzdan sınıf ağırlığı olmadan tekrarsız seçim. NumPy 1.26.4, tohum [20261228, sınıf sayısı]. Boyut iki T4'te eşit sayıda B16 ve üç tohum için seçildi. Eski 80 ve 64, XYZ geliştirme ve rezervleri, önceki bildirimler, ModelNet Flow Matching pilotu hariç. ModelNet eğitiminde 435 dışlama, 9.405 aday. Scan eğitiminde 1.368 dışlama, 941 aday. ShapeNet testinde önceki 64 XYZ, 64 LION, 0 ve 5163 hariç 10.131 aday. Adaptif panel aynı LION satırlarının alt kümesi. Ayrım satır bazında. Eğitim, CAD veya sahne bağımsızlığı ve görülmemiş test iddiası yok. ModelNet ve Scan tam testleri daha önce kullanıldı. ShapeNet'in 128 satırı da tam kaynak ölçümünde kalır. Bu ölçümle LION ayarı seçilmez.

[Code] [Paket](evidence/lion_paper_20261226/source_20261228/pack.py) ve [işçi](evidence/lion_paper_20261226/source_20261228/worker.py) 27 Aralık pilotunun doğrulanmış kaynak ZIP'ini ve iki başlığını kullanır. Sadece ilgili Point-MAE yüklenir. Ham XYZ, dış native FPS1024, dondurulmuş sınıflandırıcı, eval, tam token, dahili 32 komşu. Scan 128 grup ve 15 sınıf, ShapeNet 64 grup ve 55 sınıf. Tohum 0, B16, kontrollü backend. İki işçi aynı koşullarda sırasıyla [0,5136) ve [5136,10261), Scan'de [0,288) ve [288,581) satırlarını alır. İki kümede son beş satır dahildir. Pilot kararlarının SHA-256 özeti arşivin logits değerlerinden türetildi. Her kart önce eski sırada 64 × 16 ShapeNet kararını doğrular. Bu kopyalar tam sayıya eklenmez.

- [Code] **Scan**, düzey 2. `main_split` OBJ_BG test H5, aynı 581 sıra. Ayrı arşiv temiz ve Gaussian 5, sonra H5'ten üç çekim. Her satırda 0/1/2 tohumuyla [tohum, satır] permütasyonu. İlk 1.024 ve 2.048'in tamamı. Gaussian için [tohum, satır, 2] ve özgün üreticinin σ=0,03, float32, [−1,1] kırpma sırası. Ortak noktalar birebir denetlendi. Ek şiddet 8 tanısı aynı standart normal çekimle σ=0,045. Nokta sayısı etkisi için 2.048 eksi 1.024, şiddet için 8 eksi 5. Düzelen ve bozulan, tohum sonuçları ve nesne bazlı 10.000 eşli bootstrap, tohum 20261226. Yön tohumlarda tekrarlanmazsa veya aralık sıfırı içerirse güvenilir kazanım sayma. Tek türden 15 türe çıkarım yok. Arşiv ve üretim farkı çok değişkenli.
- [Code] **ShapeNet**, tam kaynak, tek deterministik giriş düzeni. 15 × 10.261 = 153.915 bozuk kararın eşit tür ortalaması ve ayrıca 10.261 temiz. [Etiket adayları](evidence/shapenet_20261226/label_candidates.csv) ile 0–54 sıra ve frekans denetimi. Yeniden numaralama yapılmaz. Tam testte eski pilotla kesişimin kararlarını ayrıca karşılaştır. Nesne ağırlıklı doğruluk ile sınıflara eşit ağırlık verilmesinin etkisini ayır. Sınıf sırasını temiz karışıklık sayımlarıyla tanısal incele. Aynı sayıda nesne tek başına eşlemenin kanıtı olamaz.

## Kaynak GPU aşaması ve kurtarma

[User report/Run/Plan] Kaggle CLI 2.2.6, 06.36 UTC'de 47,46/60 saat kalmıştı. Ek ücretli kaynak yok. Özel `batuhanorhon1/lion-source-inputs-20261228`, 27 etiketsiz koordinat dizisi, 4.170.068.340 bayt. Eski iki özel girdiden yalnız iki Point-MAE dosyası. Çevrimdışı özel `batuhanorhon1/lion-source-20261228`. Yerel kök `result/preparation/lion_source_20261228/`. Tahmini kurulum 4–12 dk, 175.796 karar ve iki pilot denetimi 5–35 dk. Kuyruk hariç 0,15–0,8 kota saati, tek sürüm için 5.100 s yumuşak ve 5.400 s sert sınır. Pilot öncesi veya çalışırken SHA, model durumu, kimlik, iki T4, FPS, sonluluk, CUDA hatası veya bellek sorunu yaşanırsa etkilenen işçiyi durdur. İşçiler her koşul bitince logitleri, FPS dizinlerini, zamanı ve belleği SHA makbuzuyla yazar. Betik son işçiden sonra çıkar, GPU bekletilmez. Çıkışı ve kota durumunu CLI'dan denetle. Başka oturum ya da Colab kullanılmaz.

[Plan] Bağlantı koparsa önce aynı sürümün durumuna ve kalıcı dosyalarına bak. Kısmi çıktıları ayrı sakla. Aynı girdiler, kaynak ve ortam doğrulanmadan birleştirme. Gerekirse yalnız eksikleri ayrı kaydet. İki çalışan kart, günlük, betik ve ZIP eşliği, iki sıfır çıkış, 104 makbuz ve bağımsız sayım olmadan tamamlandı sayma. Kaynak farkı sürerse [yazar sürümü](https://github.com/hamidreza-dastmalchi/3DD-TTA/tree/107305fd7baf40b359f31c07d235599198be7324) ile eşitlik savı kurma. Yayın dosyaları olmadan yapılacak eşli deney yalnız kayıtlı yerel protokolle sınırlıdır. LION için [devirdeki beş kol ve karar kuralları](plans/lion_handoff_20261228.md#4-kaynaktan-sonra--eşli-lion-doğrulaması) sabit. Aynı girdideki ilk gerçek ayrışma yayınla kaynak eşleşmesi sağlanırsa araştırılacak.

## Yazar kaynaklarını yeniden kontrol

[Paper/Code] [Makalede Tablo 3, s. 1573](https://openaccess.thecvf.com/content/WACV2025/papers/Dastmalchi_Test-Time_Adaptation_of_3D_Point_Clouds_via_Denoising_Diffusion_Models_WACV_2025_paper.pdf#page=8) gösterilen 15 kaynak hücresinin ortalaması %61,4733. Başlıkta yuvarlanan %61,5 ile tutarlı. Ancak [özgün ölçümün](https://github.com/hamidreza-dastmalchi/3DD-TTA/blob/107305fd7baf40b359f31c07d235599198be7324/main_3dd_tta.py#L129-L149) tek koşuda bütün satırları birleştiren hesabını 581 nesneye uygularsak **iki kaynak hücresi** ve **bir uyarlama hücresi** en yakın ondalığa yuvarlanarak elde edilemiyor.

| Tablo 3 satırı | Basılı % | Hemen alttaki doğru sayısı ve % | Hemen üstteki doğru sayısı ve % |
|---|---:|---:|---:|
| Kaynak, RBF | 73,6 | 427 / 581 = 73,494 | 428 / 581 = 73,666 |
| Kaynak, ters RBF | 72,9 | 423 / 581 = 72,806 | 424 / 581 = 72,978 |
| 3DD-TTA, Rotation | 59,8 | 347 / 581 = 59,725 | 348 / 581 = 59,897 |

[Inference/Open] Bu bulgu yalnız tek koşu, 581 nesne ve doğrudan yuvarlama birleşimini sınırlar. Tekrar ortalaması, raporlama, farklı satır sayısı veya başka toplama biçimleri ayırt edilemiyor. İki RBF hücresindeki yuvarlama büyüklüğü 27,42 puanlık farkı açıklayamaz. Gaussian için 343/581 = %59,04 olasıdır.

[Code/Open] Yazarın [veri yönergesi](https://github.com/hamidreza-dastmalchi/3DD-TTA/blob/107305fd7baf40b359f31c07d235599198be7324/data/readme.md) bu iki küme için üretim istiyor. [3DD-TTA #1](https://github.com/hamidreza-dastmalchi/3DD-TTA/issues/1), [#2](https://github.com/hamidreza-dastmalchi/3DD-TTA/issues/2), [MATE #3](https://github.com/jmiemirza/MATE/issues/3) ve [#4](https://github.com/jmiemirza/MATE/issues/4) başlıklarında 28 Aralık kontrolünde yanıt bulunmadı. [MATE #2](https://github.com/jmiemirza/MATE/issues/2#issuecomment-2204947139) farklı çalışmanın en yüksek şiddeti kullandığını belirtiyor. [Önceki doğrudan indirme denetimleri](colab_scanobjectnn_severity5_20261017.md#validated-colab-results-and-pause-handoff) ve [ShapeNet kaydı](shapenet_integration_20261226.md) dağıtılan ağırlıkların özetlerini destekliyor. Depodaki 107305f sürümü ile yerel iki YAML dosyası aynı. Tabloyu üreten çalışma zamanının dosya özetleri hâlâ eksik.

## Ağırlıkların doğrulama puanından çıkarılabilenler

[Code] MATE'in [eğitim ayarında](https://github.com/jmiemirza/MATE/blob/674194493d0710f3926fa814c5bac7bfa22dac97/cfgs/pre_train/pretrain_scanobject.yaml#L15-L21) üç bölüm de [main_split_nobg](https://github.com/jmiemirza/MATE/blob/674194493d0710f3926fa814c5bac7bfa22dac97/cfgs/dataset_configs/ScanObjectNN_objectonly.yaml) kullanıyor. [Okuyucu](https://github.com/jmiemirza/MATE/blob/674194493d0710f3926fa814c5bac7bfa22dac97/datasets/ScanObjectNNDataset.py#L12-L43) test H5'ini bu kökten alıyor. [Sınıf seçimi](https://github.com/jmiemirza/MATE/blob/674194493d0710f3926fa814c5bac7bfa22dac97/tools/runner_pretrain.py#L58-L79) iki Scan adı için de çıkış sayısını 15 yapıyor. Kökü değiştirmiyor. [MATE makalesi §4.1](https://openaccess.thecvf.com/content/ICCV2023/papers/Mirza_MATE_Masked_Autoencoders_are_Online_3D_Test-Time_Learners_ICCV_2023_paper.pdf#page=5) 581 test nesnesi ve çıkarımda tüm token'ları bildiriyor. Arka plan seçimini bu sayı belirlemiyor.

[Code/Run] Tek süreç varsayımında [eğitim betiği](https://github.com/jmiemirza/MATE/blob/674194493d0710f3926fa814c5bac7bfa22dac97/train.py#L45-L58) doğrulama partisini eğitim partisinin iki katı yapıyor. [Veri yükleyici](https://github.com/jmiemirza/MATE/blob/674194493d0710f3926fa814c5bac7bfa22dac97/tools/builder.py#L15-L30) sıralı testte son partiyi koruyor. [Doğrulama](https://github.com/jmiemirza/MATE/blob/674194493d0710f3926fa814c5bac7bfa22dac97/tools/runner_pretrain.py#L744-L785) parti yüzdelerinin basit ortalamasını alıyor. Yeni tahminleri açmadan, SHA-256 doğrulamalı iki dosyada 227'şer model anahtarı ve aynı dosya içinde eşit `metrics.acc` ve `best_metrics.acc` okundu. Aşağıdaki sayılar **hesapla uyumlu olasılıklar**. Son eksik partideki her olası doğru sayısı k için ilk f tam partide gereken toplam doğru, B × ((f + 1) × puan / 100 − k / kalan) formülüyle bulundu.

| Ağırlık, epoch | Kayıt % | B | Tam partilerin doğrusu | Son parti | Nesne ağırlıklı % |
|---|---:|---:|---:|---:|---:|
| Scan, 93 | 87,96875 | 64 | 499 / 576 | 5 / 5 | 86,7470 |
| Scan, 93 | 87,96875 | 64 | 563 / 576 | 0 / 5 | 96,9019 |
| [ShapeNet](https://github.com/jmiemirza/MATE/blob/674194493d0710f3926fa814c5bac7bfa22dac97/cfgs/pre_train/pretrain_shapenetcore.yaml), 292 | 86,99323 | 256 | 8.887 / 10.240 | 20 / 21 | 86,8044 |

[Run/Inference] [Önceki A100 ölçümünde](colab_scanobjectnn_severity5_20261017.md#validated-colab-results-and-pause-handoff) aynı Scan ağırlığı, arka plansız 2.048 nokta, B32, temiz 504/581 ve Gaussian 248/581. İki eski ZIP'in CRC ve SHA-256 kayıtları doğrulandı. Temiz sayı ilk olasılıkla tutarlı. Son beş karar ayrı saklanmadı. Arka planlı H5'e göre o deneydeki Gaussian farkı +11,19 puan. Arka plansız sonuç %42,69 ile yayının 16,31 puan altında. Bu 2.048 noktalı tarihsel ölçümün kontrolü %31,50. Bunu 1.024 noktalı arşivle veya yeni iç içe örneklemeyle tek değişkenli kıyas gibi sunmuyoruz.

[Code] Eğitim doğrulamasından ayrı olarak [kaynak puanlayıcı](https://github.com/jmiemirza/MATE/blob/674194493d0710f3926fa814c5bac7bfa22dac97/tools/tta.py) kalan kararları birleştirse de `drop_last=True` kullanıyor. [Varsayılan B1](https://github.com/jmiemirza/MATE/blob/674194493d0710f3926fa814c5bac7bfa22dac97/utils/parser.py#L12) satır düşürmez. Bizim B16'da beş satır her kümede eksik parti oluşturur. Sıralı son beşi düşürme ve eğitimdeki parti ortalaması yalnız mevcut kararlardan hesaplanır. Bunlar farklı bir parti boyutunda yeniden çıkarım veya yazarların karışık sırasının tekrarı değildir.

## Şiddet ve kamera eksenleri

[Run] [Geometri kontrolü](evidence/lion_paper_20261226/source_20261228/geometry.py) ve [ölçüm](evidence/lion_paper_20261226/source_20261228/noise.csv). Scan'in arşiv temiz ve Gaussian dizilerindeki her sütunun H5 karşılığını ilk 80 nesnenin XYZ dizilerini karşılaştırarak aradık. Temizin tüm 581 satırı birebir eşleşti. Gürültülü dosyada 80–159 arası nesnelerle de aynı 1.024 ayrı H5 sütunu bulundu. Temiz ile Gaussian'da yalnız 511 ortak sütun var. Kırpmadan uzak |H5 koordinatı| < 0,75 olan 1.720.849 koordinatta artıkların ortalaması 0,00000966 ve standart sapması 0,0300047. Arşiv bu bakımdan şiddet 5 ile tutarlı. Şiddet 8'deki 0,045 ile uyumsuz. [ShapeNet'te de](shapenet_integration_20261226.md) ölçülen σ yaklaşık 0,03.

[Run/Inference] [Kamera kontrolünde](evidence/lion_paper_20261226/source_20261228/camera.csv) her bulutu ayrı merkezleyip birim yarıçapa getirdik. Bozuk noktalardan kendi temiz satırlarına tek yönlü ortalama en yakın komşu uzaklığını ölçtük. Sabit ters dönüş (−x, z, y) sonrası uzaklık Scan'de Uniform için 0, Occlusion için 580, LiDAR için 566 nesnede azaldı (n=581). ShapeNet'te sırasıyla 1, 7.367 ve 8.925 (n=10.261). Bu iki türde farklı kamera eksenleriyle tutarlı bir etki var. Sınıflandırma kazancı ölçülmedi. Adaya tür, kamera veya temiz eş bilgisi verilmez.

## Eski tam Scan kaynağının yeniden sayımı

[Run] [İlk arşiv kaydı](evidence/lion_scan_surface_pm_20261202/verified.json#L146-L155) ile eşleşen `844858ba…` ZIP'in içindeki 2.190 Point-MAE bloğunun SHA-256, kimlik, etiket ve 15 tür sayımlarını doğruladık. NVIDIA L4, B4, tohum 0, arşiv `source_raw`. [Sayım](evidence/lion_paper_20261226/source_20261228/score.py) tüm türlerin karışıklık matrisinin satırları ve sütunları arasında en yüksek toplamı veren birebir atamayı hesapladı. Tek bir sınıf sırası değişikliğiyle ulaşılabilecek **üst sınır da 2.970/8.715**. Orijinal etiketler korundu. Son beşi her türden düşürünce 2.943/8.640 = %34,0625, fark −0,0167 puan. Aynı tahminlerin B64 parti ortalaması %34,2563. İki kamera türü birlikte sadece 93/1.162 doğru. Bu iki türdeki bütün yanlışlar düzeltilse bile diğerleri sabitken ulaşılabilecek en yüksek ortalama 4.039/8.715 = %46,35. Bu hesapların hiçbiri %61,5'i açıklamıyor.

## Doğrulama için ayrılan girişler

[Run] [Hazırlama](evidence/lion_paper_20261226/validation_20261228/panels.py) ve [etiketsiz kayıt](evidence/lion_paper_20261226/validation_20261228/prepared.json). Kaynak işi kuyruktayken 48 dizi, toplam 6.144 girdi üretildi. Her sınıfı eşit sayıda temsil etme hedefi yok. 128 satırda ModelNet 33/40, Scan 14/15, ShapeNet 30/55 sınıf. Etiketler yalnız yerel JSON dosyalarında. Open3D, Scan eğitim satırı 1578'in yüzeyinde iki kök uyarısı verdi. Occlusion ve LiDAR sırasıyla 1.024 ve 408 farklı koordinat içeriyor. Ters eksenlerde kendi temiz örneğine ortalama uzaklık 0,096 ve 0,097. Bir sonraki satıra 0,232 ve 0,267. 768 kamera görünümünün her birinde sonlu koordinatlar ve merkezleme sonrası üç bağımsız eksen görüldü. Tekrarlı nokta var. Scan'in en seyrek LiDAR örneğinde yalnız 43 farklı nokta var. Satır değiştirilmedi. Paketlerin SHA-256 değerlerini koru. Yeniden yüzey çıkarımının dosya eşliği varsayılmamalı.

## Çalıştırma ve çıktı

[Run] Ön kayıt ve GPU kaynağı `23d61fd`, puanlayıcı ve ayrılmış girdiler `f111f1d`. Kaggle tek özel çevrimdışı betik `batuhanorhon1/lion-source-20261228/1` 06.47 UTC gönderim, 07.39 ilk RUNNING, 07.53 COMPLETE. İki işçi 809,4 saniyede çıktı. İki T4'ün 107 örnekte ortalama kullanımı %88,48 ve %87,95. Eşzamanlı etkinlik %85,98. Python 3.13.16, PyTorch 2.11.0+cu130, CUDA 13.0, NumPy 2.1.3. TF32 kapalı. Backend bit eşliğini tüm platformlarda garanti etmiyor. Kaggle kalan kota 47,46 → 47,23 saat. Başka oturuma dokunulmadı.

[Run] [Ham ve standart arşivlerin özetleri](evidence/lion_paper_20261226/source_20261228/accepted.json) · [Özet tablo](evidence/lion_paper_20261226/source_20261228/summary.csv) · [Bağımsız sayım](evidence/lion_paper_20261226/source_20261228/recount.py). CLI üzerinden okunan betik ve giriş tanımı, çevrimdışı ve özel çalışma, indirilen günlük ve hizmet günlüğünün JSON içeriği eşleşti. Yerel arşiv denetiminin ilk denemesi geri okunan betiği yerel adıyla aradı. Kaggle'ın bildirdiği dosya adı kullanılarak aynı SHA-256 denetiminden geçildi. Yeni çıkarım gerekmedi. 216 dosya, iki sıfır çıkış, 104 makbuz, 175.796 karar, 36 koşul ve 22 özet satırı doğrulandı. İki NumPy puanlaması bayt düzeyinde eşleşti. PyTorch ile ayrı makbuz taraması bütün doğru sayılarını doğruladı. CSV süreleri iki işçinin toplam saniyesi. Standart arşivler `result/{scanobjectnn_c,shapenet_c}/source_only/20261228-064745_lion-source-20261228/` ve kardeş ZIP'leri. Yerel ham arşiv `result/preparation/lion_source_20261228/raw1.zip`, dizin `raw1/`, SHA listesi `files1.json`. Git'e ham skor, veri, kullanıcıya özel yol veya ağırlık taşınmadı.

### Tekrar

[Code] Doğrulamada mevcut çıktıyı kullan. Hazırlama için yeni boş hedef dizin seç. `prepare.py` ile `pack.py` önceden kaydedilen kimlikleri, dosya ve model özetlerini kontrol eder. GPU betiğinin tamamlanmış sürümünü yeniden gönderme.

```sh
export PYTHONPATH=.
R="$HOME/Desktop/projects/3DD-TTA-worktrees"
U="$R/guidance-components/result/preparation/guidance_component_sensitivity_20261025/assets_v2/datasets/scanobjectnn_c"
SH="$R/shapenet-flow-20261226/.cache/shapenet_c/data/shapenet_c"
X="$R/scan-development-20261219/result/preparation/scan_development_20261219"
H="$R/cloudfixer-scan-five-heads-20261128/result/scanobjectnn_c/cloudfixer_plain/20261128-153613_cloudfixer-scan-five-s5-seed0.zip"
P=result/preparation/lion_paper_20261226
T=result/preparation/lion_pilot3_20261227
A=result/preparation/lion_source_20261228
D=knowledge/evidence/lion_paper_20261226/source_20261228
PY=$P/venv/bin/python
# Hazırlama komutları. Bilimsel koşu 28 Aralık'ta bu paketle tamamlandı.
# "$PY" "$D/prepare.py" "$A" "$U" "$SH" "$X/sources/test_objectdataset.h5"
# "$PY" "$D/pack.py" "$A" "$T" "$P/kaggle"
# kaggle kernels push -p "$A/science" --accelerator NvidiaTeslaT4 --timeout 5400
OUT=$(mktemp -d "$A/verify.XXXXXX")
"$PY" "$D/geometry.py" "$U" "$X/sources/test_objectdataset.h5" "$SH" "$OUT"
"$PY" "$D/score.py" "$A/raw1" "$U" "$SH" "$H" "$OUT/check"
"$PY" "$D/recount.py" "$A/raw1" "$U" "$SH" "$OUT/check"
diff -rq "$A/analysis1" "$OUT/check"
cmp "$D/camera.csv" "$OUT/camera.csv"
cmp "$D/noise.csv" "$OUT/noise.csv"
```
