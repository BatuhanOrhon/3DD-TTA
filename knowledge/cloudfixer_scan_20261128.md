# ScanObjectNN-C üzerinde orijinal CloudFixer transferi

28 Kasım 2026. [Code/Decision] Kullanıcı yeni bir Colab oturumunda Point2Vec ve diğer kaynak modelleriyle test ve sonuç arşivi istedi. Kaynak dalı experiment/cloudfixer-scan-20261128, temel b9261c483193f7578e268cad60938861512cf1a8. Resmî CloudFixer f043e24414fcf4165fdc892abff21215c9989141. [Önceki transfer kararı](cloudfixer_multibackbone_preparation_20261122.md), [ScanNet arşiv incelemesi](cloudfixer_scannet_scanobjectnn_lion_provenance_20261122.md).

## Deney

Sabit ModelNet40 XYZ modeli diffusion_model_transformer_modelnet40.npy (SHA-256 b64841d022e08b1a89f58dd9b16d9023e00be52fbca3dca735d5798362bb5a5a), plain CloudFixer/vote1, 30 orijinal Adamax güncellemesi. Aynı nesnelerde uyarlamasız kaynak ve CloudFixer sonrası doğruluğu, ayrıca koordinat dönüşümünün etkisini ayırmak için dönüşüm uygulanmış kaynak kontrolü. Etiketler yalnız değerlendirmede. Kabul edilmiş ScanObjectNN-C main_split, 581 orijinal ID, 15 bozulma, şiddet 5, seed 0. Clean ayrı kontrol. Her model ve yöntem için 8.715 değerlendirme. Aynı semantik sınıf sıralı, dondurulmuş 15 çıkışlı beş head hedefleniyor. Point-MAE, DGCNN, CurveNet ve PointNeXt hashleri [önceki tam çalışmanın kimliklerinde](evidence/fulltest_n5_proximal_n8_20261112/complete_results_20261114.json). Point2Vec için [yazar yayını](https://github.com/karimknaebel/point2vec/releases/tag/paper), fine_scanobjectnn-epoch.146-step.52332-val_acc.0.8747.ckpt ve main_split perturbed eğitim reçetesi. Veri varyantını ayrıca belirt. CloudFixer'ın PointDA-10 DGCNN dosyaları 10 sınıf; deneyde kullanılacak başlıklar ScanObjectNN görevine ait.

## Yürütme ve kurtarma

Göreve özel A100 oturumu tta-cloudfixer-scan-s5-a100-20261128-r1. Tahsis komutu colab new -s tta-cloudfixer-scan-s5-a100-20261128-r1 --gpu A100 --high-mem. Canonical setup notebook hücre 1 ve aynı VM üzerinde sırasıyla 2–10. CLI yürütmesi ve doğrulanmış Drive erişimi. Kabul edilmiş Scan paketinin kimlik, dosya, etiket ve boyutları doğrulanacak. Ayrı Scan girdi adaptörü, resmî CloudFixer adapt.cloudfixer, Scan-specific frozen head ve örnek kimlikleri. Küçük CUDA kontrolünde temsili girişlerde bellek/hız karşılaştırması, OOM'da küçültme. Her bozulmada son kısmi batch dahil. Tarihsel 3 başlıklı ModelNet taraması 3 saat / 37.020 nesne-bozulma. Bu yeni 8.715 nesne-bozulma, iki ek sınıflandırıcı, ilk kurulum ve kayıtlarla toplam tahmin 2–4 saat, 10,99 CU/saat referansla yaklaşık 22–44 CU; kesin faturalama ayrı. 5 saat aktif çalışma sınırında arşivle ve yeniden değerlendir. Hash/veri/native hata, sonuç sayım tutarsızlığı veya alan yetersizliğinde ilgili işleme ara ver. Başka oturumlara müdahale etme. Tekrarda doğrulanmış blokları yeniden kullan. Kullanıcı ayrıca onay vermeden oturumu kapatma.

Hazırlık kayıtları result/preparation/cloudfixer_scan_20261128/. Yerel ve Drive sonuç kökü result/scanobjectnn_c/cloudfixer_plain/<UTC-run-id>/ (Drive altında MyDrive/thesis/). Çalışan kaynak ve SHA, komut/config/ortam/log, ID-etiket-tahmin/logit, batch süreleri, corruption sayım/overall, düzeltilemeyen hatalar ve SHA manifestlerini her parçadan sonra doğrula. Drive'a yazıp geri oku ve yerel kopyayla karşılaştır. Yalnız kabul edilmiş ölçümleri doğruluk olarak kaydet.

## Doğrulanan dosyalar ve kaynaklar

[Paper/Code] CloudFixer §5.1 ve Tablo 5, PointDA-10 doğal alan kayması deneyinin DGCNN ile yapıldığını belirtiyor. Kaynak alanında hem DGCNN hem denoiser eğitiliyor. Yazarın [kaynak alanına göre checkpoint seçimi](https://github.com/shimazing/CloudFixer/blob/f043e24414fcf4165fdc892abff21215c9989141/scripts/hparam_tune_baselines.sh#L941-L982) ve [resmî dosya envanteri](evidence/cloudfixer_scannet_lion_20261122/drive_inventory.json) şu eşlemeyi destekliyor. Bunlar Tablo 5’in özgün çalıştırma logları değil.

| Yön | DGCNN checkpoint | Difüzyon checkpoint |
|---|---|---|
| PointDA ModelNet → ScanNet | dgcnn_modelnet_best_test.pth | diffusion_model_transformer_modelnet.npy |
| PointDA ShapeNet → ScanNet | dgcnn_shapenet_best_test.pth | diffusion_model_transformer_shapenet.npy |
| ScanNet → ModelNet veya ShapeNet | dgcnn_scannet_best_test.pth | diffusion_model_transformer_scannet.npy |

[Code/Artifact] Point2Vec’in [resmî ağırlıklarını](https://github.com/karimknaebel/point2vec/releases/tag/paper) ve önceki Scan sınıflandırıcı dosyalarını doğruladık. ModelNet40-C önceki deneyin bozulmuş test kümesidir. Burada seçilen difüzyon modeli temiz ModelNet40 kaynak eğitimini kullanır. Denoiser sınıf etiketi üretmez. Sınıflandırıcı 15 sınıfla semantik olarak eşleşmelidir.

| Kullanım | Dosya | SHA-256 |
|---|---|---|
| Denoiser | diffusion_model_transformer_modelnet40.npy | b64841d022e08b1a89f58dd9b16d9023e00be52fbca3dca735d5798362bb5a5a |
| Point2Vec | fine_scanobjectnn-epoch.146-step.52332-val_acc.0.8747.ckpt | 705f5b7254e2b5ff6d6413041f4faf18a1f3ed3292f6e7a7198c79d8f1a9e24f |
| Point-MAE | scanobject_jt.pth | 53f6c2e46d3c982c9c144a9c822acf5852ef626e2e3124ec0d165c64b9535dac |
| DGCNN | svwa_dgcnn_scanobjectnn.pth | 7816a3ccf915406c5cc613883d8deb187d78e8f505df925d83cdcb8ac1343bfe |
| CurveNet | 3deformrs_curvenet_scanobjectnn_better.t7 | 470725f49015908c9ec8c4ab6cf27d827ce021ab7d91b638bfe416c0d9649085 |
| PointNeXt | pointnext_scanobjectnn.pth | 5b51fe01381c65889f268c85a1a52fa37f00941c874cf228e39dcc881a85e52a |

[Code/Artifact] Point2Vec dosyası CPU’da weights_only ile açıldı. 180 state öğesi, son ağırlık (15, 256), 2.048 eğitim noktası, 128 grup, main_split ve perturbed=True. PB_T50_RS eğitim varyantı ile 581 nesnelik test varyantının farkı raporlanacak. CloudFixer’ın özgün Point2Vec forward yoluna eldeki bozulmuş nokta sayısı verilir; 2.048'e yapay tamamlama uygulanmaz. Dört diğer model önceki çalışmada kaydedilen kendi ön işlemelerini kullanır.

[Artifact] BFTT3D ScanObjectNN-C all-15 paketi, 14 Kasım çalışmasının fae1cd8010694045c23ebc902703a1f020282ab7da1a181b8928a6b4874df1fd manifesti ile bayt düzeyinde karşılaştırıldı. 17 dosya (15 bozulma, clean, etiket), clean SHA 5b54ed22bbb5061f13109883202b6701555bdb7e2427548882a1cf8d68889fd0, etiket SHA e54a388693c681ddc7e668827719f8145ae6301d6179e8a504930667677bcbc3. Geçersiz eski Drive receipt'i kullanılmadı. Altı checkpoint dahil yerel aktarım arşivi 871100915 bayt, SHA-256 35509cfa7fa3750830991db5fca85a6eb9dc7b6d20073e5e87218bc9e43d81a4. Resmî Point-MAE yayını bu görevde yeniden indirilip önceki hash ile eşleşti.

Planlanan çalıştırma sırası: canonical kurulum, bilimsel kaynak ve girdilerin doğrulanmış aktarımı, Scan Point2Vec ortamı/CUDA smoke, temsili batch profili, ortak geometri ve Point2Vec, kalan dört head, kapsama ve doğruluk sayımı. Geometri RNG’si sıfır temel seed, sabit bozulma sırası ve batch başlangıç kimliği ile belirlenir; her head'in rastgeleliği düzeltmeden ayrılır.

### 28 Kasım tahsis durumu

[Code/Artifact/Open] A100 tahsis denemeleri r1–r7, standart ve yüksek RAM seçeneklerinde Colab CLI tarafından Service Unavailable ile sonlandırıldı. Sunucu envanterinde bu göreve ait VM yok. 24 CPU testi geçti; sayımda temiz panelin ayrı tutulması, eksiksiz ID kapsamı ve arşiv bozulması dahil. CUDA smoke ve doğruluk bekliyor. [Dosya ve tahsis kayıtları](evidence/cloudfixer_scan_20261128/preparation.json).

### Yeni çalışma dalı ve yürütme

[User report/Code] Yeni oturumda testleri tamamlama talebi üzerine ayrı worktree cloudfixer-scan-five-heads-20261128, experiment/cloudfixer-scan-five-heads-20261128 dalı güncel origin/thesis-integration b9261c4 üzerinden açıldı. Önceki hazırlık 8fdb526 bu dala 1bd759a ile taşındı. Bu denemelerin yerel kayıtları result/preparation/cloudfixer_scan_five_20261128/ altında. GPU tahsis sırası A100 ardından L4, oturum adı tta-scan-cloudfixer-five-<gpu>-20261128-rN. Önceki kabul edilmiş 17 veri ve 6 ağırlık ile aynı protokol. A100 tahmini toplam 2–4 saat, L4 önceki hız oranına göre kurulum ve aktarım dahil 4–8 saat. Referans saat ücretleri A100 8,88–10,99 CU ve L4 1,94 CU; tahmini toplam A100 18–44, L4 8–16 CU. Atanan cihazda gerçek oran ve hız ölçülür. 10 saatlik toplam tahsis penceresinde yeni GPU çalışması durur, bloklar korunur ve kalan süre tekrar değerlendirilir. Çalışma sonunda kullanıcıdan ayrıca kapanış talimatı olmadan VM kapatılmaz.

[Code] Bu dala aktarılan deneye L4 SM8.9 için gerçek cihaz ve derleyici doğrulaması, atanan cihazda temizden PointNeXt CUDA derlemesi ve dört modelin ayrı CUDA ön kontrolü eklendi. İlk kontrol iki temiz nesnenin her modelde 15 sonlu logit verdiğini ve dondurulmuş model kimliklerini önceki Scan kayıtlarıyla doğrulamalı. Kalibrasyon Background ve Upsampling üzerinde 2, 4, 8, 16, 32, 64 batch seçeneklerinden bellek payı bırakan en hızlısını seçer. Point2Vec'e ait Python 3.10 ortamı ve diğer dört modelin Python 3.8 ortamı ayrı. Yeni worker ve ilgili kodları kapsayan 99 CPU testi geçti. Bunlar GPU sonucu değildir.

[Run/CPU] Yazarın giriş ve sınıflandırıcı koordinat dönüşümleri, temiz kontrol ve 15 bozulmada 581 nesnenin tamamında doğrudan normalize edilmiş XYZ ile karşılaştırıldı. 9.296 karşılaştırmada en büyük mutlak fark 3,58 × 10⁻⁷ oldu. Bu kontrol bir doğruluk ölçümü üretmez. [Bozulma başına en büyük fark ve nokta sayısı](evidence/cloudfixer_scan_20261128/coordinates_cpu.json).

[Run] 13.47 UTC’de r12 için L4 tahsisi alındı. 23.034 MiB GPU belleği oturum içinde doğrulandı. İlk CLI bağlantısı hücre gövdesine ulaşmadan koptu. Aynı VM’de Conda henüz kurulmamıştı. Yeniden çalıştırılan hücre 1 tamamlandı ve kernel yeniden başladıktan sonra aynı boot kimliğiyle Conda 26.3.2 doğrulandı. Hücre 2 başladı. [Tahsis ve kurulum kaydı](evidence/cloudfixer_scan_20261128/five_head_runtime.json).

[Run/Open] L4 r12 üzerinde on hücrenin hepsi tamamlandı. CUDA 12.1 ve PyTorch 2.1.2+cu121 ile beş gerçek CUDA kontrolü geçti. 14.51 UTC’de veri aktarımı sırasında sunucu envanteri sıfır oturuma düştü. 139 parçanın 126’sı r12’nin geçici diskine yüklenmişti. GPU sınıflandırması henüz başlamamıştı. Oturum kapatma komutu verilmedi. Kurtarmada aynı 10 saatlik ilk tahsis penceresi içinde yeni VM, yeni on hücrelik kurulum ve Drive üzerinde her parçası SHA-256 ile doğrulanan kalıcı girdi aktarımı uygulanacak.

[Code/CPU] ModelNet varyantı için entegre edilen 096d274 tek nesne düzeltmesi incelendi. Scan için kullanılan 3DeformRS CurveNet de grup ve yürüyüş eksenlerinde boyutu belirtilmeyen squeeze çağırıyor. Tek nesnelik son sınıflandırma batch’inde aynı nesne CurveNet’e iki kez verilir, iki logit vektörü karşılaştırılır ve tek tahmin sayılır. Kalibrasyon, ortak difüzyon, diğer modeller ve nesne sayıları korunur. CUDA ön kontrolünde bir nesnenin skoru, gerçek ikinci bir nesne içeren iki örnekli batch ile de sınanacak. 134 CPU testi ve 11 alt test geçti.

[Run/Open] r13–r37 arasındaki 25 tahsis isteğinin ardından r38’de yeni NVIDIA L4 tahsis edildi. Farklı boot kimliği ve 23.034 MiB bellek doğrulandı. İlk iki kurulum hücresi tamamlandı ve bu VM için Google Drive izin istemi 16.20 UTC’de kullanıcıya iletildi. Ayrı araştırma çalıştırması ebc9fa5 kaynağına ve yeni çıktı kimliğine bağlı. [Kurtarma ve kaynak kimlikleri](evidence/cloudfixer_scan_20261128/five_head_recovery.json).

### Drive üzerinde blok bazında devam

[User report/Code] Kullanıcı, kesilen deneyin kaldığı yerden devam etmesini istedi. Çıktı kimliği `20261128-153613_cloudfixer-scan-five-s5-seed0` olarak sabit. Başarılı geometri bloğu düzeltme öncesi ve sonrası XYZ’yi, Point2Vec’in üç logit vektörünü, örnek kimliklerini ve etiketlerini içeriyor. Point-MAE, DGCNN, CurveNet ve PointNeXt kendi bloklarını ayrı kaydediyor. Her blok Drive’a önce içerik, ardından SHA-256, bayt sayısı, blok adı ve üreten VM kimliğini taşıyan kayıt olarak yazılıyor. Mac, Drive’dan tekrar alıp kod/veri kimliği, SHA-256, nesne/etiket sırası, tensör boyutları ve sonlu değerleri kontrol ediyor. Bu kopya kalıcı diske yazıldıktan sonra worker bir sonraki bloğa geçiyor. Bağlantı koparsa son onaysız blok yeniden değerlendirilebilir. Aynı blok sonuç tablosuna bir kez girer.

Yeni VM’de aynı teslim manifesti ve çıktı dizini kullanılır. Mac’te doğrulanmış, Drive’da eksik dosyalar geri yüklenir. İlk kalibrasyonun batch boyutu ve örnek bazlı tohum düzeni korunur. Yeni GPU aynı batch boyutuyla iki temsilî koşulda denenir. Native kurulum ve dondurulmuş modellerin kontrolleri yeni VM’de tekrarlanır. Ham sonuç dizini `MyDrive/thesis/result/scanobjectnn_c/cloudfixer_plain/20261128-153613_cloudfixer-scan-five-s5-seed0/`, Mac kopyası `result/scanobjectnn_c/cloudfixer_plain/verified_blocks/20261128-153613_cloudfixer-scan-five-s5-seed0/`. Operatör, kendi oturumu kaybedilirse `python3 result/preparation/cloudfixer_scan_five_recovery_20261128/resume_operator.py` ile aynı teslimi açar. Bu komut mevcut Scan oturumu canlıyken yeni VM ayırmaz. İlk teslim, araştırma kaynağını ve yeniden başlatma operatörünü de Drive’a yazar.

[Run/CPU] Sonuç yazımı ile blok kaydının tamamlanması arasına kesinti enjekte edildi. Yeni bir dizinde ilk iki tamamlanmış adım yeniden kullanılabildi, yarım kalan üçüncü model yeniden çalıştı. Host onayı gelmeden sonraki adıma geçilmediği ve yanlış hash’in reddedildiği sınandı. Host komutunun dosya aktarımı yerel bir CLI benzetimiyle çalıştırıldı. Beş model bloğu mühürlendikten sonra geçici VM kayıtları ve Drive kopyaları kaldırıldı; yeni bağlantıda bağımsız host kopyasından aynı baytlar geri getirildi. İlgili 154 test ve 11 alt test geçti. Gerçek Drive’dan ilk bilimsel blok geri okuması ayrı bir koşum kanıtıdır ve henüz bekleniyor.

[Run] 17.35 UTC’de r38’in Drive erişimi doğrulandı. Üçüncü kurulum hücresi Drive’daki 5.717 baytlık KNN paketini kopyaladı. Deneye ait Drive klasörüne yazılan bağlantı kaydını Colab CLI ile Mac’e indirip çalışma ve VM kimliklerini doğruladık. [Koşum kaydı](evidence/cloudfixer_scan_20261128/five_head_recovery.json).

[Run] r38’de on kurulum hücresi 18.03 UTC’de tamamlandı. CUDA 12.1 ve PyTorch 2.1.2 ile geçen doğrulama raporu Drive ve Mac üzerinde aynı SHA-256 değerini verdi. 140 girdi ve kod parçasının tamamı Drive’dan geri okundu. Point-MAE, DGCNN, CurveNet ve PointNeXt için eğitim ağırlıklarının kimlikleri doğrulandı. Her biri iki temiz Scan örneğinde sonlu, 15 sınıflı çıktı üretti. [Koşum kaydı](evidence/cloudfixer_scan_20261128/five_head_recovery.json).

[Run] Point2Vec’in Scan checkpoint’i L4 CUDA testini geçti. Background ve upsampling üzerinde ölçülen altı adayda en hızlı batch 4 oldu (0,790 örnek/s). Beş model toplam 11.680 blok üretir. Doğrulama için aynı VM’de ayrı bir Colab CLI bağlantısı Drive’daki her blok kaydını ve verisini Mac’e iletir. Mac örnekleri, etiketleri, sonlu logitleri ve SHA-256 değerini doğrulayıp kalıcı kopyayı yazınca sonraki blok açılır. İlk 67 geometri bloğu önceki aktarım yoluyla korundu. İki yolla okunan sekiz gerçek blok bayt düzeyinde eşleşti. [Kalibrasyon ve aktarım kaydı](evidence/cloudfixer_scan_20261128/five_head_recovery.json).

[Run] İlk beş severity 5 koşulunda Point2Vec için kaynak ve CloudFixer doğru sayıları her koşulda 581 örnek üzerinden yeniden sayıldı. Uniform 234 → 336, Gaussian 197 → 323, background 337 → 326, impulse 392 → 417, upsampling 243 → 388. Temiz kontrolde 518 → 440. Kaynak ve salt koordinat dönüşümü bu altı koşulda aynı doğru sayısını verdi. Her tamamlanan koşulun üç satırlık CSV’si Drive’dan geri okunarak doğrulandı. [İlk koşulların dosya kimlikleri](evidence/cloudfixer_scan_20261128/five_head_recovery.json).

## Beş modelin tam test sonucu

[Run, 29 Kasım 2026 TRT] Her satır aynı 581 nesnenin 15 bozulmadaki toplam 8.715 tahminini kapsar. Kaynak, modele ham girdiyi verir. Koordinat kontrolü CloudFixer’ın sınıflandırıcıya giriş dönüşümünü tek başına uygular. CloudFixer sütunu aynı dönüşümle birlikte nokta düzeltmesini içerir. Temiz kontrol ayrı sayıldı.

| Model | Kaynak (%) | Yalnız koordinat dönüşümü (%) | CloudFixer (%) | Kaynağa göre fark (puan) |
|---|---:|---:|---:|---:|
| Point2Vec | 57,35 | 57,35 | 56,67 | -0,68 |
| Point-MAE | 34,08 | 33,46 | 40,39 | +6,31 |
| DGCNN | 32,78 | 34,72 | 41,26 | +8,48 |
| CurveNet | 52,07 | 52,08 | 58,85 | +6,78 |
| PointNeXt | 49,10 | 50,80 | 53,31 | +4,21 |

Point2Vec’te net 59 daha az, Point-MAE’de 550, DGCNN’de 739, CurveNet’te 591 ve PointNeXt’te 367 daha fazla doğru tahmin elde edildi. Temiz kontrolde CloudFixer beş modelin de doğru sayısını düşürdü. Point2Vec temiz doğruluğu 518/581’den 440/581’e indi. Bu ölçüm temiz ModelNet40 XYZ difüzyon ağırlığı, ScanObjectNN’e özgü sınıflandırıcılar ve seed 0 için geçerlidir. Point2Vec’in eğitim varyantı PB_T50_RS’dir.

Drive arşivi Mac’e indirildi. SHA-256 ve ZIP bütünlüğü kontrol edildi. 11.680 blokta örnek kimlikleri, etiketler ve logitler doğrulandı. Ham logitlerden hesaplanan 225 bozulma satırı, 15 temiz kontrol satırı ve 15 genel toplam raporla eşleşti. Koşul tamamlandıkça Drive’a gönderilen 80 CSV’nin 240 satırı da aynı değerleri verdi. Kullanıcının kapanış talimatı uygulandı ve r38’in sunucu tahsisinden kaldırıldığı doğrulandı.

[Genel doğruluk CSV’si](evidence/cloudfixer_scan_20261128/all15_summary.csv) · [Bozulmalar ve temiz kontrol](evidence/cloudfixer_scan_20261128/per_corruption_and_clean.csv) · [Arşiv kimliği, yeniden sayım ve kapanış](evidence/cloudfixer_scan_20261128/complete_results.json).
