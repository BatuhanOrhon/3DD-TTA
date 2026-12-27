# İki eğitim kümesinde DGCNN ve XYZ · 26 Aralık 2026

**[Run/Inference]** Sıfır başlangıç tam gürültüye göre en çok ScanObjectNN’de fayda sağladı (+8,83 puan). Yüzey onaylı PCA’nın sıfır başlangıçta PCA kapalı duruma göre en belirgin kazancı ModelNet40 Rotation’da görüldü (+14 doğru / 120). İki yöntem birlikte hizalı ve uyarlamasız DGCNN’e göre ModelNet40’ta +9,00, ScanObjectNN’de −1,17 puan verdi. Aşağıdaki bulgular yalnızca eğitimden seçilen geliştirme nesnelerine aittir.

[User report/Plan, 08.57 UTC] Kullanıcı [ilk geometri deneyinden](xyz_joint_20261226.md) sonra önerilen altı hücreyle devam edilmesini istedi. LION ayrı çalışılıyor. Kapsam iki yöntemin geliştirme örneklemindeki top-1 etkisi, etkileşimi ve aday geniş açı. Yeni eğitim, test seçimi ve doğrulama kimliklerinde ayar yok. Bu verilerde aynı altı hücreyi içeren eski bir çalışma bulunmadı. Ana referans korunuyor.

## Ölçümden önce

- [Plan] 0d495cb7b56f470e443c64bb3d54ed1ae80c2e11, research/xyz-contribution-audit-20261226, 3DD-TTA-worktrees/xyz-contribution-audit-20261226. Sorumlu bu XYZ oturumu. 295daf3 ortak dalı incelendi. Yeni ShapeNet ve akış notları bu deneyi değiştirmiyor. colab 0.8.1, iki kontrolde sıfır atama, 636,83 CU, 0 CU/saat. Hedef tek L4, aynı anda başka atamaya bağlanma. `colab new -s tta-xyz-joint-l4-20261226-r1 --gpu L4`. Kurulum yerel `result/preparation/xyz_joint_classify_20261226/setup_r1` altında `python3 -B -u setup.py` SHA-256 862a209c69166bc218587d69da220c46b2a8669f04e5f9babbcbe4b5ea1a10b7. [On hücre](evidence/xyz_joint_classify_20261226/setup.json) ve yürütme özetleri doğrulandı. Conda 0.1.9, hücre 1 ayrı, aynı boot'a geri dön, 2'de yalnız fastrlock ertelemesi, 3 kullanıcı Drive izni, çalışma dizini korunur, 4–8 işaretleri, 8 ortam libstdc++, 9–10 veri ve L4 kontrolü. Her hücre ayrı CLI süreci ve tam işaret. Çalıştırılacak araştırma kaynakları yüklemeden önce dondurulup kaydedilecek.
- [Plan] Kurulum 35–60 dk, paket ve doğrulama 10–25 dk, araştırma yaklaşık 35–95 dk. Etkin toplam 1,5–3 saat, önceki L4 2,73 CU/saat ile yaklaşık 4,1–8,2 CU. İlk tahsisten azami 5 saat çalışma ve bu iş için 15,5 CU üst tahmini, kullanıcı izni ve sonrasında boşta kalma ayrıca kayda geçer. Saatlik tahsis 3,1 CU üstü ise yük başlamadan gözden geçir. Kapatma için işin tamamlandığına ve kapatmaya ayrı açık talimat bekle. Aynı L4 için sınırlı yeniden deneme, farklı cihaz seçme. Bağlantı koparsa önce envanter ve aynı süreç/işaretler, çift çalıştırma yok. Boot, SHA, etiket, bağımlılık, skor, Drive bağlama veya sayım uyuşmazlığında dur. Eksik blokları ayrı kimlikle tamamla. Ham çıktıyı koru. OOM'da daha küçük doğrulanmış toplu işlem.
- [Plan] [ModelNet40](evidence/xyz_joint_20261226/modelnet_receipt.json) c6a51320 ve [Scan OBJ_BG](evidence/xyz_joint_20261226/scan_receipt.json) a8775bcf. Yalnız seçilmiş eğitim kimlikleri, 120 + 120, tümünün 15 türü şiddet 5 ve temiz, 3.840 girdi. Anahtar k = tür sırası × kaynak boyutu + orijinal eğitim kimliği. NumPy okuma ve tek Gauss örneği k, sıfırdaki tekrarsız kontrol. Önsel b06cec8f, Scan 15 sınıf 322179e9 ve ModelNet40 40 sınıf 8cbefb80, [model kimlikleri](evidence/dgcnn_gate_20261220/modelnet_receipt.json). t80, 8 güncelleme, 9 çağrı, %95, dondurulmuş eşleşmede gradyan 0,1/1,2, yalnız t0. Geometrik yol B1, aynı anahtarlar ve durumsuz karşılaştırmalar. Sınıflandırma için bellek ve hız denemesi. Bağımsız gecikmeyle paylaşılan süreyi karıştırma.
- [Plan] A/B/C Gauss, D/E/F sıfır. Sırayla PCA kapalı, PCA açık yüzey kontrolü yok, t50 yüzey onaylı PCA. D−A, F−C, C−A, F−D, C−B, F−E ve (F−D)−(C−A). Birincil eşit ağırlıklı 15 bozulma. Temiz, Rotation, diğer 14, Cutout ve LiDAR ayrıca. Eşli nesne bootstrap %95, 10.000 tekrar. Sıfırda geniş açı ve kısaltılmış dönüşe yeniden onay yalnız ek aday. Adayda iki alanda da temiz ve 15 türde mevcut F'den daha düşük nokta tahmini varsa gerileme olarak raporla. Genelleme kararını bu geliştirme sonucuyla verme.
- [Plan] UTC kimlikli yeni arşivler `result/{modelnet40_c,scanobjectnn_c}/xyz_joint_classify_20261226/`, Drive `MyDrive/thesis/result/xyz_joint_classify_20261226/`. Komut, ortam, kod kopyası ve özetler, konfigürasyon, stdout, notlar, satır sonuçları, özet ve bozulma tabloları. İndirme sonrası SHA, CRC, güvenli adlar, kapsam ve skorları yerelde yeniden doğrula. Kaybolan oturumda tamamlanmış parçaları kullan. Ücret ve uç nokta tahsiste kaydedilecek.

[Run/Open, 09.01 UTC] İlk CLI talebi (08.58 UTC) kendi yeniden denemelerinin ardından HTTP 503 döndürdü. Sunucuda atama yok, bakiye 636,83 CU. Kullanıcı boş L4 açmayı teklif etmişti. Bu çalışma için açık ataması beklendiğinden eşzamanlı yeni tahsis talebi yok. Eğitim girdileri ve yalnız gerekli ağırlıkları içeren paket 60c5f4bd501a5be026a3d20e81eab8aaf4a32506cd88d3872c42d44a6221cb44. ModelNet DGCNN kaynak ve ağırlıkları cfgs/confirm_dgcnn.json, Scan DGCNN pilot_science_l4 içindeki model/weights.json, önsel sabit yazar manifestiyle eşleşti. Yerel işlev denetimi için CUDA FPS yerine aynı çekirdek kuralı ve CPU kullanılırsa CUDA bulgularına katılmayacak.

[Run/Plan, 09.07 UTC] Yerel işlev kontrolü her alanda ilk nesnenin yedi koşulunda geçti. Aynı 85 nesne × 3 koşullu pilotu yerel sınıf tahminiyle tamamla. Kod kimliği ab818761e3272c81998fd73e07c6bb25f3eb68faccaaa3cd83023eff528d0433, konum 20261226T090744Z_local. Mac M3, MPS yalnız önselde, CPU FPS ve iki sınıflandırıcı, yerel eğitim manifesti, B1 ve sınıflandırma B4. Hedef 12–25 dk, 40 dk sınırı. Sadece eşli yön ve hata değişimi. CUDA ile birleştirme.

[User report/Run, 09.09 UTC] Kullanıcı envanterdeki tek L4, gpu-l4-s-ase1b1-2rlv6hym5led5 atamasını bu XYZ çalışması için açıkça doğruladı. Sahip tta-xyz-joint-l4-20261226-r1. 09.07.59 UTC ilk görüldüğü anda 636,83 CU ve 2,73 CU/saat, son çalışma sınırı 14.07.59 UTC. Önceki CLI ataması 503 sonrası sonlandı. Colab CLIye bağlamadan önce mevcut çekirdek denetimi, sonra yalnız bu ad.

[Run] Atama CLI kayıt yardımcısı yalnız belirtilen L4'ü bağladı. Tek Python3 çekirdeği boş, çekirdek SHA-256 öneki 64f38b6105b6. 09.09.54 UTC ön kontrol geçti. NVIDIA L4, 23.034 MiB, boot 84627dfb-d335-4644-a203-f80baf59a417. Kurulum ana süreci PID 21689, setup_r1/setup.log. Onay için kurulum üçüncü hücrede Drive CLI'yı kullanıcının Terminal penceresinde bekler. Deneme çıktısı ve Google izni aktarılmıyor.

[Run/Open, 09.11 UTC] İlk hücreye bağlantı ilk Python yazımından önce kesildi. Ana CLI akışında Connection was lost, yerel istemci takılı kaldı. Aynı çekirdek 64f38b6105b6 iki denetimde boş. /content/tta_conda_constraint.txt üç denetimde de yok, yalnız VM makbuzu var. Yalnız kayıp yerel istemci ve yerel koordinatör sonlandırıldı, VM korundu. Tahmine 2 dk ekleyerek aynı L4 üzerinde aynı hücreyi yeniden gönder.

[Run/Code, 09.16 UTC] Hücre 1 yeniden gönderildi, tam başarı işareti ve aynı boot ile Conda onaylandı. İlk koordinatör yerine PID 22128, hücre 2 kurulumda. Yalnızca girdi ve kaynak dosyalarının aktarılması için `python3 -B -u result/preparation/xyz_joint_classify_20261226/stage.py --send`. Ek hücre yok. Her parça için `colab upload -s tta-xyz-joint-l4-20261226-r1 DOSYA /content/DOSYA`. 18 girdi parçası ve bir kaynak paketi, tamamı işten önce sunucuda yeniden SHA-256 denetimli. Kaynak 97da52f474779e5a86a1d412fba13858343f9cb59e9873ac8d2387c3191e5b28, 45 dosyalı [kapanış](evidence/xyz_joint_classify_20261226/pack_code.py). İlk çevrimdışı paket testi eksik manifest nedeniyle kesildi. Eksik dosya eklenip gereksiz bağımlılık çıkarıldıktan sonra bağımsız dizinde iki model ve önsel kesin yükleme kontrolünden geçti. Dört sayım testi geçti. Aktarım veya hazırlık, eğitim ya da çıkarım başlatmaz.

## Yerel DGCNN pilotu

[Run, 09.07.44–09.19.08 UTC] 20261226T090744Z_local, 684 s. Aynı 40 ModelNet40 ve 45 Scan OBJ_BG eğitim nesnesi. Yerel M3, PyTorch 2.15.0, Python 3.11, NumPy 2.4.6. Mac Metal önsel, CPU uyarlama ve FPS. Önceki pilotla eşli sıfır ve CPU Gauss üreteci. İlk nokta ve merkeze yakınları dışlayan FPS kuralı korundu, CUDA ile eşitlik garantisi yok. Aynı açı kararını paylaşan koşullarda aynı skor kullanıldı. Yalnız bu pilotta sınıflandırma B4. [ModelNet sayımı](evidence/xyz_joint_classify_20261226/local_modelnet_per_corruption.csv), [eşli farklar](evidence/xyz_joint_classify_20261226/local_modelnet_paired.csv), [Scan sayımı](evidence/xyz_joint_classify_20261226/local_scan_per_corruption.csv), [eşli farklar](evidence/xyz_joint_classify_20261226/local_scan_paired.csv). Ham arşiv result/preparation/xyz_joint_classify_20261226/20261226T090744Z_local.zip, SHA-256 c53c5aa4ee4ee12e017102f5ba59ccf43a7b1203fd0c608df89fd84a21fd70c5. 255 girdi × 9 karar. Geliştirme başlangıç ve geniş açı CSV'lerindeki her karar, bütün logit sayımları ve nesne kimlikleri doğrulandı. Paylaşımlı koşu süreleri bağımsız gecikme olarak kullanılamaz.

| Doğru sayısı | Kaynak | A | B | C | D | E | F | Geniş | Geniş ve ikinci onay |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ModelNet40 temiz, 40 | 39 | 38 | 38 | 38 | 38 | 38 | 38 | 37 | 37 |
| ModelNet40 Gaussian, 40 | 28 | 38 | 36 | 38 | 37 | 37 | 37 | 37 | 37 |
| ModelNet40 Rotation, 40 | 22 | 22 | 26 | 26 | 23 | 28 | 28 | 28 | 28 |
| Scan temiz, 45 | 45 | 44 | 38 | 43 | 45 | 43 | 44 | 43 | 43 |
| Scan Gaussian, 45 | 29 | 32 | 29 | 33 | 38 | 36 | 40 | 40 | 40 |
| Scan Rotation, 45 | 43 | 32 | 34 | 35 | 35 | 37 | 37 | 38 | 39 |

[Inference] Rotation'da sıfır başlangıçlı F−D, ModelNet +5/40 (+12,50 puan, nominal %95 [2,50, 22,50]), Scan +2/45 (+4,44 puan, [0,00, 11,11]). F−E Rotation'da her iki kümede net sıfır, Scan'de bir düzeltme ve bir kayıp. Geniş ve ikinci onay Scan'de 2 doğru ekleyip her alanda temizden 1 doğru götürdü. Scan kaynağı aynı Rotation girdilerinde 43/45 doğru. Girdiler eğitimden geldiği için kaynak modelinin bu nesnelere aşinalığı önemli sınırlama. 15 tür ve bağımsız doğrulama kanıtı bekleniyor.

[Run, 09.21 UTC] 2. hücre 09.20.15'te yalnız fastrlock pip hatası ertelenerek tamamlandı. Kullanıcının etkileşimli Drive izni, 0 kodu ve 03_a11c34e6a877.done içeriği 09.21.24'te doğrulandı. CUDA hazırlığı 09.21.40'ta başladı. 18 veri parçasının tümü yüklendi. Son dosyada ilk kod aktarımı HTTP 503. Uzaktaki listenin 18 girdi parçasını içerdiği ve kod dosyasının hiç oluşmadığı doğrulandı. Yalnız eksik dosya yeniden gönderildi. 09.21.07'de toplam 19/19 CLI aktarımı, dosya içeriği kontrolü başlatıcıda bekliyor. Veri paketinin ikinci yerel üretimi 60c5f4bd ile bayt bayt aynı. 09.21.37 CLI bakiyesi 636,38 CU. Oturum açık.

[Run/Plan, 09.55.37 UTC] 10/10 kurulum doğrulandı. 4, 5, 6, 7, 8 UTC 09.37.18, 09.39.13, 09.41.08, 09.45.14, 09.52.23. prepare, emd, chamfer, pointnet2, pvcnn-smoke işaretlerinin tümü var. 9 saat 09.53.51, 10 saat 09.55.24. a458cd46bba1288a3f41302548bc777700cbc7d4, torch 2.1.2+cu121, NumPy 1.21.2, FPS, KNN, Chamfer, EMD, 15 dizi ve ağırlıklar geçti. Makbuz ffd0323322c5ab49e06f7bd6b3838163973617345d1a9f6d1f568a30d0387a58. L4 bakiyesi 634,79, saatte 2,73 CU. Oturum sınırı 14.07.59 UTC geçerli. 45 kaynak dosyasının birebir aynı olduğu kilitlendi. Kod, devir, etkin süre ve giriş doğrulaması dahil `colab exec -s tta-xyz-joint-l4-20261226-r1 -f 20261226T095535Z_xyz_joint.py --timeout 1200`, hücre a11211e96e3fbd590ba1ba019da400fe5a1c3c91641f0c02dbef9c313d8892e2, ModelNet ardından Scan, tek ortak sonuç arşivi. Drive kökü MyDrive/thesis/result/xyz_joint_classify_20261226/20261226T095535Z_xyz_joint, her türde ayrı kurtarma bloğu.

[Run, 10.18 UTC] Ana CLI PID 29138. 09.56 UTC başlatıcı ve aktarılan tüm baytlar doğrulandı. 09.57.19 ilk ModelNet40 bloğu (120 temiz × 9 koşul × 40 skor) Drive'dan ayrı indirildi. 550a9b41473061f24bd63ddc31539b735734ff5c7a3746e9c922dae80f59d347, sıralama, sınıflar ve hareket ilişkileri geçti. 10.17.15 ModelNet40 16/16 ve 1.920 girdi. Drive'da 16 ayrı blok mevcut. Scan temiz 10.18.42'de tamamlandı. En büyük girişte yalnız DGCNN okuması için B1/2/4/8/16/32 ısınma ve kalibrasyonunda hiçbir tahmin değişmedi. ModelNet40 B2 313,78 okuma/sn, 344,85 MiB. Scan B1 124,25 okuma/sn, 345,25 MiB. Bu sayılar sınıflandırma hızıdır, dokuz çağrının süresi dahil değil. Her iki alanda da geometrik uyarlama B1.

## Doğrulanmış L4 sonucu

[Run, 10.41 UTC] 09.56.06–10.40.56 UTC, 44 dk 50 sn. 3.840 girdi × 9 sınıf kararı, 34.560 toplam. 32 koşul bloğu, arşiv boyutu 52.994.639 bayt ve [makbuz](evidence/xyz_joint_classify_20261226/receipt.json) VM, Drive ve yerel indirmede uyuştu. Arşiv 1760c3d3a046ee9be22a41199304661d41c2a4baa4c2c0ee86a85423025ead52. 10.41.18'de 632,74 CU, ilk fark 4,09 CU. Paylaşımlı çalışma tepe ayrılan CUDA belleği ModelNet 485,99 ve Scan 486,47 MiB. Doğrulayıcı her kümede tam kimlik, etiket, yöntem sırası, veto edilen skorların eşitliği, sonlu değerler, ham blok özeti, çalışma günlüğü ve tabloları yeniden saydı.

| Top-1, 15 tür | ModelNet40 eğitim / 1.800 | ScanObjectNN eğitim / 1.800 |
|---|---:|---:|
| Kaynak DGCNN, hizalı | 1.071 · %59,50 | 1.303 · %72,39 |
| A · Gauss, PCA kapalı | 1.207 · %67,06 | 1.123 · %62,39 |
| B · Gauss, onaysız | 1.191 · %66,17 | 1.064 · %59,11 |
| C · Gauss, onaylı | 1.226 · %68,11 | 1.123 · %62,39 |
| D · Sıfır, PCA kapalı | 1.219 · %67,72 | 1.278 · %71,00 |
| E · Sıfır, onaysız | 1.187 · %65,94 | 1.234 · %68,56 |
| F · Sıfır, onaylı | 1.233 · %68,50 | 1.282 · %71,22 |
| Sıfır, geniş açı | 1.228 · %68,22 | 1.277 · %70,94 |
| Sıfır, geniş açı ve ikinci onay | 1.228 · %68,22 | 1.280 · %71,11 |

[Run] [ModelNet özet](evidence/xyz_joint_classify_20261226/modelnet_summary.csv), [türler](evidence/xyz_joint_classify_20261226/modelnet_per_corruption.csv), [farklar](evidence/xyz_joint_classify_20261226/modelnet_paired.csv). [Scan özet](evidence/xyz_joint_classify_20261226/scan_summary.csv), [türler](evidence/xyz_joint_classify_20261226/scan_per_corruption.csv), [farklar](evidence/xyz_joint_classify_20261226/scan_paired.csv). Parantezler 10.000 eşli nesne örneğinde nominal %95, tohum 20261229. Bütün bozulmalar nesneyle birlikte örneklendi. Tek Gauss çekimi ile tohum belirsizliği ölçülemez.

| Yüzde puan, 15 tür | ModelNet | Scan |
|---|---:|---:|
| D−A başlangıç, dönüş yok | +0,67 [−1,06, +2,33] | +8,61 [+5,39, +11,78] |
| F−C başlangıç, onaylı | +0,39 [−1,50, +2,17] | +8,83 [+5,61, +12,00] |
| C−A onaylı PCA, Gauss | +1,06 [+0,50, +1,61] | 0,00 [−0,61, +0,61] |
| F−D onaylı PCA, sıfır | +0,78 [+0,28, +1,33] | +0,22 [−0,50, +0,94] |
| C−B yüzey onayı, Gauss | +1,94 [+0,78, +3,28] | +3,28 [+1,78, +4,94] |
| F−E yüzey onayı, sıfır | +2,56 [+1,50, +3,89] | +2,67 [+1,11, +4,28] |
| (F−D)−(C−A) | −0,28 [−0,78, +0,22] | +0,22 [−0,56, +1,06] |
| F−kaynak | +9,00 [+6,44, +11,67] | −1,17 [−3,89, +1,39] |

[Inference] Sıfır çekim Scan'de Gauss'a göre 15 türün tümünde daha çok doğru üretti. ModelNet Cutout'ta F−C −13 doğru, Rotation'da +9 doğru. Kümeler arası benzer bir katkı ve iki bileşen arasında güvenilir bir etkileşim kanıtı yok. Scan'de uyarlamasız kaynağın temiz eğitim nesnelerinde 120/120 ve Rotation'da 108/120 doğru vermesi yorum için önemli. Bu çalışma eğitim nesneleri üzerinde keşif amaçlı. F'nin Scan'de 15 türde kaynağa göre 111 düzeltmesi ve 132 yeni hatası var.

[Run/Inference] Sıfırda onaylı PCA ile kapalı kontrol arasında ModelNet Rotation +14/120, Scan +4/120. Kalan 14 türde her iki alanda da net sıfır (3 düzeltme ve 3 kayıp, 11 düzeltme ve 11 kayıp). Temiz veride 0 ve −3 doğru. Onayın E'ye göre katkısı çok daha büyük. ModelNet'te 545 müdahalenin 92'si korundu, 49 hata önlendi ve 3 yararlı dönüş kaybedildi. Scan'de 724 müdahalenin 190'ı korundu, 68 hata önlendi ve 20 yararlı dönüş kaybedildi. Yeni geniş ve yeniden onaylı aday mevcut F'ye karşı Scan Rotation'da 7 düzeltme ve 1 kayıp (+5,00 puan), kalan 14'te 5 düzeltme ve 13 kayıp. ModelNet'te 15 tür net −5 doğru. Temizde iki kümede de −1. Varsayılan değişmedi.

## Ara gürültü düzeyi ve eşit müdahale sayısı

[Plan, 10.43 UTC] İlk L4 sonuçları görüldü. [İlk plana](xyz_joint_20261226.md) göre ρ=0,5 ara kontrolü aynı geliştirme nesnelerinde, aynı anahtarla üretilen ε'yı 0,5 ile çarpar. Bu kontrol, Cutout kaybını azaltırken Scan kazancını iki alanda birlikte koruyabilir mi? G,H,I sırasıyla kapalı, yüzey onaysız ve yüzey onaylı t50. Aynı donmuş ağırlıklar, veri, %95 gradyan, B1 geometri, t0 ve ana deneyin DGCNN grupları. Kaynağın 3.840 kararı ve giriş eşleşmeleri kontrol edilir. A–F yeniden üretilmez. G−A, D−G, I−C, F−I ve I−G ana farklar. Kullanıcının yöntemleri ortak eğitim setinde geliştirme isteği kapsamında. Aynı L4 ve hazırlık ile ilk sınır korunuyor. Ek 20–30 dk yaklaşık 0,9–1,4 CU. Tamamlanmış girdiler ve önceki sonuçlar salt okunur, yeni UTC ad ve ayrı arşiv. Kriter iki alanda 15 tür ve temiz doğruluk birlikte. Teste, ayrılmış nesnelere, yeni modele veya yeni bozulmaya erişim yok.

[Plan] Ek çevrimdışı kontrol, aynı sayıda PCA müdahalesini her bozulmada uygun olanlar arasından rastgele seçmenin beklenen doğruluğu. Her başlangıçta öneri havuzu yüzey onaysız PCA'nın kabul ettiği nesneler. Seçim oranı o bozulmada doğrulamanın kabul sayısı / uygun sayı, boş havuzda sıfır. Tekrar örneklenen nesnelerde aynı oranı yeniden hesapla. Böylece yalnızca müdahale sayısının azalmasının etkisi ile yüzey bilgisinin seçiciliğini ayır. Bozulmayı bilmek gerektiren bu kontrol yalnız sonradan analiz içindir.

[Code/Plan, 10.45 UTC] Kaynak 1ba65ac üzerine 45 dosyalı arşiv a2c96beb76b07958b432179306ceb5002e70123961872f9091e5577feb4e995f. Yalnız bu yeni kod paketini aktar. Aynı makine ve 18 giriş parçası. 7 yerel test, ilk arşivin iki alanının yeniden sayımı ve dört yerel örnek üzerinde G,H,I ve kaynak kontrolü geçti. Bakiye 632,51 CU.

[Plan, 10.45 UTC] `colab exec -s tta-xyz-joint-l4-20261226-r1 -f 20261226T104509Z_xyz_half.py --timeout 1200`, e0e715619a7c5ab281ebf2470ef74ea52e7723429b7f3f750121931b623134e7. Makbuz, SHA, uyarlama ve durum kontrolleri ana aşamadakiyle aynı. 3.840 × 4 karar. Drive MyDrive/thesis/result/xyz_joint_classify_20261226/20261226T104509Z_xyz_half/. 14.07.59 UTC son sınır. Yarım gürültü yalnız önceden ayrılan geliştirme kümesi.

[Run/Open, 10.47 UTC] Ek aşamada ilk CLI yerel süreç 32841, herhangi bir hücre satırı alınmadan bağlantı kaybı. İki sunucu sorgusunda çekirdek boş ancak son etkinlik 10.40.57 ile 10.45.52 arasında değişti, yeniden gönderme önce durduruldu. Yalnız kayıp yerel istemci sonlandırıldı. Aynı boot ve Drive, /proc ve GPU üzerinde deney süreci yok ve VM/Drive iş dizini yok (NO_HALF_PROCESS_OR_OUTPUT). Aynı kod ve tahsisle bir kez tekrar gönder, süre öngörüsüne 2 dk ekle.

[Run/Open, 10.48 UTC] Yeniden gönderim Colab CLI has_kernel GET çağrısında 10 sn okuma zaman aşımı ile hücre tesliminden önce sonlandı. Sunucu çekirdeği ikinci deneme öncesindeki denetimden (10.47.07) beri boş. Yeni VM iş dizini yok. Süreye yaklaşık 1 dk eklendi. Aynı atamada ikinci yeniden gönderim.

[Run, 10.51 UTC] PID 33155, 10.48 UTC'de doğrulanmış başlatıcı ve eğitim paketi, 10.48.53 CUDA kalibrasyonu. Sınıflandırıcı grupları önceki deneyle aynı. İlk dört ModelNet bloğu tamamlandı. Yeni çalışma sadece G/H/I ve giriş kontrolünü içeriyor.

## Üç gürültü düzeyi

[Run, 11.11 UTC] [Ek arşiv](evidence/xyz_joint_classify_20261226/receipt_half.json), SHA-256 d428ce4669534e7454062f2e56387d56c6c2f92b62c0943d9e505f6376a3c945, 52.395.320 bayt. 10.48.42–11.11.02 UTC, 22 dk 20 sn. Tepe ayrılan bellek ModelNet 483,94 ve Scan 484,59 MiB. Her iki çalışmada aynı boot, a458cd46 sunucu kaynakları, f6482087 kurulum farkı. Aynı 18 girdi parçası ve aynı sınıflandırma grupları. 11.11.18 UTC'de 631,38 CU. Başlangıca göre hesap bakiyesi 5,45 CU azaldı. Kesin cihaz faturası ayrıca doğrulanmadı. Kapatma talimatı verilmedi, L4 korunuyor.

İki çalışmadaki 64 blok VM ve Drive üzerinde arşivlendi ve CLI ile indirildi. Kimlikler, şartlar, ilklendirme anahtarları ve etiketler eşit. Bütün girişler için **kaynak DGCNN skorlarında en büyük mutlak fark 0**. Ana çalışmada 34.560, ek çalışmada 15.360 sınıf kararı var. Kaynak tekrarı dahil. Payda 3.840 ayrı girdi, 240 nesne. Yalnız 15 bozulma için her alanın paydası 1.800.

| Yüzey onaylı PCA, 15 tür | ModelNet | Scan |
|---|---:|---:|
| Tam Gauss, C | %68,11 | %62,39 |
| Yarım Gauss, I | %69,50 | %69,61 |
| Sıfır, F | %68,50 | %71,22 |
| I−C, puan | +1,39 [−0,17, +2,94] | +7,22 [+4,44, +10,00] |
| F−I, puan | −1,00 [−2,17, +0,11] | +1,61 [+0,17, +3,06] |
| F−C, puan | +0,39 [−1,50, +2,17] | +8,83 [+5,61, +12,00] |

[Run/Inference] [Başlangıç karşılaştırmaları](evidence/xyz_joint_classify_20261226/noise.csv), [ModelNet yarım](evidence/xyz_joint_classify_20261226/half_modelnet_per_corruption.csv), [Scan yarım](evidence/xyz_joint_classify_20261226/half_scan_per_corruption.csv). ModelNet Cutout'ta C, I ve F 78, 71, 65 doğru. Rotation'da 83, 91, 92. Yarım gürültü Cutout'taki sıfır kaybının altısını geri aldı, Scan'de aynı değişim 103 doğruyu 97'ye düşürdü. Yarım ayar iki alanda ortak kazanç vermedi. Scan'de yarım ve sıfırın ikisi de tam Gauss'a göre belirgin biçimde iyi. Sıfırın tamamlayıcı etkisi daha küçük. Temiz girdiler 15 tür ortalamasına girmedi. Temiz ModelNet'te C/I/F 111/110/110, Scan'de 113/111/114 doğru.

## Yüzey bilgisi mi, daha az müdahale mi?

[Inference] [Yüzey onayıyla aynı sayıda hareket](evidence/xyz_joint_classify_20261226/selection.csv) için [koşul içi rastgele seçim](evidence/xyz_joint_classify_20261226/selection.py) sonradan hesaplandı. Sıfırda, aynı bozulma içinde onaysız hareketlerin tam olarak aynı sayısını eşit olasılıkla kabul etseydik beklenen doğru sayısı ModelNet 1.226,26, Scan 1.269,02 olurdu. Gerçek F 1.233 ve 1.282. [Analiz komutları](evidence/xyz_joint_classify_20261226/README.md).

| Beklenen rastgele seçime göre yüzey onayı, puan | ModelNet | Scan |
|---|---:|---:|
| Tam Gauss | +0,41 [+0,15, +0,69] | +0,52 [−0,07, +1,14] |
| Yarım Gauss | +0,32 [+0,11, +0,55] | +0,64 [+0,17, +1,15] |
| Sıfır | +0,37 [+0,05, +0,77] | +0,72 [+0,06, +1,37] |

[Inference] Bu kıyas hareket sayısını ve bozulma dağılımını sabit tutar. Veto edilen ve kabul edilen hareketlerin büyüklüklerini eşitlemez. F−E'nin sırasıyla +2,56 ve +2,67 puanının tamamını doğru aday seçimine bağlamak aşırı olur. Aynı sayıda rastgele müdahale ile karşılaştırıldığında ek bilgi lehine küçük bir işaret var. Aralıklar seçimin koşullu beklentisi için, tek bir rastgele seçimin gerçekleşecek sonucu için kullanılmamalı. Karşılaştırmalar nominal. Çoklu deneme ve adayların geliştirme verisiyle seçilmesi göz önünde tutulmalı.

## Karar

- [Decision] İki yöntemi de katkı adayı olarak koru. Sıfır başlangıç ve mevcut dar yüzey onayı araştırma kontrolü olarak kalsın. Geniş açı ve yarım gürültüyü genel varsayılan yapma. Kodun varsayılanları ve çalışma referansı aynı kaldı.
- [Open] Yeni değerlendirmeden önce kaynak modelin zaten doğru olduğu örneklerde uyarlamanın kayıplarını, özellikle Scan Rotation ve temiz, önceliklendir. ModelNet ve Scan'de kaynak Occlusion 6/120 ve 10/120, LiDAR 2/120 ve 5/120 doğru. H5 üzerinden üretilen bu görünümlerin koordinat, görüş açısı, dolgu ve etiket hizasını resmi üreticiyle denetle. Tüm 15 tür ana hesapta korundu.
- [Open] Güçlü geometri kontrolü olarak aynı sayıda müdahale eden basit açı eşiğini ve doğrudan gözlemden PCA'yı değerlendir. Sonrasında kural ve kabul ölçütlerini dondur. İkinci mimari ve ayrılmış 120 + 120 eğitim kimliği ile aktarımı, birden çok rastgele çekimi ve bağımsız B1 maliyetini sınamadan genellenebilirlik veya hız üstünlüğü iddia etme. Bu çalışmada CF9/CF30 yeniden ölçülmedi.
