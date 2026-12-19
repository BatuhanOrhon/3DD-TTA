# ScanObjectNN-C’de kaynak kaybı ve ModelNet40-C’nin yöntem seçimindeki rolü

19 Aralık 2026 · [15 bozulmayı gösteren grafik](evidence/scan_publication_audit_20261219/scan.png) · [Yeniden sayım](evidence/scan_publication_audit_20261219/scan.csv) · [Önceki mekanizma deneyleri](scan_mechanisms_20261219.md)

**[Inference] Yayın kararı.** Elde edilen bulgular, yöntemin sentetik nesnelerden gerçek taramalara güvenilir biçimde aktarıldığı iddiasını desteklemiyor. Scan’deki düşüş tek başına testle eğitimin kanıtı olamaz. İncelenen çıkarım yolunda ModelNet40-C etiketleriyle ağ ağırlığı güncellendiğine rastlamadım. Öte yandan yöntem geliştirilirken bu test sonuçları kullanıldı. Bu nedenle bir makalede ModelNet40-C’yi geliştirme geçmişi olan bir kıyaslama olarak açıklamak, yeni doğrulamayı ayrı tutmak gerekir. Scan’de kaynak geçilse de bu gereklilik sürer.

**[Run] Yeni bulgu.** Son geliştirme pilotunun kapsamı ana sorunun büyük bir bölümünü dışarıda bırakıyor. Mevcut yöntem, 581 test nesnesinde CurveNet ile pilotun kapsadığı 10 türde kaynağın 29 doğru önünde, kalan beşinde 207 doğru gerisinde. Üç modelin birleşik 1.031 net kaybının 581’i sadece üç deformasyonda. Öte yandan 30 adımlı CloudFixer karşısındaki açığın tam yarısı dört gürültü türünde. Kaynağı geçmek ile CloudFixer’a yetişmek iki ayrı araştırma hedefi.

**[Code] İnceleme sınırı.** Denetim dalı `research/scan-publication-audit-20261219`, ortak taban `origin/thesis-integration@91e277e`. Son deney dalı `research/scan-development-20261219@4064e36`, [önceki deney dalının](gsd_scan_20261219.md) bütünleşik sonuçlarından ilerliyor. Son deneyin `knowledge/scan_development_20261219.md`, `knowledge/evidence/scan_development_20261219/` ve `scripts/prepare_scan_development.py` kayıtları incelendi. Bu metin, pilotun puanları açılmadan yapılan geçmiş arşiv denetimidir. Geliştirme verisi hazırlığı ve ön kayıtlar incelendi. Devam eden çalışmanın kısmi çıktılarından sonuç çıkarılmadı. Yeni çıkarım, GPU işlemi, ağırlık seçimi veya yöntem değişikliği yok.

## 1. Hangi yöntem ve hangi kaynak?

[Code] **D**, [güncel tez yöntemidir](current_baseline.md). Dondurulmuş ModelNet40 XYZ difüzyon ağı kullanılır. t80’den sekiz ters güncelleme yapılır. Seçici Chamfer uzaklığına dayalı düzeltme (SCD) iki yönde en yakın eşleşmelerin %95’ini tutar, τ = 0,1. t50’deki dönüş önerisi, 5–30° aralığı ve gözlem yüzeyinin desteği dahil kontrolleri geçerse uygulanır. t20 ve t10’daki SCD öncesi temiz kestirimlerle gerçek t0’ın sınıf olasılıkları eşit ortalanır (PM). GSDTTA yazarlarının yayımladığı ağırlıklar **sınıflandırıcıya** aittir. Burada GSDTTA güncellemesi çalışmadı.

[Code] **CF30**, aynı XYZ önseliyle yerel tek çıktılı CloudFixer. [Yazarın uygulaması](https://github.com/shimazing/CloudFixer/blob/f043e24414fcf4165fdc892abff21215c9989141/adapt.py#L102-L183) gözlemin her noktasına ait yer değiştirmeleri ve tek bir ortak dönüşü Adamax ile optimize eder. Nokta hareketi cezalandırılır. Sınıflandırıcıya gözlemin düzeltilmiş hali gider. [D’nin uygulamasında](../cloudfixer_diffusion.py#L115-L170) sınıflandırıcı ters difüzyonun kestirdiği bulutları görür. İki yöntem aynı ağı kullanıp farklı girdi üretebilir. CF30 ile D, sınıflandırıcı çağrısı veya toplam hesap açısından eşit maliyetli değildir.

[Run] **Birincil Scan karşılaştırması** 581 nesne × 15 bozulma, şiddet 5, model başına 8.715 karar. [GSDTTA yazar ağırlıklarıyla yeniden okuma](gsd_scan_20261219.md) her modeli kendi kaynağıyla eşler. Kaynak bozuk girdiyi yazar ön işlemesiyle görür. Temiz doğruluk ayrıca incelendi. Kasım CF30 ve Aralık D geometrileri tohum 0 ile ayrı koşularda üretildi. 19 Aralık’ta ortak okuyucuda tohum 1, B32 ve son beş nesne dahil. Aşağıdaki farklar yüzde puan, aralıklar nesne düzeyinde eşli %95 bootstrap aralıklarıdır.

| Sınıflandırıcı | Kaynak % | D t0 % | D PM % | CF30 % | D PM − kaynak [%95] |
|---|---:|---:|---:|---:|---:|
| DGCNN | 55,07 | 51,70 | 51,93 | 58,38 | −3,13 [−4,58, −1,72] |
| CurveNet | 53,07 | 50,96 | 51,03 | 57,97 | −2,04 [−3,45, −0,61] |
| PointNeXt | 51,89 | 45,28 | 45,23 | 55,66 | −6,66 [−8,34, −5,01] |
| Üç model | 53,34 | 49,31 | 49,40 | 57,34 | **−3,94 [−5,16, −2,74]** |

[Run] D − CF30 **−7,94 puan [−8,90, −6,97]**. D, Rotation’da %51,98 ile kaynağın 9,87 puan, diğer 14 türde %49,21 ile 3,52 puan altında. Ağırlık değişimi kritik. Aynı yazar kodu ve sabit geometrilerle yerel ağırlıktan yazar ağırlığına geçince D − kaynak DGCNN’de +5,07’den −3,13’e, CurveNet’te +1,56’dan −2,04’e döndü. PointNeXt’te giriş kanalı ve mimari de değişti. [Önceki beş yerel modelde](scan_mechanisms_20261219.md) D %42,86, ham kaynak %45,08, düzeltme çıktısıyla aynı çerçeveye alınan kaynak %45,68 ve CF30 %50,10. O panelde D, DGCNN ve CurveNet’in kaynağını geçiyordu. Dolayısıyla her tarihsel modelin kaybettiği söylenemez.

[Paper/Run] [Wei vd., Tablo 2, s. 7](https://arxiv.org/pdf/2507.18225#page=7) CurveNet kaynağını %53,06 bildiriyor. Yerel %53,07 ve 15 türün 13’ündeki uyum, kaynak düzeyi yakınken de zararın sürdüğünü gösterir. Yayındaki DGCNN %55,72, yerelde %55,07. Background farkı 12,73 puan olduğundan veri ve koşu özdeşliği açık. GSDTTA’nın makale tablosundaki “CloudFixer” ile yerel CF30’u eşit kabul etmedim. [Sürüm ve protokol ayrıntıları](gsd_scan_20261219.md#referansın-anlamı).

## 2. Son pilot neyi ölçebiliyor?

[Run] Bu geriye dönük incelemeden sonra [60 nesnelik pilot ve 120 nesnelik tekrar](scan_development_20261219.md) tamamlandı. Aşağıdaki tarihsel test sayımlarını yeni geliştirme sonuçlarıyla birleştirme.

[Code] 19 Aralık pilotu OBJ_BG eğitim H5’inden her sınıfa dört nesne, toplam 60 nesne seçti. Sınıf başına sekiz ek satır, toplam 120 nesne ayrıldı. Tohumlar 0/1/2, B1 geometri, B32/B28 okuma. Tek müdahale t80’de SCD **sonrası** konum ile aynı indeksli gözlemi yarı yarıya karıştırmak. Bu işlem gözlemden toplam uzaklaşmayı yarıya indiriyor. İleride t50 dönüş kararı da değişebilir. İlk SCD katsayısını yarıya indirmenin etkisini tek başına ölçmüyor. İlk gürültünün sıfırlandığı tek deterministik koşu üç bağımsız çekim sayılmamalı.

[Run] Aşağıdaki satırlar **mevcut 581 test nesnesinin** aynı tür adlarına göre geriye dönük ayrımıdır. 60 eğitim nesnesinin sonucu değildir. Pilot sınıf dengeli, test sınıf sıklığına göre ağırlıklı. Birincil model CurveNet.

| Mevcut testte kapsam | Üç modelde D − kaynak [%95] | Net doğru | CurveNet D − kaynak [%95] | CurveNet net doğru |
|---|---:|---:|---:|---:|
| Pilotun kapsadığı 10 tür | −2,10 [−3,50, −0,72] | −366 | +0,50 [−1,15, +2,19] | +29 |
| Dışarıdaki beş tür | −7,63 [−8,85, −6,40] | −665 | −7,13 [−8,67, −5,61] | −207 |
| 15 tür | −3,94 [−5,16, −2,74] | −1.031 | −2,04 [−3,45, −0,61] | −178 |

[Run] **Üç deformasyon** (FFD, RBF, ters RBF) 5.229 kararda kaynak %72,46 → D %61,35, CF30 %68,56. D 253 hata düzeltti, 834 doğruyu kaybetti. Net −581, yani toplam net kaybın %56,35’i. Bunlar 581 farklı nesne anlamına gelmez. Occlusion ve LiDAR birlikte −84. Bu iki türde kaynak zaten %11 ve %10 civarında. Küçük net düşüşler yüksek başarı anlamına gelmiyor. Pilot dışında kalan beş tür toplam kaybın %64,50’sini oluşturuyor. Yalnız üç deformasyonu kaynak düzeyine getirmek diğer her şey sabitken yine 450 net eksik bırakır.

![Şiddet 5’te D ve CF30’un donmuş kaynağa göre farkları](evidence/scan_publication_audit_20261219/scan.png)

[Run] **Yeni örnekleme kontrolü.** [Ham XYZ eşleşmesi](evidence/scan_publication_audit_20261219/sampling.csv) her nesnenin orijinal H5 satırındaki 2.048 noktayı ve onun 1.024 noktalık temiz girdisini ayırıyor. Kalan her noktanın aynı H5 satırında tam karşılığı var. Temiz alt kümedeki karşılık sayısı iki panelde farklı.

| Bozulma | Kalan nokta | Testte temiz girdide bulunan medyan [min, maks] | 60 nesnelik pilotta |
|---|---:|---:|---:|
| Cutout | 724 | 368 [347, 389] | 724 [724, 724] |
| Density | 649 | 330 [307, 355] | 649 [649, 649] |
| Density Increase | 1.024 | 512 [463, 553] | 510 [484, 538] |

[Inference] Pilot Cutout ve Density için aynı 1.024 noktadan başlıyor. Testte aynı bozulmaların temiz ve bozuk görünümleri farklı alt kümeler içeriyor. Bu nedenle temizden bozuğa kayıp örneklemeyi de yansıtabilir. Aynı bozuk girdide kaynak, D ve CF30 karşılaştırması geçerli. Bu kontrol üç bozulmayla sınırlı. Örnekleme farkının doğruluk etkisini ölçmedik. **Aktarım doğrulamasında** aynı başlangıç alt kümesi ve ayrı başlangıç alt kümeleriyle üretilmiş iki eşli kontrol kullanmak yararlı olur.

## 3. Doğru kararlar nerede kayboluyor?

[Run] 26.145 sınıflandırıcı–nesne–bozulma kararında kaynağın 13.946 doğrusu ve 12.199 yanlışı var. D, doğruların **%23,05’ini bozuyor** (3.215), yanlışların **%17,90’ını düzeltiyor** (2.184). CF30 aynı tabanda %14,25 zarar (1.988) ve %24,86 düzeltme (3.033) veriyor. Oranların paydaları farklı. Net doğru farkı sayılar çıkarılarak bulunur.

| Türler | Kaynak → D → CF30 (%) | D düzeltme / kayıp | CF30 düzeltme / kayıp | CF30’un ek doğrusu |
|---|---|---:|---:|---:|
| Uniform, Gaussian, Impulse, Upsampling | 45,31 → 52,12 → 67,01 | 1.143 / 668 | 1.779 / 266 | 1.038 |
| Kalan 11 tür | 56,26 → 48,41 → 53,82 | 1.041 / 2.547 | 1.254 / 1.722 | 1.038 |

[Run/Inference] Gürültüde D’nin kaynağa katkısı +6,81 puan. CF30 açığının %61,3’ü daha az yanlış düzeltmekten geliyor. Kalan 11 türde kaynak kaybı −7,85 puan. CF30 açığının %79,5’i daha fazla doğru bozmaktan geliyor. **İki gruba aynı müdahale ters etki yapabilir.** Bozulma ismine bakarak farklı yöntem seçmek burada ölçülen görev tanımını değiştirir.

### Arşivdeki aynı kararların izlenmesi

- **Temizde tanınabilen nesneler.** [Yeni sayımda](evidence/scan_publication_audit_20261219/scan.csv) 3.215 kaybın 2.805’inde aynı sınıflandırıcı hem temiz hem bozuk gözlemi doğru tanımıştı. O 13.135 kararda D %21,36, CF30 %12,14 zarar verdi. Üç sınıflandırıcının da temiz görünümü bildiği 402 nesneyle sınırlayınca bile D − kaynak −4,32 [−5,83, −2,84] puan. Temiz karar bu hesapta sadece gruplama amacıyla kullanıldı.
- **Sınıf etkisi.** Sekiz ortak isimli sınıfta (bed, chair, desk, door, sink, sofa, table, toilet) net etki −4,35 [−5,83, −2,95], kalan yedide −3,48 [−5,48, −1,48] puan. Sınıfların 12’sinde net kayıp var. Cabinet −298, shelf −227, desk −158 doğru. Display +278, door +129, bag +64. Her sınıfa eşit ağırlık verilirse kaynak %48,25, D %43,86, CF30 %51,24. Sınıf sıklığı sonucu tek başına açıklamıyor. Ortak ad, nesne geometrisinin veya etiket tanımının eşitliğini garanti etmez.
- **Geç oylama.** Son üç tahminin üçü de 3.215 kaybın 2.538’inde yanlış. Kaybedilenlerin 1.907’sinde CF30 doğru. Bunlar örtüşebilen sayılar. PM, t0’a yalnız 22 net doğru ekledi (+0,08 puan). Bu sayımlar olasılıkları yeniden ağırlıklandırmanın matematiksel üst sınırı değildir. Son üç sınıf kararından birini seçen bir kuralın sınırını gösterir.
- **Dönüş önerisi.** [İki önerinin birlikte reddedildiği 8.005 girdide](gsd_scan_20261219.md#pca-önerisinin-değişebileceği-kararlar) 1.031 net kaybın 993’ü var. Sadece PCA önerisini bozuk gözlemden veya t50’den almak arasında geçiş yapılırsa, ortak retlerde çıktı aynı kalıyorsa ve kalan bütün yanlışlar düzelse bile en fazla %52,81’e erişilir. Bu sınır farklı bir dönüş kuralına uygulanamaz.

### İlk kestirim ve daha sonraki değişiklikler

[Run] [32 nesne, iki yazar modeli, aynı girdiler](evidence/scan_publication_audit_20261219/steps.csv). Aşağıdaki her satır dört gürültü türü dışındaki 11 türde **352** kararı kapsar. Kayıp, bozuk girdi üzerinde başlangıçta doğru olan sınıfın yanlış hâle gelmesi. İlk temiz t80, SCD ve t50 dönüşünden önceki ağ kestirimi. “Geri geldi” son PM’nin tekrar doğru olduğu durumdur.

| Model | t80’de kayıp | PM’de geri geldi | t80 ve PM’de yanlış | t80 doğru, PM yanlış | PM’de toplam kayıp |
|---|---:|---:|---:|---:|---:|
| CurveNet | 55 | 27 | 28 | 9 | 37 |
| DGCNN | 72 | 30 | 42 | 9 | 51 |
| CurveNet, ilk çekim sıfır | 55 | 35 | 20 | 7 | 27 |
| DGCNN, ilk çekim sıfır | 53 | 36 | 17 | 15 | 32 |

[Inference] Olağan başlangıçta son 88 kaybın 70’i ilk temiz kestirimde de yanlış. Ama aynı aşamada bozulan 127 kararın 57’si geri geliyor. **t80 zararı ile son zarar aynı olay değil.** Ara adımlarda başka geçişler olabilir. Başlangıç çekimini sıfırlamak, t80’de ağı yine çalıştırdığı için gözlemi özdeş geçirmez. [Tam 32 nesne kontrolünde](scan_steps_20261219.md) PCA açıkken sıfır çekimin D’ye karşı etkisi CurveNet +2,50 [−3,13, +8,54], DGCNN +5,00 [−2,08, +13,33] puan. PCA kapalı eşli kontrolde SCD’yi kaldırmak sırasıyla −6,46 ve −7,71 puan. SCD bir miktar koruyor. Bu küçük panelde CurveNet’in net yönü 581 nesnelik sonuçtan farklı. 70/88 oranını bütün teste yayamayız.

## 4. ModelNet40-C ile fark hangi aşamada büyüdü?

[Run] [Tarihsel ortak üç mimarideki sayım](evidence/scan_publication_audit_20261219/historical.csv) DGCNN, CurveNet ve PointNeXt’in **eski yerel** ağırlıklarıyla yapılmış koşuları kullanır. İki veri kümesinin sınıfları, sınıflandırıcı ağırlıkları ve nesneleri farklı. Aynı mimari ailelerinin iki alandaki davranışı karşılaştırılabilir. Aşağıdaki sayılar bir önceki bölümün yazar ağırlıklarıyla birleştirilemez.

| Veri ve kapsam | Ham % | Aynı çerçevede kaynak % | D t0 % | D PM % | CF30 % | D PM − çerçeveli kaynak |
|---|---:|---:|---:|---:|---:|---:|
| ModelNet40-C, 15 tür | 62,89 | 66,63 | 73,69 | 74,06 | 74,08 | +7,43 |
| ScanObjectNN-C, 15 tür | 44,65 | 45,87 | 45,41 | 45,54 | 51,14 | −0,33 |
| ModelNet40-C, dört gürültü | 64,91 | 72,68 | 88,62 | 89,11 | 88,32 | +16,42 |
| ScanObjectNN-C, dört gürültü | 35,97 | 37,44 | 49,08 | 50,27 | 59,11 | +12,84 |
| ModelNet40-C, kalan 11 | 62,16 | 64,42 | 68,25 | 68,58 | 68,90 | +4,16 |
| ScanObjectNN-C, kalan 11 | 47,81 | 48,93 | 44,07 | 43,82 | 48,24 | −5,11 |

[Inference] Eski Scan tablosunda ham kaynağa göre +0,89 puan, çerçeveli kaynağa göre −0,33 puan elde edilmesi, referans seçiminin küçük bir kazancın işaretini değiştirebildiğini gösteriyor. Çerçeveli kaynağa karşı iki veri arasındaki kazanç farkı dört gürültüde 3,59 puan. Kalan 11 türde **9,27 puan** ve yön değişiyor. Bütün farkı Scan’de daha düşük mutlak doğruluğa bağlamak yetersiz.

### Geçmiş adımlardan çıkarılabilecekler

1. **Eylül ve Ekim.** [3DD-TTA yeniden üretiminde](reproduction_gap.md) ModelNet40-C Point-MAE kaynak farkı zaten uyarlamadan önce vardı. [Scan’de eski 8 ve yeni 5 şiddeti](papers/3dd_tta.md) ve eski üretim dosyaları bugünkü BFTT3D şiddet 5 koşularıyla karıştırılmamalı. [Ekim’de](gsd_multibackbone_final_findings_20261019.md) GSD esinli spektral yönlendirmenin son tahmini, iki veri ve üç mimaride özgün 3DD-TTA’nın gerisindeydi. O yöntem güncel D’den farklı.
2. **Kasım.** [LION N8 + PM](scan_cause_20261202.md) üç ortak mimaride ham kaynaktan ModelNet’te +3,85, Scan’de +3,59 puan kazandı. XYZ t50’ye geçince kazançlar +11,16 ve +0,89 oldu. Önselin eğitim alanı, temsil ve ters süreç birlikte değişti. [Yüzey kontrolünün geliştirilmesinde](publication_readiness_20261215.md) ModelNet’teki ek kazanım büyük ölçüde Rotation’da toplandı. Bütün ModelNet kaynak kazanımını PCA’ya yazmak hatalı olur.
3. **Aralık’ta farklı önseller.** [Eşlenmiş sekiz sınıfta](scan_gap_20261202.md) t80 bilinen gürültü kestirim MSE’si ModelNet 0,7021, Scan 0,7678. Fark +0,0657 [0,0531, 0,0785]. [Alternatif XYZ ağırlıkları](scan_cause_20261202.md) gürültü kestirimini iyileştirebildi, fakat 128 kararlık DGCNN pilotunda ModelNet40 ağırlığının 42 doğrusuna karşı ShapeNet 33 ve ScanNet 40 verdi. Daha düşük MSE daha yüksek doğruluğu garanti etmiyor.
4. **LION’a geri dönüş.** [Tam Scan Point-MAE](lion_scan_surface_pm_20261202.md) ham %34,08, XYZ t50 %31,62, LION t50 %36,41, eski LION %37,61, CF30 %40,39. [Üç tohumlu 64 nesnede](submit_controls_20261217.md) LION t50’nin XYZ’ye göre kazancı +3,33 puan [1,08, 5,90]. Önceden doğru kararların daha fazla korunması baskın. Tek modeldeki bu sonuç LION’un bütün modellerde daha iyi olduğunu göstermez.
5. **Giriş kontrolleri.** [İki okuyucu](scan_axis_20261204.md) 8.715 bozuk ve 581 temiz girdide aynı XYZ ve etiketleri verdi. [Özgün merkez ve yarıçapa dönüş](scan_native_frame_replay_20261202.md) eski beş modelde CF30 farkını 7,24’ten 6,81 puana indirdi. [Sabit FPS indeksleri](scan_fps_20261219.md) Point-MAE pilotunda D’ye −0,07 puan getirdi. [Gözlem olasılığını eşit katmak](scan_axis_20261204.md) D’yi %42,86’dan %46,65’e taşıdı. Aynı imkânla CF30 %50,27. Bu kontrollerin hiçbiri açığı kapatmadı.
6. **PointDA-10.** [ScanNet hedefinde](pointda_plain_cf_20261202.md) ölçeği düzeltmek başarımı büyük ölçüde değiştirdi. Bu sorun ScanObjectNN-C’de iki yöntemin aynı standartlaştırılmış girdiyi gördüğü durumda gösterilmedi. ScanNet ve ScanObjectNN ayrı görevlerdir. [Bazı sahneler ortaktır](scannet_scanobjectnn_pipeline_20261202.md). İki doğal alan yönündeki küçük ve zıt işaretli farklar bağımsız gerçek tarama başarısı sayılamaz.

**[Inference] En güçlü çalışma hipotezi.** CAD verisinde öğrenilen XYZ önselinin gerçek, eksik veya çevre noktaları içeren taramalardaki tahmin hatası, üretilen bulutu doğrudan sınıflandıran D’de bazı ayırt edici yapıları değiştiriyor olabilir. CF30 gözleme bağlı kalmayı daha doğrudan teşvik eder. Aynı önselle farklı sonuç alınması, önselin eğitim alanına ek olarak düzeltme biçiminin ve sınıflandırıcı hassasiyetinin önemli olduğunu düşündürür. Arşivler belirli bir yüzeyin silindiğini veya nedenlerin bağımsız yüzde paylarını göstermiyor.

## 5. ModelNet40-C test verisi nerede kullanıldı?

### Ağ ağırlıkları ve çıkarım

[Code] Son tam ModelNet koşusunun [yürütücüsü](../scripts/submit_full.py#L138-L208) başlangıç ve bitişte dondurulmuş model durumlarını karşılaştırıyor. [Veri hazırlığı](../scripts/run_publication_tests.py#L125-L156) etiketi kimlik kontrolünde okuyor. [D ve CF30 hesabı](../scripts/submit_full.py#L42-L69) sınıf doğruluğunu girdi olarak almıyor. [D örneklemesi](../cloudfixer_diffusion.py#L82-L170) gradyan hesabı kapalı çalışıyor. [Doğruluk hesabı](../scripts/report_submit_full.py#L17-L56) kayıtlı tahminleri sonradan etiketle karşılaştırıyor. [Scan yeniden okumasında](../scripts/scan_gsd_readouts.py#L100-L184) da kaynak, CF30 ve D aynı donmuş başlıklarla puanlanıyor.

[Inference/Open] Bu yollarda test etiketiyle ağırlık güncellemesi veya doğru sınıfa bakarak örnek başına dal seçimi görmedim. Bu kontroller dışarıdan alınan ağırlıkların eğitim geçmişini tek başına doğrulayamaz. Test anında etiketsiz nokta bulutunu işlemek, etikete göre deney sonucunu seçmek ve ağ parametresi eğitmek üç farklı işlemdir.

### Dış difüzyon ağı

[Paper/Code] [CloudFixer, §5.1](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/04603.pdf#page=8) ve [Ek G, s. 5](https://www.ecva.net/papers/eccv_2024/papers/04603-supp.pdf#page=5) kaynak alanında ön eğitimi anlatır. [12 Kasım denetimini](cloudfixer_denoiser_transfer_audit_20261112.md) yazarın `f043e24` sürümünde yeniden kontrol ettim.

- [Eğitim komutu](https://github.com/shimazing/CloudFixer/blob/f043e24414fcf4165fdc892abff21215c9989141/scripts/train_dm.sh#L9-L33) temiz ModelNet40 H5 dizinini seçiyor. [Veri okuyucu](https://github.com/shimazing/CloudFixer/blob/f043e24414fcf4165fdc892abff21215c9989141/datasets/dataloader.py#L112-L142) bölüm adına göre dosya açıyor. [Eğitim ve doğrulama yükleyicileri](https://github.com/shimazing/CloudFixer/blob/f043e24414fcf4165fdc892abff21215c9989141/train_dm.py#L184-L213) sırasıyla `train` ve **temiz `test`** kullanıyor.
- [Doğrulama hesabı](https://github.com/shimazing/CloudFixer/blob/f043e24414fcf4165fdc892abff21215c9989141/train_dm.py#L143-L169) koordinatlarla ve gradyan hesabı kapalı yürütülüyor. [Kayıt mantığı](https://github.com/shimazing/CloudFixer/blob/f043e24414fcf4165fdc892abff21215c9989141/train_dm.py#L309-L406) düşük doğrulama kaybıyla (NLL) en iyi durumu ve ayrıca son durumu kaydediyor. [ModelNet40-C üreticisi](https://github.com/jiachens/ModelNet40-C/blob/fad786c430c007cfbb7b4fe90ed1c9873d960921/data/generate_c.py#L329-L365) de test nesnelerinden başlıyor. Dolayısıyla yayımlanmış reçetede temiz nesne düzeyinde seçim riski var.
- [ModelNet](../scripts/run_publication_tests.py#L61-L87) ve [Scan](../scripts/run_scan_t50.py#L206-L218) için aynı ModelNet40 önseli kullanıldı. [İki yapılandırmadaki](../cfgs/submit_full.json) [önsel durum özeti](../cfgs/submit_scan.json) `3e668471…7038427`. Dağıtılan ağırlığın hangi epoch’tan ve hangi kaydetme kuralından geldiği doğrulanmadı. Bu reçete, bozuk test verisiyle gradyan eğitimi yapıldığını göstermez. Ortak önsel D ve CF30’u farklı ölçüde etkileyebilir.

### Bu projede araştırmacının yöntem seçimi

[Run/Code] **Belgelenmiş risk burada.** [1 Ekim tam test taraması](findings_log.md#2026-10-01---full-modelnet40-c-screen-spectral-candidates-do-not-improve) GSD esinli seçenekleri ModelNet40-C’de karşılaştırdı. [11 Ekim yörünge çalışması](gsd_trajectory_implementation_20261011.md) tam veri üzerinde son tahmin, entropi ve olasılık ortalamasını karşılaştırdı. [Kasım’daki Rotation ve Background incelemeleri](cloudfixer_rotation_refocus_20261122.md) yöntemin yönünü etkiledi. [29–30 Kasım taraması](surface_grid_pilot_20261129.md) 64 nesne ve altı bozulmada 54 geometri × 204 okuma kuralı = 11.016 bileşimi değerlendirdi. [Kod](../scripts/analyze_surface_grid.py#L128-L190) adayları etiketle hesaplanan doğru sayısına göre sıralıyor. Bu, 11.016 kez ağ eğitimi anlamına gelmez.

[Run] O taramanın kazananı N6/K100/t50 geliştirmede +1,24 puan, kendi 96 ayrık nesnesinde 15 tür ve iki tohumda −0,38 [−1,17, +0,39] puan verdi. Korunan D, taramanın kazananı değildi. Kapsam ve tohumlar da değiştiği için iki sayı arasındaki farkı salt aşırı uyuma atfetmek doğru olmaz. [Point2Vec tam veri karşılaştırmasında](point2vec_full_candidates_20261130.md) t60’ın +0,19 puanlık farkı da t50’nin yerine geçmedi. Bir adayın reddi bile son seçimi bilgilendirir.

[Inference] Test etiketleri çıkarım kuralında kullanılmasa bile sonuçlara tekrar bakış yöntem geliştirmesine bilgi aktarır. [Zhao vd., ICML 2023, §4.2](https://proceedings.mlr.press/v202/zhao23d/zhao23d.pdf#page=4) TTA’da model seçiminin zorluğunu ayrıca tartışır. Bizim çalışmada riskin kanıtı doğrudan deney geçmişidir. Sonraki arşiv tekrarları veya tohum değişikliği geçmiş seçimi geri alamaz.

### Kazanç özellikle pilotta kullanılan nesnelerde mi?

[Run] [18 Aralık tam testinin](submit_controls_20261217.md) 390 bloğunu yeniden saydım. 2.468 nesne × 15 tür × 3 model, aynı B96, şiddet 5 ve tohum 0. [Dokuz özel listenin birleşimi](evidence/scan_publication_audit_20261219/audit.py) 1.168 nesne içeriyor. Bu listelerin dışında 1.300 nesne var. Hesap **D − CF30**. Bu arşivde aynı koşuda kaynak kolu yok.

| Sınıflandırıcı | Tüm nesneler | Listelerde | Listelerin dışında | İçerisi − dışarısı [%95] |
|---|---:|---:|---:|---:|
| Point-MAE | +3,53 | +3,66 | +3,41 | +0,25 [−0,73, +1,23] |
| Point2Vec | −0,91 | −0,97 | −0,85 | −0,12 [−0,86, +0,65] |
| DGCNN | +0,64 | +0,68 | +0,60 | +0,08 [−0,73, +0,91] |
| Ortalama | **+1,09** | **+1,12** | **+1,05** | **+0,07 [−0,54, +0,68]** |

[Inference] İşaret her modelde iki grupta da aynı. Bu sınırlı listelerdeki nesnelere özgü büyük bir katkı görünmüyor. Bu, iki grubun istatistiksel eşdeğerliğini göstermez. **1.300 nesne de daha önceki tam testlerde görüldü.** Burada ölçemediğimiz risk, bütün kıyaslamaya özgü bozulma türlerine, şiddete ve sınıflandırıcılara uyum. Sonuçları test kaçağı olmadığına ilişkin kanıt diye kullanmamalıyız.

[Run] [Önceki eşli sonuçta](evidence/submit_controls_20261217/full_s0_paired.csv) Point-MAE hariç iki modelde D − CF30 −0,13 [−0,45, +0,18] puan. Üç modelde D − CF10 +6,43, D − F +0,015 [−0,027, +0,058] puan. F gözlemden PCA öneriyor. CF30’un ölçülen süresi D’nin 2,71–2,96 katı. Bu sürüm için desteklenen iddia, belirli donmuş modellerde ölçülen süre ve doğruluk dengesiyle sınırlı. CF30’a genel üstünlük veya t50’den öneri almanın zorunlu olduğu gösterilmedi.

## 6. Gönderim öncesi karar ve deney sırası

[Inference/Plan] Aşağıdaki öneri [mevcut P1–P5 sırasını](plans/submission_20261218.md) ayrıntılandırır. Yeni doğrulama bölmesi açılmadan önce başarı ölçütlerini ve elenecek adayları belirle.

1. **Pilotun kayıtlı ölçütünü koru.** 60 nesnede üç tohum tamamlanıp doğrulanınca CurveNet’te ilk hareketi yarıya indirmenin D’ye göre etkisi, temiz zarar ve dört gürültü sonucu birlikte yorumlanmalı. 120 ayrılmış satırı seçenekler arasında seçimde kullanma. Bunlar sınıflandırıcı eğitimiyle çakışabilir. Ham eğitim ve test listelerinin 230 sahnesi ortak ve H5 satırları sahnelere bağlanmamış. Ayrılmış H5 satırları geliştirme içi kontrol sağlar. Bağımsız test statüsü sağlamaz.
2. **En yüksek öncelik üç deformasyon.** Başka eğitim nesnelerinde, sabit [FFD ve iki RBF dönüşümüyle](../datasets_mate/create_corrupted_dataset.py#L569-L587) mekanizma kontrolü kur. Parametreleri ve üretici sürümünü önce kilitle. Aynı taramadan alternatif nokta örneklemeleri ekle. Bozulma üreticisinin BFTT3D ile birebir eşliği gösterilmedikçe sonucu geliştirme deneyi olarak etiketle. Occlusion ve LiDAR’ı güvenilir geometriyle üretemiyorsan ayrı, açık kapsam olarak tut.
3. **Tek değişkenle yanlışlanabilir hipotez.** Aynı önsel, nokta dizisi, rastgele çekim, N8/K80, SCD ve sınıflandırıcılarla D ve ilk adım müdahalesini karşılaştır. t80 öncesi ve sonrası, t50, t0 ve PM’de doğru → yanlış ve yanlış → doğru say. Dönüş kararlarının değiştiği nesneleri ayrı göster. Erken koruma artıp son zarar azalmıyorsa yalnız ilk adımı küçültmek yetersizdir. Son zarar azalırken gürültü düzeltmeleri kayboluyorsa tek kuralın genel faydası desteklenmez. İlk adım işe yaramazsa aynı önselle t80 başlangıç şiddeti ve gözlemden toplam sapma sınırını ayrı ayrı sına. Sınıf, gerçek bozulma adı ve test etiketini kullanarak yönlendirme yapma.
4. **Genelleme için yeni değerlendirme.** Sürüm, veri ve ağırlık özetleri, normalizasyon, PCA, PM, tohumlar, batch, birincil ölçüt ve durdurma kuralı tek manifestte sabitlenmeli. Birincil etki aday − aynı kaynak, ayrı karşılaştırmalar aday − D ve aday − CF30. Temiz zarar, her model ve bozulma, örnek süresi, bellek ve çağrı sayısını raporla. 0/1/2 tohumlarını eşleştir, hem ayrı sonuçlarını hem ortalamayı ver. Belirsizliği nesne düzeyinde, sahne kimliği varsa sahne düzeyinde hesapla. Yeni gerçek tarama iddiası için yöntem tasarımında açılmamış, sınıflandırıcı/önsel ve sahne çakışması denetlenmiş bir test bölmesi gerekir. Gerekirse yeni bir bölmede kaynak modeli yeniden eğit ve doğrulamayla testi baştan ayır.
5. **Harici kontrolleri en son aç.** Dört eksik PointDA yönü ek aktarım sorularına yarar. Bu dört yönün hedefleri ModelNet ve ShapeNet olduğu için yeni gerçek tarama testi yerine geçmezler. Temel ağırlıkları ve sınıf eşleşmesini doğrula. ModelNet40-C ve ScanObjectNN-C’de dondurulmuş sürümün tekrarlarını tam raporla. Tohumları değiştirmek ModelNet40-C’yi yeniden bağımsız bir teste dönüştürmez. Eğitim kökeni kritikse D ve CF30’u yalnız eğitimden ayrılmış doğrulama nesneleriyle seçilmiş ortak önselle de karşılaştır.

**[Inference] İddia sınırı.** Yeni veride kaynak üstü etki tekrarlanmazsa “genel 3B dayanıklılık artışı” iddiasını bırakırım. Daha dar bir makale, sentetik nesnelerdeki hız–doğruluk dengesi ile gerçek taramalardaki olumsuz aktarımın ölçümü üzerine kurulabilir. Bunun için de eşleştirilmiş maliyet, yeni bağımsız veri, bileşen ayrımı ve olumsuz sonuçların görünür raporlanması önemli. Tek veri kümesindeki kayıp otomatik bir yayın yasağı değildir.

### Taslak veri kullanımı beyanı

> Sunulan XYZ yönteminde önceden eğitilmiş sınıflandırıcı ve difüzyon ağının parametreleri çıkarım sırasında sabit tutuldu. Örnek başına uyarlama sınıf etiketi kullanmadı. ModelNet40-C üzerinde önceki deneylerin etiketli toplu sonuçları yöntem geliştirmesini ve aday seçimini etkiledi. ScanObjectNN-C sonuçları da aktarım sorununu incelemek ve sonraki deneyleri tasarlamak için kullanıldı. Bu kıyaslamaları bağımsız doğrulama olarak yorumlamıyoruz. CloudFixer’ın yayımlanmış eğitim kodu, temiz ModelNet40 test bölümündeki etiketsiz doğrulama kaybını checkpoint seçiminde kullanır. Kullandığımız dağıtılmış ağırlığın seçim geçmişi ayrıca doğrulanamadı.

## 7. Kanıtlar ve yeniden üretim

[Run/Code] Hesap yerel CPU’da yapıldı. [Yeniden sayım kodu](evidence/scan_publication_audit_20261219/audit.py) yedi sonuç ZIP’inin SHA-256 değerini ilgili makbuzlarla karşılaştırıyor. [Örnekleme kodu](evidence/scan_publication_audit_20261219/sampling.py) iki girdi ZIP’ini ve iki H5 dosyasını özetleriyle doğruluyor. Yeni sonuçlar [Scan](evidence/scan_publication_audit_20261219/scan.csv), [32 nesnenin geçişleri](evidence/scan_publication_audit_20261219/steps.csv), [ModelNet](evidence/scan_publication_audit_20261219/modelnet.csv), [tarihsel ortak mimariler](evidence/scan_publication_audit_20261219/historical.csv) ve [örnekleme](evidence/scan_publication_audit_20261219/sampling.csv) tablolarında. Tarihsel karşılaştırma mevcut [doğrulanmış sayımlardan](evidence/scan_gap_20261202/archive_counts.json) türetilmiştir. Bu denetim eski kampanyaların bütün ham arşivlerini baştan doğrulamıyor.

| Konum ve sürüm | Ham arşivler |
|---|---|
| `transfer-validity-20261219`, `c6736050` | `result/scanobjectnn_c/scan_gsd_source_20261219/20261219T105400Z_scan_gsd_source_{curvenet,dgcnn,pointnext}.zip` |
| Aynı ağaç, `28d34b2d`, `4fb46efc`, `a18d6cd8` | `result/scanobjectnn_c/scan_steps_20261219/20261219T111400Z_scan_steps.zip`, `result/scanobjectnn_c/scan_steps_extra_20261219/20261219T115700Z_scan_steps_extra.zip`, `result/scanobjectnn_c/scan_steps_zero_20261219/20261219T120900Z_scan_steps_zero.zip` |
| `submit-controls-20261217`, `ce4e1a22` | `result/modelnet40_c/submit_controls_20261217/20261217T215645Z_full_s0.zip` |
| `cloudfixer-scan-five-heads-20261128` ve `scan-development-20261219`, hazırlık `b7dcc70` | `result/preparation/cloudfixer_scan_five_20261128/inputs.zip` ve `result/preparation/scan_development_20261219/` altında `pilot.zip`, `sources/{training,test}_objectdataset.h5` |

[Code] ModelNet liste birleşimi [iki 128’lik dönüş paneli](../cfgs/cloudfixer_output_rotation.json), [512 yüzey nesnesi](../cfgs/cloudfixer_surface512.json), [64 geliştirme ve 96 kontrol](../cfgs/surface_grid_joint_20261129.json), [128 PM kontrolü](evidence/surface_grid_20261129/weight_selection.json), [iki 64’lük yayın paneli](../scripts/publication_protocol.py#L30-L36) ve [64 eksen örneğinden](../cfgs/submit_axis.json) oluşuyor. Örtüşmeler yalnız bir kez sayıldı. Bu seçim geçmiş kullanımın tümünü kapsamaz. 32 nesneli Scan paneli için seçim tohumu 20261202, çekimler nesne kimliğiyle sabit. Adım denetimi B1 üretim ve B32 sınıflandırma kullanır.

[Run] %95 aralıklar 10.000 yüzdelik bootstrap çekimiyle hesaplandı. Aynı nesnenin bütün modelleri ve bozulmaları birlikte çekildi. ModelNet liste grupları bağımsız çekildi. Tohum 20261219, ModelNet alt gruplarında 20261220 ve 20261221. Aralıklar veri, model, üretilmiş geometri ve seçilen deneylerle koşulludur. Çoklu keşifsel incelemeyi, yeni tohumları veya sahne bağımlılığını kapsamaz. Önceki B96 [batch duyarlılık hesabı](evidence/submit_controls_20261217/full_s0_paired.csv) tam panelde ayrıca mevcut. Listelerin içinde ve dışında aynı batch’e düşen nesneler bulunabilir. Yuvarlamalar ham sayılardan ayrı yapıldı.

Proje kökünden, `W` yerel deney ağaçlarının üst dizini olmak üzere aşağıdaki komutlar türetilmiş dosyaları yeniden üretir. Python 3.11, NumPy 2.4.6, PyTorch 2.15.0, SciPy 1.17.1, h5py 3.16.0 ve Matplotlib 3.11.2 kullanıldı.

```bash
ev=knowledge/evidence/scan_publication_audit_20261219
python "$ev/audit.py" "$W/transfer-validity-20261219" "$W/submit-controls-20261217"
python "$ev/sampling.py" \
  "$W/cloudfixer-scan-five-heads-20261128/result/preparation/cloudfixer_scan_five_20261128/inputs.zip" \
  "$W/scan-development-20261219/result/preparation/scan_development_20261219"
python "$ev/plot.py"
```

[Code/Run] İkinci çalıştırmada beş CSV ve grafiğin SHA-256 değerleri aynı kaldı. GSDTTA yazar sınıflandırıcılarında t0, PM, kaynak ve CF30 için yayımlanmış bozulma tablolarıyla ve ModelNet40-C üç modelin tüm nesne toplamlarıyla eşleşme doğrulandı. Dört ilgili test dosyasında 20 CPU testi ve üç yeni betiğin Ruff denetimi geçti. Birleştirme kapsamı yalnız bu rapor, özet tablolar, yeniden sayım kodu, grafik ve knowledge bağlantılarıdır. Ham veriler, ağırlıklar, yürütücüler ve başka dalın devam eden çalışması dahil edilmedi.
