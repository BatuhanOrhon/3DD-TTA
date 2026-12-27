# LION’da 15 bozulma için sabit adım sayısı

**[Run] 27 Aralık 2026 · [İki eğitim panelinde yeni sonuçlar](lion_kaggle_results_20261227.md)** · Bu notun sonunda planlanan N5 ve N8 testleri tamamlandı. Bütün girdilerde tek çizelge uygulandı. Yerel N5'e karşı proksimal N5 PM farkı +0,14 ile +1,44 puan arasında. Aşağıdaki tam test sayımı ayrı tutuldu.

26 Aralık 2026 · [Tüm türler ve başlıklar](evidence/lion_paper_20261226/uniform.csv) · [Eşli farklar](evidence/lion_paper_20261226/paired.csv) · [Tekrar komutları](evidence/lion_paper_20261226/README.md) · [Yeni deney protokolü](lion_paper_protocol_20261226.md#26-aralık-2026--tek-çizelge-için-ikinci-ön-kayıt-r2)

**[User report/Code] Karar.** LION makalesinde her yöntem bütün girdilerde aynı işlem dizisini izler. Background, şiddet 5’teki 15 türden biri olarak 1/15 ağırlıkla kalır. Temiz sonuç ayrıdır. Birincil geliştirme kıyasında hem yerel 3DD-TTA hem proksimal yol **beşer adım**, ikinci kıyasta **sekizer adım** çalışır. Her iki bütçede son karar ve Probability Mean (PM) ayrı puanlanır. Klasik 5/35 ve 8/35 arşivleri özel ayarın etkisini belgelemek için korunur. Yeni N35, bozulma adına göre dallanma ve erken çıkış yok. Bu karar [önceki önerinin](lion_next_tests_20261226.md) 4. bölümündeki deney sırasını ve geçiş ölçütlerindeki 5/35 referansını günceller. [8 Kasım’daki tek çizelge kararını](lion_guidance_uniform_horizon_results_20261108.md) da sürdürür. XYZ çalışmasının protokolü değişmedi.

**[Inference] Sonuç.** Özel 35 adım, sabit adımlı adayın kazanımını bazı karşılaştırmalarda örttü. İki veri kümesinde ortak en güçlü aday hâlâ **Proximal SCD + dört olasılığın eşit ortalaması**. Sabit N5 referansına göre sabit N8 + PM sekiz hücrenin sekizinde pozitif. İki yöntem için de aynı sayıda adım kullanıldığında iki kümede birden üstünlük henüz gösterilmedi.

## 1. İki taraftan da N35 kaldırıldığında ne değişti?

[Run] [8 Kasım, ModelNet40-C, Point-MAE, B128](lion_guidance_uniform_horizon_results_20261108.md), 2.468 nesne × 15 tür, tohum 0. [Özel Background kaydı](lion_guidance_all15_results_20261108.md) ile tek çizelgedeki diğer 14 tür aynı fiziksel tahminleri kullanıyor. Aşağıdaki her hücre tam 37.020 kararı içerir. Fark proksimal PM eksi yerel gradyanlı son karar, yüzde puan.

| Karşılaştırma | Yerel kontrol | Proksimal PM | Net doğru | Fark [%95] |
|---|---:|---:|---:|---:|
| İki yöntemde de özel Background | 5/35 · %63,85 | 8/35 · %65,73 | +694 | +1,875 [1,567, 2,188] |
| Yalnız kontrolde özel Background | 5/35 · %63,85 | N8 · %63,72 | −49 | −0,132 [−0,454, 0,186] |
| İki yöntemde de sabit adım | N5 · %61,45 | N8 · %63,72 | +843 | **+2,277 [1,972, 2,580]** |

[Run] **Yalnız kontrol değişirse** N35 kontrolü N5’e göre Background’da 940 kararı düzeltip 48’ini bozmuş. Toplamdaki 892 fark 2,410 puan [2,274, 2,545]. Aynı N8 adayının eksi farkı bu nedenle artıya dönüyor. Adayın tahminleri değişmiyor.

[Run] **Her iki taraftan da özel çizelge çıkarılırsa** kontrol Background’da 1.508 doğrudan 616’ya (%61,10 → %24,96), proksimal PM 1.498’den 755’e (%60,70 → %30,59) düşüyor. İkinci kayıp 743 karar. Toplam farktaki değişim (892 − 743) / 37.020 × 100 = **+0,402 puan [0,270, 0,530]**. Aynı nesnelerle farkların farkı doğrudan yeniden örneklendi. Bu ayar gerçek Background performansını iki yöntemde de düşürüyor. Uygulama gerekçesi, gerçek bozulma türünü çıkarımda bilmeye gerek kalmaması. Adım sayısı ile başlangıç gürültüsünün etkileri bu sayımda ayrışmıyor.

[Run/Inference] [Diğer başlıkların B32 kayıtlarında](evidence/lion_paper_20261226/history.csv) ModelNet40-C DGCNN’de adayın farkı 5/35’e göre −609, N5’e göre +258 doğru. Kontrolün Background’da 963 az, kalan türlerde 96 fazla doğrusu var. CurveNet için −516 → +435, Background’da 1.102 az, kalan türlerde 151 fazla. Bu örneklerde de Background işareti tersine çevirmeye yetecek büyüklükte. B32’de diğer 14 türün kayıtları da değiştiği için tüm farkı N35’e yükleyemeyiz. PointNeXt’te ModelNet40-C kontrolü N5’e geçerken toplam **65 daha fazla** doğru üretti. Her başlıkta aynı sonuç beklenmemeli.

## 2. İki veri kümesi ve dört başlık

[Run] [14 Kasım tam testinin](fulltest_n5_proximal_n8_results_20261114.md) 240 ZIP’i yeniden açıldı. B32, şiddet 5, tek tohum 0, her türde ModelNet40-C 2.468 ve ScanObjectNN-C 581 nesne. N5 son kararında γ=η=0,01. Proksimal N8’de τ=0,1 ve eşit PM 2/4/6/son. Kırpma p=0,95. İkisi de bütün türlerde sabit. **Fark, adım sayısı ve başlangıç gürültüsü de değişen iki tam yöntemi karşılaştırıyor.** Son sütun N5’e göre PM’nin düzelttiği ve bozduğu kararlar.

| Küme ve model | N5 son % | Proksimal N8 son % | Proksimal N8 PM % | PM − N5, puan [%95] | Düzeltti / bozdu |
|---|---:|---:|---:|---:|---:|
| ModelNet40-C Point-MAE | 61,52 | 62,33 | 63,68 | +2,15 [1,86, 2,45] | 1.707 / 910 |
| ModelNet40-C DGCNN | 63,24 | 63,05 | 63,94 | +0,70 [0,35, 1,03] | 1.882 / 1.624 |
| ModelNet40-C CurveNet | 64,50 | 64,74 | 65,68 | +1,18 [0,79, 1,55] | 1.918 / 1.483 |
| ModelNet40-C PointNeXt | 68,47 | 69,04 | 70,63 | +2,16 [1,79, 2,52] | 2.231 / 1.432 |
| **ModelNet40-C dört model** | **64,43** | **64,79** | **65,98** | **+1,55 [1,34, 1,75]** | 7.738 / 5.449 |
| ScanObjectNN-C Point-MAE | 35,71 | 36,66 | 37,92 | +2,21 [1,61, 2,82] | 345 / 152 |
| ScanObjectNN-C DGCNN | 36,05 | 36,91 | 38,35 | +2,29 [1,53, 3,10] | 570 / 370 |
| ScanObjectNN-C CurveNet | 54,26 | 55,19 | 56,29 | +2,03 [1,34, 2,73] | 466 / 289 |
| ScanObjectNN-C PointNeXt | 48,57 | 49,64 | 50,09 | +1,51 [0,71, 2,31] | 505 / 373 |
| **ScanObjectNN-C dört model** | **43,65** | **44,60** | **45,66** | **+2,01 [1,60, 2,44]** | 1.886 / 1.184 |

[Run] Dört başlığa eşit ağırlık verildi. Bu ortalama tek bir örnekte modellerin tahminlerini birleştirmiyor. %95 aralıklar aynı nesnenin tüm bozulmalarını ve ortalamada dört başlığını bir arada tutan 10.000 eşli bootstrap örneğinden, tohum 20261226. Çoklu kıyas düzeltmesi yok. Aralıklar bu çıkarım tohumuna ve sabit başlıklara koşullu. Önceden görülmüş testteki bu gözlemler keşif amaçlı. Sonuç, yayımlanmış tablonun birebir tekrarını gerektiren bir savı desteklemez.

[Run] N5 sonundan proksimal N8 sonuna geçiş ModelNet40-C’de ortalama +0,356, ScanObjectNN-C’de +0,952 puan. Bunun üzerine **aynı yörüngede PM** sırasıyla +1,190 ve +1,061 puan ekliyor. ModelNet40-C DGCNN’de ilk fark −0,194, ikincisi +0,891 puan. Bu nedenle yalnız proksimal düzeltmeye bağımsız doğruluk artışı atfetmiyoruz. Önerilen her ana hücrede +1 puan eşiğinin altında kalan bu örnek de korunuyor.

[Run] **Background’ı tabloda tutmak kazanımı azaltmıyor.** Dört başlığın ortalamasında Background farkı +3,88 ve +2,62 puan. Diğer 14 tür ortalaması +1,38 [1,16, 1,59] ve +1,97 [1,55, 2,40] puan. Tek tek başlıklarda ModelNet40-C DGCNN Background −0,65 puan [−1,66, 0,36]. Bu 14 tür kesiti yalnız açıklayıcıdır.

[Run] [15 türün tamamı](evidence/lion_paper_20261226/uniform.csv) üzerinden yöntem 120 tür–başlık–küme hücresinde 80 kez önde, 39 kez geride ve bir kez eşit. Dört model ortalamasında ModelNet40-C’de 9/15, ScanObjectNN-C’de 10/15 artış ve Scan’de bir eşitlik var. Impulse +9,27 ve +9,60, Gaussian +4,91 ve +7,44 puan. Shear −2,02 ve −0,60, Distortion −0,74 ve −0,26 puan. Bu gözlemlerle bozulma bazında politika seçilmedi.

## 3. Eşit sayıda adımda kanıt

[Run] ModelNet40-C Point-MAE B128 tek N8, 15 tür. Gradyanlı SCD’nin ayarı γ=0,03 ve η=0,003. [Eşli farklar](evidence/lion_paper_20261226/paired.csv) ve [zamanlar](evidence/lion_paper_20261226/timing.csv).

| Okuma | Gradyanlı SCD | Proksimal SCD | Proksimal eksi gradyan, puan [%95] |
|---|---:|---:|---:|
| Son | %62,572 | %62,245 | −0,327 [−0,570, −0,084] |
| PM | %63,736 | %63,722 | −0,014 [−0,181, 0,154] |
| PM’nin kendi sonuna eklediği | +1,164 puan | +1,478 puan | +0,313 [0,046, 0,578] |
| PM ile ms/girdi | 148,30 | 107,26 | %27,67 kısa |

[Run/Inference] **Proksimal PM eksi gradyanlı son karar +1,151 puan [0,916, 1,386]**, 1.127 düzelen ve 701 bozulan karar. Gradyanlı yola tek başına PM eklemek +1,164 puan verdi. Eşit okuma sayısında proksimal yolun avantajı bu koşuda süre. Gradyanlı son karar süresi PM arşivinden çıkarılamaz. N5 son kararı 80,38 ms/girdi olduğu için proksimal N8 PM ona göre %33,44 daha uzun sürdü. B128 süreleri B1 gecikmesi değildir. [300 bloğun denetimi](evidence/lion_paper_20261226/audit.json) iki N8 kolunda gürültü özetlerini aynı, başlangıç latent özetlerini farklı buldu. Bu süre farkı stil ve denoiser geri yayılımı dahil bütün uygulama değişimini kapsar.

[Run/Open] [32 nesnelik terminal pilotunda](terminal_logit_pilot_results_20261110.md) beşer adımda proksimal son karar −1,04 puan, süre %32,12 kısa. Sekizer adımda −1,88 puan, süre %35,38 kısa. Tekrar denetimlerinde 55/80 başarısızlık var. Bu pilot, iki kümeye taşınmış eşit N5 PM kontrolünü sağlamıyor.

## 4. Sıradaki ölçüm ve karar

[Code/Open] [İkinci ön kayıt](lion_paper_protocol_20261226.md) ve [çalıştırıcı](../scripts/run_lion_paper.py) hazır. 80 + 80 eğitim nesnesi, 15 tür ve temiz, tohum 0/1/2. Aynı z, h, başlangıç gürültüsü ve sınıflandırıcılarla önce Point-MAE, aktarım DGCNN.

1. **Beşer adım.** Yerel 3DD-TTA ve proksimal güncelleme için son karar ve 2/3/4/son PM. En kritik eksik hücre, gradyanlı N5 + PM. Basit okuma değişimi tek başına aynı sonucu verirse doğruluk katkısı PM’ye ait olur.
2. **Sekizer adım.** Aynı dört kıyas 2/4/6/son ile. Düzeltmesiz ve sabit adım, dört son FPS, stil güncel, stil sabit ama türev hesaplı ve sadece yerel türev kontrolleri. Süreler taze kodlamayla B1 ve B16’da ayrı, üç tekrar. Stil türevi kapatılınca kazancın tamamı oluşursa proksimal işlemin bağımsız hız savı bırakılır.
3. **Seçim.** Eski GSD spektral ekinin sabit PM üstündeki tutarlı katkısı [önceki incelemede](lion_next_tests_20261226.md) gösterilmedi. Ekler şimdilik kapalı. İki kümede ortak sonuç veren tek ayar bağımsız geliştirme nesnelerine kilitlenir. Başarı ölçütleri karşılanmazsa makale iddiası daraltılır.

[Run/Open] [A100 isteği](evidence/lion_paper_20261226/uniform_allocation.json) reddedildi. Yeni GPU ölçümü yok. Tabloların tümü kayıtlı tahminlerden, testlerin kod doğrulaması CPU’dan geliyor.
