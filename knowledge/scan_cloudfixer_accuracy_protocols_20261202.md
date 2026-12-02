# ScanObjectNN-C’de CloudFixer doğruluğu hangi referansla ölçüldü?

[Run/Code, 2 Aralık 2026] 28 Kasım değerlendirmesi tek bir plain CloudFixer düzeltmesi ve iki uyarlamasız kontrol kaydetti. `source_raw` her sınıflandırıcının normal giriş yoluna ham taramayı verir. `source_cf_frame` aynı gözlemi merkezleyip birim yarıçapa ölçekler, difüzyon uygulamaz. `cloudfixer_plain` aynı sınıflandırıcı çerçevesinde düzeltilmiş bulutu verir. Her durum için top-1 doğru sayısı aynı ID ve etikete karşı hesaplanır. t50 de sınıflandırmadan önce aynı birim yarıçap çerçevesine döner. [Scan koşucusu](../scripts/run_cloudfixer_scan.py) · [t50 sınıflandırıcı çerçevesi](../scripts/run_scan_t50.py) · [İlk deneyin üç sütunu](cloudfixer_scan_20261128.md#beş-modelin-tam-test-sonucu)

## Tam arşivden yeniden sayım

[Run] Kaynak f380db3. BFTT3D main_split, şiddet 5, seed 0, beş model × 15 bozulma × 581 nesne. Clean ayrı. Plain CF ZIP (844858ba) ve t50 ZIP (1450012b) yeniden açıldı. Blok, ID, etiket, SHA-256 ve kararları denetleyen eski betiğin çıktısı 2 Aralık'taki arşiv sayımıyla bayt bayt aynı. Sonuçlar iki farklı referansla aşağıdaki gibidir. Farklar yuvarlamadan önce doğru sayılarından alınmıştır. [Sayımlar ve iki metrik](evidence/scan_cf_counting_20261202/summary.json) · [Ham arşiv denetim kodu](evidence/scan_gap_20261202/archive_probe.py)

| Aynı 43.575 kararda referans | Referans doğruluğu | Plain CF doğruluğu | t50 + PM doğruluğu | CF − referans | t50 − referans | CF − t50 |
|---|---:|---:|---:|---:|---:|---:|
| Ham kaynak | %45,08 | %50,10 | %42,86 | +5,02 puan | −2,21 puan | +7,24 puan |
| Yalnız koordinat dönüşümü | %45,68 | %50,10 | %42,86 | +4,42 puan | −2,82 puan | +7,24 puan |

[Run] Ham/çerçeve/CF/t50 doğru sayıları 19.642 / 19.906 / 21.830 / 18.677. Nokta bulutu yöntemlerinin farkı 3.153 doğru. Her bozulmada eşit sayıda nesne olduğundan 15 bozulmanın eşit ortalaması ve tüm kararların top-1 oranı aynı. Sınıflara eşit ağırlık veren makro recall ayrıca hesaplanınca CF %45,27 ve t50 %38,33, fark +6,94 puan. t50'de geç PM yerine t0 kullanılırsa %42,85 (18.674 doğru) ve CF farkı +7,24 puan. Üç ortak mimaride (DGCNN, CurveNet, PointNeXt) CF−t50 ModelNet40-C'de +0,02, ScanObjectNN-C'de +5,60 puan. Kaynağa göre t50 kazancı ham referansla +11,16 / +0,89 puan, çerçeve referansıyla +7,43 / −0,33 puan. Referans seçimi iki alandaki kazançların büyüklüğünü değiştiriyor.

[Code/Run] Scan koşusunda belgelenmiş farklı bir hata CurveNet'in son tek örnekli batch’inde eksensiz `squeeze` kullanması. Yalnız bu durumda aynı nesne iki kez okunur, çıktılar eşleşince ilk tahmin bir kez sayılır. 581/581 nesne tamamlanır. Point2Vec ve diğer dört başlık için farklı yazılım ortamları kullanıldı. CF ve t50 her başlığın aynı dondurulmuş ağırlığı ve kendi giriş işlemesiyle karşılaştırıldı. ModelNet40-C/Point2Vec'te resmî ikinci vote1 forward ayrıca kaydedilmişti (%77,11 ve plain %77,24). Scan tam testinde CF sütunu bir kez düzeltilmiş geometriyi ve plain top-1'i kullanır. 1.769 nesneli PointDA-10 ScanNet'teki 861×6 → 2.048×6 önbellek hatası da farklı bir deneydir. [Tek örnek düzeltmesi](../scripts/run_cloudfixer_scan.py#L241-L253) · [ModelNet40-C vote1 kaydı](cloudfixer_ab_detailed_tests_results_20261121.md) · [ScanNet dosya biçimi ve sınıf dağılımı](pointda10_scannet_t50_20261201.md)

## Düzeltilmiş girdilerin gerçek boyutunu geri verince ne değişiyor?

[Run] Aynı dondurulmuş DGCNN'e iki yöntemin düzeltilmiş geometrileri iki fiziksel çerçevede verildi. Birim çerçevede arşivdeki normalizasyon korunur. İkinci okumada her geometri özgün bozuk nesnenin yarıçapıyla çarpılır ve merkezi geri eklenir. FPS, ağ, sınıf sırası ve her yöntem için karar kuralı aynı kalır. Bu, sınıflandırıcıya yeni girdiler ürettiği için yüzdeleri yeni baştan ölçer. [Örnek başına ölçümler](evidence/scan_cf_counting_20261202/paired_frames.csv) · [Çalıştırma kodu](evidence/scan_cf_counting_20261202/check_frame.py)

| DGCNN’de doğru /128 | Impulse | Rotation | Gaussian | LiDAR | Toplam |
|---|---:|---:|---:|---:|---:|
| CF, birim yarıçap | 20 | 14 | 15 | 3 | 52 |
| t50, birim yarıçap | 15 | 11 | 13 | 3 | 42 |
| CF, özgün yarıçap ve merkez | 13 | 11 | 21 | 2 | 47 |
| t50, özgün yarıçap ve merkez | 11 | 10 | 20 | 5 | 46 |

[Run/Inference] Dört bozulma önceden tanı için seçilmişti, her birinde aynı 32 özgün nesne var. CF'nin tarihsel L4 geometrisi kullanıldı. t50, önceki sabit yerel çekimde yeniden üretilen geometridir. Yeni yerel CF kontrolünün birim yarıçaptaki 128 tahmini önceden kaydedilen yerel kontrole eşit. CF−t50 farkı birim yarıçapta +7,81 puandan özgün çerçevede +0,78 puana indi. Eşli değişim −7,03 puan (%95 özgün nesne bootstrap aralığı −13,28 ile −1,56, 10.000 çekim). CF beş doğru kaybetti ve t50 dört doğru kazandı. İyileşmenin yönü bozulmaya bağlı. Ayrı bir kontrolde her iki yöntemin yerel olarak erişilebilen orijinal GPU geometrilerini kullandık. Bütün 15 bozulmada ilk dört nesnenin 60 kararında iki yöntemin birim çerçevedeki top-1'i de özgün GPU ile 60/60 eşleşti. Çerçeve değişiminde CF 7’den 9’a, t50 8’den 10’a çıktı. Aradaki fark aynı kaldı. Bu dört kimlik temsilî bir örneklem değildir. [Özgün GPU geometrileriyle kontrol](evidence/scan_cf_counting_20261202/native_smoke.csv)

[Inference/Open] Yalnız referans değiştirmek tam test farkını açıklamıyor. Merkez ve yarıçapı gerçekten değiştirmek DGCNN'de bazı bozulmalarda farkı etkileyebiliyor. Bunun beş modelin ortalamasındaki payı ölçülmedi. Point2Vec zaten birim yarıçapa ölçekliyor ve 8.715 ham/çerçeve kararının tamamı aynı. Scan CurveNet FPS'den önce yeniden merkezliyor ve kendi en büyük mutlak koordinatına bölüyor. Pozitif tek biçimli ölçek ve kayma iki yolda da tam aritmetikte giderilir. Sayısal yuvarlama ve eşit mesafeli noktaların seçimi farklı olabilir. DGCNN ve Point-MAE fiziksel ölçeğe duyarlı olabilir. PointNeXt’in yükseklik özelliği kendi normalizasyonundan önce hesaplanır. Bu yüzden DGCNN sonucu tüm başlıklara aktarılmamalı. Ayırt edici tam kontrol, orijinal geometri bloklarını iki çerçevede aynı sınıflandırıcılardan geçirip düzelen ve bozulan kararları nesne bazında saymaktır. [Başlıklara özgü kod](../scripts/eval_multibackbone_source.py#L248-L271)

Tekrarlama için önceki arşiv yolları ve SHA-256 kimlikleri [2 Aralık protokolünde](scan_gap_20261202.md#tekrarlama-ve-doğrulama-kaydı). Yerel hazırlık `result/preparation/scan_cf_counting_20261202/recount.json`. İlk panel arşivdeki CF geometrisini yerel CPU'da sınıflandırır ve önceki aynı çekimin t50 kararlarını kullanır. Dört nesneli kontrol her iki yöntemin orijinal GPU geometrilerini yerel CPU'da sınıflandırır. Yeni difüzyon koşusu yok. Sabit CPU Torch iş parçacığı 4, nesne-bootstrap seed 20261202, sonuçlar gözlenen tek üretim çekimine koşullu.

```bash
ev=knowledge/evidence/scan_cf_counting_20261202
python "$ev/check_frame.py" --assets "$inputs_zip" --plain "$plain_zip" --output "$new_panel_csv"
python "$ev/check_frame.py" --assets "$inputs_zip" --plain "$plain_zip" --native-t50 "$t50_zip" --output "$new_smoke_csv"
python "$ev/summarize.py"
```
