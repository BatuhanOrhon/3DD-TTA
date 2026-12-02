# LION, difüzyon eğitim alanı ve Scan sınıflandırıcıları

## Aynı sınıflandırıcı ailelerinde eski ve yeni uyarlama kazancı

[Run] 14 Kasım tam LION taramasındaki DGCNN, CurveNet ve PointNeXt ile t50 / plain CloudFixer tam testindeki ortak üç mimari. Her veri kümesi içinde sabit kaynak ağırlıkları, tüm 15 bozulma, şiddet 5, seed 0. ModelNet40-C'de 2.468, ScanObjectNN-C'de 581 özgün nesne. Ham referans doğrulukları son CloudFixer arşivinden alınmıştır. Tarihsel batch boyutları ve rastgele sayı akışları değişir. Veri kümeleri arasında sınıf sayısı ve sınıflandırıcı ağırlıkları değişir. [LION N5/N8 kayıtları](fulltest_n5_proximal_n8_results_20261114.md) · [Tam testlerde ham kaynak ve iki XYZ yöntemi](evidence/scan_gap_20261202/archive_counts.json)

| Yöntem | ModelNet40-C doğruluk | Ham modele katkı | ScanObjectNN-C doğruluk | Ham modele katkı |
|---|---:|---:|---:|---:|
| Ham sınıflandırıcı | %62,89 | — | %44,65 | — |
| LION N5 terminal | %65,41 | +2,51 | %46,30 | +1,64 |
| LION N8 + PM | %66,75 | +3,85 | %48,24 | +3,59 |
| Güncel XYZ t50 + PM | %74,06 | +11,16 | %45,54 | +0,89 |
| Plain CloudFixer | %74,08 | +11,18 | %51,14 | +6,49 |

[Inference] LION'da mutlak doğruluk da Scan'de düşük. Buna karşılık N8 ile ham sınıflandırıcıdan kazanılan doğruluk iki alanda yalnız 0,26 puan ayrılıyor. Güncel yöntemde aynı kazanç farkı 10,27 puan. Güncel yöntem LION N8'e göre ModelNet'te +7,31, Scan'de −2,70 puan. Bu gözlem iki bütün yöntemin karşılaştırması. Eski yöntem ShapeNetCore all55 LION VAE/latent difüzyonu, özgün kodlanmış stil ve 2/4/6/8 okumaları ile çalışıyor. Güncel yöntem XYZ nokta uzayında gürültülenmiş gözlemden başlıyor ve t20/t10/t0 okumalarını birleştiriyor. Yalnız eğitim kümesinin LION farkını yarattığı bu sayılardan belirlenemez. [LION ağırlığı ve eğitim alanı](cloudfixer_scannet_scanobjectnn_lion_provenance_20261122.md)

## Algoritma sabitken eğitim ağırlığı değiştiğinde

[Code] Resmî 40 sınıflı checkpoint temiz ModelNet40 eğitim bölümünde eğitildi. ModelNet40-C ve ScanObjectNN-C bizim bozulmuş değerlendirme kümelerimiz. Plain CloudFixer ve güncel t50 koşusunda aynı ModelNet40 ağırlığı kullanıldı. Resmî ayrı PointDA-10 ModelNet ve ShapeNet eğitimleri farklı veri kapsamlarına ve epoch bütçelerine sahip. PointDA ScanNet gerçek taramalarda eğitildi. ScanNet, ScanObjectNN ile veri kökeni paylaşabildiği için bu son kontrol bağımsız genelleme skoru olarak kullanılamaz. [Yazarın eğitim reçeteleri](https://github.com/shimazing/CloudFixer/blob/f043e24414fcf4165fdc892abff21215c9989141/scripts/train_dm.sh) · [Veri kümelerinin kapsamları](cloudfixer_scannet_scanobjectnn_lion_provenance_20261122.md)

[Run] Ağ mimarisi, resmî kaynak kod, tüm gürültü katsayıları, nokta sayısı/ön işlemi ve çekimler sabit. Yalnız öğrenilmiş denoiser tensörleri değiştirildi. Dört checkpoint'in yayımlanan zaman çizelgeleri de birebir eşleşti. Her alanda 128 temiz nesne, sekiz ortak sınıftan 16'şar örnek, eşleşen sınıfa aynı gürültü. Tablo bilinen gürültüyü kestirmenin ortalama karesel hatasını gösterir, küçük değer daha iyi. Aralıklar sınıf içinde 10.000 eşli bootstrap ile hesaplandı. [Tüm adımlar ve yeniden sayım](evidence/scan_cause_20261202/summary.json)

| XYZ ağırlığının eğitim alanı | t50 temiz ModelNet MSE | t50 temiz Scan MSE | Scan − ModelNet [%95 aralık] |
|---|---:|---:|---:|
| ModelNet40 | 0,7478 | 0,8286 | +0,0808 [+0,0672 / +0,0942] |
| PointDA ModelNet | 0,8187 | 0,9955 | +0,1768 [+0,1560 / +0,1990] |
| PointDA ShapeNet | 0,7528 | 0,7602 | +0,0074 [−0,0090 / +0,0248] |
| PointDA ScanNet | 0,7465 | 0,7052 | −0,0413 [−0,0518 / −0,0311] |

[Inference] ModelNet40 ağırlığında temiz Scan hatası her üç adımda ve sekiz sınıfın tamamında daha yüksek. ShapeNet ağırlığında üç adımda da alan farkının aralığı sıfırı içeriyor. ScanNet ağırlığında üç adımda da yön tersine dönüyor. Geometri ölçümündeki farkın ağırlığa duyarlı olduğu böylece doğrudan gösterildi. Eğitim kümesi boyutu, sınıf kapsamı ve eğitim süresi checkpoint'le birlikte değiştiği için bu bir tek-etkenli yeniden eğitim deneyi değildir.

## Aynı Scan örneklerinde ağırlık değişiminin DGCNN kararlarına etkisi

[Run] Önceden sabitlenmiş 32 nesne, nesne başına dört şiddet-5 bozulma, yerel DGCNN, N8/K80 ve eşit t20/t10/t0 PM. Dört XYZ kolunda aynı nesneye aynı başlangıç gürültüsü verildi. Önceki yerel ModelNet40 kontrolünün 128 top-1 tahmininin tamamı tekrarlandı, gerçek sınıf olasılıkları 10⁻⁶ içinde eşleşti. Ham ve plain CF sayıları aynı panelde önceki çalışmanın kayıtlı girdilerini aynı yerel sınıflandırıcıyla okumaktan geliyor. Plain CF'ye ayrıca bu yeni ağırlıklar takılmadı. [Dört kolun örnek düzeyindeki kayıtları ve kod](evidence/scan_cause_20261202/) · [A100 ile yerel pilotun uyumu](scan_gap_20261202.md#aynı-scan-nesnesinde-pca-ve-başlangıç-gürültüsü)

| DGCNN girdisi | Impulse | Rotation | Gaussian | LiDAR | Toplam doğru / 128 | ModelNet40 t50'ye göre puan [%95 aralık] |
|---|---:|---:|---:|---:|---:|---:|
| Ham | 8 | 10 | 11 | 4 | 33 | −7,03 [−14,84 / +0,78] |
| Plain CloudFixer, ModelNet40 | 20 | 14 | 15 | 3 | 52 | +7,81 [+1,56 / +14,06] |
| t50, ModelNet40 | 15 | 11 | 13 | 3 | 42 | Referans |
| t50, PointDA ModelNet | 11 | 7 | 9 | 3 | 30 | −9,38 [−18,75 / −1,56] |
| t50, PointDA ShapeNet | 11 | 10 | 8 | 4 | 33 | −7,03 [−14,84 / +0,78] |
| t50, PointDA ScanNet | 13 | 12 | 11 | 4 | 40 | −1,56 [−8,59 / +6,25] |

[Inference] ShapeNet ve ScanNet ağırlıkları temiz Scan girdisindeki gürültü hatasını düşürdü. İki ağırlıkla da bozulmuş girdilerdeki doğru sayısı bu panelde artmadı. Aralıklar her nesnenin dört ölçümünü birlikte tutan 10.000 bootstrap çekimine ait. Her iki alternatif ile ModelNet40 arasındaki sınıflandırma farkının aralığı sıfırı içeriyor. Dört bozulma önceki sonuçların yönüne göre seçildi ve tek gürültü çekimi kullanıldı. PointDA ShapeNet XYZ, eski LION'daki ShapeNetCore all55 latent modelinden farklı.

## Scan sınıflandırıcıları ve arka plan

| Scan başlığı | Temiz kaynak (%) | Bozulmuş kaynak (%) | LION N8 − ham (puan) | t50 − ham (puan) | Plain CF − ham (puan) |
|---|---:|---:|---:|---:|---:|
| Point2Vec | 89,16 | 57,35 | — | −11,29 | −0,68 |
| Point-MAE | 70,22 | 34,08 | +3,84 | −2,46 | +6,31 |
| DGCNN | 68,67 | 32,78 | +5,57 | +6,06 | +8,48 |
| CurveNet | 77,45 | 52,07 | +4,22 | +1,15 | +6,78 |
| PointNeXt | 92,08 | 49,10 | +0,99 | −4,53 | +4,21 |

[Run/Code] Beş head Scan için 15 sınıflı dondurulmuş modellerdir. Point2Vec PB_T50_RS ve 2.048 nokta ile eğitilmiş, testte bozulmanın kendi nokta sayısını alır. PointNeXt, normalizasyondan önce hesaplanan yüksekliği de girdi olarak kullanır. SVWA DGCNN'in indirilen 15 sınıflı ağırlığı ve strict yüklemesi doğru. Yayımlanan eğitim YAML'i OBJ_ONLY'yi gösteriyor, bu dosyaya bağlı eksiksiz eğitim kaydı yok. DGCNN'in bozulmuş ham doğruluğu dış referanslardan uzak olsa da t50 ile en çok artan başlık. En güçlü iki temiz sınıflandırıcıda ise t50 ham kaynağın altına iniyor. [Temiz ve bozulmuş sayımlar](evidence/cloudfixer_scan_20261128/per_corruption_and_clean.csv) · [Scan başlıkları ve çerçeveler](cloudfixer_scan_20261128.md) · [DGCNN ağırlık denetimi](scan_dgcnn_checkpoint_audit_20261030.md)

[Run] Aynı 581 temiz Scan nesnesinde, 1.024 noktanın tamamı arka plan maskeli özgün H5'te tam XYZ ile eşlendi. Maske değeri −1 arka plan, diğerleri nesnenin sınıfı. Aynı koordinata çelişkili atama yok. Yerel ve tarihsel DGCNN kararları 573/581 örnekte eşleşti. A100 doğruluğu 399/581 (%68,67), yerel 401/581 (%69,02). Yerel DGCNN'e yalnızca gerçek nesne noktaları verildiğinde 452/581 (%77,80), aynı sayıda rastgele nokta bırakıldığında 357/581 (%61,45) oldu. Yerel tam girdiye karşı +8,78 puan (%95 eşli aralık +4,99 / +12,56), eşit sayıda rastgele noktaya karşı +16,35 puan (+12,39 / +20,31). Tüm kollarda aynı FPS1024 ve sınıflandırıcı kullanıldı. Yalnız nesne kolunda 17–1.024 özgün girdi noktası kaldığından FPS gerektiğinde noktaları tekrarlıyor. Gerçek maske yalnız tanı amaçlıdır. Ayrı no-background H5 dosyası bağlı arşiv yolunda bulunamadı. Bu ölçüm özgün arka planlı H5'in kendi maskesini kullanır. [Örnek başına üç kontrol](evidence/scan_cause_20261202/foreground.csv)

[Run] Her başlıkta tam 8.715 bozulma sonucunu temiz girdideki arka plan payıyla eşleştirdik. Sınıf içinde karşılaştırıldığında arka plan payındaki +10 puan başına DGCNN'in t50−CF farkındaki değişim +0,55 puan (%95 −0,08 / +1,21). Yön Point-MAE'de +1,29, PointNeXt'te −0,70, Point2Vec'te −0,65 ve CurveNet'te +0,12. Beş başlığın aralıkları ve ham sayılar kayıttadır. Çoklu test düzeltmesi yapılmadı. Bu gözlemsel analizde bütün sınıflandırıcılar için ortak bir arka plan etkisi çıkmadı. [Arka plan payı ve 15 bozulma kararları](evidence/scan_cause_20261202/background_archive.csv)

## Sonuç ve doğrulama sınırı

[Inference/Open] Eğitim alanı XYZ ağının Scan geometrisinde bilinen gürültüyü kestirme başarısını değiştiriyor. Seed 0 tam testinde aynı ModelNet40 ağırlıklarıyla plain CloudFixer, Scan'de beş başlıkta da t50'nin önünde. Geç PM yerine son t0'ı almak 43.575 kararda net yalnız üç doğru fark yaratıyor. Point2Vec'te giriş doğruluğu %57,35'ten ilk kayıtlı temiz tahminde (t20) %45,06'ya düşmüş. Kaybı ara okumaların nasıl birleştirildiğinden önce de görüyoruz. Plain CloudFixer komşuluk cezasıyla gözlenen noktaları kaydırırken t50 gürültülenmiş girdiden koordinatlar kestiriyor. Scan'de bu kestirimlerin sınıfı ayırt eden bilgiyi daha az koruması bulgularla uyumlu. Farkın bu mekanizmaya atfedilecek payı ölçülmedi. Aynı ana ağırlık ve sınıflandırıcı altında, gözlenen noktayı koruma ve başlangıç gürültüsü etkilerini ayrık nesneler ve birden çok seed'de ayıran bir karşılaştırma bu yorumu sınayabilir. Birden çok seed, tüm bozulmalar ve başlıklarda checkpoint değişimi kaybı kapatırsa eğitim alanının göreli ağırlığı yeniden değerlendirilmelidir. [Tam karar arşivinin analizi](scan_gap_20261202.md) · [CloudFixer nokta güncellemesi](https://github.com/shimazing/CloudFixer/blob/f043e24414fcf4165fdc892abff21215c9989141/adapt.py#L103-L183)

## Doğru kararlar yörüngenin hangi kısmında kayboluyor?

[Run] 2 Aralık'ta mevcut A100 arşivinin 75 model/bozulma hücresini yeniden topladık. 43.575 kararda ham girdi 19.642 (%45,08), t20 temiz tahmini 18.456 (%42,35), t10 18.512 (%42,48), terminal t0 18.674 (%42,85), geç PM 18.677 (%42,86) doğru verdi. Plain CloudFixer aynı girdilerde 21.830 (%50,10) doğru verdi. t20 ile terminal arasındaki net değişim +218 doğru. Bu toplulaştırma üç mimaride artış, iki mimaride küçük kayıp ve nesne bazında iki yönde tahmin değişiklikleri içeriyor. En erken kayıtlı **sınıflandırılmış** tahmin t20. İlk difüzyon çağrısı t80'de. Bu arşiv t80–t20 aralığında açığın hangi adımda başladığını göstermiyor. Seed 0, şiddet 5, 581 farklı nesne ve 15 bozulma. [Model ve bozulma bazında arşiv](evidence/scan_gap_20261202/archive_counts.json) · [Tam çalışmanın dosya kimlikleri](scan_t50_five_20261201.md#tam-test-sonucu)

[Inference/Open] İlk ucuz tanı, sabit sekiz-adım yörüngesini gözleyerek ilk ve sonraki temiz kestirimleri aynı donmuş sınıflandırıcıyla okumaktır. Ham girdi, sınıflandırıcı çerçevesine taşınmış girdi ve LION için gürültüsüz encode/decode ölçümü başlangıç kayıplarını ayırır. İlk kestirimden itibaren açık varsa başlangıç gürültüsü için iki geçerli düzey, sonraki adımlarda açılıyorsa aynı başlangıç düzeyinden seyrek ve sık ters adımlama öncelik kazanır. İlk düzey ve tekrar sayısı bağımsız değiştirilir. Tek adım ve sekiz adımın uçları karşılaştırılırken aynı terminal okuma yapılır. SCD ve poz gibi adım sayısıyla birlikte uygulama sayısı değişen bileşenler yalın tanı kollarında kapalı tutulur. Tam yöntem ayrıca referanstır. Önerilen kontroller yeni bir çalışma kararı veya ölçülmüş bir iyileşme değildir.

## Yeniden üretim

[Run] Kaynak 3DD-TTA `d56293cdbc89972758f571862aa3366585b14ff8`, dal `research/scan-cause-20261202`. CloudFixer `f043e24414fcf4165fdc892abff21215c9989141`. Ham yerel çıktılar `result/preparation/scan_cause_20261202/`. Aynı gün 08.06–08.16 UTC, yerel macOS arm64, denoiser Apple MPS, FPS/DGCNN CPU, 4 CPU iş parçacığı. Temiz panel yaklaşık 315 s, bozulmuş panel 551 s, arka plan kontrolü 142 s sürdü. Paneller kısmen eşzamanlı çalıştı. Tepe bellek ve CU ölçülmedi. Tekrar sayım yalnız NumPy gerektirir. Tam yeniden üretimde yeni çıktı dizinleri/dosyaları kullanılır.

```bash
ev=knowledge/evidence/scan_cause_20261202
for phase in clean classify
do
  python "$ev/checkpoint_control.py" --phase "$phase" --official "$cloudfixer" --assets "$inputs_zip" \
    --pointda "$pointda_weights" --scannet "$scannet_xyz" --clean_modelnet "$modelnet_clean" --out "$new_out"
done
python "$ev/background_control.py" --assets "$inputs_zip" --h5 "$source_h5" --plain "$plain_zip" \
  --t50 "$t50_zip" --clean "$new_out/foreground.csv" --archive "$new_out/background_archive.csv"
python "$ev/recount.py"
```

[Run] PointDA ScanNet XYZ ağırlığı resmî CloudFixer checkpoint klasöründeki `diffusion_model_transformer_scannet.npy`, Drive dosya kimliği `1V4yDzvCxVy2S7uqCXNd8N2N6S8XKDpX3`, SHA-256 `b72b137d6fee94285d4646fd7ce13f105cb7bfb6decc963a1f35e069c93c4838`. Arka plan maskeli H5 `MyDrive/thesis/dataset/scanobjectnn/h5_files/main_split/test_objectdataset.h5`, SHA-256 `4465e207202fe9375e3c58d2e13bf44bddc1baa1fcb6b123b82f99e55353e22e`. Mevcut CPU oturumu `tta-scan-gap-archive-cpu-20261202-r1` yalnız bu dosyayı okumak için kullanıldı. Kullanıcının tamamlanma ve kapatma onayından sonra Colab CLI oturumu kapattı, sunucu listesinden kalktığı doğrulandı. Entegrasyona tanı betikleri, örnek sayımları ve özet alındı. Büyük arşivler, ağırlıklar ve H5 özgün konumlarında. [Girdi ve kaynak ağırlık kimlikleri](scan_gap_20261202.md#tekrarlama-ve-doğrulama-kaydı) · [Diğer PointDA ağırlıkları](evidence/pointda10_scannet_t50_20261201/official_assets.json) · [Yazarların yayımladığı dosyalar](https://github.com/shimazing/CloudFixer/blob/f043e24414fcf4165fdc892abff21215c9989141/README.md#L41)

## Çalışma öncesi tanı protokolü

[User report/Decision, 2 Aralık 2026] Soru mevcut algoritmanın ModelNet40-C ve ScanObjectNN-C davranışını açıklamak. Taban d56293c. Yeni yöntem, eğitim veya ayar seçimi yok. 14 Kasım LION N8 ve mevcut t50 kayıtları aynı başlık ailesinde ham doğruluğa göre karşılaştırılır. Temiz Scan ve bozulmuş Scan sonuçları ile ağırlık/girdi koşulları ayrıca incelenir.

[Plan] Yazarın yayımladığı aynı mimarili XYZ modelleriyle sadece denoiser ağırlığını değiştir. Ana kontrol ModelNet40. PointDA ModelNet, ShapeNet ve yayımlanmış PointDA ScanNet dosyaları karşılaştırma koşullarıdır. ScanNet, ScanObjectNN ile bazı veri kaynaklarını paylaşır. Bunu bağımsız test veya aday üstünlüğü olarak kullanma. Tüm ağırlıklarda aynı ağ ve resmî 500 adımlı çizelge doğrulanmalı. Önce önceki temiz tanıdaki 8 sınıf × 16 eşleşme × t80/t50/t20 üzerinde aynı gürültüyle hata ölç. İkinci tanı için önceki sabit DGCNN Scan panelindeki 32 nesne × Gaussian, Impulse, Rotation, LiDAR üzerinde aynı girdiler, çekimler, sınıflandırıcı, N8/K80, PCA ve PM ile yalnız checkpoint'i değiştir. ModelNet40 kontrolünde önceki yerel 128 tahmini birebir doğrula. A100 tam skorları ayrıca korunur. Betikler ve sınırlamalar kaydedilecek. Yeni Colab veya eğitim gerekmiyor.

[Plan] İkinci hipotez için mevcut sorumlu CPU arşiv oturumu tta-scan-gap-archive-cpu-20261202-r1 üzerinden main_split ve varsa main_split_nobg clean test H5'lerini oku. Yeni GPU yok. Aynı Scan DGCNN, aynı FPS1024 ve aynı koordinat ön işlemiyle arka planlı/nesne görüntülerini karşılaştır. Gerçek örnek eşleme veya foreground maskesi doğrulanamazsa karşılaştırmayı yalnız bölümler arası ortalama olarak belirt. H5 boyutu/etiketleri ve kaynak doğruluğu kontrol edilecek. Aktarım tahmini birkaç dakika, yeni CU ölçümü yok. Başka oturum kullanılmayacak.

[Plan] Yerel BFTT3D temiz dizisinin 594.944 noktasının tamamı arka planlı test H5'inde aynı özgün nesne ve tam XYZ ile bulundu. -1 arka plan, kalan değerler aynı nesnenin sınıf etiketidir. Çift anlamlı maske yok. Aynı temiz 1.024 nokta, yalnız etiketli nesne noktaları ve nesneyle aynı sayıda rastgele nokta içeren kontrolü DGCNN'e ver. Başka merkezleme/ölçekleme yapma. İstisnasız 581 nesne ve 1.024 FPS çıktısı kullanılsın. Ayrıca tam bozulma arşivinde temiz nesnenin arka plan payı ile t50−CF ilişkisinin yönünü her modelde kontrol et. Özgün nesne birimiyle, sınıf içi merkezlenmiş eğim, sınıf içinde nesne bootstrap'ı. Bu son analiz gözlemsel. Geometri/etiket müdahalesi üretim yöntemi değildir.
