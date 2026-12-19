# ScanObjectNN'de kaynak kararlarını koruma ve PCA girdisi

19 Aralık 2026 · [Dört deney ve çalışma günlüğü](scan_corruptions_20261219.md) · [15 bozulmanın grafiği](evidence/scan_development_20261219/corruptions.png) · [Sonraki deneyler](plans/submission_20261218.md#sonraki-çalışma-için-başlangıç-talimatı)

**[Decision] Sıfır başlangıç geliştirme adayı olarak kalıyor.** Donmuş XYZ önseli ve mevcut 5–30° t50 kuralı ile 15 türde üç sınıflandırıcının da ortalaması olağan başlangıçtan yüksek. Dört gürültü dışındaki 11 türün ortalaması üçünde de kaynağın altında. Temiz taramalarda hem sıfır başlangıç hem de yerel CloudFixer bazı kaynak doğrularını bozuyor. Dönüş için PCA'nın hangi buluttan çıkarılması gerektiği hâlâ açık.

[Run, 19 Aralık 2026 21.07 UTC] [İlk ağ tahmini ve t50 karşılaştırması](scan_pca_20261219.md). Dört PCA girdisi ve dönüşsüz kontrol artık 120 eğitim nesnesinde karşılaştırıldı. İlk ağ tahmini lehine açı ve sınıf kanıtı yok. Aşağıdaki plan deney öncesine aittir.

## PCA için neyi seçtik?

[User report] Kullanıcı ilk temizleme adımının PCA eksenlerini iyileştirebileceğini, buna karşılık kendi eklediğimiz gürültünün eksenleri saptırabileceğini belirtti. İki etkiyi ayırmak için başlangıç durumunu, ağın o andaki temiz bulut kestirimini ve dönüşün uygulandığı anı ayrı izlemek gerekiyor.

[Code] [Örnekleyici](../cloudfixer_diffusion.py#L117-L161) 80, 70, 60, 50, 40, 30, 20, 10 basamaklarından geçip t0'da son tahmini üretir. Gözlenen bozuk ve ön işlemden geçmiş nokta bulutu $x$, ilk rastgele çekim $\epsilon$ olsun. İlk ağ çıkışından türetilen, SCD öncesi tahmin $q_{80}$ için

$$
z_{80}=\alpha_{80}x+\sigma_{80}\epsilon,\qquad
q_{80}=\frac{z_{80}-\sigma_{80}\widehat{\epsilon}_\theta(z_{80},80)}{\alpha_{80}}.
$$

[Inference] Sıfır başlangıçta $\epsilon=0$. Bu durumda $z_{80}$ yalnızca pozitif bir katsayıyla ölçeklenmiştir. Merkezlenmiş kovaryans da katsayının karesiyle ölçeklenir. PCA yönleri, sabit ve ayrışmış eksenlerde değişmez. Ağ ise gerçek çekimin sıfır olduğunu bilmez. $q_{80}$, girdiden $-(\sigma_{80}/\alpha_{80})\widehat{\epsilon}_\theta$ kadar hareket edebilir. Dolayısıyla sıfır çekim ile ilk ağ tahminini atlamak farklı müdahalelerdir.

[Inference] Olağan başlangıçta bağımsız, izotropik Gauss çekiminin beklenen örnek kovaryansına katkısı birim matrisin katıdır. Beklenen kovaryansın ana yönleri korunabilirken tek bir çekimin eksenleri oynayabilir. Özdeğerler birbirine yakınken küçük bir değişiklik yeterli olabilir. İlk kestirim bazı tarama kusurlarını azaltabilir veya nesne formunu önselin öğrendiği şekillere doğru değiştirebilir. Her ikisi de PCA'yı etkiler. Sınıflandırma doğruluğu ve geometrik açı hatası ayrı ölçülmeli.

| Seçenek | PCA hesabına giren bulut | Dönüş anı | Kapsam |
|---|---|---|---|
| F | Gözlenen $x$. Kaynak modelin eğitim verisi ya da temiz eş değil | t50 | Ölçüldü |
| İlk tahmin | İlk ağ çağrısının SCD öncesi $q_{80}$ çıktısı | t50 | Önerilen ayrıştırma |
| İlk düzeltme | İlk SCD sonrasındaki bulut | t50 | Önerilen ayrıştırma |
| D | t80, t70, t60 güncellemelerinden sonra t50'de SCD öncesi $q_{50}$ | t50 | Referans |

[Code/Inference] [22 Kasım seçim notunda](cloudfixer_rotation_refocus_20261122.md#L59-L73) t50 tek bir öneriyi ek ağ çağrısı olmadan t20, t10, t0 okumalarının üçüne de yansıtan bir ara adım olarak seçildi. O tarihte geometrik optimum olduğu gösterilmedi. [F ve D'nin tek farkı](../scripts/run_publication_tests.py#L158-L171) PCA girdisi. [Her ikisinde](evidence/scan_development_20261219/pilot.py#L140-L167) uygulama t50'de yapılır. F aynı sekiz adımı çalıştırır. [Kabul denetimi](../scripts/surface_grid_geometry.py#L102-L124) özdeğer ayrımı, iki alt küme arasındaki tutarlılık, açı ve **gözlenen** bulutun yüzey normallerini kullanır. [PCA yönü](../cloudfixer_rotation.py#L32-L44) nesnenin ana yayılımını ölçer. En yakın koordinat ekseni ile nesnenin doğru semantik pozu farklı olabilir.

### Rotation'da ilk temizleme niçin otomatik avantaj sağlamayabilir?

[Code/Run] [Üretici](../datasets_mate/create_corrupted_dataset.py#L352-L367) özgün taramaya üç eksenli dönüş ve [ortak ölçekle normalizasyon](../datasets_mate/create_corrupted_dataset.py#L67-L81) uygular. [Aynı 1.024 nokta](../scripts/prepare_scan_development.py#L123-L134) korunur. Bu türde ek nokta gürültüsü üretilmez. Gerçek taramanın kendi kusurları kalır. Merkezleyip Frobenius normunu bire getirdikten sonra karşılıklı noktalar üzerinden en küçük karelerle katı dönüşü hesapladık. Aşağıdaki değerler difüzyona girmeden önceki temsil içindir.

| Panel | Eş | En büyük dönüş sonrası artık normu | En büyük göreli özdeğer aralığı değişimi |
|---|---:|---:|---:|
| Pilot | 60 | 5,17 × 10⁻⁸ | 1,22 × 10⁻⁸ |
| Tekrar | 120 | 5,31 × 10⁻⁸ | 9,88 × 10⁻⁹ |

[Inference] Şekil, dönüş ve tekdüze ölçek dışında sayısal hassasiyet içinde korunuyor. Dolayısıyla ilk ağ adımının eklenmiş nokta gürültüsünü gidermesi bu üretime özgü bir gereksinim değil. Test, ham eksenlerin sınıfı doğru gösterdiğini ya da t50'nin geometriyi bozduğunu ispatlamaz. Özgün eş yalnız bu çevrimdışı ölçümde kullanıldı.

### F ile D karşılaştırmaları

[Run] [ScanObjectNN eğitim panelinde](scan_corruptions_20261219.md#1833-utc--pca-girdisi-ve-dönüş-aralığı) 60 nesne üzerinde yalnız Özgün, Rotation, Background ölçüldü. Değerler Rotation doğruluğu. Parantez içindeki fark F − D, yüzde puan.

| Model | Olağan başlangıç D → F | Sıfır başlangıç D → F |
|---|---:|---:|
| CurveNet | %72,22 → %73,33 (+1,11) | %85,00 → %85,00 (0) |
| DGCNN | %61,67 → %62,22 (+0,56) | %83,33 → %83,33 (0) |
| PointNeXt | %48,33 → %49,44 (+1,11) | %65,00 → %66,67 (+1,67) |

[Run] [CurveNet'teki birincil eşli fark](evidence/scan_development_20261219/orientation/per_corruption.csv) +1,11 [0,00, +2,78]. Olağan çekimde 180 kararın 18'inde D, 18'inde F kabul gördü. Bir örnek eklenip biri düştü. Sıfır başlangıçta her ikisinde aynı 6/60 örnek kabul edildi. Aynı kabul, açıların eşit olmasını gerektirmez. Üst kabul eşiğini 60° yapmak farklı bir kontrol. Sıfır başlangıçta 18 ek dönüş CurveNet Rotation'da ek doğru sağlamadı ve özgünde iki ek hata getirdi.

[Run] [ModelNet40-C tohum 0, üç model ve 15 tür](evidence/submit_controls_20261217/full_s0_paired.csv) için [tür tablosundan](evidence/submit_controls_20261217/full_s0_per_corruption.csv) yalnız `*_5` satırları sayıldı. Dosyadaki karşılaştırma yönü D − F. Burada F'nin daha iyi / eşit / düşük olduğu türler veriliyor.

| Model | D | F | F için tür sayıları |
|---|---:|---:|---:|
| Point-MAE | %71,76 | %71,76 | 5 / 3 / 7 |
| Point2Vec | %76,20 | %76,19 | 3 / 7 / 5 |
| DGCNN | %71,93 | %71,90 | 4 / 6 / 5 |
| Toplam | %73,30 | %73,28 | 12 / 16 / 17 |

[Inference] 111.060 model ve girdi kararında F − D −0,015 [−0,058, +0,027] puan. F, D'nin 145 hatasını düzeltti ve 162 doğrusunu kaybetti. Point-MAE toplamı eşit olmasına rağmen 65 düzeltme ve 65 kayıp var. Özetler genel üstünlük ya da istatistiksel eşdeğerlik göstermiyor. [Tarihsel Scan incelemesinde](transfer_validity_20261219.md#dönüş-önerisi-için-gözlem-mi-t50-mi) 8.715 girdinin 8.005'inde iki öneri de reddedildi. Bu kabul denetimi tam Scan üzerinde F için sınıflandırma ölçümü sayılmaz.

## Kaynağın doğru bildiği nesneler

[Run] Aşağıdaki hesaplar [ayrıntılı deney kaydının](scan_corruptions_20261219.md) arşivlerinden geldi. OBJ_BG eğitim satırları sınıf dengeli. Sınıflandırıcılar bu nesneleri görmüş olabilir. CF30, yerel 30 adımlı tek çıktılı CloudFixer. D olağan çekim, sıfır yalnız ilk rastgele çekimi sıfırlar. İkisinde de XYZ önseli, N8/K80, SCD, t50'de yüzey onayı ve t20/t10/t0 sınıf olasılığı ortalaması var. Kararlar aynı bozuk girdiye karşı eşlendi. Her kolun hesap maliyeti farklı.

### 240 özgün tarama

[Run] [Temiz sonuçlar](evidence/scan_development_20261219/clean_effects.csv) ve [aşamalara göre kayıplar](evidence/scan_development_20261219/clean_stages.csv). 60 + 120 + 60 ayrık satır. Kaynak üç sınıflandırıcıda da %100. Hücrelerde doğruluk ve bozulan doğru sayısı birlikte. D ve CF30 üç çekimle 720 karar, sıfır tek geçişle 240 karar. Son sütun yüzde puan.

| Model | D | CF30 | Sıfır | Sıfır − CF30 [%95] |
|---|---:|---:|---:|---:|
| CurveNet | %95,28 (34) | %98,89 (8) | %98,75 (3) | −0,14 [−2,08, +1,67] |
| DGCNN | %91,39 (62) | %97,92 (15) | %98,75 (3) | +0,83 [−0,56, +2,22] |
| PointNeXt | %85,42 (105) | %96,94 (22) | %97,08 (7) | +0,14 [−1,94, +2,08] |
| Eşit model ortalaması | %90,69 | %97,92 | %98,19 | +0,28 [−0,97, +1,44] |

[Run/Inference] CF30'un en az bir tohumda bozduğu farklı nesne sayıları 4, 8 ve 13. Üç tohumda da bozduğu nesne sayıları 2, 3 ve 3. CurveNet'te sıfır başlangıçla kaybettiğimiz üç doğruyu CF30 her üç tohumda da korudu. Hata sayıları yakınken etkilenen nesneler farklı olabilir. Önceki konuşmada yuvarlanmış değerlerle verilen %90,70 ve +0,27 yerine ham toplamlardan %90,69 ve +0,28 kullanılmalı. Bu aralıkla üstünlük veya eşdeğerlik ileri sürülmez.

### 15 bozulma ve 60 ortak nesne

[Run] [Eşli sonuçlar](evidence/scan_development_20261219/matched_effects.csv). Şiddet 5, 900 nesne ve bozulma çifti. Kaynak ortalamaları CurveNet %70,67, DGCNN %72,44, PointNeXt %63,22. Kayıp oranının paydası başta doğru olan kararlar, düzeltme oranının paydası başta yanlış olan kararlar. CF30 ve D'de 0/1/2 tohumlarında 2.700 karar var. Sıfırda 900 karar var. Ayrı paydalarla hesaplanan oranları karşılaştır.

| Model | Kol | Doğruluk % | Kayıp / kaynak doğru | Kayıp % | Düzeltme / kaynak yanlış | Düzeltme % |
|---|---|---:|---:|---:|---:|---:|
| CurveNet | D | 67,30 | 271/1908 | 14,20 | 180/792 | 22,73 |
| CurveNet | CF30 | 77,00 | 135/1908 | 7,08 | 306/792 | 38,64 |
| CurveNet | Sıfır | 76,89 | 34/636 | 5,35 | 90/264 | 34,09 |
| DGCNN | D | 63,93 | 352/1956 | 18,00 | 122/744 | 16,40 |
| DGCNN | CF30 | 72,81 | 174/1956 | 8,90 | 184/744 | 24,73 |
| DGCNN | Sıfır | 75,67 | 39/652 | 5,98 | 68/248 | 27,42 |
| PointNeXt | D | 49,26 | 556/1707 | 32,57 | 179/993 | 18,03 |
| PointNeXt | CF30 | 66,85 | 232/1707 | 13,59 | 330/993 | 33,23 |
| PointNeXt | Sıfır | 70,89 | 53/569 | 9,31 | 122/331 | 36,86 |

[Inference] CurveNet'te sıfır başlangıç CF30'dan daha az kaynak doğrusunu bozuyor. Öte yandan başlangıçtaki hataları da daha az düzeltiyor. Bu iki etki toplam doğruluğu benzer bir düzeye getiriyor. DGCNN ve PointNeXt'te iki oran da sıfır lehine. Üç model eşit ağırlıkla, sıfır %74,48 ve CF30 %72,22. Sonradan hesaplanan eşli fark +2,26 [+0,88, +3,65] puan. Birincil CurveNet sonucu −0,11 [−1,67, +1,52] puan olarak raporlanmalı. Üç model ortalaması birincil ölçütü değiştirmiyor.

### Her türde düzeltilen ve bozulan kararlar

[Run] Hücreler **düzeltme / kayıp**. Tür başına CF30 için 180 karar, sıfır için 60 karar. Örneğin CurveNet Uniform'da CF30 51 hata düzeltti ve iki doğruyu bozdu. Net doğruluk kazancı +49/180, yani +27,22 puan. Temiz satırlar bu tablonun dışında.

| Tür | CurveNet CF30 | CurveNet sıfır | DGCNN CF30 | DGCNN sıfır | PointNeXt CF30 | PointNeXt sıfır |
|---|---:|---:|---:|---:|---:|---:|
| Uniform | 51/2 | 17/0 | 30/3 | 12/0 | 53/2 | 24/0 |
| Gaussian | 55/6 | 18/1 | 36/9 | 12/1 | 53/5 | 25/1 |
| Impulse | 83/1 | 24/0 | 32/4 | 10/1 | 61/7 | 19/1 |
| Upsampling | 48/2 | 16/1 | 24/15 | 10/6 | 63/4 | 27/0 |
| Background | 37/11 | 8/3 | 19/5 | 6/3 | 24/5 | 5/1 |
| Rotation | 2/10 | 0/5 | 15/25 | 3/6 | 16/24 | 1/11 |
| Shear | 4/12 | 1/1 | 1/14 | 1/2 | 10/16 | 0/3 |
| Cutout | 3/9 | 1/4 | 3/13 | 3/1 | 7/27 | 3/5 |
| Density | 3/22 | 1/6 | 0/15 | 1/1 | 4/37 | 2/8 |
| Density Inc. | 0/12 | 0/1 | 0/18 | 0/2 | 6/23 | 3/7 |
| FFD | 0/8 | 0/0 | 6/5 | 2/5 | 7/25 | 2/5 |
| RBF | 0/14 | 0/6 | 3/15 | 0/4 | 5/34 | 2/9 |
| Ters RBF | 0/8 | 0/1 | 0/16 | 0/2 | 3/13 | 1/0 |
| Occlusion | 10/16 | 3/3 | 8/15 | 4/5 | 9/5 | 3/1 |
| LiDAR | 10/2 | 1/2 | 7/2 | 4/0 | 9/5 | 5/1 |
| Toplam | 306/135 | 90/34 | 184/174 | 68/39 | 330/232 | 122/53 |

[Run] 45 model ve tür eşleşmesinin hepsinde CF30 en az bir kaynak doğrusunu kaybetti. Net doğruluk düşüşü sırasıyla 9, 8 ve 8 türde. Üç modelde de CF30'un gerilediği türler Rotation, Shear, Cutout, Density, Density Inc., RBF ve ters RBF. Sıfır başlangıçta en az bir doğru kaybı 12, 13 ve 12 türde, net düşüş her birinde 7 türde. [Başarı farkları](evidence/scan_development_20261219/corruptions.png) ile birlikte oku.

[Run] Sıfır başlangıçta kaybedilen kaynak doğrularından kaçında CF30'un aynı girdi üzerindeki üç kararı da hatalı? CurveNet 12/34, DGCNN 12/39 ve PointNeXt 24/53. Üçünün de doğru olduğu durumlar sırasıyla 11/34, 15/39 ve 12/53. Kalan girdilerde CF30 sonucu tohuma bağlı. Ortak kayıp ortak neden kanıtı sağlamıyor.

### Kapsam ve tekrarlanabilirlik

- [Run] [İlk 60 nesne](evidence/scan_development_20261219/receipt.json) ve [ek beş tür](evidence/scan_development_20261219/completion/receipt.json) aynı satırlardan. [120 nesne](evidence/scan_development_20261219/repeat/receipt.json) yalnız on tür. [Ayrı 60 nesnede deformasyonlar](evidence/scan_development_20261219/deformation/receipt.json) ve [iki ek tohum](evidence/scan_development_20261219/deformation_more/receipt.json) özgün satırlarla birlikte yeniden sayıldı. [Birleşik müdahale](evidence/scan_development_20261219/interaction/receipt.json) ve [dönüş ölçümü](evidence/scan_development_20261219/orientation/receipt.json) ayrı koşullar. Her arşivin tam `local` ve Drive yolu, kaynak sürümü, SHA-256, blok ve bellek ölçümü kendi makbuzunda.
- [Run] Ana veri kökü `result/scanobjectnn_c/scan_development_20261219/`. Yedi arşiv 310 blok içeriyor. Dört son GPU deneyinin 104 bloğu bu toplamın içinde. Önceki entegrasyon `32e63798526fdd3255d3ce1846a0d40ac596ae44`. [ModelNet40-C tablosu](evidence/submit_controls_20261217/full_s0_receipt.json) tarihsel `result/modelnet40_c/submit_controls_20261217/20261217T215645Z_full_s0.zip` çalışmasına dayanır. Bu turda yayımlanmış iki ModelNet CSV'sinin satır toplamları karşılaştırıldı.
- [Code] [Yerel kontrol](evidence/scan_development_20261219/retention_audit.py) eşli üç model ortalamasını, CF30 hata örtüşmesini ve dönüş geometrisini tekrar hesaplar. Güven aralığı için her nesnenin bütün koşul, tohum ve model farkları aynı kümede tutuldu. 10.000 nesne örneklemesi, tohum 20261219, yüzde 2,5 ve 97,5 sınırları. Üç modeli sabit tutar. Yeni model aileleri veya bağımsız sahneler için belirsizliği ölçmez.
- [Open] Dış doğrulama hâlâ eksik. 581 nesne yeniden puanlanmadı. Dört saklı PointDA-10 yönü yöntemin kilitlenmesini bekliyor. [Önceki LION ölçümleri](scan_development_20261219.md#1403-utc--önceki-lion-ve-curvenet-sonuçlarının-ayrıştırılması) farklı koşullara ait. Bu sonuçlar kaybı tek başına XYZ önseline yüklemeye yetmiyor.

Depo kökünde, yukarıdaki arşivlerin makbuzlarda belirtilen yolları korunarak çalıştırılır.

```bash
unset SCAN_DEV_PANEL
python -m knowledge.evidence.scan_development_20261219.retention_audit .
```
