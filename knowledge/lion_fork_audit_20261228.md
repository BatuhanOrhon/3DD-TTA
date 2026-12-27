# LION · ShapeNet-C ve ScanObjectNN-C için fork öncesi 3DD-TTA denetimi

28 Aralık 2026 TRT · [LION araştırma kaydı](lion_paper_20261226.md) · [30 koşulun sonuçları](evidence/lion_paper_20261226/fork_20261228/equality.csv) · [CPU denetimi](evidence/lion_paper_20261226/fork_20261228/compare.py)

**[Run/Inference] Aynı dosyalar ve aynı rastgele seçimlerle fork öncesi kod ile yerel LION akışının giriş koordinatları birebir eşleşti.** Aynı temsili decoder çıktısını sınıflandırıcı çerçevesine taşıyan işlemler de eşleşti. Scan'de eski okuyucunun açamadığı tek boyutlu etiketleri yalnız bellekte sütun haline getirmek gerekti. **Doğruluk farkının nedeni hâlâ açık.** Scan'de fark, Point-MAE uyarlama yapılmadan çalıştırıldığında da görülüyor. ShapeNet'te henüz karşılaştırılabilir bir tam test doğruluğumuz yok.

## Mevcut sonuçlar neyi gösteriyor?

[Paper/Run] Point-MAE, 15 bozulmanın ortalama doğruluğu (%). Temiz ayrı. Kaynak sütunu uyarlama öncesini gösterir. Yerel N5 gradyanlı son karar, P8 PM sekiz adım proksimal SCD ile 2, 4, 6 ve son okumaların olasılık ortalamasıdır. Tablodaki doğruluklar önceki kayıtlardan.

| Küme ve kapsam | Kaynak | Yayımlanmış 3DD-TTA | Yerel N5 | Yerel P8 PM |
|---|---:|---:|---:|---:|
| [Scan, makale Tablo 3, s. 1573](https://openaccess.thecvf.com/content/WACV2025/papers/Dastmalchi_Test-Time_Adaptation_of_3D_Point_Clouds_via_Denoising_Diffusion_Models_WACV_2025_paper.pdf#page=8) | 61,5 | 64,3 | — | — |
| [Scan, 581 test nesnesi, kaynak arşivi](lion_scan_surface_pm_20261202.md) | 34,08 | — | — | — |
| [Scan, 581 test nesnesi, 14 Kasım B32](fulltest_n5_proximal_n8_results_20261114.md) | — | — | 35,71 | 37,92 |
| [ShapeNet, makale Tablo 1, s. 1571](https://openaccess.thecvf.com/content/WACV2025/papers/Dastmalchi_Test-Time_Adaptation_of_3D_Point_Clouds_via_Denoising_Diffusion_Models_WACV_2025_paper.pdf#page=6) | 59,3 | 69,8 | — | — |
| [ShapeNet, yaklaşık sınıf dengeli 64 test nesnesi, 27 Aralık B16](lion_pilot3_20261227.md) | 36,46 | — | 42,08 | 43,85 |

[Inference] Scan'de kaynak 2.970/8.715. Yayımlanan kaynakla aradaki 27,42 puanın tamamını LION veya SCD açıklayamaz. Koşuların dosya, ağırlık ve ortam özdeşliği gösterilmedi. ShapeNet'in 64 nesnesiyle makale arasındaki farkı tam test açığı olarak hesaplama. Yerel adım sayısı her kolda Background dahil 15 tür için sabit. Eski kodun 5/35 ayrımı [ayrı bir duyarlılık kontrolü](lion_uniform_20261226.md).

[Run/Inference] [Üç kümede 64'er nesnelik pilotta](lion_pilot3_20261227.md) P8 PM eksi N5, ModelNet40-C / ScanObjectNN-C / ShapeNet-C sırasıyla +0,83 / +3,85 / +1,77 puan. İlk iki küme eğitimden ayrılmış geliştirme nesneleri. Yalnız Scan'de %95 eşli aralık sıfırın üzerinde. Aynı N8 ve PM ile gradyanlı SCD'ye karşı T4 B1'de düzeltme süresi %98,73–98,78, uçtan uca süre %48,36–48,81 azaldı. Bu profil küme başına tek nesne ve 15 türle sınırlı. [Adaptif erken çıkış](lion_adaptive_pm_20261227.md) 32'şer nesnede sabit altıncı adıma göre süreyi düşürdü, ShapeNet'te 5 net doğru kaybetti. [Öncüller](lion_gradient_free_prior_20261227.md) nedeniyle özgünlük iddiasını LION'daki kırpılmış yerel güncelleme ve DDIM'e aktarımıyla sınırla.

## Fork öncesindeki hangi sınıflar çalışıyor?

[Code] [Yazar deposu `107305f`](https://github.com/hamidreza-dastmalchi/3DD-TTA/tree/107305fd7baf40b359f31c07d235599198be7324) `upstream/main` ve `origin/main` dallarının ucunda. Yerel `research/lion-paper-20261226@6d94b40` ile `upstream/main` dallarının ortak atası da bu sürüm. İnceleme, yazarların herkese açık koduyla sınırlı.

1. [Özgün nicel değerlendirme](https://github.com/hamidreza-dastmalchi/3DD-TTA/blob/107305fd7baf40b359f31c07d235599198be7324/main_3dd_tta.py#L129-L138) iki kümede de [`PointDataset`](https://github.com/hamidreza-dastmalchi/3DD-TTA/blob/107305fd7baf40b359f31c07d235599198be7324/utilities_3dd_tta.py#L23-L36) çağırıyor. Dosyalar `data_<tür>_5.npy` ve açıkça verilen `label_path`. `datasets_mate` altındaki ScanObjectNN ve ShapeNet sınıfları bu yolda çağrılmıyor. Güncel [pilot](evidence/lion_paper_20261226/pilot3/worker.py) önceden seçilmiş satırları arşivden okuyor.
2. [Özgün argümanlar](https://github.com/hamidreza-dastmalchi/3DD-TTA/blob/107305fd7baf40b359f31c07d235599198be7324/main_3dd_tta.py#L19-L65) içinde yalnız `dataset_name` değiştirilirse etiket, kök dizin, YAML ve ağırlık yolları ModelNet'te kalıyor. [Pilotun kayıtlı seçimleri](evidence/lion_paper_20261226/pilot3/registration.json) Scan için `tta_scanobj.yaml`, 128 grup, `scanobject_jt.pth` ve 15 sınıf. ShapeNet için `tta_shapenet.yaml`, 64 grup, `shapenet_jt.pth` ve 55 sınıf. [Yerel yükleyici](../scripts/eval_multibackbone_source.py#L228-L245) ağırlıkları katı denetimle yüklüyor. Bu kayıt yazarların deneyde kullandığı dosyaların SHA-256 değerlerini vermiyor.
3. [Özgün işlem sırasını](https://github.com/hamidreza-dastmalchi/3DD-TTA/blob/107305fd7baf40b359f31c07d235599198be7324/main_3dd_tta.py#L78-L109) yerel [`prepare`](../scripts/run_terminal_logit_pilot.py#L40-L47) ve [`decoded_to_geometry`](../scripts/eval_multibackbone_guidance.py#L382-L388) ile karşılaştırdık. Sınırlayıcı kutunun merkezini çıkar, en büyük merkezlenmiş uzanıma böl, 2.048 noktaya getir (eksikte üç komşuyla interpolasyon, fazlada tekrarsız rastgele seçim), 3,3885 ile çarp, `(−z, y, x)` sırasına dön. Ters dönüşten sonra Scan'de 3,3885'e bölüp özgün ölçeği ve merkezi geri yükle. ShapeNet'te yeniden normalleştir. Yerel [yardımcılar](../utilities_3dd_tta.py) Scan merkezini ve ölçeğini çıktı cihazına ve veri tipine taşıyor.
4. [Yerel LION](../scripts/run_lion_paper.py#L108-L118) ve özgün kodda 1.024 noktalı [FPS](../trajectory_sampling.py#L39-L45) ve [`classification_only(..., only_unmasked=False)`](../classifier_backbones.py#L61-L62) çağrıları var. Bu son adımları yalnız kodda izledik. GPU çekirdeğinin seçtiği indeksler ve sınıf skorları bu denetimde ölçülmedi.

## İki CPU çalıştırmasında ne eşleşti?

[Run] Çıkarım düzeylerinden bağımsız bir veri ve işlem denetimi. İki kez aynı tohum dizisiyle tekrarlandı. Şiddet 5, 15 tür, temiz hariç, B32, son eksik parti dahil. Her eşleşme bir nesne ve bir bozulma türünü temsil ediyor.

| Küme | Nesne × tür | Eşleşen | Özgün okuyucu için gereken işlem |
|---|---:|---:|---|
| ScanObjectNN-C, main_split | 581 × 15 | 8.715 | `(581,)` → `(581, 1)` |
| ShapeNet-C | 10.261 × 15 | 153.915 | Yok |

- [Run] [Scan](evidence/cloudfixer_scan_20261128/preparation.json) ve [ShapeNet](evidence/shapenet_20261226/audit.json) etiketleri ile 30 bozulma dosyasının SHA-256 değerleri kayıtla eşleşti. Scan'in 581 etiketinin tamamı [ham test H5](../scripts/prepare_scan_development.py) ile aynı sırada. Eski `torch.from_numpy` tek bir `numpy.int64` alınca `TypeError` verdi. İlk okumadan sonra yalnız eski sınıfta etiket vektörüne bir eksen ekledik. Yerel `torch.as_tensor` özgün vektörü okuyor. Sınıf numarası, sıra veya diskteki dosyalar değişmedi. Bu hata doğrudan okumayı durdurur. Sessiz bir doğruluk kaybı göstermiyor.
- [Run] İki okuyucunun ham noktalarını ve düzleştirilmiş etiketlerini, ardından gerçek LION girişini karşılaştırdık. Özgün `process_batches` içindeki yeniden yapılandırma çağrısı yerine her iki tarafa aynı `girdi.roll(1, dims=-1) * 0.75 + 0.125` tensörünü verdik. FPS çağrısında 1.024 talebini, sonlu değerleri ve koordinatların `torch.equal` ile eşleşmesini kontrol edip durduk. N5 argümanı bu temsili dönüşümü etkilemiyor. Negatif kontrolde tek Scan koordinatına 1 eklenmesi kontrolü beklendiği gibi durdurdu.
- [Run] Ek olarak [27 Aralık ShapeNet pilotunun](evidence/lion_paper_20261226/pilot3/prepare.py) kayıtlı arşiv ve kimlik özetlerini denetledik. Yerel `result/preparation/lion_pilot3_20261227/shapenet_c.json` içindeki 64 kimlik ve etiket ile `assets/shapenet_c_pilot.bin` içindeki 16 × 64 nokta bulutu, ana paketin karşılık gelen satırlarıyla birebir eşleşti. Bu ek kontrol temizi içeriyor. Scan'in 64 nesnelik pilotu eğitim verisinden üretildiği için Scan test satırlarına eşlenmedi.
- [Open] LION kodlayıcısı, denoiser, SCD, gerçek decoder, CUDA FPS, Point-MAE ve doğruluk hesabı çalıştırılmadı. Aynı dosyaları iki okuyucunun aynı yorumlaması, dosyaların yayınla aynı olduğunu ya da sınıf indekslerinin öğrenilen başlıkla uyuştuğunu kanıtlamaz. [ShapeNet paketinde](shapenet_integration_20261226.md) orijinal CAD kimlikleri eksik.

## Hangi farklar hâlâ önemli?

[Code] [Özgün üretici](https://github.com/hamidreza-dastmalchi/3DD-TTA/blob/107305fd7baf40b359f31c07d235599198be7324/datasets_mate/create_corrupted_dataset.py#L686-L734) Scan H5 dizisini tek elemanlı Python listesinde tutuyor. ShapeNet H5 parçalarını birleştiriyor. [Ana döngü](https://github.com/hamidreza-dastmalchi/3DD-TTA/blob/107305fd7baf40b359f31c07d235599198be7324/datasets_mate/create_corrupted_dataset.py#L865-L884) Scan'de listenin `data.shape` alanını okumaya çalışıyor. İki kümede de başlangıç sayısı 2.048, Density Increase için 4.096. 2.048 noktadan tekrarsız 4.096 seçilemez. Üretici şiddet 8'e, okuyucu şiddet 5'e ayarlı. [Ekim denetimi](3dd_tta_citation_reproduction_audit_20261025.md) bu tutarsızlığı da kaydetti. Yayımlanan tabloların bu betiğin aynısıyla üretildiği varsayılamaz.

[Run/Inference] Yerel Scan dosyalarında Gaussian / Background / LiDAR sırasıyla 1.024 / 1.075 / 768 nokta içeriyor. ShapeNet'te 2.048 / 2.150 / 1.536. Bunlar LION'a hazırlanmadan **önceki** sayılar. [Önceki H5 incelemesinde](scan_publication_audit_20261219.md) Scan testindeki 724 Cutout noktasının medyan 368'i temiz dosyada bulundu. Geliştirme panelinde 724'ü de vardı. Örneklemenin değiştiğine kanıt var, doğruluğa etkisi açık. [DGCNN için farklı ağırlıklar](gsd_scan_20261219.md) güçlü bir etki göstermişti. Bu etkiyi Point-MAE'ye aktarmıyoruz.

**[Open] Sıradaki öncelik uyarlamasız Point-MAE sonuçlarını doğrulamak.**

1. Scan'de aynı H5 nesneleri ve sabit Point-MAE ile temiz ve Gaussian girdileri için iç içe 1.024 / 2.048 nokta seçimini karşılaştır. Ortak noktalarda aynı gürültüyü tut. Dış FPS, grup sayısı, ağırlık ve koordinat çerçevesini sabitle. Bu yalnız bir neden sınaması. Etki tekrarlanmazsa nokta sayısını açıklama olarak bırak. Yazar ağırlıkları ve dosya özetleri bulunursa aynı girdide tek değişkenli kontrol yap.
2. ShapeNet'te önce tüm testin uyarlamasız sonucunu, sınıf sıklıklarını ve 15 türü ayrı kaydet. LION doğrulaması için eski pilot kimliklerini dışarıda bırak. Test etiketleriyle ayar seçme. Aynı girdide ve başlangıçta yerel N5, gradyanlı N8, sabit katsayılı N8 ve proksimal N8'i son karar ve PM ile eşleştir. Üç tohum, nesne bazlı eşli aralık, tüm türlerde aynı adım kuralı ve ayrı temiz ölçümü koru.
3. Yazarların dizilerine erişilirse aynı denetimi bu dosyalarda tekrarla. Aynı model çıktısında FPS öncesi koordinatlar farklı çıkarsa ters dönüşümü yeniden incele. Eşleşen kaynak doğruluğuna rağmen fark kalırsa FPS indeksleri ve sınıf skorlarından sonra gerçek latentleri, gürültüyü ve ilk DDIM adımını izle. Yeni GPU işi başlatılmadı.

## Tekrar

[Code/Run] Depo kökünde `107305f` Git nesnesi ve kayıtlı yerel veri dizinleri gerekir. Python 3.12.10, NumPy 1.26.4, SciPy 1.17.1, PyTorch 2.6.0, h5py 3.16.0, CPU, tek PyTorch iş parçacığı. İki yolun her partisinden önce NumPy tohumu `[20261228, türün sıfır tabanlı sırası, ilk satır]`. Ham veriler ve günlükler Git dışında.

```sh
R="$HOME/Desktop/projects/3DD-TTA-worktrees"
U="$R/guidance-components/result/preparation/guidance_component_sensitivity_20261025/assets_v2"
SH="$R/shapenet-flow-20261226/.cache/shapenet_c"
X="$R/scan-development-20261219/result/preparation/scan_development_20261219"
AF=knowledge/evidence/lion_paper_20261226/fork_20261228
PF=result/preparation/lion_fork_20261228
mkdir -p "$PF"
O=$(mktemp -d "$PF/audit.XXXXXX")
PYTHONPATH=. result/preparation/lion_paper_20261226/venv/bin/python "$AF/compare.py" \
  "$U/datasets/scanobjectnn_c" "$SH/data/shapenet_c" \
  "$X/sources/test_objectdataset.h5" "$O/check.csv" &&
  cmp "$O/check.csv" "$AF/equality.csv"
```

[Run] `result/preparation/lion_fork_20261228/` altında `check1.log` ve `check2.log` ile iki CSV var. İki CSV'nin ve kaydedilen tablonun SHA-256 değeri `1c7ce61e65e00d03e596372eb198a4e98217b69cca8c8fafa509de7ba2cb4c59`. Bu tekrar aynı girdilerde tutarlılığı sınar. Bağımsız doğruluk tekrarı veya hız ölçümü sayılmaz.
