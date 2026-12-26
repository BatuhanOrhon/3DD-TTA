# ShapeNet'i üçüncü veri kümesi olarak eklemek

> **26 Aralık 2026 · Sonraki adım** [Hazır ShapeNet-C ile yerel deneme ve Drive'dan okuma](shapenet_flow_20261226.md) eklendi. İlk incelemedeki çıkarım yapılmadığı ve tekrar filtresinin henüz eklenmediği bilgileri bu raporun yazıldığı aşamaya aittir. Yeni akışta bir Gaussian nesnesinde CF ve Sıfır XYZ çalıştı. LiDAR 5163'te yalnız maske ve komşu hesabı denendi. Kullanıcı ZIP'i Drive'a yüklediğini bildirdi. Uzak kopyanın doğrulanması ve GPU deneyi açık.

26 Aralık 2026 · [Denetim kaydı](evidence/shapenet_20261226/audit.json) · [SHA-256 listesi](evidence/shapenet_20261226/SHA256SUMS) · [55 etiket için aday eşleme](evidence/shapenet_20261226/label_candidates.csv)

## Karar

[Inference] **Ana tez deneyi için ShapeNetCore v2 tabanlı ShapeNet-C, 55 sınıflı Point-MAE ve 15 bozulmanın 5. şiddetini seçelim.** İlk aşamada hazır 10.261 örneklik paketi kullanalım. Aynı dosyalarla önce uyarlamasız sınıflandırıcıyı, sonra 3DD-TTA'yı, CloudFixer'ı ve Sıfır XYZ'yi ölçebiliriz. Ham arşivden veri üretme zorunluluğu yok. Paket sürümünü sonuç başlığında açıkça belirtelim. 3DD-TTA yazarlarının aynı satırları kullandığı henüz kanıtlanmadı.

[Inference] CloudFixer makalesindeki ShapeNet hedefini de ölçmek istersek **PointDA-10 ModelNet → ShapeNet** ayrı ve daha küçük bir deney. Gerekli veri ve ModelNet kaynaklı ağırlıklar zaten yerelde. Bu deney, sentetik bozulmalara dayanıklılıktan farklı olarak eğitim ve test alanlarının değişmesini sınar.

| Özellik | 3DD-TTA ile aynı araştırma sorusu | CloudFixer makalesindeki ShapeNet hedefi |
|---|---|---|
| Kaynak → hedef | Temiz ShapeNetCore v2 → ShapeNet-C | PointDA ModelNet veya ScanNet → PointDA ShapeNet |
| Sınıflandırıcı | MATE ile ortak eğitilmiş Point-MAE, 55 çıkış | Kaynak alanda eğitilmiş DGCNN, 10 çıkış |
| Test | Hazır pakette 10.261 × 15, ayrıca temiz | 2.492 temiz hedef nesnesi, 10 ortak sınıf |
| Girdi | Temiz XYZ 2.048 nokta, bozulmaya göre 1.024–4.096 | Her dosya 1.024 XYZ |
| Ana ölçü | 15 bozulmanın eşit ağırlıklı top-1 ortalaması | Her aktarım yönü için ayrı top-1 |
| Yayımlanmış referans | %59,3 → %69,8 · [3DD-TTA Tablo 1](https://openaccess.thecvf.com/content/WACV2025/papers/Dastmalchi_Test-Time_Adaptation_of_3D_Point_Clouds_via_Denoising_Diffusion_Models_WACV_2025_paper.pdf#page=6) | M → S %81,38 → %83,46 · [CloudFixer Tablo 5](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/04603.pdf#page=11) |

[Open] Yukarıdaki yüzdeler yayınlardan. Bu çalışmada ShapeNet üzerinde model çıkarımı yapılmadı. CloudFixer'a 55 sınıflı görevi eklediğimizde elde edeceğimiz sonuç, aynı deney koşullarında bizim uyguladığımız yeni bir karşılaştırma olacak.

## Tezdeki yeri

[Code/Run] Başlangıçtaki `gsd-multibackbone-study@5d0b89b` ile [ortak tez dalının denetlenen sürümü](https://github.com/BatuhanOrhon/3DD-TTA/tree/826105465124d2b40127d3f60b257a03dfcac7d5) ayrışıyor. Aşağıdaki dosya yolları ve komutlar ikincisine ait. [Tez kapsamı](thesis_scope.md), [güncel referans](current_baseline.md) ve [beş ağın sonuçları](xyz_five_20261223.md) uyarınca amaç, sınıflandırıcıyı dondurup tek örnekte nokta bulutunu düzelterek test zamanı uyarlaması. Sıfır XYZ PM'nin beş ağ ortalaması ScanObjectNN-C'de %55,29, ModelNet40-C'de %73,09. Yerel CF30'a göre +1,67 ve −0,44 yüzde puan. Bazı kontroller tarihsel. İki kümeye yayılan tutarlı üstünlük gösterilmedi.

[Inference] Yeni testte en temiz soru, aynı Point-MAE ve aynı XYZ önseliyle, önceden sabitlenmiş yöntemlerin daha geniş bir CAD sınıflandırmasında ne ölçüde genellendiği. Önceki iki kümede de Point-MAE satırlarını ayrıca kullanmak gerekir. Yeni tek model sonucunu beş ağ ortalamasıyla birleştirmeyelim. [Eşit çağrı sayısı çalışması](cf9_components_20261223.md) ve yerel `research/xyz-contribution-audit-20261226@b65116b`, PM ile terminal t0 katkısını ayırma gerekçesini güçlendiriyor. Yeni kümede doğruluk görülmeden karşılaştırmalar sabitlenebilir.

[Run] Aralık ayındaki [PointDA deneyi](pointda10_scannet_t50_20261201.md) ve [ölçek düzeltmesi](pointda_plain_cf_20261202.md) 1.769 **ScanNet hedef** nesnesindeydi. ShapeNet o deneylerden birinde kaynak alandı. ShapeNet hedefinde 2.492 örnek veya ShapeNet-C'nin 55 sınıfı üzerinden alınmış bir sonuç bu kayıtlardan çıkmaz. ScanNet ve ScanObjectNN-C de ayrı veri kümeleri.

## 1. 3DD-TTA'nın veri zinciri

[Paper] [WACV 2025, bölüm 4 ve Tablo 1](https://openaccess.thecvf.com/content/WACV2025/papers/Dastmalchi_Test-Time_Adaptation_of_3D_Point_Clouds_via_Denoising_Diffusion_Models_WACV_2025_paper.pdf#page=6) 51.127 şekil, 55 kategori ve ModelNet40-C'den gelen 15 bozulmayı bildiriyor. Sınıflandırıcı MATE'in ortak eğitimli Point-MAE modeli. Makalede test kimlik listesi veya bozulmuş dizilerin dosya özeti yok. Ayrı ayrı bakılacak güçlü göstergeler arasında Background %15,0 → %77,6 ve Gaussian %66,4 → %80,7 var. [Makale eki A](https://openaccess.thecvf.com/content/WACV2025/supplemental/Dastmalchi_Test-Time_Adaptation_of_3D_Point_Clouds_via_Denoising_Diffusion_Models_WACV_2025_supplemental.pdf#page=1) Gaussian σ=0,03 ve yaklaşık %5 arka plan noktası tarif ediyor.

[Code] [3DD-TTA veri yönergesi](https://github.com/hamidreza-dastmalchi/3DD-TTA/blob/107305fd7baf40b359f31c07d235599198be7324/data/readme.md) ile [MATE](https://github.com/jmiemirza/MATE/tree/674194493d0710f3926fa814c5bac7bfa22dac97) aynı [Tsinghua bağlantısını](https://cloud.tsinghua.edu.cn/f/06a3c383dc474179b97d/) veriyor. [PointCloudDatasets](https://github.com/antao97/PointCloudDatasets#shapenetcorev2) bu bağlantıyı ShapeNetCore.v2 olarak tanımlıyor. Her modelin yüzeyinden en uzak nokta örneklemesiyle (FPS) 2.048 nokta elde ediliyor, merkezleme ve ölçekleme uygulanıyor. Kodda beklenen klasör `shapenetcorev2_hdf5_2048/`. ShapeNetPart'ın parça etiketleri, 16 kategorilik segmentasyon görevi veya ShapeNet-55 için başka bir ön eğitim bölünmesi burada kullanılamaz.

[Paper/Open] İki yayın, sonuçları neden aynı koşullarda yeniden ölçmemiz gerektiğini gösteriyor.

- [SMART-PC, Tablo 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/bahri25a/bahri25a.pdf#page=7) ShapeNet-C üzerinde yeniden ölçtüğü MATE-SO için %56,5 bildiriyor. 3DD-TTA'nın %59,3'ünden 2,8 puan düşük. [Önceki yayın denetimi](pointcloud_tta_reporting_audit_20261025.md) hangi ağırlığın ve veri dosyalarının birebir aynı olduğunu belirleyemedi. Farkı tek başına ZIP'e bağlayamayız.
- [Uni-Adapter, Tablo 2](https://ojs.aaai.org/index.php/AAAI/article/download/37888/41850#page=5) ve [yazarların sayfası](https://mehran-tam.github.io/Uni-Adapter/) ShapeNet-C üzerinde sonradan CloudFixer† karşılaştırması yapıyor. Omurga Uni3D-Large. Basılı %57,24 ile [15 hücrenin ortalaması](evidence/cloudfixer_frozen_20261222/means.csv) %55,0293 farklı. Bu satır CloudFixer'ın kendi PointDA-10 sonucu veya bizim Point-MAE kontrolümüz yerine geçemez.

### Bölünmenin neden ayrıca belgelenmesi gerekiyor

| Kaynak | Eğitim | Doğrulama | Test | Toplam |
|---|---:|---:|---:|---:|
| [SHREC16 kimlik listesi](https://github.com/ajhamdi/MVTN/blob/e07327d926b1c8c18ab03c72b3bb85314920bf5a/data/shapenet_split.csv) üzerinden sayım | 35.765 | 5.159 | 10.266 | 51.190 |
| [PointCloudDatasets, HDF5-2048](https://github.com/antao97/PointCloudDatasets#shapenetcorev2) | 35.708 | 5.158 | 10.261 | 51.127 |
| [MATE ICCV 2023, bölüm 4.1](https://openaccess.thecvf.com/content/ICCV2023/papers/Mirza_MATE_Masked_Autoencoders_are_Online_3D_Test-Time_Learners_ICCV_2023_paper.pdf#page=5) | 35.789 | 5.113 | 10.225 | 51.127 |
| 3DD-TTA makalesi | — | — | — | 51.127 |
| Denetlenen hazır `shapenetcore_c.zip` | — | — | 10.261 | — |

[Run] CSV'nin 3.249.007 baytı ve SHA-256 değeri [TensorFlow Graphics'in yayımladığı SHREC kaydıyla](https://github.com/tensorflow/graphics/blob/d1e930cad76807b59890fba3ca006e1d08fb2b83/tensorflow_graphics/datasets/shapenet/checksums.tsv) eşleşti. 51.190 farklı `id` ve `modelId`, 55 synset var. HDF5 sağlayıcısı ilk indirmesinde 63 şeklin eksik olduğunu yazıyor. Sayı farkları eğitimde 57, doğrulamada 1, testte 5. Bu, güncel Hugging Face paketinde de aynı 63 dosyanın eksik olduğunu göstermez.

[Run/Inference] Hazır paketin etiket frekanslarını yerel [PointFlow sözlüğünün](../datasets/pointflow_datasets.py#L26) ekleme sırasıyla SHREC testine bağladığımda 54/55 sınıf sayısı aynı. Tek fark 13. etiket için olası `02958343 / car`, 704 ve 709. Synset numarasını alfabetik sıralayınca 54/55 sayı uyuşmuyor. [Aday tablo](evidence/shapenet_20261226/label_candidates.csv) bir doğrulama aracı. Bazı sınıflar aynı sayıda örnek içeriyor. Sayım, sınıf anlamlarını, eksik beş modeli veya satır sırasını tek başına belirlemiyor. Etiketleri yeniden numaralandırmayalım.

[Open] MATE'in yazdığı test sayısı ile hazır diziler arasında 36 fark var. 3DD-TTA'nın gerçekte hangi satırları değerlendirdiğini çözmek için özgün `testN.h5`, `testN_id2file.json`, `testN_id2name.json`, üretim kaydı veya doğrudan yazar dizileri gerekir. Temiz veri ve etiketleri sırayla, gerekirse nokta permütasyonuna duyarsız olarak eşleştirmek, ardından bozuk dizileri ayrıca karşılaştırmak gerekir. İlk 10.225 satırı almak, rastgele 36 nesne çıkarmak veya sonuçlara göre bölünme seçmek savunulamaz.

### Hangi dosyalar erişilebilir

- [Code] Denetim tarihinde Tsinghua sayfası ve indirme bağlantısı HTTP 200 ile HTML içinde “Link does not exist” döndürdü. Sağlayıcının [Baidu alternatifi](https://pan.baidu.com/s/154As2kzHZczMipuoZIc0kg) bu ortamda TLS aşamasında doğrulanamadı. [3DD-TTA #2](https://github.com/hamidreza-dastmalchi/3DD-TTA/issues/2) ve [MATE #3](https://github.com/jmiemirza/MATE/issues/3) üzerinden yazarların tam dizi kopyasına ulaşamadım.
- [Code/Run] [SMART-PC](https://github.com/AliBahri94/SMART-PC#data-preparation) ve [Purge-Gate](https://github.com/MosyMosy/Purge-Gate#data-preparation) aynı [Drive klasörüne](https://drive.google.com/drive/folders/1v2VP-K0x0TIsPjpmJox6j-CgVPMLhe6Q) işaret ediyor. [shapenetcore_c.zip](https://drive.google.com/file/d/1vNES0J868wAc7JomENAPm2RhV6f_UaW7/view) tek kaynaktır. İki bağlantı bağımsız doğrulama sağlamıyor.
- [Run] 7.501.212.590 baytlık ZIP64'ün merkez dizini 153.949 girdi içeriyor. Yalnız gerekli 17 NPY üyesinin tamamı HTTP aralıklarıyla okundu. Sıkıştırılmış 3.507.797.911, açılmış 4.027.362.588 bayt. Her üyede başlık, boyut, ZIP CRC32 ve SHA-256 doğrulandı. Ek `data_scale_5.npy` için yalnız başlık okundu. PLY'ler indirilmedi. Tüm ZIP'in SHA-256'sı alınmadı. Hazır dizilerde CAD kimliği yok.

## 2. Hazır ShapeNet-C paketinin denetimi

[Run] Özel yerel hazırlık dizini ana çalışma kopyasında `result/preparation/shapenet_20261226/`. Veri, üç model dosyası ve SHREC CSV'si toplam 4.807.672.212 bayt (4,81 GB). Bu dosyalar Git'e eklenmedi. Ayrı bir çalışma ağacında `S` değişkeni bu dizinin mutlak yolunu göstermeli. Dosya manifesti aynı dizinde ve [araştırma kayıtlarında](evidence/shapenet_20261226/SHA256SUMS) bulunuyor.

| Yerel yol | Biçim |
|---|---|
| `data/shapenet_c/data_original.npy` | ZIP'teki `shapenetcore_c/clean.npy` ile aynı baytlar, float32 [10261,2048,3] |
| `data/shapenet_c/label.npy` | int64 [10261,1], 0–54 arası her etiket mevcut |
| `data/shapenet_c/data_<tür>_5.npy` | float32 [10261,N,3], her türün N değeri aşağıda |
| `checkpoints/` | Point-MAE, CloudFixer ShapeNetCore difüzyonu ve Point2Vec |
| `shapenet_split.csv` | SHREC16 referans listesi, ZIP'in satır manifesti olarak kullanılamaz |

| N | [Kanonik listedeki](../research_artifacts.py#L11) bozulma adları |
|---:|---|
| 1.024 | `density_inc` |
| 1.536 | `lidar` |
| 1.673 | `density` |
| 1.748 | `cutout` |
| 2.048 | `uniform`, `gaussian`, `impulse`, `distortion_rbf`, `distortion_rbf_inv`, `shear`, `rotation`, `distortion`, `occlusion` |
| 2.150 | `background` |
| 4.096 | `upsampling` |

[Run] Tüm diziler `allow_pickle=False` ile açıldı. Koordinatlar sonlu, her satırda en az bir eksende sıfırdan büyük bir koordinat aralığı var. Temizde nokta sırasını koruyan bayt özetleriyle 10.261 farklı bulut var. En büyük mutlak merkez koordinatı 1,15×10⁻⁵'in altında, en uzak nokta yarıçapı 0,99999982–1,00000012 aralığında. Temiz veri birim küre ile uyumlu. Birim küp normalizasyonu farklı bir işlem.

**Dosyalar gerçekten aynı nesne sırasını izliyor mu?** [Run] Aşağıdaki kontroller, ilk 128 nesnedeki her nokta sütununun koordinatlarını art arda dizip en yakın temiz sütunu arayarak ortak permütasyon adayını elde etti. Her ilgili türde 2.048 farklı sütun bulundu. Kontroller 10.261 satırın tümüne uygulandı.

- `gaussian` için eşleştirmeden sonra koordinat farklarının kare ortalamasının karekökü 0,029993. Satır değerleri 0,029008–0,030979. `background` 102 nokta ekliyor. İkisi de makale ekindeki ölçekle uyumlu.
- `cutout`, `density` ve `density_inc` için permütasyona ihtiyaç yok. Her XYZ üçlüsü aynı satırın temiz kümesinde bayt düzeyinde bulunuyor. Çoklu tekrarlar serbest.
- `background` ve `upsampling` ilk 2.048 noktasını ve temiz satırı ayrı ayrı sınırlayıcı kutunun ortasına taşıyıp en uzun kenarı 2'ye getirdikten sonra maksimum koordinat farkı 2,54×10⁻⁷'nin altında. Doğrudan ham ölçek karşılaştırması başarısız.
- `rotation` ve `shear` için merkezleme ve satır başına en küçük karelerle doğrusal dönüşümden sonra en büyük mutlak fark 2×10⁻⁷'nin altında.

[Open] Bulgular bu sekiz bozulmada aynı başlangıç geometrisini kuvvetle destekliyor. Kalan yedi türde, özellikle görünüşten üretilen LiDAR ve Occlusion'da satır kimliğini doğrulamıyor. Tek bir `label.npy` dosyasının bulunması da etiketlerin tüm satırlara doğru bağlandığının kanıtı değil.

### Yeniden üretici ile farklar

[Code] [3DD-TTA](https://github.com/hamidreza-dastmalchi/3DD-TTA/blob/107305fd7baf40b359f31c07d235599198be7324/datasets_mate/create_corrupted_dataset.py#L840-L884), [MATE](https://github.com/jmiemirza/MATE/blob/674194493d0710f3926fa814c5bac7bfa22dac97/datasets/create_corrupted_dataset.py#L840-L884), [SMART-PC](https://github.com/AliBahri94/SMART-PC/blob/main/datasets/create_corrupted_dataset.py) ve [Purge-Gate](https://github.com/MosyMosy/Purge-Gate/blob/main/datasets/create_corrupted_dataset.py) üzerinden okunan üreticiler aynı Git dosya kimliğine sahip (`2764cf0e6733f68d2984526a4c095289083f47d5`). Tohum satırı yorumda, şiddet döngüsü `[8]`. `density_inc` 2.048 noktadan yerine koymadan 4.096 nokta seçmeye çalışıyor. Değiştirilmeden bu kodu çalıştırmak hazır paketi üretmiyor.

[Code] [Tez dalındaki sürüm](../datasets_mate/create_corrupted_dataset.py#L813-L906) tohum ve şiddet seçimini destekliyor, örneklem sayısını üstten sınırlandırıyor. Yine de [density_inc](../datasets_mate/create_corrupted_dataset.py#L526-L545) çıktısı 2.048, [LiDAR](../datasets_mate/create_corrupted_dataset.py#L656) çıktısı 768 nokta. Hazır pakette bunlar sırasıyla 1.024 ve 1.536. Ayrıca temiz dalda da sütunlar karıştırılabiliyor. `clean.npy`'ye karşılık sınıflandırıcı `data_original.npy` bekliyor. Hazır paketi kullanırken hiçbir noktayı tekrar örneklemeden yalnız dosya adına uyum sağlandı.

[Paper/Code/Inference] [MATE yazarının yanıtı](https://github.com/jmiemirza/MATE/issues/2), yayımlanan değerlendirme okuyucusu, `_5.npy` dosya adları ve Gaussian/Background ölçüleri birlikte şiddet 5'i destekliyor. Özgün rastgele üretim akışını belirlemiyor. `scale` ek bir üretici seçeneği. 15 türün ortalamasına veya temiz kontrole eklenmemeli.

### 55 sınıflı modeller

| Dosya | Denetlenen sonuç | Kullanım |
|---|---|---|
| `shapenet_jt.pth` | 351.649.311 bayt, SHA-256 `0e2a3ec9…0416b345`, 227 durum girdisi, son katman [55,256] | Birincil sınıflandırıcı |
| `diffusion_model_transformer_shapenetcore.npy` | 159.801.477 bayt, `a54af2b6…241b5126`, 158 durum girdisi | XYZ ve CloudFixer için ortak önsel adayı |
| `point2vec_shapenetcore.ckpt` | 265.609.829 bayt, `ff52d696…bdd592c1`, 180 durum girdisi, son katman [55,256] | Sınıf sırası ve giriş dönüşümü doğrulandıktan sonra ikinci mimari |

[Run] [3DD-TTA](https://drive.google.com/drive/folders/1MTH8WpOqfAIiZ0DZV9p-tSKiDgQ_Id5A) ve [MATE](https://drive.google.com/drive/folders/1TR46XXp63rtKxH5ufdbfI-X0ZXx8MyKm) klasörlerindeki `shapenet_jt.pth` dosyaları ile [CloudFixer](https://drive.google.com/drive/folders/1nkoyupwKIxUOkoI8qmrqFb03EpjPmB6e) klasöründeki `pointMAE_shapenetcore.pth` tamamen aynı. Üç dosyanın SHA-256 değerleri [tek kayıtta](evidence/shapenet_20261226/audit.json) aynı içerik altında toplandı. Sınıflandırıcıları yeniden eğitmeden aynı ağırlıklarla çalışmak mümkün.

[Run] PyTorch 2.16.0 ve NumPy 2.4.6 ile yalnız CPU'da, ağırlıklar için `weights_only=True` kullanıldı. Point-MAE'de `base_model` altındaki `module.` öneki kaldırıldı. [tta_shapenet.yaml](../cfgs/tta_shapenet.yaml) ile parametre anahtarları ve boyutları `strict=True` geçti. Parametresiz CUDA KNN, Chamfer, DropPath ve yardımcı modüller yalnız model kurulumu için yer tutucularla temsil edildi. Gerçek yerel uzantılar, ileri geçiş ve doğruluk sınanmadı.

[Run/Code] `.npy` uzantılı difüzyon dosyası PyTorch durum sözlüğü. [CloudFixer get_model](https://github.com/shimazing/CloudFixer/blob/f043e24414fcf4165fdc892abff21215c9989141/diffusion/build_model.py) ile Transformer, 500 adım, `polynomial_2`, 10⁻⁵ ve L2 ayarlarıyla katı yükleme geçti. [Gamma kontrolü](../cloudfixer_diffusion.py) yazarın EMA sabit noktasıyla uyumlu. PointDA'ya ait `diffusion_model_transformer_shapenet.npy` ile gamma aynı, 156 dinamik tensörün hiçbirinin bütünü aynı değil. İki dosyayı birbirinin yerine kullanmayalım.

[Open] Dosya adı, eğitimde hangi CAD kimliklerinin kullanıldığını, eksenleri ve normalizasyonu kanıtlamıyor. [CloudFixer eğitim girişi](https://github.com/shimazing/CloudFixer/blob/f043e24414fcf4165fdc892abff21215c9989141/train_dm.py#L185-L199) 55 sınıflı bu dosyanın tüm geçmişini vermiyor. Eğitim/test örtüşmesi bilinmediği sürece “hiç görülmemiş CAD'ler” iddiası kurulmamalı. Aynı önseli CF ile XYZ'de tutmak yöntem farkını yorumlamayı kolaylaştırır. ModelNet40 önseliyle aktarım ayrı bir kontrol olabilir.

[Code/Run] LION'un `unconditional_all55` ağırlığının [köken kaydı](cloudfixer_scannet_scanobjectnn_lion_provenance_20261122.md) ve Point2Vec kayıtları `ShapeNetCore.v2.PC15k` yolunu işaret ediyor. Bu, yoğun eğitim nokta bulutlarına dair bilgi. Mevcut 3DD-TTA çıkarımı HDF5 veya PC15k gerektirmeden hazırlanmış NPY dosyalarını okuyor. Point2Vec'te 1.024 nokta ve merkezleme/birim küre bilgisi var. [Yerel yükleyici](../scripts/run_cloudfixer_point2vec.py#L65-L75) 40 sınıfa bağlı. [Yazarın sınıflandırıcısı](https://github.com/shimazing/CloudFixer/blob/f043e24414fcf4165fdc892abff21215c9989141/classifier/point2vec/models/classification.py#L164) ve [ShapeNet55 sıralaması](https://github.com/shimazing/CloudFixer/blob/f043e24414fcf4165fdc892abff21215c9989141/classifier/point2vec/datasets/ShapeNet55.py#L28) ayrıca denetlenmeli. 55 çıkışın anlam sırası veya bu dosyanın katı yüklemesi henüz doğrulanmadı.

## 3. CloudFixer için PointDA-10

[Paper] [CloudFixer bölüm 5.1 ve Tablo 5](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/04603.pdf#page=11), [ek E.2 ve G](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/04603-supp.pdf#page=3) ve [PointDAN Tablo 1](https://proceedings.neurips.cc/paper_files/paper/2019/file/3341f6f048384ec73a7ba2e77d2db48b-Paper.pdf#page=7) birlikte okunduğunda hedef sürüm **PointDA-10'un ShapeNet-10 alt kümesi**. PointDAN, 55 kategorili ShapeNetCore'dan ortak kategorileri ve yüzeyden uniform örneklemeyi anlatıyor. Alt kümenin tümünü belirli bir ham v1 veya v2 arşivine bağlayan bir sürüm bildirimi saptamadım.

[Paper] DGCNN sonuçları aşağıda. M, S ve S* sırasıyla PointDA ModelNet, ShapeNet ve ScanNet. Tek oylu CloudFixer ve uyarlamasız kaynak karşılaştırılıyor. Üç oylu sürüm ile sınıflandırıcıyı da güncelleyen CloudFixer-O ayrı deneyler.

| Yön | Kaynak modeli | CloudFixer | Fark (puan) |
|---|---:|---:|---:|
| **M → S** | %81,38 | %83,46 | +2,08 |
| **S* → S** | %64,69 | %67,85 | +3,16 |
| S → M | %77,10 | %77,80 | +0,70 |
| S → S* | %44,83 | %43,30 | −1,53 |
| M → S* | %52,23 | %53,12 | +0,89 |
| S* → M | %62,03 | %63,97 | +1,94 |

[Code/Run] [PointDAN](https://github.com/canqin001/PointDAN) ve [CloudFixer](https://github.com/shimazing/CloudFixer) aynı [PointDA_data.zip](https://drive.google.com/file/d/1-LfJWL5geF9h0Z2QpdTL0n4lShy8wy2J/view) arşivine işaret ediyor. Önceki deneyden kalan `result/preparation/pointda10_scannet_t50_20261201/assets/PointDA_data.zip`, [mevcut makbuzla](evidence/pointda10_scannet_t50_20261201/official_assets.json) boyut ve SHA-256 düzeyinde eşleşti. `PointDA_data/shapenet/<sınıf>/{train,test}/*.npy` altında 19.870 dosyanın tamamı sonlu float64 [1024,3]. Ham XYZ baytları birebir aynı olan eğitim/test çifti bulunmadı. Bu test dönüşmüş geometrileri dışlamıyor.

| Sıra | Sınıf | Eğitim klasörü | Test | SHREC16 ile dosya adı üzerinden bağlantı |
|---:|---|---:|---:|---|
| 0 | bathtub | 599 | 85 | 02808440 |
| 1 | bed | 167 | 23 | 02818832 |
| 2 | bookshelf | 310 | 50 | 02871439 |
| 3 | cabinet | 1.076 | 126 | 02933112 |
| 4 | chair | 4.612 | 662 | 03001627 |
| 5 | lamp | 1.620 | 232 | 03636649 |
| 6 | monitor | 762 | 112 | 03211117 |
| 7 | plant | 158 | 30 | Kısmi ve birden fazla synset |
| 8 | sofa | 2.198 | 330 | 04256520 |
| 9 | table | 5.876 | 842 | 04379243 |
| | **Toplam** | **17.378** | **2.492** | |

[Run] `plant` hariç dokuz sınıfta altı haneli dosya gövdelerini SHREC `id` alanına bağladım. 17.220 eğitim dosyasının hepsi ilgili synset'in `train` bölümünde. **2.462 test dosyasının hepsi aynı sınıfların `val` bölümünde.** `plant` için uzun gövdeleri `modelId` ile birleştirince 188 dosyanın 71'i eşleşiyor. Eğitimde 56 train, 2 test ve 100 eşleşmeyen var. Testte 10 train, 1 val, 2 test ve 17 eşleşmeyen var. Eşleşen kimlikler `03991062` ve `03593526` altında. [PointDAN'daki ilgili tartışma](https://github.com/canqin001/PointDAN/issues/22) ile birlikte bu bulgu, tek bir synset veya rastgele %20 ayırarak PointDA testini kurmanın neden güvenilir olmadığını gösteriyor. Kimlik eşleşmesi nokta koordinatlarına dair kanıt değil.

[Code/Run] [19 Aralık aktarım incelemesi](transfer_validity_20261219.md#shapeneti-hedef-olarak-kullanmak) ve [nihai altı yön planı](plans/submission_20261218.md) dört yönde başarı ölçümünü yöntem sabitlenene kadar erteliyor. Bu veri incelemesinde hedef dosyaları, etiket sayımları ve okuyucu davranışı görüldü. Model tahmini veya doğruluk elde edilmedi. Bu erişimi kayda geçirelim ve ileride yalnızca performansın önceden ölçülmediğini söyleyelim. Toplam altı yön tamamlanmadan ortalama açıklamayalım.

**Projeye bağlama sırası**

1. [Code] [CloudFixer adapt.py](https://github.com/shimazing/CloudFixer/blob/f043e24414fcf4165fdc892abff21215c9989141/adapt.py#L384-L397) içinde `shapenet` doğrudan `PointDA10`'a yönlenir. [Okuyucu](https://github.com/shimazing/CloudFixer/blob/f043e24414fcf4165fdc892abff21215c9989141/datasets/dataloader.py#L415-L557) sınıf sırasını `train` klasörlerinden çıkarır. Test dosyalarını sıralar, float32 XYZ'ye çevirir. `train` ve `val` istenirse eğitim listesinin indeks mod 10 değerleriyle ayrıca bölünmesi, yukarıdaki SHREC ilişkisinden bağımsız.
2. [Run] Okuyucunun ve dönüşümün sabitlenmiş kaynak kodunu CPU'da ayrıştırıp 2.492 test girdisini okudum. `plant` hariç [X çevresinde −π/2 dönüşü](https://github.com/shimazing/CloudFixer/blob/f043e24414fcf4165fdc892abff21215c9989141/utils/pc_utils.py#L345-L353) uygulanıyor. Satır vektörüyle çıktı `(x,−z,y)`. 1.024 nokta olduğundan FPS/doldurma gerekmedi, bütün maskeler geçerli ve indeksler özdeş. `plant` istisnası etiket kullanıyor. Birincil etiketsiz protokolde önceden seçilen tek dönüşümü istisnasız tüm sınıflara uygulayalım. Sentetik etiketleri değiştirdiğimizde XYZ, maskeler, indeksler ve tahminler sabit kalmalı. Yazar okuyucusunun sınıfa bağlı davranışını ayrı bir tanı satırında gösterelim.
3. [Code/Inference] İlk yön M → S için kaynak `dgcnn_modelnet_best_test.pth` ve `diffusion_model_transformer_modelnet.npy`. Buradaki `modelnet` PointDA'nın 10 sınıflı kaynağıdır. `modelnet40`, `shapenet` veya `shapenetcore` ile karıştırılmamalı. S* → S için [CloudFixer klasöründe](https://drive.google.com/drive/folders/1nkoyupwKIxUOkoI8qmrqFb03EpjPmB6e) `dgcnn_scannet_best_test.pth` ve `diffusion_model_transformer_scannet.npy` listeleniyor. Bu iki dosyayı ayrıca denetlemek gerekir.
4. [Code] [Önceki çalıştırıcı](../scripts/run_pointda10_scannet_t50.py) 1.769 ScanNet girdisi, H5 biçimi ve o hedefin tekrar temizleme adımlarına bağlı. Yeni 2.492 satırlık manifestte sıralı bağıl yol, sınıf sıra numarası ve giriş özeti tutulmalı. Mevcut ScanNet arşivine yazılmamalı.
5. [Paper/Code/Inference] [Ek G](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/04603-supp.pdf#page=5) merkezleme ve birim varyans tarif ediyor. Yayımlanmış PointDA test okuyucusunda `random_remove=False` iken ölçek ayarı tek başına bu dönüşümü yapmıyor. Yazar kodunun girişini ve difüzyon için açıkça merkezlenip standartlaştırılan girişi ayrı kaydetmek, sınıflandırıcı çerçevesine dönüşü her yöntemde eşlemek gerekir. [Önceki ScanNet ölçümü](pointda_plain_cf_20261202.md) bu ayrımın büyük fark yaratabildiğini gösterdi.

## 4. Hugging Face arşivlerinden üretim

[User report/Code] Kullanıcının [ShapeNetCore-archive](https://huggingface.co/datasets/ShapeNet/ShapeNetCore-archive) v1 ve v2 erişimi var. Bu incelemede yalnız [yayımlanan dosya bilgileri](https://huggingface.co/api/datasets/ShapeNet/ShapeNetCore-archive?blobs=true) okundu. Korumalı ZIP içerikleri açılmadı. [Sabit sürüm](https://huggingface.co/datasets/ShapeNet/ShapeNetCore-archive/tree/6305b350216d5d5aa6572d1e59e39ea97c4ea4bf) altında v2 arşivi 26.793.802.707 bayt, v1 arşivi 32.194.983.873 bayt. [ShapeNet koşulları](https://huggingface.co/datasets/ShapeNet/ShapeNetCore-archive) doğrultusunda CAD'leri ve türetilmiş veriyi özel araştırma alanında tutalım. Açık depoda yalnız kaynak bağlantıları, sayı ve dosya özetleri bulunsun.

| Hedef | En kısa yol | Ham v2'nin rolü |
|---|---|---|
| 55 sınıflı hazır test | Denetlenmiş 17 NPY ve ortak Point-MAE | Gerekli değil |
| 3DD-TTA ile daha güçlü eşleme | Özgün HDF5 ve kimlikleri, tercihen yazarın bozuk dizileri | Kimlik kısıtları biliniyorsa kontrol sağlar |
| Şeffaf, yeniden üretilebilir yeni benchmark | v2 + SHREC + sabit örnekleme ve üretici | Uygun kaynak, ayrı sürüm adı gerekir |
| PointDA-10 | Resmî ZIP | Özel `plant` seçimi ve nokta örneklemesi nedeniyle tek başına yetersiz |

[Inference] **Yeniden üretim gerekiyorsa yalnız v2 ile başlayalım.** v1, kaynağının v1 olduğu bilinen bir örnek için ayrı incelemede işe yarayabilir. Eksik v2 modellerini sessizce v1 ile tamamlamayalım. [CloudFixer'daki üçgen ağ okuyucusu](https://github.com/shimazing/CloudFixer/blob/f043e24414fcf4165fdc892abff21215c9989141/datasets/shapenetcore.py#L64) v1 için `model.obj`, v2 için `models/model_normalized.obj` bekliyor. Bu okuyucunun varlığı, CloudFixer Tablo 5'in ham OBJ dosyaları kullandığı anlamına gelmiyor.

### Dönüşüm reçetesi

1. **İndirmeyi sabitle.** Yetkili Hugging Face ortamında `hf_hub_download(repo_id="ShapeNet/ShapeNetCore-archive", repo_type="dataset", filename="ShapeNetCore.v2.zip", revision="6305b350216d5d5aa6572d1e59e39ea97c4ea4bf")`. Kimlik bilgisi koda eklenmez. Beklenen SHA-256 `10ea5262bdb2a1402c1dd8e7d7a1e8c3ea73ce47b4a1f55b3c2ce4fcc946180d`. Önce ZIP dizinini ve varsa iç arşivleri listele. Yalnız gereken dosyaları güvenli bağıl yollara çıkar.
2. **Kimlikleri koru.** `synsetId`, `modelId` ve altı haneli `id` alanlarını metin olarak oku. Başlangıç sıfırlarını sakla. `<synsetId>/<modelId>/models/model_normalized.obj` ile SHREC'i birleştir. Eksik, tekrar, sıfır alanlı veya okunamayan ağları kimlik ve gerekçeyle raporla. Bölümler arası model kesişimini denetle. HDF5 kimlikleri bulunursa onların sırası öncelikli. Yoksa SHREC testinin erişilebilen satırlarını belirli bir sırada sakla. Sayıyı 10.261'e zorlamadan farklı sürüm olarak adlandır.
3. **Etiketleri sabitle.** Orijinal sınıf listesi, satır adları veya eğitim sözlüğü ile `synsetId → sınıf` bağlantısını test tahminlerine bakmadan kur. Temiz referanstan frekansları denetle. Birden fazla olası eşleme kaldıysa 55 çıkışlı hazır modelle sınıf doğruluğunu raporlama. Sıfırdan eğitim gerekiyorsa yeni seçimleri ayrı protokol olarak tanımla.
4. **Önerilen örnekleme.** Ekseni koruyarak tüm geçerli üçgen yüzeyleri birleştir. Alanla orantılı yüz seç, üçgen üzerinde uniform barysentirik örnekle yoğun bir aday havuzu oluştur. Örneğin 16.384 aday, model kimliğinden türetilen sabit tohum ve benzersiz FPS ile 2.048 noktaya in. `p ← p − mean(p)`, sonra `p ← p / max‖p‖₂` uygula. Sıfır yarıçapı hata say. Bu aday havuzu, FPS başlangıcı ve normalizasyon tarifinin ayrıntıları bizim önerimiz. Sağlayıcı FPS, merkezleme ve ölçeklemeyi doğruluyor. Başlangıç noktası, yoğunluk, tam rastgelelik ve sıra bilgisi yok.
5. **Ara biçimi yaz.** [Bozulma üreticisinin HDF5 okuyucusu](../datasets_mate/create_corrupted_dataset.py#L772-L800) `<main_path>/shapenetcorev2_hdf5_2048/test0.h5`, `test1.h5` şeklinde kesintisiz numaralandırma bekler. Anahtarlar `data` float32 [B,2048,3] ve `label` int64 [B,1]. Her parça için aynı sırada `test0_id2file.json` ile `test0_id2name.json` listelerini sakla. [Tam veri okuyucusu](../datasets_mate/ShapeNetCoreDataset.py#L120-L156) bu yan dosyaları kullanır. Üretici için test parçaları yeterli. Eğitim/validasyon gerekiyorsa `trainN` ve `valN` ayrı hazırlanır. Eski kod dosyaları `r+` ile açtığı için salt okunur arşivlere doğrudan çalıştırma.
6. **Bozulmaları üret.** Temiz diziyi herhangi bir nokta permütasyonundan önce koru. 15 tür ve şiddet 5 için üretici sürümü, RNG, nokta sayıları ve her satırın kaynak kimliğini kaydet. [Yerel üretici](../datasets_mate/create_corrupted_dataset.py#L803-L811) Occlusion/LiDAR için noktalardan normaller ve derinlik 9 Poisson yüzeyi oluşturuyor. `test_meshes/<satır>.ply` sırası, Open3D görünüşü ve başsız görüntüleme ayrı sınanmalı. Doğrudan CAD yüzeyinden görünüş üretmek farklı bir deney. `density_inc` ve LiDAR'ın hazır paketten farklarını açıkça sürümle.
7. **Tekrar denetle.** Geçerli sınıf aralığı, tek etiket, sonlu XYZ, yarıçap, benzersiz nokta sayısı, her bozulmanın satır sırası, normalizasyon ve maskeleri raporla. Bir satır bozulma üretiminde başarısız olursa gizlice düşürme. Düzeltip aynı kimlikle yeniden üret veya eksik kolu açıkça işaretle. Farklı paketlerin bozulmalarını tek bir sonuçta birleştirme.

[Inference] Sadece 55 sınıflı TTA karşılaştırması hedefleniyorsa yeni 26,79 GB indirme, eğitim ve Open3D üretimi bu aşamada bilimsel belirsizliği azaltmıyor. Yeni v2 hattının asıl getirisi, her CAD modelinin kökeni ve bozulma sürecini açıkça belgeleme olanağı.

## 5. Yerel entegrasyon ve deney sırası

### Bugün çalışan veri yolu

[Code/Run] [run_baseline.py](../run_baseline.py#L843-L887) üzerinden `parse_arguments`, `build_config` ve `selected_data_path` ile üç seçim doğrulandı. Temiz `source_only`, 15 türde `source_only` ve 15 türde `3dd_original` doğru dosyalara ve 55 sınıfa çözümlendi. [PointDataset](../utilities_3dd_tta.py#L23-L39) sınıfının kodu CUDA bağımlılıklarından ayrı yüklenerek 16 giriş dizisinin her birinde 0, 5163 ve 10260. satırlar CPU'da okundu. Etiketler [N,1] olarak kalabilir, değerlendirme [düzleştiriyor](../run_baseline.py#L635-L701).

[Inference] Aşağıdaki örnek, hazır CUDA ortamına aktarılan özel kopya için ilk kaynak kontrolü. Ortak tez dalının kökünden çalıştırılacak. `S` dosya manifestinin bulunduğu dizin. Yalnızca dosya kontrolü ve komut çözümlemesi sınandı. Bu komutlarla GPU çalıştırılmadı.

```bash
S="$PWD/result/preparation/shapenet_20261226"
(cd "$S" && shasum -a 256 -c SHA256SUMS) || exit 1
D="$S/data/shapenet_c"
common=(--dataset-name shapenet-c --dataset_root "$D" --label_path "$D/label.npy"
        --pointmae_config cfgs/tta_shapenet.yaml --pointmae_ckpt "$S/checkpoints/shapenet_jt.pth"
        --batch_size 32 --seed 0 --max-batches 0)
kinds=(uniform gaussian background impulse upsampling distortion_rbf distortion_rbf_inv
       density density_inc shear rotation cutout distortion occlusion lidar)
python run_baseline.py legacy "${common[@]}" --method source_only --corruptions original
python run_baseline.py legacy "${common[@]}" --method source_only --corruptions "${kinds[@]}"
```

[Code] `--max-batches` varsayılanı 2. Temiz kontrol tek başına çalışıyor. Uyarlamasız yol dosyadaki noktaları doğrudan FPS(1024) ile Point-MAE'ye veriyor. `source_only` bir değerlendirme kipi, [MATE klasöründeki](https://drive.google.com/drive/folders/1TR46XXp63rtKxH5ufdbfI-X0ZXx8MyKm) `shapenet_src_only.pth` ise ayrı eğitim ağırlığı. İlk kıyasta her iki tarafta da `shapenet_jt.pth` kullanılmalı. Varsayılan ModelNet YAML'ına ve 40 çıkışlı ağırlıklara dönülmemeli.

[Code/Inference] 3DD-TTA için ikinci komuttaki `--method source_only` yerine `--method 3dd_original --gamma 0.01 --eta 0.01 --lambdaa 0.96 --lion-eval-mode` ve doğrulanmış `--diff_config`, `--diff_ckpt` kullanılmalı. LION dosyaları yeni pakette bulunmuyor. [Yerel kod](../main_3dd_tta.py#L90-L122) kutu merkezleme ve ölçekleme, rastgele alt örnekleme veya komşularla 2.048'e tamamlama, 3,3885 ile ölçekleme, döndürme, LION, ters dönüş, yeniden kutu normalizasyonu ve FPS(1024) uyguluyor. DDIM çizelgesi 100, geriye adım sayısı çoğunda 5 ve Background'da 35. Bu son seçim bozulma adını kullanıyor. λ varsayılanı 0,95, makale 0,96. Ham ağırlıklar ve eval kipi yerel sabit kontrol seçimi. [Yeniden üretim farkları](reproduction_gap.md) nedeniyle birebir yazar çalıştırması diye sunulmamalı.

### CF ve Sıfır XYZ için eklenecekler

[Code] [CloudFixer'ın standart girişinde](https://github.com/shimazing/CloudFixer/blob/f043e24414fcf4165fdc892abff21215c9989141/adapt.py#L464-L474) Point-MAE yapılandırması ModelNet'e bağlı. Tezdeki [eşli protokol](evidence/paired_final_20261220/protocol.py) iki kümenin 581/15 ve 2468/40 sözleşmelerini sabitliyor. [Genel çalıştırıcının tarihsel yolu](../scripts/cloudfixer_surface_four_runtime.py#L65-L85) Gauss gürültüsü çekiyor. Sıfır başlangıç için [doğrulanmış sıfır gürültülü yolu](evidence/scan_priors_20261220/priors.py#L99-L126) ve [CF9 kontrolünü](evidence/cf9_components_20261223/inference.py#L12-L55) esas almak gerekir. Önceki deneylerin kayıtlarını değiştirmeden yeni veri ve sınıflandırıcı bağdaştırması eklenmeli.

- **Girdi ve çerçeve.** `shapenet_c` için sayıyı manifestten doğrula. Ortak arayüzde `[1,N,3]` XYZ, geçerli nokta maskesi, kaynak indeksleri ve satır kimliği tut. Etiket yalnız puanlamaya gider. Değişken N değerlerini kalıcı olarak 1.024'e indirme. Özellikle 2.150 ve 4.096 noktalı dosyalarda 2.048'lik geçerli altküme maskesini ve tam bulut uzunluğunu ayır. [CloudFixer okuyucusunda](https://github.com/shimazing/CloudFixer/blob/f043e24414fcf4165fdc892abff21215c9989141/datasets/dataloader.py#L278-L337) `rotate=True` birim standart sapma ve x ekseninde dönüş ekliyor. Yalnız veri tipine bakarak yön varsayma. Adaptasyonsuz gidiş-dönüşü, kutu ve küre ölçeklerini, aynı FPS seçimini ve Point-MAE'ye giren eksenleri kontrol et. Ham kaynak ve yalnız aynı ön işlemlerden geçmiş kaynak sonuçlarını ayrı tut.
- **Tekrarlar.** Maske politikasının `occlusion`, `density_inc` ve `lidar` adlarını kullandığını raporla. Doğrudan aktarımda bir bellek sorunu var. [Yazar filtresi](https://github.com/shimazing/CloudFixer/blob/f043e24414fcf4165fdc892abff21215c9989141/datasets/dataloader.py#L284-L305) karesel uzaklığı 10⁻⁸'den küçük üst üçgen çiftlerinin sayısı P için P×P karşılaştırması yapıyor. LiDAR'da 0 tabanlı **5163** satırında 1.536 konum yalnız 4 farklı XYZ'den oluşuyor. Tekrar sayıları 357, 374, 391, 414. P=295.033. Yalnız float64 dizi 8P² bayt, yaklaşık **648,53 GiB**. Bu bir bellek tahmini, OOM deneyi yapılmadı.
- **Önerilen dar düzeltme.** Aynı `row < col` çiftlerinde, eşik veya sıra değişmeden `(row.reshape(-1,1) == col).astype(float).sum(-1) == 0` yerine `~np.isin(row, col)` kullan. Her iki yol da satır değerinin sütun indeksleri arasında hiç geçmemesini sınar. 30 örneğin 29'unda özgün ifadeyle, uç örnekte Python kümesiyle eşitlik ve `mask[index]` geçerliliği sınandı. Çalıştırıcıya henüz uygulanmadı. Bu değişiklik P×P dizisini önler, N×N uzaklık hesabı kalır.
- **Sayısal uçlar.** LiDAR'da farklı XYZ sayısı en az 4, medyan 794, en fazla 846. `density_inc` için 915/945/971. İki türde de her satır tekrarlı. `occlusion` için 176 tekrarlı satır var. [PCA](../cloudfixer_rotation.py#L102-L122) 6'dan az destekle öneri yapmıyor, yüzey denetimi 17 farklı nokta arıyor. [CloudFixer k=5](https://github.com/shimazing/CloudFixer/blob/f043e24414fcf4165fdc892abff21215c9989141/utils/pc_utils.py#L19-L50) için geçersiz komşular, normlar, FPS tekrarları ve sonlu logitler gerçek çalıştırmada ayrıca denetlenmeli. Uç örneği testten çıkarmayalım.

### Önerilen deney ve karar ölçütleri

[Inference] Aşağıdaki sıra bir öneri. Yeni bir tez referansı seçilmedi.

1. **Ön kontrol.** Tüm dosya özetleri, etiket aralığı, eksen dönüşü, uç örnek, her N için bir örnek ve son eksik parti. Ağırlık yüklemede eksik/fazla anahtar, sonlu olmayan tensör, farklı giriş kimliği veya bellek hatasında tam koşuyu başlatma. Sınıf anlamlarını model tahminlerine göre değiştirme. Küçük pilotla yalnız teknik geçerliliği, bellek ve süreyi ölç.
2. **Kaynak ve 3DD-TTA.** Önce temiz ve 15 türde dondurulmuş kaynak. 3DD-TTA Tablo 1'in kaynak satırını tür tür kontrol et. Büyük sistematik sapmada sınıf sırası, yakın eşleşen örnekler, FPS, eksen ve ölçek araştırılsın. Yalnız ortalamanın %59,3'e yaklaşması veri özdeşliğini kanıtlamaz. Ardından LION ile aynı veri üzerinde ayrı karşılaştırma yap.
3. **Tez karşılaştırması.** Tek nesne, aynı dondurulmuş Point-MAE, aynı XYZ ağırlığı ve girdi çerçevesi. Hizalı kaynak, tek oy CF9, tek oy CF30, Sıfır XYZ t0 ve PM. XYZ için t80, sıfır ek gürültü, 8 ters adım + t0, %95 koruma, τ=0,1, t50'de yüzey onaylı PCA, PM'de t20/t10/t0 olasılıklarının eşit ortalaması. PM−CF9 eşit denoiser çağrısında ana yöntem farkı, t0−CF9 eşit tek sınıflandırmada kontrol, PM−t0 okuma katkısı. CF30 ayrıca raporlanır. PM üç sınıflandırma yaptığı için dokuz ağ çağrısı eşit toplam maliyet demek değildir.
4. **Kapsam.** Tohum 0 ile önceden sabitlenmiş ilk tam ölçüm, stokastik kollar için 1 ve 2 tekrarları. Aynı satır kimlikleri ve mümkün olduğunda ortak rastgele seçimler. Her kol ve tohum için 153.915 bozuk, 10.261 temiz, toplam 164.176 karar. Temiz doğruluk ayrı raporlanır. İlk 25 satırdan doğruluk iddiası kurma. Tüm ayarları sonuçları görmeden kilitle. Geliştirme için testten ayrı bölünme kullan.
5. **Raporlama.** Tür başına doğru/toplam, eşit ağırlıklı 15 tür ortalaması, temiz fark, sınıf dengeli hatırlama, eşli değişen kararlar, tohumlar arası dağılım, uçtan uca medyan/p95 süre ve tepe bellek. Aynı nesnenin 15 kez ölçülmesini 15 bağımsız örnek sayma. Kimlik bağı kurulursa nesne düzeyinde ortak yeniden örneklemeyle %95 aralık, kurulamazsa tür içinde eşli aralık ve türler arası bağımlılık sınırlaması. Önerilen başarı koşulu [mevcut CF9 planındaki](cf9_components_20261223.md) gibi bozuk farkın %95 alt sınırı >0, temiz farkınki >−1 puan. Kanıt yetersizse üstünlük iddiası kurulmaz. [Deney ve arşiv protokolü](experiment_protocol.md) uygulanır.

[Open] Özgün HDF5 veya yazar dizileri bulunur ve farklı çıkarsa hazır paket ayrı bir çalışma olarak kalır. 55 etiketin anlamı, önselin eğitim örtüşmesi ve eksen yönü netleşmeden tam yeniden üretim veya görülmemiş nesnelere genelleme iddiası yok. Kod tabanındaki veri üreticisi, modeller ve deneyler değiştirilmedi. Eğitim veya GPU çalışması yapılmadı, yeni doğruluk ölçülmedi.
