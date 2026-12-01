# PointDA-10 ScanNet hedefinde kilitli t50 baseline

[User report/Code/Open, 2026-12-01] Kullanıcının yetkilendirdiği deney, CloudFixer
Tablo 5’teki ModelNet → ScanNet ve ShapeNet → ScanNet koşullarına güncel
`pose_pca_surface_t50` yöntemini taşır. Başlangıç `8caf892`, dal
`experiment/pointda10-scannet-t50-20261201`. [Sabit protokol](current_baseline.md) ·
[Girdi sözleşmesi](cloudfixer_scannet_scanobjectnn_lion_provenance_20261122.md#6-pointda-10-scannet-hedefi-için-t50-protokolü)

Seed 2, B1, tamamı doğrulanacak resmî `scannet/test_*.h5` ve 10 sınıf.
Yayımlanan kaynak DGCNN ve ilgili XYZ prior her yönde eşlenir. Yazarın
PointDA10 test dönüşümü ve maskesi korunur. Öncelik tam source-only sayım,
ardından küçük CUDA smoke, sonra N8/K80/t50 yüzey, tau 0,10, retained 0,95,
t20/t10/gerçek t0 eşit PM. Yayımlanan CloudFixer değerleri toplu referanstır.
Örnek bazında farklar yalnız aynı ID/etiket/girdi hash’i olan arşivlenmiş
kontrol tahminlerinden çıkarılır.

[Operator] Oturum ailesi `tta-pointda-scannet-t50-a100-20261201-rN`.
İlk envanter sıfır oturum, 667,30 CU. Standart A100 tercih edilir.
ModelNet40-C B1 zamanlarına göre 3.538 yörüngenin salt çıkarımı yaklaşık
15–25 dk. Kanonik on hücre, varlık erişimi, CPU ön işleme, source-only B1,
smoke, blok geri okuma ve kapanış doğrulaması dahil ön tahmin 1–3 saat,
A100 geçmiş tarifeleriyle 8–33 CU. İlk sınır 4 aktif A100 saatidir.
Varlık, sınıf sırası, hash, CUDA ya da Drive bütünlüğü hatası fazı durdurur.
Onay gerektiren hesap etkileşimi kullanıcıya bırakılır.

Çalıştırma sırası: aynı VM’de kanonik cell1, yeniden bağlantı, cell2–10.
Sonra resmi arşiv/4 ağırlık SHA doğrulaması, sabit girdi manifesti, tam
source-only B1 ve küçük CUDA smoke. Eşleşen girdi ve koşu kimliğine bağlanan
32 nesnelik bloklar Drive’da SHA-256 ile yazılır ve okunur. Kesintide yalnız
doğrulanmış blok tekrar kullanılır. Her iki yön için PM, gerçek t0 ve source
top-1, sınıf recall, süre ve eşli onarım/kayıp sayımı ham logitlerden türetilir.
Drive hedefi `MyDrive/thesis/result/pointda10_scannet_t50_20261201`.
Yerel sonuç kökü `result/pointda10_scannet/pose_pca_surface_t50`, hazırlık
`result/preparation/pointda10_scannet_t50_20261201`. Çalışma zamanı, ayrıca
kapatma talimatı gelene kadar korunur.

[Artifact/Code] CloudFixer’ın yayımladığı 761.065.337 baytlık arşivde tek
ScanNet test üyesi `PointDA_data/scannet/test_0.h5` var. Şekli
1.769 × 2.048 × 6. İki kaynak alanın klasörleri aynı 10 sınıf sırasını
doğruladı. Etiket destekleri 26, 85, 146, 149, 801, 41, 61, 25, 134, 301.
Dört resmî checkpoint CPU’da strict yüklemeyi geçti. İki DGCNN 10 çıkışlı.
501 değerlik gamma dizileri yazarın EMA sabit noktasıyla uyumlu.
[Varlık manifesti](evidence/pointda10_scannet_t50_20261201/official_assets.json) ·
[CPU ağırlık denetimi](evidence/pointda10_scannet_t50_20261201/strict_cpu_load.json)

[Code/Run] Resmî arşiv `processed_test.pt` içermiyor. Yazar yükleyicisinin
taze hazırlık dalı ilk bulutu kopya elemesinden sonra 2.048’den 861 noktaya
indiriyor. Yoğun HDF5 dizisinin satırına 861×6 değer yazılırken yayımlanan kod
ön işleme sırasında biçim hatası veriyor. Çalıştırıcı yalnız `load_scannet`
sonucunu bulutların listesine çeviriyor. Yazarın aynı kopya eleme, eksen
dönüşümü, FPS/dolgu, maske ve indeks kodu çalışıyor. Seed 2’den türetilen
özgün-ID başına NumPy seed’i aynı işlenmiş girdiyi iki yönde ve kontrolde
tekrar kullanmaya yarıyor. Test yoluna yeniden merkezleme veya ölçekleme
eklenmedi. İlk A100 standart ve High-RAM istekleri hizmet kapasitesi
hatası verdi. GPU bilimsel ölçümleri beklemede.


[Code/Artifact, 16:12 UTC] 1.769 hazırlanmış girdinin tamamı doğrulandı.
Manifest SHA-256 `19d899e600d52edd99350530044b90051dbaa3712649c6564d1a01078e32fd80`,
hazır XYZ/maske/ind arşivi SHA-256
`27924281bb7f086697eecc1781bd168369c13da8fe52aed9089745b8551a47c6`.
718 bulut kopya dolgusu kullanıyor. En az 24 geçerli nokta var. Nesne
başına eksen standart sapmalarının ortalaması 0,0162–1,1871.
Colab’da bu tam cache yeniden okunup tüm örnek hash’leri doğrulanacak.
Bilimsel kaynak `3edee07`, resmî kaynak `f043e244`. 20.125.132 baytlık
kapalı kaynak/girdi paketi SHA-256
`f1247c017d03af90c37010c5263e2e784c30211f4084fce6839ed5c2bad1ee16`.
`result/preparation/pointda10_scannet_t50_20261201/deployment.json` kesin
koşu kimliğini ve paketi belirtir. 43 hedefli CPU testi, sentetik
yazma/geri okuma arşiv denetimi ve iki gerçek girdiyle (her yönde ID 0)
CPU şekil/donmuş durum kontrolü geçti. CPU tanı denetimi yalnız DGCNN’in
sabit CUDA indis yerleşimini geçici olarak CPU’ya yönlendirdi. GPU
source-only, CUDA smoke ve doğruluk ölçümleri ayrı kabul adımlarıdır.

[Run, CPU ön sayım] Aynı hazırlanmış 1.769 ID’de uyarlamasız DGCNN
ModelNet kaynağında 937 doğru (%52,9678), ShapeNet kaynağında 795 doğru
(%44,9406) verdi. Ham logitler, özgün ID, etiket ve girdi SHA-256 ile
yeniden sayıldı. Bu yerel CPU tanısı, yazarın CUDA sabit konumunu geçici
olarak CPU’ya yönlendirir. Deneyin A100 source-only denetimi ve GPU
gecikmesi ayrı kalır. [CPU tekrar sayım özeti](evidence/pointda10_scannet_t50_20261201/cpu_source_diagnostic.json).

[Operator/Run, 16:40 UTC] 24 kapasite reddinden sonra standart
`tta-pointda-scannet-t50-a100-20261201-r25` atandı. Uç nokta
`gpu-a100-s-ass1b0-p5l5gzhncw8k`, A100-SXM4-40GB (40.960 MiB), hız 8,16 CU/saat.
Kanonik hücre 1 tamamlandı ve Conda yeniden başlatmasından sonra aynı boot ID
`0c906937-5264-48fe-98a4-0dd894f3eca1` doğrulandı. Hücre 2 sürüyor.
Söz konusu kurulumun iş sahibi bu deney dalı ve worktree’dir. İşçi çıktı
uçları yerel `result/preparation/pointda10_scannet_t50_20261201/setup/` altında.

[Operator, 16:47 UTC] Aynı r25 boot’unda hücre 2 Python 3.8 ortamını
doğruladı. Yalnız bilinen fastrlock tekerlek derlemesi ertelendi. İlk
Drive CLI istemi onay olayı oluşmadan 1 ile çıktı. Sunucu r25’i listelerken
ikinci resmî CLI istemi gerçek Google Drive onay sayfasını açtı.
Terminal’de kullanıcı onayı ve Enter bekleniyor. Fiziksel mount doğrulaması
geçince yerel tek denetleyici hücre 3–10’u sırasıyla çalıştırıp mühürlü
GPU paketini çalıştıracak. Bu kayıtta A100 kaynak-only ve bilimsel
çıkarım henüz başlamadı.

[Operator, 16:52 UTC] 20.125.132 baytlık mühürlü kaynak ve girdi paketi
r25’e Colab CLI ile ulaştı. Önceki Drive istemi tamamlanmadı. Yalnız eski
yerel istemci kapatıldı. Aynı VM boot ID ve fiziksel Drive mount yokluğu
CLI’den doğrulandı. Colab’ın bu oturumdaki varsayılan mount süresi
120 saniye. Aynı kurulu CLI’nin resmî hesap onayı akışında sağlayıcı
`timeout_ms=600000` ile yeni istem açıldı. Kullanıcı son Terminal’de Enter
verince fiziksel Drive doğrulaması geçerse setup ve bilimsel çalıştırıcı
otomatik devam eder. r25 canlı tutuluyor.

[Operator, 17:39 UTC] Kullanıcının isteğiyle r25 için yeni Drive onay istemi
17:33:56 UTC’de açıldı. Onay 17:34:04 UTC’de Colab’a ulaştı ve mount
17:34:21 UTC’de tamamlandı. Aynı boot ID’de `/content/drive` fiziksel mount’u
ve KNN wheel erişimi CLI ile doğrulandı. İlk yerel kurulum istemcisi hücre 3
tamamlanma işaretini kaydedemeden sona erdi. Boş günlük saklandı ve aynı VM’de
hücre 3 tekrar çalıştırıldı. KNN wheel kopyası Drive’daki dosyayla eşleşti ve
`POINTDA_SETUP_03_DONE` alındı. Hücre 4 aynı oturumda başlatıldı.

[Operator/Run, 18:10 UTC] Kanonik 10 hücre ve gerçek CUDA/native denetimleri
aynı A100’de geçti. Setup checkout `a458cd46`, Python 3.8.20,
PyTorch 2.1.2+cu121, NumPy 1.21.2. 9.003 baytlık ortam makbuzu SHA-256
`a2c47ba82520360a3c009ace88511f9f9c8cfffb1fbf19a311f5edb7ae70304f`.
ModelNet kaynak kontrolü 937/1.769, ShapeNet 794/1.769 doğru verdi.
CPU tanısına göre ShapeNet sayımı bir örnek değişti. Her kaynak için
56 Drive bloğu kapandı. İlk CUDA smoke, kaynak paketine eklenmemiş
`frame_check.py` içe aktarımında durdu. Aynı boot ve önceki işlemin sonu
doğrulandı. Eksik dosya bilimsel commit `3edee07` üzerinden byte düzeyinde
geri getirildi, SHA-256 `7b660cc5989040af9ad3010ea8198a63999fb5e5e0a62552b89cc763a0c5d4e9`.
Kurtarma aynı koşu yapılandırmasını ve algoritma dosyalarını kullanır.
Kaynak bloklarını yeniden doğrular ve yardımcı modülü Drive ve son arşive
ekler.

## Tam test sonucu

[Run, 2026-12-01 18:23 UTC] Aynı A100’de seed 2 ve batch 1 ile her yön için
1.769 nesne tamamlandı. İki yönde de ID 0, 884 ve 1768’in CUDA smoke
tekrarları bit düzeyinde eşleşti. N8/K80, t50 yüzey onaylı PCA, SCD τ=0,10,
tutulan oran 0,95 ve t20/t10/gerçek t0 eşit olasılık ortalaması kullanıldı.
t60 aday statüsündedir.

### Top-1 ve çıkarım süresi

| Yön | Uyarlamasız DGCNN | t50 + geç PM | Gerçek terminal t0 | PM ort. / p50 / p95, ms/nesne | Uyarlamasız ort. / p50 / p95, ms/nesne |
| --- | ---: | ---: | ---: | ---: | ---: |
| ModelNet → ScanNet | %52,97 (937) | %7,46 (132) | %7,97 (141) | 196,72 / 193,72 / 213,74 | 4,63 / 4,39 / 4,77 |
| ShapeNet → ScanNet | %44,88 (794) | %6,11 (108) | %6,78 (120) | 195,43 / 192,89 / 212,38 | 4,49 / 4,41 / 5,04 |

Uyarlama sayacı CUDA senkronlu tek nesne yörüngesini ve üç DGCNN okumasını
kapsar. PM, bu üç logitten raporlamada hesaplanır. Terminal t0, aynı
yörüngenin son okumasıdır. Host→GPU girdi aktarımı, raporlama ve Drive I/O
sayaç dışındadır. Adaptasyon süresi toplamı ModelNet için 348,00 sn ve
ShapeNet için 345,71 sn. Uyarlamasız toplamlar 8,18 sn ve 7,94 sn.

### Sınıf recall’u (%)

| Sınıf | Test n | ModelNet DGCNN | ModelNet PM | ModelNet t0 | ShapeNet DGCNN | ShapeNet PM | ShapeNet t0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| bathtub | 26 | 57,69 | 0,00 | 0,00 | 42,31 | 0,00 | 0,00 |
| bed | 85 | 37,65 | 44,71 | 38,82 | 3,53 | 3,53 | 4,71 |
| bookshelf | 146 | 31,51 | 0,00 | 0,00 | 28,08 | 0,00 | 2,05 |
| cabinet | 149 | 1,34 | 0,00 | 0,00 | 0,67 | 0,67 | 0,00 |
| chair | 801 | 63,30 | 0,00 | 0,00 | 62,92 | 0,62 | 1,62 |
| lamp | 41 | 48,78 | 0,00 | 0,00 | 75,61 | 0,00 | 0,00 |
| monitor | 61 | 31,15 | 0,00 | 0,00 | 59,02 | 0,00 | 0,00 |
| plant | 25 | 96,00 | 100,00 | 100,00 | 32,00 | 100,00 | 100,00 |
| sofa | 134 | 44,78 | 6,72 | 9,70 | 34,33 | 26,87 | 20,90 |
| table | 301 | 70,43 | 19,93 | 23,26 | 37,54 | 12,62 | 15,61 |
| **Makro recall** | **1.769** | **48,26** | **17,14** | **17,18** | **37,60** | **14,43** | **14,49** |

[Doğru sayıları ve tam recall değerleri](evidence/pointda10_scannet_t50_20261201/per_class.csv) · [Top-1 özeti](evidence/pointda10_scannet_t50_20261201/summary.csv)

### Yayımlanmış referanslar

| Yön | Uyarlamasız | CloudFixer | CloudFixer + Voting K=3 |
| --- | ---: | ---: | ---: |
| ModelNet → ScanNet | %52,23 | %53,12 | %53,47 |
| ShapeNet → ScanNet | %44,83 | %43,30 | %43,64 |

[Paper] CloudFixer Tablo 5’teki uyarlamasız satır batch 64 ile raporlandı.
CloudFixer’a ait doğrulanmış örnek tahminleri bulunmadığı için eşli fark
yalnız yerel DGCNN kontrolünden çıkarıldı. [CloudFixer Tablo 5](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/04603.pdf#page=11)

### Eşli sonuç ve girdi sözleşmesi

[Run/Inference] PM, aynı ID, etiket ve girdi hash’ine sahip uyarlamasız
kontrolde ModelNet yönünde 16 hatayı düzeltti ve 821 doğruyu kaybetti
(−45,51 yüzde puan). ShapeNet yönünde 57 hatayı düzeltti ve 743 doğruyu
kaybetti (−38,78 puan). PM, `plant` etiketini sırasıyla 1.572 ve 1.369 kez
seçti. Testte 25 gerçek `plant` nesnesi var. ModelNet’te t20/t10/t0 doğru
sayıları 127/130/141, ShapeNet’te 95/110/120. t0’da da `plant` yoğunluğu
görüldü (1.557 ve 1.309 tahmin). Yüzey onayı PCA dönüşümünü sırasıyla 93
ve 86 nesnede kabul etti. Kilitli t50 protokolü bu doğal ScanNet kaymasında
uyarlamasız DGCNN’in altında kaldı.

[Code/Run] Önce yazarın yakın kopya elemesi, ScanNet X ekseninde −90°
dönüşümü, 1.024 noktaya FPS/dolgu ve maske/indeksleri uygulanır. Her iki
yön ve yerel kontrol aynı float32 XYZ arşivinden beslenir. Difüzyon
`alpha * XYZ + sigma * noise` ile başlar. Bu yola ekstra merkezleme veya
birim varyans ölçeği eklenmedi. Denoiser, yazarın `phi` çağrısı gibi tam
1.024 noktalık diziyi görür. SCD ve yüzey onayı özgün maskeyi kullanır, PCA
tekrarlı noktaları indeksleriyle eler. Sınıflandırıcı kendi `scale_to_unit_cube_torch`
çağrısını hem uyarlamasız girdide hem dönüştürülmüş okumalarda uygular. Ek G
difüzyon girdisi için birim varyans tarif eder. Girdi ölçeğinin bu sonuçtaki
payı tek sabit koşudan ayrıştırılamıyor. [Yayımlanmış kod ve Ek G ayrıntıları](cloudfixer_scannet_scanobjectnn_lion_provenance_20261122.md#6-pointda-10-scannet-hedefi-için-t50-protokolü)

### Arşiv doğrulaması

[Artifact/Run] `20261201-161226_pointda10_scannet_t50_seed2.zip` Drive’dan
Colab CLI ile yerel worktree’ye indirildi. 19.531.871 bayt, SHA-256
`d3a85e90710c93e2a9d9a6f754da3feab2cbeb00205d8edd476a68321b147c85`.
ZIP CRC, 224 blok makbuzu ve yükü, 1.769 hazır girdi hash’i, 7.076 kontrol ve
adaptasyon nesne kaydı, smoke logitleri ve özetler doğrulandı. İkinci sayım
özgün ID’ye göre ham logitlerden top-1, sınıf doğru sayıları ve eşli farkı
yeniden üretti. Kaynak paketi, ortam, ilk smoke hatası ve geri getirilen
PCA modülü arşive bağlandı. Runtime r25 canlı. [Arşiv makbuzu ve yollar](evidence/pointda10_scannet_t50_20261201/archive_receipt.json)
