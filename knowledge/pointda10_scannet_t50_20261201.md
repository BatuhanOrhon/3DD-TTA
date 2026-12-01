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
yayınlama öncesi biçim hatası veriyor. Çalıştırıcı yalnız `load_scannet`
sonucunu bulutların listesine çeviriyor. Yazarın aynı kopya eleme, eksen
dönüşümü, FPS/dolgu, maske ve indeks kodu çalışıyor. Seed 2’den türetilen
özgün-ID başına NumPy seed’i aynı işlenmiş girdiyi iki yönde ve kontrolde
tekrar kullanmaya yarıyor. Test yoluna yeniden merkezleme veya ölçekleme
eklenmedi. İlk A100 standart ve High-RAM istekleri hizmet kapasitesi
hatası verdi. GPU bilimsel ölçümleri beklemede.
