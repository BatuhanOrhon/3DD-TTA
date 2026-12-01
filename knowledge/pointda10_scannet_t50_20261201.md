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
