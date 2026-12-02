# LION ile ModelNet40-C yüzey onaylı geç PM

[User report/Decision, 2 Aralık 2026] Amaç güncel t50 PCA, adım gürültüsü ve geç PM'yi eski LION proximal N8 koşusuna taşımak. Tarihsel Point-MAE/ModelNet40-C ortak paydasında seed 0, şiddet 5, 15 × 2.468 ID. Aynı başlangıç latentleri ve gürültü ile eski N8 ve yeni yörünge eşli ölçülür. Eski tam referans %63,7223. Yeni kol sekiz geçiş, τ=0,1, tutulan oran 0,95 ve üç eşit softmax okuması içerir. CF'nin 80/70/.../0 gürültü oranları LION'un en yakın yerel sigma/alpha değerlerine eşlenir. T50 karşılığında decode edilen temiz geometride PCA, gözlemde yüzey onayı uygulanır. Kabul edilen dönüş yerel XYZ, epsilon XYZ ve SCD referansına aktarılır. Dördüncü latent bileşeni ve global style korunur. Terminal LION çizelgesinin sıfır indeksinden nihai temiz okumadır.

[Operator] Dal `experiment/lion-surface-pm-20261202`, temel `d56293c`, yeni oturum ailesi `tta-lion-surface-pm-a100-20261202-rN`. `colab new -s … --gpu A100`, kanonik 1, aynı VM'ye yeniden bağlanma, 2, Drive, 3–10. Sonra gerçek checkpoint ve rota smoke'u, kalibrasyon ve tam çiftli çalıştırma. Geçmiş tek kol 3.971 s B128, kurulum ve iki kol dahil tahmini 4–8 aktif A100 saati, önceki standard tarife ile yaklaşık 33–65 CU, ilk aktif süre sınırı 10 saat. Belleğe göre kalibre edilmiş aynı batch ve RNG her iki kolda. Hata, süre sınırı veya hash uyuşmazlığında sonuçlar korunur. Tamamlanan blokların ID ve veri SHA denetimi ile devam edilir. Drive hedefi `MyDrive/thesis/result/lion_surface_pm_20261202`. Ham kararlardan iki PM, gerçek terminal, bozulma bazında doğruluk ve süreler yeniden sayılır. Kapatma ayrıca kullanıcıya aittir.

[Code] Her iki kolda LION ağırlığı `807f6732…` (raw, EMA kapalı) ve Point-MAE `507e0bbf…`; XYZ arşivindeki Point-MAE dosyasıyla aynı SHA-256. Normalizasyon, 2.048 noktaya tarihsel yeniden örnekleme, 3,3885 ölçek ve eksen dönüşü, encoder ve gürültü ortaktır. PCA onayı için özgün bozuk noktalar aynı LION koordinat sistemine taşınır; enterpolasyonla eklenen noktalar normal kestirimine girmez. Başlangıç, kodlama ve gürültü hash'leri bloklarda saklanır. Tarihsel kontrolde gerçek GPU float32 dört-okuma PM; adayda GPU ve CPU float64 üç-okuma PM denetlenir. Sınıflandırma girdisi ters eksen dönüşü, bounding-box normalizasyonu ve FPS1024 sonrası oluşur.

| XYZ indisi | LION indisi | Hedef σ/α | Gerçek σ/α |
|---:|---:|---:|---:|
| 80 | 67 | 0,230750 | 0,231494 |
| 70 | 58 | 0,200981 | 0,202017 |
| 60 | 49 | 0,171593 | 0,172770 |
| 50 | 40 | 0,142537 | 0,143705 |
| 40 | 31 | 0,113727 | 0,114759 |
| 30 | 22 | 0,085141 | 0,085838 |
| 20 | 13 | 0,056725 | 0,056730 |
| 10 | 5 | 0,028469 | 0,029988 |
| 0 | 0 | 0,003162 | 0,010001 |

[Open] Her iki öncülün en düşük desteklenen pozitif gürültüsü farklıdır. Terminal her birinin kendi sıfır indeksindeki temiz kestirimdir. Tek eşli kol karşılaştırması, gürültü çizelgesi, PCA ve PM değişikliklerinin birlikte etkisini ölçer. Tarihsel XYZ Point-MAE sonucu 26.567/37.020 (%71,76); iki yöntem arasındaki bağımsız rastgele çekimler ve geometri ön işlemleri korunmuştur. Kaynaklar: [güncel baseline](current_baseline.md), [checkpoint denetimi](evidence/cloudfixer_surface_four_20261128/setup_and_drive_audit.json).

[Code] Çalıştırıcı `scripts/run_lion_surface_pm.py`, tam sayım ve arşiv `scripts/archive_lion_surface_pm.py`. Blok başlangıç çekimi seed 0 + 1.000 × bozulma sırası + 10 × blok sırası; boyut A100 ısınması ve hız/bellek kalibrasyonuyla kilitlenir. Eski ve yeni kollar aynı blokları kullanır. Bozulma, 0–2.467 ID, etiket, PM girdisi olan tüm logitler, PCA açısı, blok süreleri ve bellek ölçülür. Ayrı arşiv doğrulayıcı SHA-256, CRC, blok makbuzları, ID/etiket ve ham sayımlardan CSV'leri denetler.

[Run, yerel CPU] İki yeni örnekleyici doğrulaması ve sentetik tam arşiv sayımıyla birlikte ilgili pytest seçkisinde 44 test geçti. Sahte denoiser ile dokuz gerçek indeks, t20/t10/terminal okumaları, dördüncü bileşenin korunması ve tek tek olasılıkların ortalaması doğrulandı. Sentetik 37.020 kararın arşivi yeniden sayıldı; değiştirilmiş ID makbuzu reddedildi. Bunlar GPU doğruluğu ölçümü değildir.
