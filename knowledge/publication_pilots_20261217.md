# Yüzey onaylı dönüş, hesaplama maliyeti ve Scan aktarımı

17 Aralık 2026 · Point2Vec geliştirme pilotları · [İlk yayın değerlendirmesi ve kaynaklar](publication_readiness_20261215.md) · [Tez yöntemi](current_baseline.md)

## Hangi katkıyı savunabiliriz?

[Inference] En güçlü sonuç, gözlemdeki yüzey normalleriyle tutarsız PCA dönüşlerini reddetmek. Özellikle Rotation dışındaki zarar azalıyor. Daha basit bir yöntemle aynı doğruluğa ulaşılabiliyor. PCA teklifini t50 yerine doğrudan gözlemden üretmek temel ModelNet40-C pilotunda doğru sayısını değiştirmedi. Bu yüzden t50 teklifini zorunlu, geç olasılık ortalamasını benzersiz veya yaklaşımı her difüzyon ailesinde etkili olarak tanımlamayı destekleyen kanıt yetersiz. [İlham alınan yöntemler ve ayrışma](publication_readiness_20261215.md) korunmalı. Her parçanın kaynağı ve test edilen ek katkısı ayrı açıklanmalı.

[Run] ModelNet40-C ve BFTT3D ScanObjectNN-C main_split için önceden seçilen farklı 64'er özgün nesne. Her birinde 15 bozulma şiddet 5, tohum 0/1/2. 2.880 bozuk, ayrı 192 temiz karar. Her kol aynı nesne, girdi, gürültü ve sınıflandırma örneklemesini paylaşabildiği ölçüde eşleştirildi. Eşli farkların %95 aralıkları, tohum ve bozulmaları birlikte tutup 64 özgün nesneyi 10.000 kez yeniden örnekliyor. Birimler yüzde puandır. İkincil analizler çoklu test düzeltmesizdir. Önceden görülen test nesneleri dış doğrulama sayılmaz.

## Dönüşün katkısı nerede?

[Run] A, dönüşsüz N8/K80, τ=0,1 ve t20/t10/t0 olasılık ortalaması. D, A’ya t50'de tek yüzey onaylı PCA düzeltmesi ekler. B aynı kararlılık kontrolleriyle yüzey vetosunu kaldırır. C normalleri t50’den alır. E aynı hareketi yalnızca çıktıya uygular. F teklif ve normalleri gözlemden üretip t50’de uygular. [Temel panel](evidence/publication_tests_20261215/pose_modelnet40_base_pilot.json) · [Tüm eşikler ve hareketler](evidence/publication_tests_20261215/pose_base_effects.csv)

| ModelNet40-C | Karşılaştırma | Fark ve %95 aralık | Düzelen / bozulan |
|---|---|---:|---:|
| 15 tür, birincil | D − A | +0,97 [+0,52, +1,49] | 33 / 5 |
| Diğer 14, birincil | D − B | +3,16 [+1,56, +5,06] | 96 / 11 |
| Rotation | D − A | +15,63 [+8,33, +23,96] | 30 / 0 |
| Diğer 14 | D − A | −0,07 [−0,33, +0,11] | 3 / 5 |
| 15 tür | D − C | +0,28 [+0,03, +0,63] | 8 / 0 |
| 15 tür | D − E | +0,42 [+0,07, +0,80] | 13 / 1 |
| 15 tür | D − F | 0,00 [−0,35, +0,35] | 6 / 6 |
| 15 tür | D − tek t0 | +0,56 [−0,21, +1,39] | 51 / 35 |
| 15 tür | D − üç terminal FPS oyu | +0,24 [−0,24, +0,76] | 32 / 25 |

[Inference] Diğer 14'te B'nin 757 önerisinin 739'unu D reddetti. Temizde 36 önerinin tamamını reddetti. A ve D 182/192, B 178/192 doğru verdi. C’ye göre sekiz ek doğru Rotation’dan geldi. Toplam kazanç tek bozulma türünde yoğunlaşıyor. Yüzey kontrolü olmadan PCA uygulamak ise diğer türlerde ciddi kayıp doğuruyor.

## CloudFixer kıyası ve süre

[Run] A100 40 GB, senkronize B1. 15 tür şiddet 5, temiz hariç top-1. Süreler temiz dahil 3.072 girdide p50 / p95 milisaniye. D 9 gürültü giderici ve 3 sınıflandırma çağrısı kullanıyor. CloudFixer (CF) adım başına bir gürültü giderici ve toplam bir sınıflandırma çağrısı kullanıyor. Kısa CF adım sayısı ayrı ısınma ölçümlerinden sabitlendi. Kaydedilen tepe PyTorch belleği yaklaşık 585 MiB.

| ModelNet40-C | Doğruluk | Süre | D ile fark (D − satır) |
|---|---:|---:|---:|
| Girdi | %57,50 | 18,2 / 19,2 | +17,50 |
| D | %75,00 | 240,4 / 348,3 | — |
| CF10 | %68,37 | 264,5 / 390,4 | +6,63 [+3,65, +10,03] |
| CF30 | %75,21 | 750,9 / 1.128,0 | −0,21 [−2,33, +2,33] |
| CF30, kosinüs | %75,31 | 749,1 / 1.127,5 | −0,31 [−2,57, +2,26] |

[Inference] Eşli medyan CF30/D 3,14. CF10/D 1,104. Kısa kontrol yaklaşık %10 daha yavaş. Bu, yakın maliyette avantajı destekliyor. Tam CF30 ile eşdeğerlik gösterilmedi. Rotation için D %57,29, CF30 %67,71, kosinüs CF30 %68,23. Zaman çizelgesi tek başına [yayımlanan CF ve yerel CF arasındaki farkı](publication_readiness_20261215.md) açıklamıyor. Sıra etkileri sabit çalıştırma düzeninde ölçülemedi.

## Scan açığı ağırlık değişince kapanıyor mu?

[Run] Aynı XYZ mimarisinde yalnızca dinamik ağ ağırlıkları değiştirildi. Her iki kolda girdi, maske, gürültü, FPS tohumları, etiketler ve ham sınıflandırma skorları eşleşti. [ModelNet40 ağırlıkları](evidence/publication_tests_20261215/scan_modelnet40_base_pilot.json) · [ShapeNet ağırlıkları](evidence/publication_tests_20261215/scan_shapenet_base_pilot.json) · [İkincil farklar](evidence/publication_tests_20261215/scan_contrasts.json)

| ScanObjectNN-C | ModelNet40 önseli | ShapeNet önseli |
|---|---:|---:|
| Girdi | %54,34 | %54,34 |
| A | %42,33 | %39,72 |
| D | %42,36 | %40,24 |
| Yalnız τ=0,2 | %48,26 | %44,86 |
| D ile girdi 1:1 | %53,99 | %51,53 |
| CF9 | %45,24 | %43,89 |
| CF30 | %55,625 | %54,44 |
| CF30 ile girdi 1:1 | %58,92 | %59,03 |

[Run/Inference] Birincil etkileşim (D−CF30)ShapeNet − (D−CF30)ModelNet40 = −0,94 [−5,56, +3,65]. Ağırlık değişiminin açığı kapattığı yönünde kanıt yok. Aralık iki işareti de kapsıyor. CF9 süre olarak yakın ve iki önselde de önde. D/CF9 medyanları 245,0/243,8 ve 246,9/243,6 ms. Temizde girdi %93,23, D %60,94 ve %58,33. Girdi bilgisini korumak öncelikli hipotez. Girdi karışımı D’yi 11 puandan fazla iyileştirse de aynı kontrol CF'ye uygulandığında fark sürüyor. [Örnek duyarlılığı](evidence/publication_tests_20261215/scan_panel_sensitivity.json) eski Point2Vec çalışmasında bu 64 nesnenin D−CF farkını tam sete göre 3,66 puan daha olumsuz gösterdiğini buldu. Yeni skorlara düzeltme eklenmedi.

[Run/Inference] [Önceki Point-MAE LION sayımı](evidence/publication_tests_20261215/scan_overlap.json) 581 nesne × 15 tür, seed 0 için LION t50 %36,41, XYZ t50 %31,62, CF %40,39. LION−XYZ +4,78 [+3,37, +6,22], LION−CF −3,98 [−5,43, −2,54]. Ön eğitim, nokta seçimi, koordinatlar ve örnekleme değişiyor. LION satırını bu karşılaştırmalarla birlikte ver. Bu pilotta LION yeniden çalıştırılmadı. [PointDA-10 ScanNet](pointda_plain_cf_20261202.md) farklı bir aktarım görevidir.

## Dönüş sınırını genişletmeli miyiz?

[Run] [Açı paneli](evidence/publication_tests_20261215/pose_modelnet40_angles_pilot.json) ve [koşul bazında sayımlar](evidence/publication_tests_20261215/pose_angles_effects.csv). ModelNet40-C'nin hazır Rotation şiddetleri 1–4 bu panelden, 5 temel panelden. Her sütunda aynı 64 nesne ve üç tohum. Şiddetler birleşik Euler bozulmalarıdır. Tek bir bilinen SO(3) açısı olarak yorumlanmamalıdır.

| 192 karar başına doğru | s1 | s2 | s3 | s4 | s5 |
|---|---:|---:|---:|---:|---:|
| A, dönüş yok | 177 | 173 | 146 | 129 | 80 |
| D, 5–30° | 177 | 173 | 152 | 143 | 110 |
| 5–60° kabul, en çok 30° hareket | 177 | 173 | 152 | 143 | 114 |
| 5–60° kabul, en çok 60° hareket | 177 | 173 | 152 | 143 | 113 |
| CF30 | 180 | 180 | 178 | 169 | 130 |

[Run/Inference] D−A farkı 0, 0, +3,13, +7,29 ve +15,63 puan. 5° alt eşiğini kaldırmak temel veya açı panelinde tek bir doğru/yanlış değişimi yaratmadı. Üst sınırı 20°’ye indirmek s5 Rotation’da 29 doğru kaybettirdi. Önceki [512 nesnelik kayıt](evidence/publication_tests_20261215/rotation_replay.json) da faydanın 279/284'ünü 20–30° **uygulanmış hareket** bandında göstermişti. 15 bozulmada yalnız kabulü 60°'ye genişletmek 12 ek doğru getirdi, kayıp olmadı. Bunların 5'i Shear, 4'ü Rotation, 3'ü Occlusion. Artış +0,42 [+0,10, +0,83] puan. Aynı 91 kabulle hareket de 60°’ye açıldığında 21 kez 30° aşıldı ve 4 doğru kaybedildi.

[Code/Run] Sentetik koşullar temiz ModelNet40 nesnelerinden üretildi. Her biri ±3°, 10°, 20°, 30°, 35°, 45°, 60°, 90° büyüklüklerinde z ekseni, normalize (1,1,1) ekseni ve ikinci eksenin σ=0,02 gürültülü sürümü. İşaret ID paritesiyle sabitlendi. Bir nesne iki işarette birden sınanmadı. Bunlar üç eşzamanlı Euler açısı değildir. Aşağıdaki her doğruluk değeri 192 karar üzerinden hesaplandı. Ortalama kalan açı, girdi ve uygulanan dönüşlerin bileşiminin SO(3) açısıdır. Reddedilen öneriler de ortalamaya katılır.

![Üç dönüş koşulunda doğruluk ve yön hatasındaki azalma](evidence/publication_tests_20261215/pose_angles.png)

| Bilinen dönüş | D | Kabul 60°, hareket 30° | İki sınır da 60° | İki sınır da 60° ile D farkı, %95 aralık |
|---|---:|---:|---:|---:|
| Çapraz 35° | %16,67 | %42,71 | %43,23 | +26,56 [+16,67, +36,98] |
| Çapraz 45° | %9,38 | %33,85 | %40,63 | +31,25 [+20,83, +42,19] |
| Çapraz 45° + gürültü | %8,33 | %32,29 | %41,15 | +32,81 [+22,40, +43,75] |
| Çapraz 60° | %6,77 | %8,85 | %17,71 | +10,94 [+4,17, +18,23] |
| z 30° | %93,75 | %90,63 | %89,58 | −4,17 [−8,85, −0,52] |
| z 60° | %79,69 | %72,92 | %72,92 | −6,77 [−13,54, −1,04] |
| Çapraz 90° | %5,73 | %5,21 | %5,21 | −0,52 [−1,56, 0,00] |

[Inference] [Gözlemden PCA ile geometrik sınama](evidence/publication_tests_20261215/raw_geometry.json) ve difüzyonlu sonuçlar aynı riski gösteriyor. Çapraz 45°’de D, 60° kabul ve 60° hareket seçeneklerinin ortalama kalan açıları sırasıyla 44,93°, 33,49° ve 30,22°. z 60°'de 63,44°, 69,48° ve 70,17°. Son seçenekte kabul edilen 63 kararın tamamı doğru yönden uzaklaştı. Beşinde çift yönlü, RMS yarıçapa bölünmüş en yakın komşu uzaklığı yine de azaldı. İkisinde A'ya göre sınıf kararı düzeldi. z 30°'de dokuz sınıf kararı açı hatası azaldığı halde bozuldu. Yüzey hizası, kanonik yön ve sınıflandırma ayrı ölçülmeli. Bu ölçüler nesnenin semantik simetri grubunu belirlemiyor.

[Code/Inference] PCA en yakın işaretli eksen permütasyonunu seçiyor. Yüzey puanı işaret ve eksen değişimlerini ayırt edemiyor. 60° z dönüşünü 90°'ye yaklaştırmak bu nedenle yüzey puanını artırabilir. Kolay ve zor eksenleri tek ortalamayla birleştirmek bu riski gizler. **5–30° referansı koru.** 60° kabul / 30° hareketi ayrı aday olarak sabitle. Gerçek açıyı veya bozulma adını bilerek yöntem seçmek testte kullanılamaz.

## Yayın kararı ve sıradaki deneyler

[Inference] Mevcut kanıt hedefi daraltılmış bir yöntem makalesi için anlamlı. Genel 3D TTA üstünlüğü ve önselden bağımsız iyileşme iddiaları için gönderime hazır görmüyoruz. Yeni bir modül eklemeden önce aşağıdaki sınamalar en fazla belirsizliği giderecek.

1. **Ayrık nesneler ve ikinci mimari.** D, A, B, F ve 60° kabul / 30° hareketi önceden ayrılmış diğer 64 ID'de Point2Vec ve DGCNN ile karşılaştır. Aynı nesne için iki dönüş işaretini de üret. Birincil sonuçlar D−A tüm 15, D−B diğer 14 ve yeni adayın D’ye kıyasla z 60° zararı olsun. F benzer sonuç verirse t50 teklifini zorunlu katkı olarak sunma. Bu bölme pilotun tekrarını kontrol eder. Daha önce görülmemiş bir veri kümesi ayrıca gerekir.
2. **Adil maliyet.** Çalıştırma sırasını dengele. CF9 ve CF10’u sabit tutup aynı donanımda gecikme–doğruluk karşılaştırmasını tekrarla. Point-MAE için eksik tam CF kontrolünü tamamla. Üç zaman okumasını üç terminal oya karşı doğrula.
3. **P3.** Aynı sınıflandırıcı ve aynı nesnelerle XYZ ve LION sürümlerini iki veri kümesinde ölç. Gözlemle karışım ve τ değişimini her iki rakibe adil bir çağrı bütçesiyle uygula. Ham girdide doğruyken bozulan örnekleri ve ham girdideki hataların düzeltildiği örnekleri ayrı say. Temiz zarar sürerse gerçek taramalara genelleme iddiasını daralt.

## Yeniden üretim

[Code/Run] Deney dalı `experiment/publication-tests-20261215`, taban `60b7c4e`, bilimsel kod `2efd972`. [Protokol](../scripts/publication_protocol.py) · [GPU çalıştırıcısı](../scripts/run_publication_tests.py) · [Doğrulayıcı](../scripts/report_publication_tests.py). NVIDIA A100-SXM4 40 GB, CUDA 12.1, PyTorch 2.1.2+cu121, Python 3.10.14. Her paneldeki JSON, koşum kimliği, örnekler, tohumlar, ağırlıklar, girdiler, kaynak paketi ve ham arşivin SHA-256 değerlerini içeriyor. Önceki r6 kesildiğinde ilk Scan pilotunun [382 bloğu geri alındı](evidence/publication_tests_20261215/scan_recovery_r120.json). İki eksik blok ve sonraki üç panel aynı donanım türünde r120'de tamamlandı. Bu nedenle ilk Scan pilotu iki farklı VM içeriyor.

Ham arşivler Drive `MyDrive/thesis/result/publication_tests_20261215/{pose,scan}/archives/<phase>_<sha256>.zip` altında. Yerel ZIP ve .sha256 dosyaları aşağıdaki dizinlerde. Her sekiz nesne ayrı kimlik ve SHA ile saklanıyor. Tamlık işareti, blok listesi, etiketler, skorlar ve iki CSV ham bloklardan yeniden doğrulandı. Özetler CSV’de kesir, burada yüzde olarak verildi.

```sh
p=result/modelnet40_c/publication_tests_20261215
s=result/scanobjectnn_c/publication_tests_20261215
e=knowledge/evidence/publication_tests_20261215
python "$e/scan_contrasts.py" "$s" | cmp - "$e/scan_contrasts.json"
python "$e/pose_effects.py" "$p/modelnet40_base_pilot.zip" | cmp - "$e/pose_base_effects.csv"
python "$e/pose_effects.py" "$p/modelnet40_angles_pilot.zip" | cmp - "$e/pose_angles_effects.csv"
uv run --no-project --with matplotlib==3.11.2 python "$e/plot_angles.py"
```
