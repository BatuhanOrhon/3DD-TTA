# ScanObjectNN-C · İlk gürültüden son karara

## Tasarım · 19 Aralık 2026 11.13 UTC

[User report/Plan] Kullanıcı özellikle CurveNet ve farklı veri kümelerinde nerede kaybettiğimizi sordu. [Arşiv sayımı](scan_mechanisms_20261219.md) kaybı en geç t20’de gösteriyor. [Önceki 128 karar](scan_gap_20261202.md) eski DGCNN’de PCA kapalıyken gürültüsüz başlangıçla 43’ten 50 doğruya çıktı. Bu sonuç tek bir küçük tanı. Aynı 32 nesneyi (NumPy 20261202, 581 içinden geri koymadan) ve aynı dört bozulmayı (Impulse, Rotation, Gaussian, LiDAR) tekrar kullan. Ayrı ve önceden adlandırılmış ek kontrol Background. Şiddet 5. Ana özet ilk dört bozulma. Birincil CurveNet, ikincil DGCNN, ikisinde de [yazar ve yerel ağırlıklar](gsd_scan_20261219.md). Seçim için test etiketlerini kullanma.

[Plan] Dondurulmuş aynı giriş ve başlıklarda kaynak → t80 gürültülü durum → ilk temiz kestirim → aynı adımda SCD → t50 öncesi ve sonrası → t20/t10/t0 ve PM. Yerel tek çıktılı CF30 arşiviyle karşılaştır. Ana eşli müdahale PCA kapalı iki zincirde yalnız ilk Gauss çekimini sıfırlamak. Zaman adımları ve gürültü katsayıları sabit. Yan kontroller standart gürültüde D ile PCA kapalı zincir, PCA kapalı zincirde SCD açık ve kapalı. Her değişkene ayrı karşılaştırma. Aynı çekirdekte GPU gürültüsü nesne kimliğiyle başlatılacak. CPU pilotuyla sayısal eşlik beklenmiyor. Standart zinciri arşivdeki geç geometrilerle ve salt sınıflandırmayla denetle. Eşleşmeyen kayıtlar tanı sonucuyla birleştirilmeyecek. %95 aralık 10.000 nesne çekimi, tohum 20261219.

[Plan] Yazar ağırlıklı CurveNet’te gürültüsüz başlangıç lehine fark ve alt sınır sıfırın üzerinde kalırsa bağımsız geliştirme verisinde başlangıç gürültüsü için gerekçe say. Ters işaretler veya sıfırı içeren aralık ortak reçete seçmek için yetersiz. Diğer müdahaleler ve Background keşif amaçlı. Pilotun hiçbir kolu yeni ana yöntem ilan edilmeyecek.

[Plan] `research/transfer-validity-20261219`, `tta-scan-fps-a100-20261219-r2`, `gpu-a100-hm-ass1c0-3j4h2ocov7qv1`, `5e713754-29ba-41bc-a189-75b93395e786`, tek A100 High-RAM, 13,10 CU/saat. İlk iki aşamada süre kalırsa aynı kurulumda 5–15 dk (1,1–3,3 CU) tahmin. Önceki iki aşama dahil 12.34.50 UTC veya 30 CU etkin iş sınırı. Çalışma kimliği `20261219T111400Z_scan_steps`. Sıra, SHA ve CUDA durumunu denetle, B1 üretim ve aynı sınıflandırıcı B32, blok başına 32 kimlik. En yüksek nokta sayısında ön ısınma. `MyDrive/thesis/result/scan_steps_20261219/` altında her türde ham puan ve özet doğrulaması. Kesinti olursa önce çalışan süreç ve imzaları denetle. Yalnız aynı çalışmanın doğrulanmış bloklarını tekrar kullan. Son ZIP, yedi çıktı, kaynak ve çalışma ortamı yerelde `result/scanobjectnn_c/scan_steps_20261219/`. Sınırlara ulaşılması oturum kapatma yetkisi vermez.

## 11.17 UTC · Hazırlık

[Code/Run] [Ölçüm](evidence/scan_steps_20261219/probe.py), [ayrım ve kesinti testi](../tests/test_scan_steps.py). Sürüm `28d34b2deb5b31bfce27c7afe82f1dc35f909c15`, paket `76d38ae902adeb8288db5d935872e006fdfac8cc2ee9c1071c7e1f7b116ac41d`, başlatıcı `9e5c93f42e616d52170016a30c9b06bde6827bc869411578ad51befc652f57b2`. `colab exec -s tta-scan-fps-a100-20261219-r2 -f exec_steps.py --timeout 2400`. Paket önceki GSD ölçümünün salt okunur ve doğrulanmış model/veri dizinini kullanır. [Eski betikteki](evidence/scan_gap_20261202/paired_probe.py) okuyucu ve prior, [özgün CloudFixer](https://github.com/shimazing/CloudFixer/tree/f043e24414fcf4165fdc892abff21215c9989141) dosyalarının doğrulanmış alt kümesi. Ham girdiler ve prior aynı Scan paketine bağlıdır. Ağırlık durumu `b06cec8f25456e182c469304d9bfac98ea673db693fe3f92e7a3ed2251aa5574`. CPU’da ilk örneğin Background (1.075 nokta) ve LiDAR (768 nokta) koşullarında 17 sonlu görünüm ve PCA reddinde özdeş zincir kontrol edildi. Sınıflandırma puanı hesaplanmadı.

## Ek tasarım · 11.57 UTC

[Plan/Inference] Üç yazar modelinde [tam puan karşılaştırması](gsd_scan_20261219.md) dört gürültü türünde kaynağa göre iyileşme, kalan 11 türde kayıp gösterdi. Önceki dört tür bu ayrımı kapsamıyor. İlk pilotun iki bloğu yazıldı, henüz kol sonuçlarına bakılmadı. Aynı 32 kimlik ve yöntemle **yalnız eksik 10 tür** eklenecek. Üçüncü bir kaynak modeli veya yeni bir difüzyon parametresi seçilmeyecek. İki panelin birleşiminde gürültü grubu Uniform, Gaussian, Impulse, Upsampling, ikinci grup kalan 11 tür. Asıl dört türün raporu değişmez. Ek sonuçlar keşifsel.

[Plan] Aynı A100 r2, 13,10 CU/saat. İlk iki blok 30–31 sn sürdü. Upsampling ve nokta sayısı farklı türler dahil ek tahmin 6–12 dk, 1,3–2,6 CU. Tüm işlerin ortak sınırı 12.34.50 UTC veya 30 CU. Durma, Drive’a blok yayımlama, SHA ve kurtarma koşulları ilk panelle aynı. `20261219T115700Z_scan_steps_extra` ayrı kimlik. `MyDrive/thesis/result/scan_steps_extra_20261219/` ve `result/scanobjectnn_c/scan_steps_extra_20261219/`. Birleşik değerlendirme için aynı gözlemlerin tekrar edilmemesini, tüm türleri, etiketleri, önsel ve sınıflandırıcı kimliklerini denetle.

[Code] Ek kapsama ait sürüm `4fb46efc780738eb7758d86e9fbadad337034ef0`, paket `e6d395783361a1cf83abe3b3d10184eb38d86ec822d8a49fa5d1cc56dcea0975`, başlatıcı `3ff23182a262c03e8a6ebd0ce9dbcdd0c1a9ba23b1cd40d754c68ceb20d8cd06`. `colab exec -s tta-scan-fps-a100-20261219-r2 -f exec_extra.py --timeout 2400` ölçüm betiğini `--extra` ile çağırır. En büyük nokta sayısında ısınma Upsampling ile. Toplam 15 türün çakışmaması, ilk dört ve ek on türün paydaları, yanlış SHA ve eşli gürültü hesabı yerelde doğrulandı. Önceki pilotun üretim kodu ve ana ölçüsü değişmedi.

## İlk pilotun sonucu · 11.59 UTC

[Run] [Doğrulanmış arşiv](evidence/scan_steps_20261219/receipt.json) · [Dört tür](evidence/scan_steps_20261219/summary.csv) · [Her tür ve Background](evidence/scan_steps_20261219/per_corruption.csv). Aynı 32 nesne dört kez. Her sayı 128 karardaki doğru sınıflandırma sayısı. t80 durumunu sınıflandırırken gürültülü durum α’ya bölünüp aynı birim çerçeveye alındı. Bu ara durum dağıtılabilir bir çıktı olarak tasarlanmadı.

| Model ve ağırlık | Kaynak | Gürültülü t80 | İlk temiz t80 | t80 SCD sonrası | t50 önce / sonra | t20 / t10 / t0 | D | CF30 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CurveNet yazar | 48 | 18 | 55 | 58 | 63 / 65 | 60 / 61 / 64 | 64 | 70 |
| CurveNet yerel | 47 | 21 | 53 | 50 | 57 / 53 | 59 / 57 / 52 | 58 | 69 |
| DGCNN yazar | 57 | 22 | 52 | 51 | 53 / 55 | 55 / 58 / 57 | 56 | 71 |
| DGCNN yerel | 33 | 14 | 36 | 39 | 45 / 44 | 49 / 46 / 44 | 46 | 52 |

[Code] D’de her temiz kestirimden sonra gözlenen noktalara yaklaşma adımı (SCD) uygulanır. t50 sonrası sütunu aynı zamanda yüzey onaylı dönüş uygulanmışsa onu içerir. t20 ve t10 kayıtları o adımın SCD düzeltmesinden öncedir. t0 son kestirim, PM son üç olasılığın ortalamasıdır. Aşağıdaki müdahalelerde yalnız belirtilen bileşen değişir. Sıfır gürültü ve SCD kapalı sütunlarının **ikisinin de referansı PCA kapalı** koldur. SCD kapalı kolda olağan gürültü kullanılır. Sıfır gürültü kolunda SCD korunur ve N8/K80 değişmez.

| Model ve ağırlık | PCA kapalı | İlk çekim sıfır | SCD kapalı | Sıfır − olağan [%95], puan |
|---|---:|---:|---:|---:|
| CurveNet yazar | 63 | 70 | 59 | +5,47 [−0,78, +11,72] |
| CurveNet yerel | 57 | 68 | 50 | +8,59 [+1,56, +14,84] |
| DGCNN yazar | 55 | 69 | 42 | +10,94 [+1,56, +21,09] |
| DGCNN yerel | 46 | 52 | 38 | +4,69 [−1,56, +10,94] |

[Inference] Ana CurveNet karşılaştırmasında 12 ek doğru, 5 ek yanlış, net +7. **Önceden belirlenen güven aralığı ölçütü karşılanmadı.** DGCNN yazarında 23 kurtarma ve 9 zarar var. Dört türde düzeltme adımını kaldırmak hepsinde negatif. Hiçbiri sıfır gürültünün bütün taramalarda güvenli olduğunu göstermiyor. Bu küçük panelde CurveNet D’nin kaynağı geçmesi tam panel sonucuyla birlikte gösterilmeli.

[Run] Ayrı Background kontrolünde CurveNet yazar kaynak / D / CF30 12 / 8 / 9, gürültüsüz ve PCA kapalı 8. DGCNN yazar 6 / 6 / 11, gürültüsüz ve PCA kapalı 10. Rotation’da CurveNet bu kez 20 / 21 / 23. Tek bozulmanın 32 örneğinde ana 581 satırının yönü dahi değişebilir.

[Run] 160/160 girişte tekrar üretilen t20/t10/t0 koordinatları ile dondurulmuş t50 geometrileri arasında en büyük mutlak fark 0. Kaynak, CF30 ve üç geç okuma kararı iki ağırlık ve iki sınıflandırıcı için önceki tam arşivlerle eşleşti. Rotation’da 4, Impulse ve Gaussian’da birer, diğer iki türde sıfır kabul. 5/5 Drive bloğu, 14.080 puan vektörü, 178,88 sn ölçüm, 0,89 örnek/sn, tepe 2.619,51 MiB. Başlatıcı 11.55.48, son blok 11.59.03 UTC. ZIP SHA-256 `f30c947cb5841d79e999f22ec038db7dd497e69ef1ecad8884cd78f1c0fcc28e`. Yerel ve Drive kopyaları doğrulandı.

## 12.06 UTC · 15 türün tamamında aynı 32 nesne

[Run] [Ek on türün makbuzu](evidence/scan_steps_20261219/extra/receipt.json) · [On tür özeti](evidence/scan_steps_20261219/extra/summary.csv) · [Tür başına puanlar](evidence/scan_steps_20261219/extra/per_corruption.csv) · [İki arşivden birleşik sayım](evidence/scan_steps_20261219/combined.csv). Ek 320 giriş, 28.160 puan vektörü. 10/10 blok, 367,00 sn hesap, tepe 4.790,85 MiB. 11.59.12 başlangıç, son blok 12.05.37 UTC. Arşiv SHA-256 `e0d6b5b0bcdf8bd206d21f3c2ededacdf25030a2829b021365e45930f6f55434`. Her iki arşivde tüm girdi ve sınıf kimlikleri, denoiser ve dört sınıflandırıcı durumu, geometri, zaman çizelgesi, sürüm ve kapsam kontrol edildi. Toplam 480/480 girdide tekrar edilen üç geç bulutun koordinatları arşivle birebir aynı. Kaynak, CF30 ve bu üç buluttaki tekil sınıf kararları tam arşivlerle eşit. PCA yalnız 23/480 girdide kabul edildi.

[Run/Inference] Aşağıda **480 kararda doğru sayıları** var. Son üç sütunda PCA kapalı. Δ gürültü, başlangıçta Gauss çekimini sıfırlama eksi olağan çekim. Δ SCD, SCD kapalı eksi açık. Farklar yüzde puan ve %95 nesne aralıkları. N8/K80, bozuk gözlem, sınıflandırıcı ve örnek kimlikleri aynı.

| Model ve ağırlık | Kaynak | D | CF30 | PCA kapalı | İlk çekim sıfır | SCD kapalı |
|---|---:|---:|---:|---:|---:|---:|
| CurveNet yazar | 243 | 260 | 270 | 262 | 270 | 231 |
| CurveNet yerel | 255 | 265 | 290 | 265 | 277 | 239 |
| DGCNN yazar | 258 | 238 | 273 | 236 | 261 | 199 |
| DGCNN yerel | 176 | 191 | 225 | 195 | 218 | 153 |

| Model ve ağırlık | Δ gürültü [%95] | Δ SCD [%95] |
|---|---:|---:|
| CurveNet yazar | +1,67 [−3,75, +7,50] | −6,46 [−11,25, −2,08] |
| CurveNet yerel | +2,50 [−1,88, +6,67] | −5,42 [−8,33, −2,71] |
| DGCNN yazar | +5,21 [−2,08, +13,54] | −7,71 [−11,88, −3,75] |
| DGCNN yerel | +4,79 [−3,33, +12,71] | −8,75 [−13,13, −4,79] |

[Inference] İlk gürültüyü sıfırlamanın bütün paneldeki aralıkları sıfırı içeriyor. Dört ağırlıkta da gözleme yaklaştıran SCD’yi kaldırmak olumsuz. Yazar CurveNet’inde PCA’yı kapatma +2, yazar DGCNN’inde −2 doğru. Önceki tüm verideki PCA ret analiziyle uyumlu. Sıfır gürültü kolu PCA da kapalı olduğu için, D ile bu kolun farkını tamamen gürültüye bağlama. Bu iki arşivde eksik kalan sıfır çekim ve PCA açık kolu aşağıda ayrıca denetlendi.

### İlk kayıp nerede?

[Run] **İlk dört pilot türü ile aşağıdaki dört gürültü türü farklı kümelerdir.** Aşağıdaki gruplar GSDTTA’nın gürültü ayrımını izliyor. Her satırda yazar ağırlığı ve 32 farklı nesne var. D, son üç okumanın ortalamasıdır.

| Model ve grup | Kaynak | İlk temiz t80 | SCD sonrası | t50 önce / sonra | t20 | t0 | D | CF30 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CurveNet, dört gürültü (128) | 53 | 66 | 66 | 74 / 78 | 71 | 75 | 76 | 85 |
| CurveNet, kalan 11 (352) | 190 | 168 | 170 | 179 / 186 | 182 | 185 | 184 | 185 |
| DGCNN, dört gürültü (128) | 67 | 73 | 71 | 72 / 73 | 68 | 69 | 70 | 84 |
| DGCNN, kalan 11 (352) | 191 | 142 | 153 | 154 / 158 | 163 | 167 | 168 | 189 |

[Run/Inference] Gürültü dışındaki 352 kararda D’nin kaynak doğrusunu bozduğu 37 CurveNet vakasının 28’i, 51 DGCNN vakasının 42’si ilk temiz t80’de de yanlış. İlk t80’de doğru kalıp sonda kaybedilenler iki modelde de 9. İlk t80’de kaybedilip sonda kurtarılanlar sırasıyla 27 ve 30. Bu kesişim, iki zaman noktası arasında her an yanlış kalındığını göstermez. Birinci temiz kestirim kaybın önemli bir bölümünü erken görünür kılıyor. Sonraki güncellemeler kısmen telafi ediyor. İlk t80 − kaynak CurveNet’te −6,25 [−13,07, +0,58], DGCNN’de −13,92 [−21,59, −6,82] puan.

[Run/Inference] PCA kapalı, yalnız ilk gürültüyü sıfırlamanın etkisi dört gürültü türünde CurveNet’te 76 → 92 (+12,50 [+3,91, +22,66]), DGCNN’de 69 → 84 (+11,72 [+2,34, +21,88]). Diğer 11 türde sırasıyla 186 → 178 (−2,27 [−7,95, +3,69]) ve 167 → 177 (+2,84 [−4,83, +11,36]). Bu örneklemde en belirgin yarar zaten gürültülü girdilerde ikinci kez gürültü eklememekten geldi. Diğer grupta ilk kestirimin kaybı, sadece bu çekime indirgenemiyor. Zaman çizelgesi, önsel ve gözlemin nasıl korunduğu hâlâ açık.

[Open] **Panel temsili sınırlı.** CurveNet’te D − kaynak bu 32 nesnede +17/480. Aynı kararlar 581 nesnelik ana ölçümden çıkarılınca diğer 549 nesnede −195/8.235. Tam sonuç −178/8.715. Bu nedenle küçük panelde 270 doğru ile CF30’a ulaşan bir kontrol, tam veri üzerinde eşitlik sayılmaz. Hiçbir aşamada yeni etiket temelli yöntem veya ana parametre seçimi yapılmadı.

### Birleşik sonuçları denetleme

[Code] Proje kökünden, üç makbuzda gösterilen ZIP’ler yerel yollarındayken çalıştır. Aşağıdaki kesişim hesabında son yanlışların ilk t80’de de yanlış olmasına bakılıyor.

```python
from pathlib import Path
from zipfile import ZipFile
import json
import numpy as np
from knowledge.evidence.scan_steps_20261219 import probe as p

root = Path("knowledge/evidence/scan_steps_20261219")
files = []
for d in (root, root / "extra", root / "zero"):
    r = json.loads((d / "receipt.json").read_bytes())
    assert p.g.report.file_sha(Path(r["local"])) == r["sha256"]
    files.append(r["local"])
with ZipFile(files[0]) as a, ZipFile(files[1]) as b:
    table = p.combine(a.read, b.read).decode().splitlines()
    assert table == (root / "combined.csv").read_text().splitlines()
    with ZipFile(files[2]) as z:
        paired = p.combine(a.read, b.read, z.read).decode().splitlines()
        assert paired == (root / "zero" / "paired.csv").read_text().splitlines()
    panel = {**p.read_panel(a.read)[1], **p.read_panel(b.read)[1]}
kinds = [c for c in p.g.CONDITIONS[1:] if c not in ("uniform", "gaussian", "impulse", "upsampling")]
for h in p.HEADS:
    src, first, final = [np.stack([panel[c,h,"author"][k] for c in kinds]) for k in ("source","pre80","d")]
    print(h, (src & ~final).sum(), (src & ~first & ~final).sum(), (src & ~first & final).sum())
```

## 12.09 UTC · Son mekanizma kontrolü

[User report/Plan] Kullanıcı açıklama için gerekli ayrı adımlar varsa aynı A100’de devam edilmesini, açıklama tamamlanınca oturumun kapatılmasını istedi. İlk iki arşivde eksik bir müdahale var. Ana D’de PCA açık. Başlangıç gürültüsü yalnız PCA kapalıyken değiştirildi. Bu iki etkiden birini diğerine yüklememek ve ilk t80 kaybını ayırmak için tek ek koşul **PCA açık, ilk çekim sıfır**. İlk t80 kestirimini de kaydet. Aynı güçte gürültü çizelgesi, aynı tohumlar, yazar ve yerel CurveNet/DGCNN, aynı 32 nesne ve 15 bozulma, SCD açık. Yalnız önceki kollarla karşılaştır, ayar seçme.

[Plan] Ana ölçü D ile sıfır çekimli D’nin doğru farkı. İkinci ölçü ilk temiz t80 çıktılarındaki fark. İlk kestirim iyileşmezse başlangıç çekimi bu ilk kaybı tek başına açıklayamaz. Önceki gürültüsüz PCA kapalı PM kararlarını ve dondurulmuş D geometrisi için sınıf kararlarını kontrol et. Ana 581 sonuçlarının yerine bu alt kümeyi koyma. Başka ayar araması yok.

[Plan] `20261219T120900Z_scan_steps_zero`, A100 r2, önceki çalışma zamanı ve sınırlar. Nesne başına B1, sınıflandırmada B32, Upsampling ısınması. Tahmin 4–9 dk, 0,9–2,0 CU, bakiye 507,58 CU. 12.34.50 UTC veya toplam 30 CU sınırı. `MyDrive/thesis/result/scan_steps_zero_20261219/` ve yerel `result/scanobjectnn_c/scan_steps_zero_20261219/`. Aynı SHA, durdurma ve blok kurtarma protokolü. Son arşiv denetimi tamamlanınca yetkiye göre yalnız atanmış A100’ü kapat.

[Code/Run] Sürüm `a18d6cd8bc7b662c762f0706471195398165f6e8`, paket `2ae1d5f66cb401456a2c1f2df84f29fbf98b36fa8fe143c13d259811a480e865`, başlatıcı `969e53f9e243853fb6481b9f25d00d48f75b7daba720e4a6c4f05f46a53c2750`. `colab exec -s tta-scan-fps-a100-20261219-r2 -f exec_zero.py --timeout 2400`, ölçüm betiğine `--zero-start`. Yerel 10 test geçti. CPU’da Upsampling ve LiDAR ilk nesne için 11 çıktı doğrulandı. Sıfır çekimli ilk durumun gözlemle en yüksek koordinat farkı sırasıyla 1,19 × 10⁻⁷ ve 1,79 × 10⁻⁷.

### İlk gürültü olmadan da erken kayıp var

[Run] 12.11.27–12.17.15 UTC. [Makbuz ve iki kopyanın yolları](evidence/scan_steps_20261219/zero/receipt.json) · [Tüm kollar](evidence/scan_steps_20261219/zero/summary.csv) · [Her bozulma](evidence/scan_steps_20261219/zero/per_corruption.csv) · [Önceki iki arşivle eşli farklar](evidence/scan_steps_20261219/zero/paired.csv). SHA-256 `7e1e0c4fab7692a56a0de4476f866bededc1045200e8e33cedf755d26793b57b`. 15/15 blok, 480 giriş, 30.720 sınıf puanı vektörü. 334,10 sn blok süresi, 1,44 giriş/sn, blok başına p95 31,20 sn ve tepe 4.786,33 MiB. Bu süre bütün tanı kollarını içerir. Yalnız D’nin çıkarım süresi olarak kullanma.

[Run] Aynı 32 nesneyi 15 türde izledik. Başlangıçta yalnız rastgele bileşen sıfırlandı. Zaman çizelgesi, ilk t80 seviyesi, XYZ ağırlığı, SCD ve sınıflandırıcı aynı. Başlangıç durumunu ölçekleyip sınıflandırıcı çerçevesine alınca gözleme göre en büyük koordinat farkı 4,18 × 10⁻⁷ altında. Kaynakla aynı 1.920/1.920 sınıf kararı var. Kaynak, CF30, eski D ve sıfır çekim + PCA kapalı kontrollerinin her birinde iki model ve iki ağırlıkta önceki arşivlerin sınıf tahminleri birebir üretildi. Giriş baytları, kimlikler ve etiketler eşleşti. PCA kabulü olağan çekimde 23, sıfır çekimde 21 girişte. Müdahale t50’deki öneriyi de değiştirebilir.

[Run] **PCA açıkken** yalnız başlangıç çekimini sıfırlamak. Yazar ağırlıkları. Sayılar doğru karar sayısı, son sütun sıfır çekim eksi olağan D, yüzde puan ve 32 nesne üzerinden %95 eşli bootstrap aralığı. Dört tür Uniform, Gaussian, Impulse ve Upsampling.

| Model ve kapsam | Kaynak | İlk t80 olağan → sıfır | D olağan → sıfır | Düzeltti / bozdu | Son fark [%95] |
|---|---:|---:|---:|---:|---:|
| CurveNet, 15 tür | 243 | 234 → 235 | 260 → 272 | 48 / 36 | +2,50 [−3,13, +8,54] |
| DGCNN, 15 tür | 258 | 215 → 236 | 238 → 262 | 67 / 43 | +5,00 [−2,08, +13,33] |
| CurveNet, dört tür | 53 | 66 → 80 | 76 → 92 | 21 / 5 | +12,50 [+3,91, +22,66] |
| DGCNN, dört tür | 67 | 73 → 78 | 70 → 84 | 25 / 11 | +10,94 [+2,34, +21,09] |
| CurveNet, kalan 11 | 190 | 168 → 155 | 184 → 180 | 27 / 31 | −1,14 [−6,82, +4,83] |
| DGCNN, kalan 11 | 191 | 142 → 158 | 168 → 178 | 42 / 32 | +2,84 [−4,55, +11,36] |

[Run] Kalan 11 türde **ilk t80 ile kaynak** arasındaki farkı ayrıca hesapladık. Sıfır çekim altında CurveNet 20 hata düzeltti ve 55 doğru bozdu, net −9,94 [−18,18, −2,56] puan. DGCNN 20 düzeltti ve 53 bozdu, net −9,38 [−15,06, −3,98]. İlk SCD sonrasında doğru sayıları 155 → 167 ve 158 → 171. Zincirin sonunda 180 ve 178. Yerel ağırlıklarda tüm türler üzerinden son kararın sıfır çekime geçişi CurveNet’te +2,71 [−1,67, +6,88], DGCNN’de +5,83 [−2,08, +13,54] puan.

[Inference] İlk kayıp, rastgele başlangıç kaldırıldığında bile t50’deki dönüş ve son oylamadan önce görülüyor. İlk temiz kestirim gözlemin sınıf bilgisini her zaman korumuyor. SCD ve sonraki adımlar kısmen toparlıyor. Başlangıç çekimi dört gürültü türünde etkili görünüyor. Bu alt gruba göre testte yöntem seçilemez. Ana etki aralıkları sıfırı içeriyor. Bu kontrol t80 seviyesi, önselin eğitim alanı ve ters güncellemenin tekil rollerini ayırmıyor. Gerçek gürültü olmadan aynı t80 koşullamasını vermek, modelin eğitimde gördüğü giriş dağılımını da değiştirebilir. Ayrı geliştirme doğrulaması olmadan D’yi değiştirme.

[User report/Run] Kullanıcının tanı tamamlanınca kapatma talimatı uygulandı. Son arşivin Drive doğrulaması, yerel yeniden sayım ve tüm kontrollerin sınıf eşliğinden sonra iki çekirdek boş ve tek tahsis atanmış A100 idi. 12.17.53 UTC’de yalnız `tta-scan-fps-a100-20261219-r2` sonlandırıldı. Sunucu 0 tahsis ve 0,00 CU/saat bildirdi. 10.34.50–12.17.53 UTC arasında görülen bakiye 527,92 → 506,50 CU. Fark 21,42 CU, yedi deneyle beraber kurulumu ve beklemeyi de içeren gözlem aralığı. Başlı başına bir deney maliyeti ölçümü sayılmaz.
