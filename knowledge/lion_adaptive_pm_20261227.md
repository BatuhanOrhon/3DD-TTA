# LION'da girdiye göre erken çıkış

**[Run/Inference, 28 Aralık 2026] [Güncel ICHORA değerlendirmesi](lion_validation_20261228.md#yayın-değerlendirmesi)** · Sabit P8 PM üç yeni küçük panelde yerel N5 doğruluk hedefini geçti. G8 karşısındaki ortak kayıp sınırı ve temiz performans açık. Erken çıkış için yeni deney yok. Aşağıdaki sonuçlar 27 Aralık'taki adaptif deneye ait.

## Sonuç · 27 Aralık 2026, 17.31 UTC

**[Run/Inference] Adaptive Early PM süre hedefini geçti. Sabit altı adıma göre doğruluğu koruma koşulu üç kümede de gösterilemedi.** Şimdilik F6'yı basit erken çıkış kontrolü, F8'i tam yörünge ve adaptif sürümü düşük ortalama gecikme seçeneği olarak ayrı tut. [SCD ve CD için özgünlük incelemesi](lion_gradient_free_prior_20261227.md) · [Geri yayılımın doğrudan profili](lion_pilot3_20261227.md). Hipotezler, takvim ve ek hakem kontrolleri aşağıda.

![Sabit altı adıma göre süre kazancı %42–49, doğruluk aralıklarının alt uçları −0,30 puan eşiğinin altında.](evidence/lion_paper_20261226/adaptive_20261227/figure.png)

### Ölçülen tek girdi sonuçları

[Run] Her kümede 32 nesne × 15 bozulma × 7 kol, şiddet 5. Temiz ayrı. B1, T4 ve donmuş Point-MAE. ModelNet/Scan geliştirme, ShapeNet test pilotu. [Tüm kollar, p50/p95, bellek ve iki kart](evidence/lion_paper_20261226/adaptive_20261227/live_scores.csv) · [Bozulma türüne göre doğru sayıları](evidence/lion_paper_20261226/adaptive_20261227/live_conditions.csv) · [Eşli belirsizlikler](evidence/lion_paper_20261226/adaptive_20261227/live_effects.csv). İlk tabloda hücreler **doğruluk yüzdesi / ortalama ms**. F2, F4, F6 ve F8 aynı proksimal N8 zincirinden sırasıyla 2, 4, 6 ve 8. adımda çıkan bağımsız çalıştırmalar. N5 yerel gradyanlı 3DD-TTA son kararı. Her politika bütün türlerde aynı şekilde uygulanıyor.

| Küme | N5 | F2 | F4 | F6 | F8 | Adaptif | Geometri denetimli |
|---|---:|---:|---:|---:|---:|---:|---:|
| ModelNet40-C | 61,67 / 1062 | 61,46 / 296 | 61,67 / 518 | 62,71 / 740 | 62,92 / 965 | 62,71 / 422 | 63,13 / 741 |
| ScanObjectNN-C | 37,92 / 1062 | 41,25 / 296 | 41,88 / 520 | 41,46 / 742 | 41,25 / 966 | 42,08 / 427 | 41,25 / 738 |
| ShapeNet-C | 41,88 / 1058 | 43,54 / 294 | 44,17 / 516 | 44,38 / 739 | 43,96 / 961 | 43,33 / 378 | 44,17 / 761 |

[Run] Adaptif eksi kontrol, yüzde puan. %95 marjinal aralıklar, aynı nesnenin 15 bozulmasını birlikte örnekleyen 10.000 bootstrap tekrarı. Süre kazancı ortalamaların oranıyla hesaplandı. Tekrarlı tohum ve donanım değişkenliğini içermiyor. Türler ve kollar arasında çoklu sınama düzeltmesi yok.

| Küme | F6 farkı [%95] | F6 süre azalması % [%95] | N5 farkı [%95] | N5 süre azalması % [%95] | F8 farkı [%95] |
|---|---:|---:|---:|---:|---:|
| ModelNet40-C | 0,000 [−1,042, +1,042] | 43,00 [36,85, 48,48] | +1,042 [−0,625, +2,708] | 60,26 [56,00, 64,08] | −0,208 [−1,250, +0,833] |
| ScanObjectNN-C | +0,625 [−0,417, +1,875] | 42,45 [38,13, 46,55] | +4,167 [+0,833, +7,917] | 59,76 [56,82, 62,59] | +0,833 [0,000, +1,875] |
| ShapeNet-C | −1,042 [−2,083, −0,208] | 48,86 [45,19, 52,28] | +1,458 [−1,458, +3,958] | 64,26 [61,65, 66,66] | −0,625 [−1,667, 0,000] |

[Inference] Alt sınırlar süre hedefi %15'i aşıyor, doğruluk eşiği −0,30 puanı aşmıyor. Bu, üçünde de anlamlı kayıp var demek değildir. N5'e karşı 1.440/1.440 eşli girdi daha kısa sürdü. Bu fark başlama zamanı, güncelleme, çıkış ve karar kuralının toplamından geliyor. Geri yayılımın doğrudan maliyeti ayrı, eşit sekiz adımlı kontrolde ölçüldü. N5'e göre 15 türde artış / aynı / düşüş sayıları sırasıyla 5/6/4, 8/6/1, 5/7/3. F8'e karşı üç kümede de +1 puan hedefi geçilmedi.

[Run] Ortalama ileri çağrı sayısı 3,13 / 3,17 / 2,75. İkinci adımda 320 / 304 / 363 karar verildi. F6'ya göre düzelme ve bozulma 5/5, 4/1 ve 1/6. ShapeNet'te ikinci adımda 0/4, dördüncüde 1/1, altıncıda 0/0, sekizincide 0/1. Tip bazında Gaussian −2, Impulse, Distortion RBF, Distortion RBF Inv ve Cutout −1'er, Density Inc +1. Gecikmenin 95. yüzdeliği adaptif kolda 954 / 946 / 746 ms, F6'da 768 / 773 / 775 ms. Sıkı süre sınırı olan uygulamalarda ModelNet ve Scan için uzun örneklerin maliyeti artıyor. Temizde N5, F6, adaptif doğru sayıları ModelNet 29/28/29, Scan 26/25/25, ShapeNet 24/22/22. Bu 32 nesne önceki 64'ün parçası. Eski ve yeni gözlemleri bağımsız tekrarmış gibi toplama.

[Run/Inference] Geometrik hareket sınırı ikinci adımda 1.440 bozuk girdinin 1.427'sinde aşıldı. Denetim 1.197 girdide çıkışı erteledi. F6'ya göre net doğru farkı +2 / −1 / −1. Süre F6 civarında. %1 geometri eşiğini ele, test sonucuna bakarak eşik seçme. Şu anki ana makale katkısı hâlâ geri yayılımsız SCD. Erken çıkışı ek bir hız ve doğruluk karşılaştırması olarak sun. Hakem açısından en değerli ek doğrulama, aynı çıkış kuralında gradyanlı SCD ile eşli doğruluk ve süreyi ayrı ölçmek. Aşağıdaki hakem notunda geçen kapsam ve belirsizlikler korunuyor.

## 27 Aralık 2026, 13.41 UTC · Analiz öncesi kararlar

[User report/Plan] Sabit Early PM'den sonra girdiye göre 2/4/6/8 çıkışını sınama. [Üç küme pilotu](lion_pilot3_20261227.md) ve [geçmiş sabit önekler](lion_legacy_20261227.md). `research/lion-paper-20261226@26e092c`. Level 1. Sabit N8 başlangıcı ve aynı iki yönlü %95 kırpmalı proksimal SCD, τ=0,1. Amaç sabit altıncı adıma kıyasla doğruluğu koruyarak maliyeti azaltmak. İkinci soru, kazanımın ne kadarının daha erken bir sabit çıkışla alınabileceği. Her örnekte aynı algoritma. Bozulma adı, veri kümesi, etiket, gelecek karar ve temiz eş kullanılmayacak. Yeni bir gürültü ya da PCA değişikliği yok.

[Code/Plan] 2/4/6 adımlarında güncelleme öncesi temiz tahmin, 8'de son güncelleme sonrası okuma. O ana kadar sınıf olasılıklarının düz ortalaması. Bu dağılımın entropisi log(sınıf sayısı) ile bölünecek. İkinci adımda eşik θ/2, dördüncüde θ ve altıncıda 2θ. Son iki tekil karar ve ortalama aynı sınıfı seçmeli, bu tutarlılık koşulu 4. ve 6. adımda geçerli. İzin çıkmazsa 8'e devam. Sabit 2/4/6/8, yalnız entropi ve yalnız tutarlılık kontrolleri. 4 ve 6 daima o ana kadarki PM. Örnekler aynı çıkış oranlarında rastgele atanırsa beklenen doğruluk ve doğru öneki kusursuz seçme üst sınırı ayrıca hesaplanacak.

[Plan] θ ∈ {0,05, 0,10, 0,15, 0,20, 0,25, 0,30, 0,40, 0,50}. Seçim yalnız eski T4 geliştirme Point-MAE, ModelNet ve Scan eğitiminden 80'er nesne, 15 tür × 3 tohum, temiz hariç. İki kümede de 6 ve 8'e göre nokta farkı ≥−0,30 puan olanlar arasından ortalama çağrı sayısı en düşük olan, eşitse küçük θ. Hiçbiri yoksa küçük θ yalnız teşhis için. Bu kalibrasyon başarı testi değildir. Sabitlendikten sonra ayrık 64'er nesne, tek tekrar, ModelNet/Scan/ShapeNet pilotu ve eski 14 Kasım tam ModelNet/Scan arşivi dört mimaride, B32, tohum 0. Eski sonuçları daha önce gördük. Bu tekrarlar bağımsız doğrulama sayılmaz.

[Plan] Önce 15 bozulma eşit ağırlık, şiddet 5. Temiz varsa ayrı. Düzelme, bozulma, eşli %95 nesne bootstrap (10.000 örneklem, 20261226), tür farkları, çıkış sayıları. Birincil sabit 6, ayrıca sabit 8. Zaman hedefi gerçek T4 B1'de her kümede ≥%15 azalma ve doğruluk alt ucu >−0,30 puan. Kalıcı doğruluk katkısı için her kümede P8 PM üzerine ≥1 puan ve alt uç >0. Çıkış sayısı gerçek süre sayılmayacak. Geometrik kıyas için arşivlerde temiz latent dizisi yok. Canlı testin planı ve üst sınırı işten önce kayda girecek.

[Paper/Inference] [Ekim kararı](gsd_trajectory_selection_20261011.md) ile uyumlu nedensel çıkış. [PCEE-BERT §2.2.2](https://aclanthology.org/2022.findings-naacl.25.pdf#page=4) daha önce entropi ve tutarlılıkla erken çıkış uyguladı. Burada aynı dondurulmuş sınıflandırıcının LION yörüngesindeki olasılıklarını ortalıyoruz. Erken çıkış fikrinin ilk kez burada önerildiği iddiası yok.

## 13.44 UTC · T4 işinden önce

[Run] Eşik θ 0,50, uygun 5/8. [Kalibrasyon](evidence/lion_paper_20261226/adaptive_20261227/calibration.csv) ve [kilit](evidence/lion_paper_20261226/adaptive_20261227/lock.json). Ayrık pilot Point-MAE'de ortalama 3,07 / 3,10 / 2,86 ileri çağrı. Eski tam test arşivlerinde sabit 6'ya göre −0,070 / +0,126 puan, adım sayısı 3,11 / 3,23. Bu bulgular tek girdide zaman ölçümünü destekliyor.

[Plan] Kaynak `26e092c`, Kaggle özel betik ve kapalı ağ, daha önce doğrulanan `lion-scd-input3-20261227` ve `lion-dev-inputs-20261226`. Yeni veri yükleme veya Colab tahsisi yok. Önceki pilotun karıştırılmış sabit sırasındaki ilk 32 nesne, her birinde 15 tür + temiz, tek ortak rastgele çekim (satır konumu), 3 küme. Yalnız B1. T4 × 2, kart başına 16 nesne. 1.536 girdide aynı ön işleme, latentler ve RNG ile taze çalıştırmalar. Kolların sırası döner ve tersine çevrilir. Yerel N5, sabit 2/4/6/8, kilitli adaptif PM ve geometri denetimli aynı kural. Birincil kıyas adaptif eksi sabit 6. Diğerleri yardımcı. Son adım hariç tüm çıkışlar o adımdaki düzeltmeden önce durur. Sabit 8 tüm güncellemelerden sonra karar verir. Isınma ve disk hariç, girdi hazırlama ve karar dahil senkronize GPU duvar süresi, ortalama, p50/p95 ve bellek. Çalışan çıkış ve tam çalıştırmanın önek kararları karşılaştırılacak. Yerelde etiketle doğruluk. B1 ölçümü B16 veya B32'nin bağımsız doğrulaması sayılmayacak.

[Plan] Geometri kontrolü ilave ileri çağrı istemez. Son iki ardışık temiz yerel tahminin ilk üç kanalındaki indeks eşli RMS hareketi önceki tahminin RMS yarıçapına böl. Bu oran %1'i aşarsa sınıflandırıcının erken çıkış iznini ertele. 2, 4 ve 6'da aynı kural. %1 bir keşif eşiğidir. Çözülmüş yüzey mesafesi olduğu iddiası yok. Hareket, ek çağrı ve doğruluk karşılaştırılacak.

[Plan] `result/preparation/lion_adaptive_20261227/`. 48,65 saat kalan kota. T4 B1 sürelerine göre derleme ve ölçüm 60–75 dakika, kuyruk hariç. Üst sınır iki saat, 10 dakika önce yumuşak dur. Yedi girdi özeti, iki T4 ve yerel eklenti sınamaları, donmuş ağırlık ve ilk çağrı kontrolleri gerekli. İki kartta 48'er makbuz, altı alan bitişi ve başarılı çıkış kodları beklenir. İlk hatada bilimsel sonuç kabul edilmez. Yarım kalan bloklar korunur ve aynı hata giderilmeden tekrar çalıştırılmaz. İş bittiğinde betik çıkar ve GPU'lar serbest kalır. Hesap durumu ayrıca denetlenecek.

[Code] `13.47 UTC`. Doğal CUDA işlemleri nedeniyle kodlayıcı çıktısı her çağrıda birebir aynı olmayabilir. Her giriş için zaman dışı bir ortak başlangıç alındı. Her kolda zamanın içine yeniden ön işleme ve kodlama dahil. Örnekleme için ortak başlangıç kullanılıyor, taze kodlamanın şekil, yerel temsil ve gürültü eşitlikleri ayrı saklanıyor. Her adımda aynı başlangıç özetleri ve aynı gürültü zorunlu. [Paket özeti](evidence/lion_paper_20261226/adaptive_20261227/receipt.json). İki sentetik paket testi, yedi kolun işçi çıktı denetimi, 69 yerel test geçti. Önceki pilotun kaynak arşivinden çalışma kopyası ve yedi doğrulanmış girdi. Komut `kaggle kernels push -p "$PA/science" --accelerator NvidiaTeslaT4 --timeout 7200`.

## 13.52 UTC · Çevrimdışı doğruluk sınaması

[Run] Kaggle `batuhanorhon1/lion-adaptive-20261227/1` 13.47 UTC'de kabul edildi. Geri indirilen betik gönderilenle aynı, iki özel girdi, T4 isteği, internet kapalı. Aşağıdaki sonuçlar bu yeni süre deneyinden bağımsız. [Eşli farklar](evidence/lion_paper_20261226/adaptive_20261227/effects.csv) · [Tür düzeyinde doğru sayıları](evidence/lion_paper_20261226/adaptive_20261227/conditions.csv) · [Çıkışlar](evidence/lion_paper_20261226/adaptive_20261227/exits.csv) · [Adım başına düzelme ve kayıp](evidence/lion_paper_20261226/adaptive_20261227/depth.csv).

[Code] [Tek çıkış kuralı](evidence/lion_paper_20261226/adaptive_20261227/policy.py) θ=0,50 ile ikinci adımda normalize entropi ≤0,25 ise duruyor. Dördüncü adımda sınır 0,50, altıncıda 1. Son iki okuma ile ortalama aynı sınıfı vermiyorsa bu iki adımda devam ediyor. Altıncı adımda entropi sınırı tüm dağılımları kabul ettiğinden tek belirleyici anlaşma. Sekizinci adımda normal dört okuma PM. [Örnekleyici](../lion_guidance_pilot.py) yalnız istenen B1 N8 proksimal yolda duruyor. [Canlı çağrı](../scripts/run_lion_paper.py) gelecek okumaları hesaplamıyor. Arşivde bütün okumalar zaten hesaplandığından bu tablodaki çağrı sayıları beklenen işlem bütçesidir.

### Point-MAE sonuçları

[Run] F2 yalnız 2, F4 iki okuma, F6 üç okuma, F8 dört okuma. Aynı N8 gürültü düzeyiyle başlar. Yerel N5 gradyanlı son karar. N5'e göre fark güncelleme, başlangıç ve okuma birlikte değiştiği için adaptif çıkışın tek başına doğruluk katkısını ölçmez. Bu katkı F6 ve F8 sütunlarıyla değerlendirilir.

| Set ve kapsam | N5 % | F2 % | F4 % | F6 % | F8 % | Adaptif % | N5 farkı [%95] | Ort. çağrı |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ModelNet40-C, tam B32 | 61,52 | 62,97 | 63,67 | 63,82 | 63,68 | 63,75 | +2,23 [+1,90, +2,56] | 3,11 |
| ScanObjectNN-C, tam B32 | 35,71 | 38,52 | 38,69 | 38,28 | 37,92 | 38,41 | +2,70 [+1,97, +3,45] | 3,23 |
| ModelNet geliştirme, 64 | 58,33 | 58,85 | 59,17 | 59,17 | 59,17 | 59,58 | +1,25 [−0,83, +3,23] | 3,07 |
| Scan geliştirme, 64 | 41,15 | 45,52 | 45,63 | 45,63 | 45,00 | 45,73 | +4,58 [+2,19, +7,08] | 3,10 |
| ShapeNet-C test pilotu, 64 | 42,08 | 43,54 | 44,27 | 44,17 | 43,85 | 44,27 | +2,19 [−0,10, +4,48] | 2,86 |

| Tam test, 14 Kasım | F6 farkı, puan [%95] | F8 farkı, puan [%95] | 2 / 4 / 6 / 8 çıkışları, % |
|---|---:|---:|---:|
| ModelNet | −0,070 [−0,208, +0,068] | +0,076 [−0,078, +0,230] | 67,31 / 17,59 / 7,59 / 7,51 |
| Scan | +0,126 [−0,115, +0,379] | +0,482 [+0,195, +0,792] | 60,47 / 23,13 / 10,90 / 5,50 |

[Run/Inference] 14 Kasım tam taramaları 2.468 × 15 ve 581 × 15. N5'e göre ModelNet'te 1.888 düzelme, 1.063 kayıp, 11 türde artış. Scan'de 406 düzelme, 171 kayıp, 13 türde artış. Net +825 ve +235 doğrunun sırasıyla 613 ve 165'i Uniform, Gaussian, Background, Impulse toplamından. Kalan 11 türde net +212 ve +70 doğru. +2 puan düzeyi alt sınırlarla kanıtlanmış değil. Bu tablolarda tam ShapeNet yok. [Kaynak farkları](lion_pilot3_20261227.md) nedeniyle yayımlanmış skorları geçme sonucu çıkmaz.

[Run/Inference] Aynı çıkış adetlerini rastgele dağıtmanın beklenen doğruluğuna göre adaptif fark +0,538 / −0,095 puan. İlk veri kümesinde örneğe göre seçimin faydasına işaret ediyor. Scan'de F4 de adaptiften +0,287 puan yüksek [+0,034, +0,551]. Yalnız entropi kuralına karşı adaptif +0,057 / −0,207 puan. Tutarlılık denetimi her iki veri kümesinde ortak doğruluk artışı sunmadı. 64 nesneli ayrı pilotta adaptif eksi F6 sırasıyla +0,42, +0,10, +0,10. Temizde F6 → adaptif ModelNet 57 → 55, Scan 55 → 55, ShapeNet 46 → 42. Son fark −6,25 puan [−12,50, −1,56]. Tek küçük pilot ve çoklu karşılaştırmalar nedeniyle temiz girdi riski yeniden ölçülmeli.

### Farklı arşivler ve aktarım

[Run] Eşik değiştirilmeden yapılan tutarlılık kontrolleri. 8 Kasım ModelNet B128'de adaptif eksi F6 −0,081 puan, 2 Aralık ModelNet −0,084 ve Scan +0,275. 17 Aralık Scan B1'in 64 test nesnesi ve 3 tohumda −0,208 [−0,660, +0,208]. Aynı test kimlikleri tekrar kullanıldığından bu arşivler tek örneklem olarak birleştirilmedi. Yalnız eski koşulsuz LION çıktıları kullanıldı. Arşiv betiği şimdi aynı doğrulanan tensörleri iki analizle paylaşıyor. Önceki 96 sonuç bayt düzeyinde tekrarlandı.

[Run/Inference] 14 Kasım ModelNet'te CurveNet ikinci çağrıda %89,76, DGCNN %87,12 oranında durdu. F8'e göre kayıp −1,42 ve −1,25 puan. Net 525 ve 464 kaybın sırasıyla 495 ve 443'ü ikinci adımdaki kararlardan. ModelNet PointNeXt'te ise 37.020 örnekten yalnız sekizi ikinci adımda durdu, ortalama 5,43 çağrı. Scan'de CurveNet ve PointNeXt ortalama 6,02 ve 6,21 çağrı kullandı. Ortak entropi eşiğinin davranışı modellere göre değişiyor. Şu anki hız hipotezi dondurulmuş Point-MAE ve B1 ile sınırlı.

## 14.15 UTC · Hakem açısından daha güçlü kontroller

[User report/Run] Kullanıcının güncel ICHORA değerlendirmesi isteği üzerine, sonuçları gördükten sonra eklenen [kontroller](evidence/lion_paper_20261226/adaptive_20261227/challenge.csv) ve [kod](evidence/lion_paper_20261226/adaptive_20261227/challenge.py). Kalibrasyon değişmedi. Yalnız saklanan skorlar kullanıldı. Ek GPU işi açılmadı. Sadece kendi yöntemimizde erken çıkış yapmanın sonucu abartıp abartmadığını sınamak için bütün N8 yollarına aynı kuralı uyguladık. Alttaki değerler proksimal adaptif PM eksi karşılaştırma yöntemi, yüzde puan ve eşli %95 aralıklar. Her iki yöntemin okuma kuralı aynı, seçilen adım girdiye göre değişebilir.

| Aynı adaptif çıkıştan önceki güncelleme | ModelNet pilot | Scan pilot | ShapeNet pilot |
|---|---:|---:|---:|
| SCD yok | +1,77 [+0,63, +2,92] | +3,33 [+1,77, +5,00] | +2,60 [+1,15, +4,06] |
| Sabit katsayılı yerel SCD | +0,31 [−0,52, +1,15] | +1,04 [+0,31, +1,88] | +0,73 [−0,42, +1,88] |
| Gradyanlı SCD | +0,21 [−0,73, +1,15] | +1,46 [+0,73, +2,40] | +0,31 [−0,63, +1,25] |

[Run] ModelNet40-C Point-MAE, 8 Kasım B128 tam test arşivi. Tek tohum. Aynı zamanda girişten çıkarılan latentlerin özeti gradyanlı ve proksimal kollarda 300 bloğun hiçbirinde birebir aynı değildi. Başlangıç gürültüleri 300/300 eşleşti. Bu arşiv örnek düzeyinde eşli sistem karşılaştırmasıdır. [Eski doğrulama](lion_paper_20261226.md). Güncel pilotta ise ortak latent yeniden kullanıldı.

| ModelNet, 37.020 karar | Kontrol doğru | Adaptif proksimal doğru | Fark [%95] |
|---|---:|---:|---:|
| Yerel N5 son karar | 22.747 | 23.601 | +2,307 [+1,961, +2,647] |
| Gradyanlı N8 PM | 23.595 | 23.601 | +0,016 [−0,194, +0,224] |
| Gradyanlı N8 aynı adaptif kuralla | 23.659 | 23.601 | −0,157 [−0,348, +0,030] |
| Tarihsel N5, yalnız Background N35 | 23.639 | 23.601 | −0,103 [−0,467, +0,262] |

[Inference] Aynı adaptif kuralda ortalama 3,092 ve 3,100 adım. Tam kontrolün farkı sıfıra yakın, önceden kullanılan −0,30 puan alt sınırı az farkla dışlanamıyor. Uçtan uca adaptif gradyanlı çalışma süresi kayıtlı değil. Özel N35 tarihsel duyarlılık kıyası olarak kaldı, kullanıcı tercihine göre tüm yeni yöntemler tek bir politika kullanıyor. Adım bütçesi ve okuma denetlendiğinde +2 puanın tamamını proksimal formüle bağlamak doğru olmaz.

### ICHORA 2027 için ara hakem değerlendirmesi

[Inference] Henüz yazılmamış makalenin dil ve sunumunu puanlamadan, mevcut araştırmaya dayanarak değerlendirmem **büyük düzeltmeden sonra yayımlanabilir**. [Hakem formundaki](https://ichoracongress.com/review_form.pdf) beşli ölçeğin yalnız ilgili başlıkları aşağıda. Bunlar örnek hakem yargısı, resmî puan veya karar değil.

| Alan | Tahmini düzey | Değerlendirme |
|---|---:|---|
| Problem ve kapsam, madde 1 | 4/5 | [2027 Track 03](https://ichoracongress.com/?go=scope) ile uyumlu, tek girdide maliyet ölçülebilir bir sorun. |
| Özgünlük ve katkı, 2 ve 15 | 3/5 | [3DD-TTA §3.3](https://arxiv.org/html/2411.14495v1) SCD, [CloudFixer §4.2](https://arxiv.org/html/2407.16193v1) denoiser geri yayılımını atlama, [DiffPIR Algoritma 1](https://arxiv.org/pdf/2305.08995#page=4) proksimal veri tutarlılığı için öncül. LION'un temiz yerel latentinde kırpılmış eşleşmelerin kapalı çözümü ve DDIM'e aktarımı özgül fark. |
| Kavramsal dayanak, 6 | 4/5 | [Sabit eşleşmeli çözüm ve yerel azalma sınırı](lion_backprop_20261227.md). Bu sınır nihai doğruluk garantisi vermez. |
| Yöntem ve bulgular, 7 ve 8 | 3/5 | İki tam arşiv, eşli kontroller ve doğrudan zaman profili değerli. Tek tohumlu tekrarlar, eksik ShapeNet kapsamı, temiz veri kaybı ve Scan uyumsuzluğu genelleme riskini artırıyor. |

[Paper/Inference] [2025 resmî raporu s.5](https://ichoracongress.com/ichora2025/ICHORA2025_Congress_Information.pdf#page=5) genel 288/702 (%41,03). [2026 raporu s.5](https://ichoracongress.com/ichora2026/ICHORA2026_Congress_Information.pdf#page=5) genel 306/594 (%51,52). 2026 sayıları daha önce indirilen `result/preparation/lion_paper_20261226/ichora_20261227/2026.pdf` içinden yeniden kontrol edildi. Geçmiş yapay zekâ başlığı ile yeni bilgisayarlı görü başlığı aynı havuz değil. [2025 programında s.29](https://ichoracongress.com/ichora2025/ICHORA2025_Congress_Information.pdf#page=29) gerçek zamanlı nesne algılama modellerini karşılaştıran çalışma da var. Bu yalnız kapsam örneğidir. [Başvuru kuralları](https://ichoracongress.com/?go=submission) çift kör seçici değerlendirme, 31 Ocak 2027 ve kaynaklar dahil 4–10 sayfa. [Çağrı](https://ichoracongress.com/index.php?go=cfp) kayıt, sunum ve IEEE kalite gerekliliklerini ayrıca belirtiyor. Kişiye özgü yayın yüzdesi için kalibre edilmiş veri bulunmuyor.

[Inference] Bugünkü düzey orta, sınırda. Sadece PM, proksimal katsayı ve erken çıkışı üç ayrı yenilik sayan iddia daha zayıf. En güçlü anlatım, tüm türlerde aynı koşullarla çalışan ve geri yayılımı kaldıran verimli SCD yönlendirmesi. Temel eksik özgün bir üçüncü modül değil. Özellikle [WACV Tablo 3](https://openaccess.thecvf.com/content/WACV2025/papers/Dastmalchi_Test-Time_Adaptation_of_3D_Point_Clouds_via_Denoising_Diffusion_Models_WACV_2025_paper.pdf#page=8) Scan kaynağı %61,5 iken [yerel ölçüm](lion_scan_surface_pm_20261202.md) %34,08. Aynı başlangıç ağırlığı ve veri çerçevesinin doğrulanması veya farkın açıkça sınırlandırılması, çoklu tohumlu yeni doğrulama, temiz sonuçlar ve aynı çıkışlı karşılaştırma eklenmeli. Geniş kapsamlı üstünlük yerine donmuş Point-MAE ve gerçek gecikme iddiasını öne çıkar.

### 15.16 UTC · İlk başvuru ve revizyon takvimi

[User report/Paper] Kullanıcı büyük düzeltmenin ilk teslim tarihinden önce mi gerektiğini sordu. Bu bir hakemlik simülasyonuydu, kongreye başvuru veya resmî karar yok. [ICHORA 2027 takvimi](https://ichoracongress.com/index.php?go=imd) ve [süreç sayfası](https://ichoracongress.com/?go=flow) 31 Ocak 2027'yi ilk tam metin için son gün, 30 Mart'ı planlanan karar veya revizyon bildirimi ve 15 Nisan'ı kabul edilmiş metnin [yayına hazır dosyası](https://ichoracongress.com/?go=crs) için son gün olarak veriyor. [Form](https://ichoracongress.com/review_form.pdf) büyük düzeltme tavsiyesi ile reddedip tekrar başvurmaya teşviki ayrı seçenekler olarak gösteriyor. [Akış](https://ichoracongress.com/PaperReviewProcess.pdf) revizyon talebinden sonra bildirim, güncellenmiş dosya ve yeniden değerlendirme içeriyor. [SSS](https://ichoracongress.com/?go=faq) e-posta ve SETCMS kontrolünü istiyor. Büyük düzeltmeye özel ortak bir gün sayısı ilan edilmemiş.

[Inference] Revizyon istenirse bildirime özel süreyi esas al, belirsizse komiteden teyit al. 16 günlük takvim farkı garanti edilmiş revizyon süresi sayılmaz. İlk başvuruyu doğrulanmış birincil deneylerle yap. Yeni ve uzun GPU denemelerini karar sonrasına bırakmayı planlama.

### 15.23 UTC · Hangi iddia ne kadar güçlü?

[User report/Inference] Büyük düzeltme gerekçesi. Uygulama değeri güçlü, özgünlük orta. Kritik iki kıyasın yanıtları farklı.

1. **SCD yönlendirmesi geri yayılımsız yararlı mı?** Aynı N8 başlangıcında pilotun üç kümesinde de SCD'siz kola karşı olumlu fark var. Eşit adım ve okuma sayısında doğrudan profil geri yayılım maliyetinin kalktığını gösteriyor. Şekil güncellemesi iki kolda da kapalıyken tasarrufun çoğu korunuyor. Gradyanlı yaklaşımın doğruluğundan büyük kayıp olmadığını önceden seçilen sınırla bağımsız olarak doğrulamak gerekiyor.
2. **Her noktanın eşleşme sayısına göre katsayıyı değiştirmek ayrıca yararlı mı?** Sabit katsayılı kol da önerilen geri yayılımsız güncelleme ailesinin parçası. Bu iki kolun yakın çıkması birinci katkıyı geçersiz kılmıyor. [Yerel amaç garantisi](lion_backprop_20261227.md) matematiksel bir tercih gerekçesi. [N8 kontrolünde](lion_paper_20261226.md) 24.576 noktanın hiçbirinde çokluk 14'ü aşmadı. Tarihsel N35 sorunu tek çizelgeli deneyin doğruluk gerekçesi olamaz. Sabite karşı ek kazancın belirsizliği tabloda kalmalı.

[Inference] Önerilen ana iddia, LION'un yerel temiz tahmininde düzeltmeyi hesaplayıp DDIM'e ileterek SCD için modelden geriye türev alma ihtiyacını ortadan kaldırmak. Sabit katsayı bu işlemin bir kontrolü, PM bir karar kuralı, adaptif çıkış bir maliyet seçimi. Birbirinden bağımsız üç ilk buluş iddiasını kullanma. Düzeltme gerektiren kısım ağırlık ve veri farklarının çözümü, karşılaştırmaların denkliği ve belirsizliğin yeni nesneler üzerinde sınanması. Bunlar ek yöntem icat etmeden ele alınabilir.

## 17.33 UTC · GPU kapanışı ve tekrarlanabilirlik

[Code/Run] `research/lion-paper-20261226`, başlangıç `26e092c`, çalıştırılan kod `6ee8e74`, ek kontroller ve literatür `7155d00`. Özel Kaggle `batuhanorhon1/lion-adaptive-20261227/1`. 13.47 UTC gönderim, 16.16–16.17 arasında çalışma başladı. 17.27.39 UTC son ölçüm bloğu, 17.28.06 UTC CLI `COMPLETE`, 17.30.48 UTC yerel indirme bitti. Her iki işçi başarıyla çıktı. Kalan saat 48,65 → 47,46. Tek özel iş kendisi sonlandı. İkinci oturum açılmadı. [İki kampanya özeti, çıktı ve ortam kimlikleri](evidence/lion_paper_20261226/adaptive_20261227/live.json). PyTorch 2.11.0+cu130, CUDA 13.0, iki T4. İşçi süresince 381 çift örnekte ortalama kullanım %76,87 / %80,62. İkisinde aynı anda pozitif kullanım %95,54.

[Run] `result/preparation/lion_adaptive_20261227/raw1/` altında 199 dosya. İki doğrulanmış kaynak paketi ve yapılandırması, 96 makbuz ve 96 veri dosyası, işçi çıkış kodları, GPU izleme kaydı ve servis günlüğü. Yerel etiketler ve kimlikler `result/preparation/lion_pilot3_20261227/{modelnet40_c,scanobjectnn_c,shapenet_c}.json`. Rapor `analysis1/` ve bağımsız çalıştırma `recount1/` bayt düzeyinde eşleşti. Ek NumPy hesabıyla orijinal nesne kimliklerinden 10.752 oy, 48 koşul satırı, 42 sonuç satırı ve ortalama, p50, p95 süreleri doğrulandı. Bu, yeni bir deney tekrarı değildir.

[Code/Run] [Sayısal tutarlılık](evidence/lion_paper_20261226/adaptive_20261227/audit.csv). Her nesne için çekim tohumu paneldeki 0–31 konumudur ve türler arasında korunur. Yedi yöntemde süreye giren bağımsız kodlama ile ortak başlangıç arasında 10.752 kaydın tümünde gürültü aynı, şekil ve yerel latentlerin bayt özeti farklı. Tüm kollar örneklemeyi değişmeden kalan ortak durumdan yaptı. Süre, her kolun ön işlemesi ve kodlama maliyetini içerir. Tek girdide sabit durumlu eşli maliyet ölçümüdür. Denetimli CUDA ayarları mutlak determinizm sağlamıyor. Ayrı F8 dizisinden çıkış adımı yeniden hesaplandığında adaptif kol ile 3/1.536 uyuşmazlık, aynı derinliğin sınıf kararında 0/1.536 uyuşmazlık. Adaptif ve geometri kollarının kendi skorlarıyla yeniden bulunan tüm karar ve çıkışlar kayıtla aynı.

[Code] [Çalışma ortamı](evidence/lion_paper_20261226/README.md), [üçlü pilotun kayıtları](lion_pilot3_20261227.md) ve yerel özel arşivler gereklidir. Bunlar Git ile dağıtılmıyor. Aşağıdaki komutlar yeni GPU işi açmaz. Depo kökünde çalıştırılır.

```sh
set -eu
R="$HOME/Desktop/projects/3DD-TTA-worktrees"
K="$HOME/.codex/worktrees"
P=result/preparation/lion_paper_20261226
PP=result/preparation/lion_pilot3_20261227
PA=result/preparation/lion_adaptive_20261227
EA=knowledge/evidence/lion_paper_20261226/adaptive_20261227
A="$R/lion-guidance-publication-20261107/result/modelnet40_c/lion_guidance_speed/raw"
B="$K/2c16/3DD-TTA"
C="$K/lion-20261202/3DD-TTA/result/preparation/lion_surface_pm_20261202"
D="$R/lion-scan-20261202/result/scanobjectnn_c/lion_surface_pm"
S="$R/submit-controls-20261217/result/scanobjectnn_c/submit_controls_20261217"
RAW="$P/kaggle/delivery-submission/raw"
export PATH="$PWD/$P/venv/bin:$PATH" PYTHONPATH=.
O=$(mktemp -d "$PA/reproduce.XXXXXX")
python "$EA/replay.py" select "$RAW" "$O/replay"
python "$EA/replay.py" evaluate "$PP" "$B" "$A" "$C"/lion-*.zip "$D"/*/*.zip "$S"/*.zip "$O/replay"
python "$EA/challenge.py" "$PP" "$A" "$O/replay/challenge.csv"
python "$EA/pack.py" "$PP" "$O"
cmp "$O/receipt.json" "$EA/receipt.json"
for f in "$O"/replay/*; do cmp "$f" "$EA/$(basename "$f")"; done
python "$EA/report.py" "$PP" "$PA/raw1" "$O/live"
for f in "$O"/live/*; do cmp "$f" "$EA/$(basename "$f")"; done
cp "$EA/figure.py" "$O/live/"
MPLBACKEND=Agg python "$O/live/figure.py"
cmp "$O/live/figure.png" "$EA/figure.png"
```
