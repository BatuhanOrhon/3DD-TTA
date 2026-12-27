# LION'da girdiye göre erken çıkış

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

[Run] Kilit açılmadan eklenen tutarlılık kontrolleri. 8 Kasım ModelNet B128'de adaptif eksi F6 −0,081 puan, 2 Aralık ModelNet −0,084 ve Scan +0,275. 17 Aralık Scan B1'in 64 test nesnesi ve 3 tohumda −0,208 [−0,660, +0,208]. Aynı test kimlikleri tekrar kullanıldığından bu arşivler tek örneklem olarak birleştirilmedi. Yalnız eski koşulsuz LION çıktıları kullanıldı. Arşiv betiği şimdi aynı doğrulanan tensörleri iki analizle paylaşıyor. Önceki 96 sonuç bayt düzeyinde tekrarlandı.

[Run/Inference] 14 Kasım ModelNet'te CurveNet ikinci çağrıda %89,76, DGCNN %87,12 oranında durdu. F8'e göre kayıp −1,42 ve −1,25 puan. Net 525 ve 464 kaybın sırasıyla 495 ve 443'ü ikinci adımdaki kararlardan. ModelNet PointNeXt'te ise 37.020 örnekten yalnız sekizi ikinci adımda durdu, ortalama 5,43 çağrı. Scan'de CurveNet ve PointNeXt ortalama 6,02 ve 6,21 çağrı kullandı. Ortak entropi eşiğinin davranışı modellere göre değişiyor. Şu anki hız hipotezi dondurulmuş Point-MAE ve B1 ile sınırlı.
