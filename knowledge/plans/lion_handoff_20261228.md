# Yeni oturuma görev · LION makalesi ve 3DD-TTA doğrulaması

28 Aralık 2026 · Bu dosyayı yeni oturumun görev talimatı olarak kullan. Türkçe çalış. **İlk işin, uyarlama uygulanmadan önce Point-MAE doğruluğunun neden yayınla ayrıştığını araştırmak.** Önce aşağıdaki kaynak kontrollerini hazırla ve çalıştır. Sonuca göre eşli LION deneylerine geç. Bu devir sırasında yeni deney başlatılmadı.

## 1. Aynı çalışma ağacında ve dalda devam et

[User report] Yeni dal veya worktree açma. Başlangıç dizini ana proje ise orada düzenleme yapma. Eski `lion-makale-devir-20261226.md` dosyasındaki yeni çalışma ağacı açma adımı zaten tamamlandı. Başlarken dal adını ve son bilimsel kaydın dal geçmişinde olduğunu doğrula.

```sh
cd "$HOME/Desktop/projects/3DD-TTA-worktrees/lion-paper-20261226" || exit 1
test "$(git rev-parse --show-toplevel)" = "$PWD" || exit 1
test "$(git branch --show-current)" = research/lion-paper-20261226 || exit 1
git status --short --branch
git merge-base --is-ancestor 1e386afb2cab6b472b5875e249b5950adf9a0e0f HEAD || exit 1
git fetch origin
git log -3 --oneline origin/thesis-integration
git rev-list --left-right --count HEAD...origin/thesis-integration
```

[Code] `AGENTS.md`, `~/.codex/RTK.md` ve `.agents/skills/iterative-thesis-researcher/SKILL.md` talimatlarını uygula. [Bilgi dizininden](../README.md) başla. [Tez kapsamı](../thesis_scope.md), [deney protokolü](../experiment_protocol.md), [yeniden üretim farkı](../reproduction_gap.md), [fork denetimi](../lion_fork_audit_20261228.md) ve [LION kaydını](../lion_paper_20261226.md) güncel kodla karşılaştır. Ortak dal ilerlediyse ilgili değişiklikleri incele. Kullanıcı dosyalarını, ham sonuçları ve diğer oturumları koru. Reset, clean veya zorlamalı push yapma. Bu çalışma ağacından tamamlanan kapsamı kontrollerden sonra yalnız `origin/thesis-integration` dalına normal bir fast-forward push ile gönder.

## 2. Kaldığımız bilimsel nokta

[User report/Inference] Makale LION'un yerel temiz tahminindeki üç koordinata, iki yönlü kırpılmış eşleşmeler üzerinden kapalı formda SCD düzeltmesi uygulayıp bunu DDIM'e taşıma üzerine. **SCD yönlendirmesi korunuyor, denoiser geri yayılımı kalkıyor.** Probability Mean (PM), aynı yörüngedeki sınıf olasılıklarının ortalaması. [Quach vd. dahil öncülleri](../lion_gradient_free_prior_20261227.md) ve [GSD ile eski denemeleri](../lion_legacy_20261227.md) dikkate al. Genel gradyansız Chamfer, proksimal cebir veya PM için öncelik iddiası kurma. CloudFixer XYZ, PCA ve diğer oturumun [başlangıç gürültüsü planı](xyz_noise_initialization_20261227.md) ayrı. Ortak veri ve kodu belirt, aynı kazanımı iki makalede ayrı yenilik olarak kullanma.

[Run] Tablo, sekiz adımlı Proximal SCD ve PM (P8 PM) için Point-MAE doğruluk farklarını yüzde puan olarak veriyor. N5 son, beş adımlı yerel gradyanlı 3DD-TTA’nın son kararı. Her satır kendi içinde eşli. Temiz sonuçlar ayrı.

| P8 PM eksi karşılaştırma | ModelNet40-C | ScanObjectNN-C | ShapeNet-C |
|---|---:|---:|---:|
| [14 Kasım tam test, N5 son, B32, tek tohum](../fulltest_n5_proximal_n8_results_20261114.md) | +2,15 | +2,21 | Ölçülmedi |
| [80'er geliştirme nesnesi, N5 son, üç tohum](../lion_kaggle_results_20261227.md) | +3,08 | +2,64 | Ölçülmedi |
| [64'er nesnelik pilot, N5 son, tek tekrar](../lion_pilot3_20261227.md) | +0,83 | +3,85 | +1,77 |
| Aynı pilot, G8 PM (gradyanlı) | +0,21 | +1,25 | +0,21 |
| Aynı pilot, sabit katsayılı N8 PM | −0,10 | +0,73 | −0,21 |
| Aynı pilot, düzeltmesiz N8 PM | +1,35 | +3,02 | +2,40 |
| Aynı pilot, P8 kendi son kararı | 0,00 | +1,98 | +1,04 |

[Run/Inference] 64 nesnelik pilotta ModelNet ve Scan örnekleri eğitimden ayrıldı. ShapeNet örnekleri sınıflar yaklaşık dengelenerek testten seçildi. [P8 PM − N5 son %95 aralıkları](../evidence/lion_paper_20261226/pilot3/effects.csv) sırasıyla [−1,04, +2,60], [+1,56, +6,35], [−0,10, +3,85]. Yalnız Scan ortak doğruluk hedefini geçti. Adım, düzeltme ve karar birlikte değişti. Aynı N5'teki önceki birincil kıyas da ortak eşiği geçmedi. Eşleşme sayısına göre değişen katsayının sabit katsayıya göre ek katkısı belirsiz.

[Run] [Doğrudan geri yayılım profili](../lion_pilot3_20261227.md) T4 B1, küme başına bir nesnenin 15 bozulması, iki kart. G8'in sekiz geri yayılımı 873–878 ms. P8'de sayı sıfır. SCD bölüm süresi %98,73–98,78, aynı N8 ve PM ile uçtan uca süre %48,36–48,81, N5 son karara karşı uçtan uca süre %8,20–9,31 azaldı. Stil iki tarafta sabitken de tasarrufun çoğu korundu. [Stil kontrolleri](../lion_backprop_20261227.md). Sabit katsayılı güncelleme de benzer süre verdi. Bu hız oranını farklı donanım ve parti boyutları için ayrıca ölç.

[Run/Inference] [Adaptif Early PM](../lion_adaptive_pm_20261227.md) aynı 64'ün ilk 32 nesnesinde sabit altıncı adım çıkışına göre %42–49 süre kazandırdı. ShapeNet'te −1,04 puan, beş net doğru kaybı var. Ana yöntem P8 PM olarak kalıyor. **Adlandırmaya dikkat.** Üçlü pilotun `F8_PM` kolu sabit katsayılı düzeltme. Adaptif dosyalardaki `F8` ise sekizinci adıma kadar süren proksimal yörünge.

## 3. İlk deney · Uyarlamasız Point-MAE

[Code/Run] [Yazar sürümü `107305f` ile denetim](../lion_fork_audit_20261228.md) tamamlandı. İki veri kümesinde de nicel yol `PointDataset` kullanıyor. Eski Scan okuyucusu için etiketleri bellekte sütuna çevirince 581 etiket H5 sırasıyla eşleşti. Aynı dosyalarda ve aynı rastgele seçimlerde 162.630 nesne–bozulma çiftinde giriş ile **temsili** decoder çıktısının FPS öncesine dönüşü birebir eşleşti. Gerçek model, CUDA FPS ve sınıf skorları bu denetime dahil değildi. Aynı CPU taramasını değişiklik olmadan tekrarlama.

1. **Önce girdileri ve ölçüm kodunu denetle.** [Pilotun kayıtlı ağırlık ve ayarlarını](../evidence/lion_paper_20261226/pilot3/registration.json) kullan. [Kaynak çalıştırıcısının](../../scripts/eval_multibackbone_source.py) komut satırı yalnız ModelNet ve Scan kabul ediyor. ShapeNet için [55 sınıflı yüklemeyi](../evidence/lion_paper_20261226/pilot3/pack.py) ve [ham nokta → native FPS1024 → dondurulmuş Point-MAE yolunu](../evidence/lion_paper_20261226/pilot3/worker.py#L71-L76) örnek al. Pilot kodundaki sabit 64 satır sınırını tam test için kaldır. Kaynak aşamasında yalnız sınıflandırıcıyı yükle. Aşağıdaki doğrulama kimliklerini tam kaynak skorlarını görmeden ayır. Önce ShapeNet pilotuyla ortak satırlardaki kararları kontrol et.
2. **ScanObjectNN-C.** Yayımlanan kaynak %61,5, 3DD-TTA %64,3. Yerel [tam kaynak](../lion_scan_surface_pm_20261202.md) %34,08. Bu 27,42 puanlık fark uyarlamadan önce var. Aynı 581 `main_split` H5 satırında temiz ve Gaussian şiddet 5 için iç içe 1.024 / 2.048 nokta seç. Ortak noktalara aynı gürültüyü ver. FPS1024, çerçeve, `tta_scanobj.yaml`, 128 grup, 15 sınıf ve ağırlık sabit kalsın. Ham arşivle yeniden üretilmiş girdileri ayrı kaydet. Yazar üreticisindeki şiddet 8, okuyucudaki 5 ve başlangıç noktası farkı olası nedenler. Tek değişkenle tekrarlanmayan etkiyi neden olarak sunma. [Örnekleme denetimi](../scan_publication_audit_20261219.md).
3. **ShapeNet-C.** Yayımlanan kaynak %59,3, 3DD-TTA %69,8. Yerelde kaynak / N5 / P8 PM %36,46 / %42,08 / %43,85 yalnız 64 nesnede. [Hazır paketin](../shapenet_integration_20261226.md) tüm 10.261 nesnesinde kaynak doğruluğunu ölç. 15 türde 153.915 bozuk karar ve ayrıca 10.261 temiz karar bekleniyor. `tta_shapenet.yaml`, 64 grup ve 55 sınıf. Sınıf sırasını, sıklıkları, dosya özetlerini ve son eksik partiyi doğrula. Tam kaynak koşusunu daha sonra LION ayarı seçmek için kullanma.
4. **Karar.** Kaynak farkı sürerse yazarların tam veri ve ağırlık sürümü, örnekleme, sınıf eşlemesi, şiddet ve kamera çerçevesini birer birer kontrol et. Yazar dosyaları doğrulanamazsa yerel protokolü açıkça adlandır. Kaynak uyuşursa gerçek FPS indeksleri, skorlar, ortak latentler, gürültü ve ilk DDIM adımında iki akışın ilk ayrıştığı yeri bul. Orijinal 3DD-TTA'yı geçtiğimizi yalnız yerel N5 karşılaştırmasından çıkarma.

## 4. Kaynaktan sonra · Eşli LION doğrulaması

[User report/Plan] Point-MAE ile başla. [Kilitli ayarları](../lion_paper_protocol_20261226.md) koru. **Background dahil 15 türde aynı işlem ve adım sayısı**, şiddet 5, eşit ağırlık, temiz ayrı. Eski N35 yalnız tarihsel duyarlılık. Etiket, bozulma adı veya kamera bilgisi adayın girdisi olamaz.

- [Plan] Sonuçları açmadan kimlikleri ve ayarları sabitle. Eski ShapeNet [XYZ kimlikleri](../evidence/xyz_transfer_20261226/report.py) ile [LION kimliklerinin](../evidence/lion_paper_20261226/pilot3/registration.json) birleşimine 0 ve 5163'ü ekle. [Run] 64 + 64 + 2 = 130 ayrı satır. Bu listelerden sonra 10.131 aday kalıyor. Yeni kayıtları da kontrol et. Bu sayı CAD kimliği veya ön eğitimden bağımsızlık garantisi vermiyor. Diğer iki kümede de [önceki dışlamaları](../evidence/lion_paper_20261226/pilot3/prepare.py) ve yeni pilotları dikkate al. Görülmüş tam testleri açıkça belirt. Ayar seçimini yalnız ayrılmış geliştirme nesnelerinde yap.
- [Plan] Yerel N5 son (γ=η=0,01), G8 PM (γ=0,03, η=0,003), P8 PM (τ=0,1), aynı eşleşmelerle sabit katsayı ve düzeltmesiz N8. SCD p=0,95. LION all55 raw, eval, EMA kapalı. Her N içinde aynı başlangıç ve çekim. N8 okumaları 2/4/6/son, N5 için 2/3/4/son. Her yörüngenin kendi sonunu da say. PM'yi son buluttan dört FPS ile karşılaştır. Gerekirse aynı çıkış kuralında gradyan ve proksimal sürelerini ölç.
- [Plan] Tohum 0/1/2, nesne başına eşli 10.000 bootstrap (20261226), %95 aralık, düzelme/kayıp, tür ve tohum sonuçları. Gerçek B1 gecikmesini birden fazla nesnede ölç. B16, p50/p95, bellek, ileri/geri çağrı ve SCD sürelerini ayrı raporla. Önce küçük bir bölümde süreyi ölç, tüm aşamanın maliyetini ve durma sınırını kaydet.
- [User report/Plan] P8 PM − N5 son için **her kümede** yaklaşık +2 puan ve alt uç >0 hedefleniyor. G8 PM'ye karşı aynı bütçede B1 süre azalması ≥%15 ve doğruluk farkının alt ucu >−0,30 puan. Yeni bir yöntem ancak kilitli P8 PM üzerine her kümede +1–2 puan ve pozitif alt uç hedefiyle değerlendirilsin. Gerekirse [kısmi gözlemde karşılıklı destek hipotezini](../lion_pilot3_20261227.md) tek yönlü, çift yönlü ve rastgele eşleşme azaltma kontrolleriyle sına. [ICHORA değerlendirmesini](../lion_adaptive_pm_20261227.md) sonuçlara göre güncelle. Bu ölçütler çalışma hedeflerimiz, kongrenin kabul kuralları değil.

## 5. Kayıtlar ve GPU kullanımı

[Run] Yerel kök `result/preparation/`. Bu dizinlerdeki dosyaları koru. [Fork raporunun tekrar bölümünde](../lion_fork_audit_20261228.md#tekrar) Scan H5, tam Scan ve ShapeNet dizinleri var. Başka çalışma ağaçlarındaki varlıkları salt okunur kullan.

| Konum | İçerik |
|---|---|
| `lion_paper_20261226/venv/bin/python` | Yerel denetim ortamı. Depo kökünde `PYTHONPATH=.` kullan. |
| `lion_paper_20261226/kaggle/` | `assets/` altında LION, ModelNet ve Scan ağırlıkları. `delivery-submission/` altında ilk iki kümenin `raw/`, `analysis/` ve `recount/` kayıtları. |
| `lion_pilot3_20261227/` | `assets/shapenet_jt.pth`, 64'lük paneller, yerel etiket JSON'ları, `raw1/`, `analysis1/`, `recount1/`. |
| `lion_adaptive_20261227/` ve `lion_fork_20261228/` | Adaptif çıkış arşivi ve CPU eşleşme kayıtları. |
| [Git'teki küçük kanıtlar](../evidence/lion_paper_20261226/) | `t4_20261227/`, `pilot3/`, `adaptive_20261227/` ve `fork_20261228/`. |

[User report/Run] Önceki [Kaggle işleri](../lion_kaggle_20261226.md) bitti. 27 Aralık’ta son okunan kota 47,46 saatti. Yeni işten önce güncel kotayı CLI ile kontrol et. Eski sürümleri yeniden gönderme. Önceki özel pilot paketleri yalnız seçili satırları içeriyor. Tam veri için ayrı, doğrulanmış girdi hazırla. Yeni işte özel ve çevrimdışı çalışma, etiketleri yerelde tutma ve aynı oturumda iki T4'e dengeli iki işçi yaklaşımını koru. İki kartın gerçekten çalıştığını günlükten doğrula. Tek Colab oturumu hakkı var. Diğer oturumun VM'sine dokunma. Colab gerekirse güncel `AGENTS.md`, Colab becerisi, CLI ve on hücre kurulumunu izle.

[User report] GPU öncesi süre, kota, durma sınırı, kurtarma ve kısmi çıktı planını yaz. Kimlik ve SHA-256 doğrulaması, bağımsız sayım ve kalıcı çıktı denetimini koru. **GPU gereksinimi biter bitmez bu işe ait oturumu ayrıca izin beklemeden kapat ve kapanışı doğrula.** Yerel analiz ve raporlama sırasında GPU tutma. Başka oturumları kapatma.

[Plan] İlk teslimin kaynak doğruluk tablosu, dışlanan ve açık kalan nedenler, sonraki eşli deney kararı olsun. Olumsuz bulguları da [günlüğe](../findings_log.md), [açık sorulara](../open_questions.md) ve ilgili LION belgelerine ekle. Deneylere aynı araştırma dalında devam et.
