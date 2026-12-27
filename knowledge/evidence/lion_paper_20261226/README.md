# LION makalesi için yeniden üretim kaydı

[Türkçe sonuçlar](../../lion_paper_20261226.md) · [GPU ön kaydı](../../lion_paper_protocol_20261226.md) · [Şema ve geçmiş](../../experiment_protocol.md)

[Code/Run] Dal `research/lion-paper-20261226`. İlk ortak sürüm `295daf38622a10c9fa6d7cef72b87e58641782a8`. İkinci CPU yürütmesi ve son doğrulamalar `4994b6357643c102e93c687304fd97d5e1cde975` üzerine bu dizinin bulunduğu commit ile yapıldı. 8d7d5ab sonrasında eklenen ShapeNet hazırlığı ve CPU desteği korundu. İlk CPU çalıştırması yerel FPS/KNN uyarlamasıyla, ikincisi ortak dala eklenen Point-MAE, KNN ve FPS CPU koduyla. İki çalıştırmada `views.csv` ve `readouts.csv` bayt düzeyinde aynı. Paylaşılan model kodunda ek değişiklik yok. CPU için DGCNN'in sabit CUDA indeks cihazı yalnız süreç içinde CPU'ya yönlendirildi. Orijinal başlık dosyası ve ağırlıklar değişmedi.

## Tablolar nasıl okunur?

[Run] Yeni CPU karşılaştırması Level 1 pilot. Kasım ve Aralık tam testleri Level 3 veri kapsamını tek tohumla tarıyor. Aynı nesneler üzerinden birden fazla okuma veya tarih bağımsız tekrar sağlamıyor. Eylül toplamlarında üç tohum var ancak nesne düzeyinde yeniden örnekleme yapılamıyor. Yeni geliştirme paneli etiketli testin yerini almıyor. GPU gözlemi yok.

- [scores.csv](scores.csv) her satırın `order` sütununda okuma sırası, `correct` ve `accuracy_pct` içinde aynı sıradaki sayılar. [conditions.csv](conditions.csv) bozulma düzeyinde aynı sıra ve PM'nin kendi terminaline göre düzeltme/bozma sayıları. `2/9` gibi bir değer, ilk sayının 14 normal türe ve ikincinin özel Background'a ait olduğunu gösterir. Aralık süresi değildir.
- [paired.csv](paired.csv) her zaman aday eksi referans, yüzde puan. `repair` ve `harm` olay sayıları. İki farkın farkı için tek geçiş sayısı yok. `seed_pp` ve `seed_sd` mevcut tekrarlar için. Sonuçlardaki boş hücreler hesaplanmayan ölçüler. [timing.csv](timing.csv) zamanları batch başına bir kez toplar. Sabit çizelgeyle özel Background çizelgesinin paylaştığı 14 tür ikinci kez sayılmaz. Aralık ayı B64 süreleri her kolun kayıtlı süresidir, ortak hazırlık hariç. B1 kısa paneldir. LM ve arşivden tek okuma için süre ölçülmedi.
- [history.csv](history.csv) tam testte eski 5/35, GSD esinli 10/30, sabit N5 ve proksimal N8. Ayrı `Oct28-140` ve `Oct31-140` satırları farklı nesne panellerinde yalnız tohum 0. [september.csv](september.csv) 3DD-TTA eval/raw, toplu kayıtlar. [gsd.csv](gsd.csv) eşleşmiş spektral kontroller. `C` yalnız SCD, `CS` ek spektral, `3DD` yerel 5/35. `macro14` Background dışarıda. %95 aralıklar eski toplamlar üzerinden türetilmedi.
- [fixed.csv](fixed.csv) 16 ilk adım. `unstable_points` çokluğu 14'ü aşan nokta sayısı. `rms` doğrudan iki temiz düzeltme arası RMS. Kosinüs, eski tam yerel güncellemenin ilk üç kanalıyla yön benzerliği. [views.csv](views.csv) 192 satır, her satır 2/4/6/son ve üç ek FPS sınıfı. `gpu` Point-MAE'nin arşivdeki dört sınıfı. [readouts.csv](readouts.csv) 16 nesne × iki bozulmada her kolun PM'si eksi belirtilen karar. `pointmae_native` eski GPU, diğer satırlar CPU. Farklı kolların sınıflarını karıştırma.
- [audit.json](audit.json) hız koşularının özetleri ve başlangıç eşitlikleri. [snapshot.json](snapshot.json) tahsis öncesi kaynak, hazırlama ve taşıma kimlikleri. [panel.json](panel.json) etiketsiz girdi tanımları ve model özetleri. [ModelNet](modelnet40_c.json) ve [Scan](scanobjectnn_c.json) yerel etiketler dahil eğitim bölümü makbuzları. [allocation.json](allocation.json) 11 ret. [Kanonik hücreler](canonical_cell_sources.json) kaynak ve temel sarmalayıcı özetleri.
- Her küme ve başlık için 15 türde aritmetik ortalama. Tür başına aynı sayıda nesne olduğundan mikro ve makro eşit. Bootstrap adımı özgün nesneleri yerine koyarak örnekler, aynı nesnenin bütün türleri ve var olan tohumları toplu taşır. 10.000 çizim, `numpy.random.default_rng(20261226)`. Yüzdelik %2,5 ve %97,5, sabit tohumlara koşullu ve çoklu karşılaştırma düzeltmesiz. `seed_sd` örnek standart sapmasıdır. Düzeltme ve bozma olayları aynı nesneyi birden çok kez içerebilir. Tek operasyonel tekrar yeni bir çıkarım tohumu sayılmaz.

## Yeniden sayım

[Code] Komutlar çalışma ağacının kökünden, normal Python doğrulamaları açıkken çalıştırılır. Ham arşivler büyük olduğu için Git dışında. Bu Mac'teki yollar aşağıda. Tekrar için her seferinde yeni bir dizin kullanılır. Çevre Python 3.12.10, NumPy 1.26.4, PyTorch 2.6.0, torchvision 0.21.0, timm 0.9.16, PyYAML, matplotlib, easydict, termcolor ve pytest. Yerel ortam `result/preparation/lion_paper_20261226/venv`. GPU gerekmez.

```sh
set -eu
R="$HOME/Desktop/projects/3DD-TTA-worktrees"
H="$HOME/Desktop/projects/3DD-TTA"
K="$HOME/.codex/worktrees"
P=result/preparation/lion_paper_20261226
E=knowledge/evidence/lion_paper_20261226
O=$(mktemp -d "$P/replay.XXXXXX")
export PATH="$PWD/$P/venv/bin:$PATH"
A="$R/lion-guidance-publication-20261107/result/modelnet40_c/lion_guidance_speed/raw"
B="$K/2c16/3DD-TTA"
C="$K/lion-20261202/3DD-TTA/result/preparation/lion_surface_pm_20261202"
D="$R/lion-scan-20261202/result/scanobjectnn_c/lion_surface_pm"
T="$K/c117/3DD-TTA/result/modelnet40_c/terminal_logit_pilot/raw"
S="$R/submit-controls-20261217/result/scanobjectnn_c/submit_controls_20261217"
G="$R/guidance-components"
W="$R/lion-guidance-pilot-20261107/result/modelnet40_c/lion_guidance_pilot/raw"
U="$G/result/preparation/guidance_component_sensitivity_20261025/assets_v2"
J="$R/cloudfixer-20261110/result/preparation/cloudfixer_20261110/pointMAE_modelnet40.pth"
python scripts/recount_lion_paper.py "$B" "$A" "$T" "$C"/lion-*.zip "$D"/*/*.zip "$S"/*.zip "$O/main"
python scripts/recount_lion_gsd.py "$G" "$O/gsd.csv"
python scripts/recount_lion_history.py "$B" "$H" "$R/modelnet-trajectory" "$G" "$O/history.csv"
python scripts/probe_lion_archive.py "$W" "$U" "$J" "$O/probe"
for f in "$O"/main/* "$O"/*.csv "$O"/probe/*.csv
do
    cmp "$f" "$E/$(basename "$f")"
done
```

[Run] `J` tam olarak `modelnet_jt.pth` ile aynı Point-MAE ağırlığı, SHA-256 `507e0bbfc91b9293ef021b9078e86c0f333c04f408fa21e9c3320a83f53aec75`. Yalnız sınıflandırıcı kullanılır. Başka çalışmanın ürettiği düzeltilmiş bulutlar girdi değildir. `B` altındaki [240 asıl ZIP'in yolları ve SHA-256](../fulltest_n5_proximal_n8_20261112/complete_results_20261114.json) ile [7 Kasım teknik ve A pilotu](../lion_guidance_pilot_20261107/raw_receipts.json) korunur. 14 Kasım kaynak ZIP'lerinin 232'si ortak özetli, sekiz Scan Uniform kaydı farklı ZIP özetli. İki kaynağın 381 iç üyesi ad ve içerikle eşleşti. [Kilitli kaynak sürümü](../../fulltest_n5_proximal_n8_results_20261114.md) b651e259. 8 Kasımın dört ölçüm grubu birden fazla GPU oturumundan. Aralık kayıtlarında önceki arşiv doğrulayıcıları, makbuzlar ve CPU yeniden sayımı da kullanıldı.

[Code] [Ekim kapsamı](../../../scripts/recount_lion_history.py) 11 Ekim iç içe ZIP'ini eski doğrulayıcı ile açar. 19 Ekim altı özgün ve dört Scan GSD, 25 Ekim üç ModelNet GSD, 28 Ekim eşli alt küme ve 31 Ekim kabul edilmiş sonuç NPZ'si ayrı. Eylül ZIP özetleri bu yeniden sayımda sabitlendi. Eylül etiket dizisini doğrulayacak örnek bazında çıktı yok. [Spektral kontroller](../../../scripts/recount_lion_gsd.py) eşleştirmede arşiv makbuzlarını ve aynı önbellek kimliklerini denetler. GPU zamanında veri ve model belleği yeniden ölçülmedi.

## Geliştirme girdileri

[Code] Ayrı ortam Python 3.11.17, NumPy 1.26.4, SciPy 1.15.3, h5py 3.16.0, Open3D 0.19.0, mathLab PyGeM 2.0.5. Girdi üreticisi ve PyGeM kodu özete göre kontrol edilir. Önceki değişkenlerle çalıştırılır.

```sh
M="$R/dgcnn-gate-20261220/result/preparation/dgcnn_gate_20261220"
X="$R/scan-development-20261219/result/preparation/scan_development_20261219"
export PYTHONPATH=".:$X/deformation/PyGeM"
export PYTHONDONTWRITEBYTECODE=1
"$P/train-env/bin/python" scripts/prepare_lion_paper.py modelnet40_c "$M/modelnet40_ply_hdf5_2048.zip" "$O/modelnet40_c.zip" > "$O/modelnet40_c.json"
"$P/train-env/bin/python" scripts/prepare_lion_paper.py scanobjectnn_c "$X/sources/training_objectdataset.h5" "$O/scanobjectnn_c.zip" > "$O/scanobjectnn_c.json"
```

[Run] Girdiler `result/preparation/lion_paper_20261226/{modelnet40_c,scanobjectnn_c}.zip`. Bu dizindeki üretilmiş ZIP'ler sabit referanstır. Farklı Open3D derlemelerinde yeniden üretilmiş geometrinin birebir eşleştiğini varsayma. İndeksler ve dizi SHA-256 değerleri eşleşmeden eski kampanyayla birleştirme. Yeni GPU'da [çalıştırıcı](../../../scripts/run_lion_paper.py) için önce tam kurulum ve Scan teslim makbuzu gerekir. Kaynak paketi bu makinede `result/preparation/lion_paper_20261226/source.zip`. Özetleri kayıtlı `stage_scan.py` ve `scan_input_delivery.json`, `$R/lion-scan-20261202/result/preparation/lion_scan_surface_pm_20261202/lion_scan_c123b31c5a3d.zip` içinden. Kaynak, başlıklar ve eğitim paketleri yerel hazırlık. Aktarılmış veya GPU'da doğrulanmış sayılmaz.

## Yerel denetim

```sh
python -m pytest -q -rs tests/test_lion* tests/test_terminal_logit_pilot.py tests/test_analyze_legacy_trajectory_macro14.py tests/test_legacy_trajectory_observer.py tests/test_multibackbone_pointmae_parity.py tests/test_trajectory_sampling.py
```

[Run] 109 test ve iki alt test geçti. Ayrı eski bir LION yeniden kodlama testinde Git dışı `result/preparation/lion_reencode_20261101/operator/pilot_extracted` referansı bulunmadığı için bir test atlandı. İlk ortamda Torch 2.16 ile eski JIT içe aktarımı başarısızdı. Torch 2.6 ile yeniden çalıştırıldı. [Yeni testler](../../../tests/test_lion_paper.py) çokluk, ortak başlangıç, sahte CPU bileşenleriyle tüm kolların okuma ve çağrı sayıları, PM ve LM ayrımı, bölümleme, bozuk paket reddi ve kayıtlı sonuçların tutarlılığını kapsıyor. Bu testler gerçek CUDA çalıştırması yerine geçmez.

## 26 Aralık 2026 · Hangi kayıplar dört okumada da görülüyor?

[Run/Code] [Sonuçlar ve bir sonraki deney](../../lion_next_tests_20261226.md) · [Ek sayım](coverage.csv) · [Betik](coverage.py). Temel `ac36a8d`, NumPy 1.26.4. Ek denetim, yukarıdaki yeniden sayımda tanımlanan ortam ve yol değişkenleriyle proje kökünden çalışır. Yeni bir geçici çıktı dizini kullan.

```sh
V=$(mktemp -d "$P/coverage.XXXXXX")
python -m knowledge.evidence.lion_paper_20261226.coverage "$B" "$H" "$R/modelnet-trajectory" "$G" "$V/coverage.csv"
cmp "$V/coverage.csv" "$E/coverage.csv"
```

[Run] Sonuç SHA-256 `8fe950e422c2e85f8fe13c2eb59d2fc1d21a0fd2371e7f4d1bda09adee2d9b4a`. Betik önceki sayımın girdi denetimlerini yeniden kullanır. Buna [altı kaynak ZIP’inin kontrolünü](../../gsd_multibackbone_provenance_20261018.json) ekler. 31 Ekim verisi `result/preparation/chamfer_depth_transfer_20261031/accepted_candidate_outcomes.npz` ve `accepted_metrics.json`. 28 Ekim kolları [kabul edilen ortak durumların](../../guidance_component_sensitivity_results_20261028.md) tohum 0 alt kümesi. Tüm kayıtlar tohum 0. Tam test ve iki alt panel × iki küme × dört başlık × üç kapsam = 72 satır. Aynı tam testin farklı kesitlerini birleştirme. Eksik karşılaştırmalar boş bırakıldı.

- `original` yerel 5/35 terminal doğru sayısı. Tam test ve 31 Ekim satırlarında geçmiş B32 tam testin ilgili kimlikleri, 28 Ekimde o panelin kendi B32 kontrolü. `n5` tek N5, `terminal` ve `pm` Kasım proksimal N8. `delta_pp`, `lo`, `hi` ve `repair/harm` PM eksi original. `gradient_pm` ise 31 Ekim gradyanlı 8/35 PM. `grad_*` farkları aynı original’a göre. Tekrarlanan karşılaştırmalar için yukarıdaki bootstrap tohumu kullanıldı.
- `pm_wrong_single_right` PM yanlış ve dört tekil sınıftan en az biri doğru. `pm_right_all_singles_wrong` bunun ters yöndeki özel durumu, PM doğru ve dört tekil sınıfın hepsi yanlış. `missed_by_all` PM ve dört tekil kararın hepsi yanlış. Ayrık sınıf kararı seçimi için etiket kullanan tanısal üst sınır `pm + pm_wrong_single_right`. Yeni bir skor fonksiyonuna üst sınır koymaz.
- `lost_without_correct_single`, original doğru iken beş proksimal kararın tamamının yanlış olduğu sayı. `*_on_missed_loss` bu kümedeki doğru kararlar. `source` eski uyarlamasız sınıflandırıcı, `gsd` eski 10/30 GSD esinli PM, `c/cs` 28 Ekim’deki eşlenmiş sade ve spektral katkılı 10/30 PM, `gradient` 31 Ekim 8/35 PM. Kaynak örnekleme ve ön işleme koşulları tarihsel olup [kaynak deneyinde](../../gsd_multibackbone_source_results_20261018.md) kayıtlı. Bu sütunlarda payda PM’nin tüm hataları değildir. Bunlardan bir seçim kuralı, beklenen yeni doğruluk veya etiket kullanan bir yöntem türetilmedi.

## 26 Aralık 2026 · Sabit N5 ve N8

[Code/Run] [Karar ve sayılar](../../lion_uniform_20261226.md) · [Protokol](../../lion_paper_protocol_20261226.md). Kod `a1ef9e6`, iki tarafta da N35 etkisini ayıran sayım `a271724`. Yukarıdaki **Yeniden sayım** bölümünde verilen `python scripts/recount_lion_paper.py` komutu artık [uniform.csv](uniform.csv) ve [paired.csv](paired.csv) içinde dört yeni B128 etkisini de üretir. Komutun ve ham girdi yollarının tamamı aynı. Son iki yürütme `result/preparation/lion_paper_20261226/recount_uniform3/` ile `recount_uniform4/`. Altı çıktı byte düzeyinde eşleşti. 240 ZIP için kaynak, ağırlıklar, tahminler, 15 türün adım sayıları ve nesne eşlikleri her seferinde doğrulandı. [coverage.csv](coverage.csv) ile 24 tam test satırının paydaları ve üç yöntem için sayıları, eski [paired.csv](paired.csv) ile sekiz etki, aralık ve düzelen/bozulan sayıları eşleşti.

- `uniform.csv` SHA-256 `2e3184fe8c2714818bb16b31a770b918f12c84a7707fc10ba976251e1dad854d`. 2 küme × (4 başlık + ortalama) × (15 tür + all15 + macro14) = 170 satır. `n5`, `prox8`, `pm8` doğru sayılarıdır. Fark ve %95 aralık `pm8` eksi `n5` için. `mean4` satırında `n` dört başlığın toplam karar sayısıdır. Özgün nesne sayısı aynı kalır. Önce her özgün nesnede dört başlığı ve ilgili bütün türleri eşit ağırlıkla ortala, sonra nesneleri birlikte örnekle. `uniform` adlı tek tür ile sabit adım ilkesini karıştırma.
- `paired.csv` SHA-256 `01b593b6d35753dd9f4fb1e5816483a1bedcf07e2b58de1eccfafd166e367d50`. `Nov08/B128` içinde `3DD5/35-N5` ve `prox8/35PM-prox8PM` her yöntem için tarihsel eksi sabit. `uniform-special margin`, (N8 PM − N5) − (8/35 PM − 5/35). Her iki dış farkın sıra ve işareti bu tanıma göre. Farkların farkı için tek bir düzeltme/bozma çifti tanımlanmadı. `prox8PM-grad8terminal` aynı sekiz adımda gradyanlı yolun saklanan son okumasına karşı proksimal PM. Tek başına çalıştırılan terminal için süre üretmez.
- [r2 kaynakları](uniform_snapshot.json), [ilk paket](snapshot.json) ile aynı üyeleri içerir. Kaynak ZIP’ini yeniden kurmak için ilk paketteki `files` anahtarlarını sıralı kullan. Yalnız iki `files_changed` üyesini `a1ef9e6` ağacından değiştir. Bütün üye özetlerini doğrula. Her üyeyi `zipfile.ZipInfo(name)` ve `ZIP_DEFLATED` ile yaz. Aynı Mac’te `result/preparation/lion_paper_20261226/r2/source.zip` üretildi. Girdi, sınıflandırıcı ve kaynaklara CRC ve SHA, Python kaynaklarına 3.8 sözdizimi, iki kümede 16 girdi dizisine şekil ve sonluluk, 10 kanonik hücreye kaynak ve sarmalayıcı özeti denetimi yapıldı. [Tahsis](uniform_allocation.json) olmadığı için GPU ortamı doğrulanmadı.

```sh
python -m pytest -q -rs tests/test_lion* tests/test_terminal_logit_pilot.py tests/test_analyze_legacy_trajectory_macro14.py tests/test_legacy_trajectory_observer.py tests/test_multibackbone_pointmae_parity.py tests/test_trajectory_sampling.py tests/test_chamfer_depth.py
uvx --offline ruff check --select F scripts/recount_lion_paper.py scripts/run_lion_paper.py tests/test_lion_paper.py tests/test_terminal_logit_pilot.py lion_guidance_pilot.py
```

[Run] 134 test ve 59 alt test geçti. Önceki Git dışı yeniden kodlama önbelleği denetimi yine atlandı. Sahte CPU bileşenleri ile N5 ve N8 zamanları, ara okumalar, RNG ve terminal eşliği, yerel ve stil türevleri, üç zaman tekrarı, başlık ve çağrı sayıları denetlendi. Gerçek CUDA eşliği açık.

## 27 Aralık 2026 · [Kaggle geliştirme sonuçları](../../lion_kaggle_results_20261227.md)

[Run] [Tam teslimin özeti](t4_20261227/archives.json), [yeniden sayım özetleri](t4_20261227/report.json) ve [çalıştırma günlüğü](../../lion_kaggle_20261226.md). `t4_20261227/` altındaki CSV'ler iki T4 geliştirme panellerine ait. Bu dizinin üstündeki aynı adlı tablolar tarihsel arşivden. Eşit N8 kontrolünde PM eksi dört son FPS, `effects.csv` ile `readouts.csv` içinde aynı gözlemleri kullanır. Raporun son bölümündeki komutlarla özel ham veriden on tabloyu tekrar üret. Grafik için ham veriye ihtiyaç yok.

```sh
MPLBACKEND=Agg python knowledge/evidence/lion_paper_20261226/t4_20261227/figure.py
```
