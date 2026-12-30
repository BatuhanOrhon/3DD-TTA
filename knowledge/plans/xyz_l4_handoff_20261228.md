# Tarihsel L4 devri · Kurulum ve deneyler tamamlandı · [Güncel devri aç](xyz_next_handoff_20261228.md)

**Bu eski görevi tekrar başlatma.** [Son durum](../xyz_l4_20261228.md#L208). 28 Aralık sabahındaki istek aşağıda korunuyor. 3DD-TTA tez araştırmamı buradan devral. Türkçe çalış. Yeni ajan oturumu istiyorum. **Mevcut çalışma ağacı, dal ve Colab makinesi değişmeyecek.** Önce kurulumu doğrula, sonra aşağıdaki ilk açık araştırma sorusundan devam et. Yeni bir GPU ayırma. Önceki ajan L4'te yalnız kurulum yaptı. Aşağıdaki önerilen deneyleri yapılmış sayma.

**Devir anı, 28 Aralık 2026 06.17 UTC** · 1–3 tamamlandı, Drive onaylandı. Dördüncü hücre 06.16.24 UTC'de başladı. Yerel gözetmen PID 45814, 4–10 sırasını yürütüyor. Canlı durumu [kurulum kaydı](../xyz_setup_20261228.md) ve makbuzlarla yeniden kontrol et. Önceki ajan yeni deney göndermeyecek. Aynı L4 üzerinde operasyonu sen devral.

## 1. Çalışma ağacını ve görevi doğrula

```sh
cd '/Users/batuhan/Desktop/projects/3DD-TTA-worktrees/xyz-contribution-audit-20261226' || exit 1
test "$(git rev-parse --show-toplevel)" = "$PWD" || exit 1
test "$(git branch --show-current)" = research/xyz-contribution-audit-20261226 || exit 1
git merge-base --is-ancestor 1ac61c399866765191738f50dd2565e2a05080cb HEAD || exit 1
git status --short --branch
git log -3 --oneline
```

`1ac61c3` önceki T4 araştırmasının kayıt noktası. Daha yeni devir ve kurulum kayıtları aynı yerel dalda. HEAD'i geriye alma. Kullanıcı değişikliklerini koru. Yeni çalışma ağacı veya dal açma. Başka ajanın süreçlerine dokunma. Uzak ortak dalda güncellemeler olabilir. `git fetch origin` ve gerektiğinde `git show origin/thesis-integration:knowledge/...` ile incele. Bu deney için ortak dalı yerel dalın üstüne yazma.

1. `AGENTS.md`, RTK talimatları, `.agents/skills/iterative-thesis-researcher/SKILL.md` ve `.codex/skills/colab-research-operator/SKILL.md`. [Bilgi dizini](../README.md) ve işaret ettiği tez kapsamı, deney protokolü, yeniden üretim, bulgular ve açık sorular.
2. [L4 kurulum kaydı](../xyz_setup_20261228.md) ve [CLI kurulumu](../colab_cli_setup_20261017.md). Canlı durumu yeniden sorgula.
3. [Sonuçlar ve karar](../xyz_session_20261227.md), özellikle [iki alanda artış](../xyz_session_20261227.md#ortak-artış-hangi-karşılaştırmada-var) ve [filtre sınırı](../xyz_session_20261227.md#aynı-filtreyle-kapanabilecek-fark). [Kısa zaman](../xyz_short_20261227.md), [t52](../xyz_pose52_20261228.md), [eşit filtre](../xyz_karsilastirma_20261227.md) ve [kontrol kodları](../xyz_repair_20261226.md).
4. [Önceki sıra](xyz_noise_initialization_20261227.md), [literatür](../xyz_initialization_literature_20261227.md), [LION kanalları](../xyz_channels_20261228.md), [sayısal tekrar](../xyz_replay_20261228.md). [Eski devir](xyz_noise_handoff_20261227.md) tarihsel. İlk altı aşamayı yeniden başlatma. Yeni atama ve süre için eski talimatları taşıma.

## 2. Yalnız devredilen L4'e bağlan

[User report/Run] Bu işe bizzat açtığım ve yeni ajana devrettiğim Standard NVIDIA L4, 23.034 MiB. CLI adı `tta-xyz-setup-l4-20261228-r1`, uç nokta `gpu-l4-s-usw4c0-1meszhfcr99xp`, açılış kimliği `462de78b-c3a4-4b5f-b648-d34a9cb000a1`. Önceki T4 artık listede yok. L4'ü oluşturma, değiştirme veya kapatma. Atama kaybolursa eldeki kanıtları koru ve bildir. Başka bir oturumda devam etme.

```sh
S=tta-xyz-setup-l4-20261228-r1
D=result/preparation/xyz_setup_20261228/l4_r1
colab version
colab sessions
colab usage
tail -12 "$D/setup.log"
cat "$D/vm.json"
colab ls -s "$S" /content/xyz_l4_setup_steps
colab ls -s "$S" /content/3DD-TTA/.colab_setup/native
```

- İsim, uç nokta ve donanımı eşle. `colab sessions` atamayı gösterir. Meşgul çekirdeğe hücre yollama. Gerekirse kurulu CLI ile `/Users/batuhan/.local/share/uv/tools/google-colab-cli/bin/python -B "$D/kernel.py"` çalıştır. Bu yalnız çekirdek durumunu sorgular. `setup_monitor.pid` tek başına çalıştığına kanıt sayılmaz. Günlük, süreç ve uzak makbuzlarla karşılaştır.
- Kurulum sürüyorsa mevcut işlemi izle. İkinci bir `setup.py`, `attach.py` veya Drive istemcisi çalıştırma. Drive izni kullanıcıya ait. Gözetmen bitmişse son adımı [kurulum notundan](../xyz_setup_20261228.md) ve uzak işaretlerden kesinleştir. Başarılı adımı tekrarlama. İlgili komutun bitişi, bağımsız işaret ve kimlik uyuşmadan ilerleme. CLI kopuşu uzaktaki işin sonlandığını göstermez.
- Kurulum tamamlandıysa `canonical_verified.json`, uzak `/content/cli_setup_verification.json`, dört yerel CUDA derlemesinin `.complete` kayıtları, gerçek açılış kimliği, bağlı Drive, disk, GPU süreçleri ve ağırlıklar eşleşsin. Yerel araştırma dalı ile kurulum defterinin VM'ye klonladığı `dev` tabanı farklıdır. Çalıştıracağın araştırma kaynaklarını mevcut çalışma ağacından sürüm ve SHA-256 ile paketle. Uzak kaynak ve değişiklikleri ayrıca kaydet. Her CLI çağrısında `/content/3DD-TTA` dizinini ve `3dd_tta_env` ortamını açıkça kullan. Eski T4 göndericilerinin sabit cihaz, boot, süre ve dizinlerini aynen çalıştırma.
- Eski 12 saatlik T4 penceresi sona erdi. L4 hazırlık süresi yalnız kuruluma aittir. İstenen araştırma içinde ayrı GPU onayı isteme. Her yeni aşamanın toplam tahmini, CU hızı, üst sınırı, kesin komutları, kontrol koşulları ve kesintiden dönüşünü yeni kayda yaz. Tek yetkili makine bu L4. İşin tamamlandığını ve kapanabileceğini ayrıca açıkça söylemedikçe oturumu sonlandırma.

## 3. Hangi sonuca güveniyoruz?

[Run] DGCNN, ModelNet40 ve ScanObjectNN eğitiminden dengeli 120'şer geliştirme nesnesi. Şiddet 5, 15 bozulma, temiz ayrı. İlk 40 + 15 nesne seçimde kullanıldı. Kalan 80 + 105 de geliştirme grubunda. [11 tam çalışma](../evidence/xyz_session_20261227/runs.csv) toplam 114.240 karar içeriyor. Bağımsız geliştirme nesnesi sayısı 240. Tüm farklar önce ModelNet, sonra Scan olmak üzere yüzde puan.

| Soru | Sonuç | Karar |
|---|---|---|
| Aynı XYZ t60'ta tam Gauss yerine sıfır ek gürültü | +1,83 / +6,06 | Her ikisinde artış var. Kalan 80 + 105'te +1,83 / +5,59. ModelNet belirsiz. |
| Sıfır t60 eksi sıfır t80 | +0,67 / +2,33 | Zaman etkisi ayrı. Yarım t80'e göre −0,11 / +3,72. |
| Sıfır t60 eksi CF30 | −1,22 / +1,83 | İlk 40 + 15'teki +1,33 / +2,22 kalan nesnelerde tekrarlanmadı. |
| Sıfır t60 + t52 yüzey onaylı PCA | %69,44 / %73,11 | CF9'a göre +7,67 / +6,22. CF30'a göre −0,17 / +1,72. İki CF30 aralığı da sıfırı kapsıyor. |
| LION N8 ilk üç kanalda sıfır eksi tam | −1,50 / +3,68 | 80 + 105'te dördüncü kanala tam gürültü ekli. Temiz kayıp −3,75 / −1,90. |

[Inference] Çift kovaryansı, önsel yönü, ters işaret, ilk guidance, ayırt edicinin zaman seçimi ve 6B poz aynı bütçedeki iki alan kontrolünü birlikte geçmedi. T52'nin ModelNet'teki 19 net ek doğrusunun 18'i Rotation'dan. Sabit başlangıç, zaman, poz, filtre, SCD ve olasılık ortalamasını (PM) ayrı tut. Aynı tohum LION'da aynı VAE tensörlerini garanti etmedi. Birleşik sonuçlar keşif. Henüz iki alanda aynı ön işlemli CF30 üstünlüğü, üç veri kümesinde hedef, yeni mekanizmanın özgünlüğü veya bağımsız doğrulama gösterilmedi.

## 4. Sonraki araştırma sırası

[Open/Öneri] Bu bölüm yeni oturumun çalışma önerisi. Kullanıcının küçük ortak artış sorusunu ve önceki doğrulama ölçütünü ayrı raporla. İlk soru, iki alanda da **sıfırdan büyük** fark olup olmadığı. İkincisi, aynı protokolde üç alanda da en az **+2 puan** ve belirsizlik ölçütlerinin karşılanması. İlkini ikincisinin yerine kullanma.

### A. İlk iş olarak eski sonuçları ve eşleşmeyi doğrula

Kökten, kaydedilmiş Python 3.11 ve NumPy 2.4.6 ile `python -B -m knowledge.evidence.xyz_session_20261227.filter_margin` çalıştır. Bu işlem yalnız yerel ZIP okur. Girdi paketi `result/preparation/xyz_joint_classify_20261226/inputs.zip`, SHA-256 `60c5f4bd501a5be026a3d20e81eab8aaf4a32506cd88d3872c42d44a6221cb44`. Hazır eğitim girdilerini kullan. Kurulumdaki ModelNet40-C test dosyalarını geliştirme verisiyle karıştırma. ScanObjectNN için ilgili hazırlık ve Drive makbuzunu doğrula, geçersiz makbuzu atlama. [ModelNet](../evidence/xyz_joint_20261226/modelnet_split.json) ve [Scan](../evidence/xyz_joint_20261226/scan_split.json) içindeki yalnız `development` kimlikleriyle çalış. `reserved` seçimde kapalı.

| Arşiv | Okunacak kayıt |
|---|---|
| `result/preparation/xyz_pose52_20261228/20261228T023515Z_xyz_pose52_complete.zip` | [Sıfır t60 + t52](../evidence/xyz_pose52_20261228/t4/receipt.json), `surface52` |
| `result/preparation/xyz_repair_20261226/20261227T013338Z_xyz_equal_modelnet_complete.zip` | [Aynı filtreli kaynak ve CF30](../evidence/xyz_repair_20261226/receipt_modelnet_equal.json), `changed` ve `cf_filtered` |
| `result/preparation/xyz_time_20261227/20261227T165840Z_xyz_time_complete.zip` ve `result/preparation/xyz_short_20261227/20261227T224623Z_xyz_short2_complete.zip` | [t60 poz kapalı birleştirme](../evidence/xyz_session_20261227/pool.py) |
| `result/preparation/xyz_transfer_20261226/20261226T145104Z_xyz_modelnet_complete.zip` | [Kaynak, CF9/30 ve ağırlık kimlikleri](../evidence/xyz_transfer_20261226/verify.py) |

Mevcut kodu kullan. [Sabit filtre](../evidence/xyz_repair_20261226/rules.py) içinde `spatial(raw)`, [eşleştirme](../evidence/xyz_repair_20261226/equal.py), [t52 zinciri](../evidence/xyz_pose52_20261228/worker.py), [B1 sınıflandırma](../evidence/xyz_time_20261227/pilot.py). Arşivleri, geçmiş kodları ve varsayılanları koru. Önce CPU'da sabit `k=8` kuralından ham tutma maskesini yeniden üret. Etkin satırları eski `changed` ile, tüm kimlik, etiket, sıra ve çekim anahtarlarını eşleştir. Beklenen sayı ModelNet 92, Scan 123, temiz iki alanda da 0. Önceden filtrelenenleri yalnız konumlarından seçme. Kararı ham geometri belirlesin.

### B. İlk L4 pilotunda tek değişkeni ölç

**Soru** · Filtresiz t60 sıfır + t52 sisteminde CF30'a göre Background kaybı −16 / −9 doğru. Aynı sabit filtre iki tarafa da uygulanırsa 15 türde iki fark da pozitif olur mu? Diğer 14 türde net +13 / +40 doğru var. Background'ı çıkarmak veya adını kullanmak yasak. Bu analiz, mevcut bir ön işlemin etkisini ölçer. Özgünlük iddiası çıkarma.

- [Öneri] Aynı DGCNN ve ModelNet önseli, 120 + 120 eğitim kimliği, 15 tür şiddet 5 ve temiz. B1, 60/500, ek gürültü sıfır, 60 → 52 → 45 → 38 → 30 → 22 → 15 → 8 → 0, dokuz denoiser çağrısı. Yalnız t52'de mevcut yüzey onaylı PCA. %95 SCD gradyan 0,1/1,2 ve tek t0. PM, kaynak güveni ve ikinci kamera kapalı. Temel tohum 20261226, satır anahtarı `id + koşul_sırası × (9840 veya 2309)`. Eski CF30'un kendi çekimlerini eşle. Ana fark filtreli aday eksi aynı filtreli CF30. Ayrıca filtresiz farkı, filtrenin her iki yönteme ayrı katkısını ve farkların farkını bildir.
- T4 → L4 öncesi sınıflandırıcı ve önsel kimliklerini, nokta sırasını, normalizasyonu, filtre sonrası örneklemeyi ve anahtarları doğrula. Her iki alanda karar sonuçlarına bakmadan seçilmiş küçük ve sabit bir eşlik denetimi yap. Değişen ve değişmeyen örnekler, temiz, Background ve Rotation dahil olsun. Logit farkı, argmax ve PCA kabulünü raporla. Önceki başlıkların bazıları toplu. Eşleşmeyen protokolleri tek bir kesin sonuçta birleştirme. Sayısal ayrışma varsa etkilenmiş kontrolleri de aynı L4'te eşleştir. T4 ile L4 sürelerini oranlama.
- Eşleşme sağlanırsa yalnız değişen 215 girdi için yeni XYZ çıktısı gerekir (1.935 denoiser çağrısı, ön denetim hariç). Eski sabit satırları ve filtreli CF30'u SHA ile eşle, her alanda yine 1.800 bozuk karar ve ayrı 120 temiz karar raporla. Tamamı L4'te yeniden ölçülmüş gibi yazma. Eski çıktılar korunursa artı için 92'de en az 76 ve 123'te en az 79 doğru gerekiyor. [ModelNet üst sınırı +0,94 puan](../xyz_session_20261227.md#aynı-filtreyle-kapanabilecek-fark). Bu aşama küçük ortak artışı sınar. Sonuca göre filtre eşiği arama.
- Bütün koşul farklarını, düzelen / bozulan kararları, Rotation, Rotation dışındaki 14, Background, Background dışındaki 14, tüm 15 ve temizi ayır. Bir nesnenin bütün ölçümlerini birlikte yeniden örnekle. 10.000 eşli tekrar, 20261227, nominal %95. Gecikme, bellek, çağrılar ve ön işlem maliyetini ayrı ver. Pozitif nokta tahmini ile istatistiksel kanıtı ayır.

### C. Gürültü etkisini ve temiz veriyi sınamaya devam et

[Open] Filtre tek başına ModelNet hedefini karşılayamıyor. Sonraki soru, eğitim geliştirme kimliklerinde aynı t60 ve poz kapalıyken sıfır / yarım / tam ek gürültü farkının şiddet değiştikçe korunup korunmadığı. Mevcut şiddet 5 satırlarını tekrar kullan. Yarım t60 için ilk 40 + 15 kapsamını kontrol et, 80 + 105 sonucunu 120'şer diye sunma. Aynı kimlik ve üretim protokolüyle önce düşük ve orta şiddet (öneri 1 ve 3), temiz kontrol ve ortak çekimler. Ön işlem tek, başlık sabit. Ayar seçiminde alan, bozulma, şiddet, etiket, üretici kamerası veya kaynak sınıf güveni kullanma. Basit sabitleri ve filtreyi ayrı tut. T52'yi ancak poz etkisini ayrıca ölçtüğünde ekle.

[Open] Scan'deki kazanım temiz örneklerle ModelNet'i koruyorsa aynı hipotezi LION N8'de eşlenmiş VAE, stil, zaman ve dördüncü kanalla incele. Aksi halde hangi girdilerde hata arttığını kaydet. Sistem ve mekanizma iddialarını ayrı değerlendir. Yeni aday ancak mevcut sabitlerin açıklayamadığı belirli bir bulguya dayanıyorsa tasarlansın. Her zaman önce karşı hipotezi ve vazgeçme koşulunu kaydet. Ortak daldaki `knowledge/lion_fork_audit_20261228.md`, `knowledge/lion_adaptive_pm_20261227.md` ve `knowledge/lion_pilot3_20261227.md` farklı protokolleri anlatıyor. Point-MAE bulgularını bu DGCNN tablosuna katma.

### D. Doğrulamayı koru

[Plan] [Önceden kaydedilen karar kuralını](../xyz_session_20261227.md#tamamlayıcı-karşılaştırmadan-önce-karar-kuralı) koru. Basit sabitleri iki alanda aşmadan ve tek adayı, sürümünü, kabul sınırlarını, örneklem ve analiz planını dondurmadan ayrılmış 120'şer nesneyi açma. Koşullar sağlanırsa ikinci sınıflandırıcı ve bağımsız üretici, şiddet 1–5, temiz, ortak tohumlar 0/1/2, ShapeNet-C'de incelenen 64 test kimliği dışında daha geniş dengeli panel ve iki önsel. Ana sistem ölçütü DGCNN'de üç veri kümesinin her birinde eş ön işlemli CF30'a göre en az +2 puan, %95 alt sınır sıfır üstünde ve temiz kayıp en çok 1 puan. Yeni tarama için doğrulama veya resmî testi kullanma.

## 5. Kayıt ve geri dönüş

Her aşamada benzersiz UTC kimliği, tam komut, yerel ve uzak kaynak farkları, giriş ve ağırlık imzaları, seçilen kimlikler, tohum, gerçek çağrı ve zamanları kaydet. `result/README.md` şemasını ve `MyDrive/thesis/result/<çalışma>/<kimlik>/` yolunu kullan. Blokların SHA-256 değerlerini doğrula. Kısmi ve başarısız denemeler dahil ZIP, CLI indirmesi ve Drive kopyasını eşle. Gizli hesap bilgisi kaydetme. Eksik kanıtı tamamlanmış sayma. Yeni bulguları ilgili notlara, [bulgulara](../findings_log.md), [açık sorulara](../open_questions.md) ve gerekiyorsa [dizine](../README.md) ekle.

İlk mesajında L4'ün ve kurulumun gerçek durumunu, doğruladığın son adımı ve ilk ölçümün sorusunu kısaca Türkçe bildir. Çalışma sonunda bu L4'ün hâlâ açık olup olmadığını belirt.
