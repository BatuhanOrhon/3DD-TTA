# ScanObjectNN çalışmasını yeni oturumda sürdürme

19 Aralık 2026 · Son bilimsel kayıt [kaynak koruma ve PCA](scan_retention_20261219.md) · [Ayrıntılı deney günlüğü](scan_corruptions_20261219.md) · [P1–P5 sıralaması](plans/submission_20261218.md#sonraki-çalışma-için-başlangıç-talimatı)

**[User report/Decision] Kullanıcı bundan sonrasını yeni sohbete bıraktı.** Yedi çalışma tamamlandı. Devam ettirilecek yarım GPU bloğu yok. Yeni aşamada ilk soru, gözlenen buluttan PCA almak yerine ilk ağ kestiriminden almanın dönüşü iyileştirip iyileştirmediği. İki başlangıç ve dört PCA girdisiyle bu karşılaştırma henüz çalıştırılmadı. Varsayılan yöntem değişmedi.

[Run, 19 Aralık 2026 21.07 UTC] **Güncelleme.** Devir alındı. [A100 PCA karşılaştırması](scan_pca_20261219.md) tamamlandı. Aşağıdaki tahsis kaydı ve ilk çalışma talimatı tarihsel. Yeni görevde önce son deney günlüğünü oku.

## Yeni sohbetin ilk işlemleri

1. Uzak `origin/thesis-integration` ucunu getir, son değişiklikleri ve [bilgi dizinini](README.md) oku. [Araştırma yönergesi](../.agents/skills/iterative-thesis-researcher/SKILL.md), [Colab yönergesi](../.codex/skills/colab-research-operator/SKILL.md) ve [deney protokolü](experiment_protocol.md) geçerli. Kök çalışma ağacında başka değişiklikler var. Yeni geliştirmeye güncel uzak daldan ayrı bir dal ve çalışma ağacıyla başla.
2. **Tahsis hâlâ mevcutsa önce onu tanı.** Kullanıcı tarayıcıdan açtığı A100'ün yeni sohbet için açık kalmasını istedi. CLI 0.8.1 ile 19.39 UTC'de tek atama `gpu-a100-s-usc1f0-c4d0wi8sx26v`, Standard GPU. CLI'da yerel ad `[?]`. NVIDIA A100-SXM4-40GB, 40 GiB VRAM, 83,47 GiB RAM ve 235,68 GiB disk. Son kaynak kontrolünde çekirdek boş, GPU kullanımı %0. 19.39 UTC bakiyesi 486,26 CU, hız 9,59 CU/saat. Bunlar zaman damgalı gözlemler. Colab'ın tahsisi koruyacağı garanti edilemez.
3. `colab sessions` ve `colab usage` ile sunucu envanterini yeniden oku. Uç noktayı karşılaştır. Aynı kullanıcı tahsisi mevcutsa görev için adlandırıp bağlan, işi ve sahibiyle birlikte kaydet. Örneğin `tta-scan-pca-a100-<UTCdate>-r1` adını çakışma yoksa kullan. `[?]` oturum adı olarak kullanılamaz. Başka bir makineye ait kimliği devralma. Bu A100'de bu çalışma için yalnız envanter ve kaynaklar okundu. Kurulum, Drive bağlantısı, deney, izleyici veya açık CLI süreci başlatılmadı. Eski L4 artık envanterde yok.
4. **İlk bilimsel kontrol** aşağıdaki çevrimdışı yeniden sayım. İlk geliştirme işi 120 eğitim nesnesi üzerinde önceki anahtarların, kaynak, D ve sıfır kararlarının eşleşmesini sağlamak. Pilotun 60 satırını bu 120 satırın yerine geçirme.

## Kod ve ham veriye erişim

[Code] Bütünleşmiş önceki sürümler `00e393e` (ilk üç geliştirme deneyi), `32e6379` (15 tür, etkileşim ve dönüş), `0c1bebb` (koruma ve geometrik denetim). Kaynak dal `research/scan-development-20261219`. Bu dalın yerel ağacında `result/scanobjectnn_c/scan_development_20261219/` altında yedi ZIP var. Yeni Git ağacında büyük arşivlerin bulunmaması beklenir. Ham ZIP'leri taşımadan okumak için depo kökünde şu komutları kullan.

```bash
git fetch origin thesis-integration
git worktree list
archive_root="$(git worktree list --porcelain | awk '/^worktree /{p=substr($0,10)} $0=="branch refs/heads/research/scan-development-20261219"{print p}')"
unset SCAN_DEV_PANEL
python -m knowledge.evidence.scan_development_20261219.replay --root "${archive_root:-.}"
```

[Code/Run] [Yeniden sayım](evidence/scan_development_20261219/replay.py) yalnız yerel dosyaları okur. `--root` doğrudan ZIP dizini yerine içinde `result/` bulunan ağacı alır. Yerel doğrulama Python 3.11, PyTorch, NumPy ve SciPy ile yapıldı. Gerekirse `python` yerine bu bağımlılıkları taşıyan yorumlayıcıyı kullan. Dokuz CSV için `MATCH` ve en sonda `SCAN_REPLAY_VERIFIED` beklenir. Dosya eksikse araç her eksik için yerel hedefi ve Drive kaynağını listeler. Makbuzdaki `drive` dosyasını `local` yoluna indir. İndirilen arşivin SHA-256 değerini denetle. Eksik ZIP için deneyi yeniden başlatma.

[Run] Drive kökü `MyDrive/thesis/result/scan_development_20261219/archives/`. Dosya adında çalışma kimliği ve tam SHA-256 var. Makbuzlar ilgili kod, veri, ağırlıklar, ortam ve blok kimliklerini içerir. Tablodaki toplam **310 blok**. Farklı deneylerin aynı nesneleri kullandığı yerler var.

| Makbuz | Panel | Blok | SHA-256 başlangıcı |
|---|---|---:|---|
| [Pilot](evidence/scan_development_20261219/receipt.json) | 60 nesne, özgün ve 10 tür | 66 | `8e333271` |
| [Tekrar](evidence/scan_development_20261219/repeat/receipt.json) | Ayrı 120 nesne, özgün ve 10 tür | 132 | `2336861d` |
| [Deformasyon](evidence/scan_development_20261219/deformation/receipt.json) | Üçüncü grup, 60 nesne, üç deformasyon ve özgün, tohum 0 | 8 | `b4821799` |
| [Birleşik müdahale](evidence/scan_development_20261219/interaction/receipt.json) | İlk 60, sıfır ve yarım hareket birlikte | 22 | `ba856cf4` |
| [Ek tohumlar](evidence/scan_development_20261219/deformation_more/receipt.json) | Deformasyon grubuna 1 ve 2 | 16 | `6433bd10` |
| [Kapsam](evidence/scan_development_20261219/completion/receipt.json) | İlk 60 için eksik beş tür ve üç ayrı örnekleme kontrolü | 48 | `eea32887` |
| [Dönüş](evidence/scan_development_20261219/orientation/receipt.json) | İlk 60 için Rotation, Background ve özgün | 18 | `6e84805f` |

[Code] Öncelikli ZIP `20261219T151400Z_scan_repeat.zip`. İçindeki `proof/pilot.zip` tekrar panelinin doğrulanmış girdisidir. `proof/science.zip` o koşudaki bilim kodunu ve hazırlanmış kaynakları belgeler. Kayıtlı başlatıcıların eski VM, L4, çıktı adı ve süre sınırları var. Onları olduğu gibi yürütme. Yerel hazırlık ağacı `result/preparation/scan_development_20261219/` altında. Makineye özel geçici dosyalar Git'e alınmadı.

## Ne öğrendik?

[Run] OBJ_BG eğitim H5'i, 15 sınıf, şiddet 5, yazarların dondurulmuş CurveNet, DGCNN ve PointNeXt ağırlıkları. GSDTTA ağırlıkları kullanıldı, GSDTTA uyarlaması çalıştırılmadı. CF30 aynı XYZ önseliyle yerel tek çıktılı CloudFixer. Aşağıdaki oranlar aynı **60 nesnenin 15 bozulmasında** eşit tür ortalaması. [Grafik](evidence/scan_development_20261219/corruptions.png) · [Eşli tablolar](evidence/scan_development_20261219/matched_effects.csv)

| Model | Kaynak | D | Yarım ilk hareket | Sıfır | CF30 | Sıfır − kaynak, diğer 11 tür |
|---|---:|---:|---:|---:|---:|---:|
| CurveNet | %70,67 | %67,30 | %74,11 | %76,89 | %77,00 | −2,58 puan |
| DGCNN | %72,44 | %63,93 | %72,19 | %75,67 | %72,81 | −1,06 puan |
| PointNeXt | %63,22 | %49,26 | %63,78 | %70,89 | %66,85 | −3,64 puan |

- [Run] Birincil CurveNet'te sıfır − D +9,59 [+5,52, +14,04] puan. Sıfır − CF30 −0,11 [−1,67, +1,52]. Sıfır kaynağı 5 türde geçiyor, 3 eşit, 7 düşük. Uniform, Gaussian, Impulse, Upsampling net +73 doğru, diğer 11 tür −17. CF30 da 45 model ve tür hücresinin tamamında kaynağın en az bir doğrusunu kaybetti. [Kayıp oranları ve farklı paydalar](scan_retention_20261219.md#kaynağın-doğru-bildiği-nesneler).
- [Run] **240 özgün taramada** üç kaynağın doğruluğu %100. D ortalaması %90,69, sıfır %98,19, CF30 %97,92. Sıfır − CF30 +0,28 [−0,97, +1,44]. Sıfırda sırasıyla 3, 3, 7 hata. Dönüşü kapatınca 2, 3, 6 hata kalıyor.
- [Run] **Ayrı 120 nesnede Rotation** için CurveNet 108 → 94 doğru. 18 kayıp ve 4 düzeltme. Kayıpların 17'si t20'de yanlış, 13'ü geç üç tahminde aynı yanlış sınıfta, 11'i yastık. PCA kapalıyken 18 kayıp da sürüyor. Kaynak olasılığını yarı yarıya katmak 12 kaybı geri aldı. Dört gürültüde CurveNet −2,50 ve PointNeXt −12,71 puan. Bu kuralı seçmedik. [Hata izi](scan_corruptions_20261219.md#1812-utc--rotationda-kaç-doğru-bozuldu).
- [Run] Dönüş panelindeki **60 nesnede** CurveNet Rotation, olağan başlangıç D %72,22 ve F %73,33. Sıfır başlangıçta D, F ve 60° kabulü %85. Geniş kabul 18 ek öneri uyguladı ve iki yeni özgün hata üretti. Hareket hep en çok 30°. t50 ve 5–30° korundu. ModelNet40-C'de D ve F %73,30 ve %73,28. Eşdeğerlik sonucu çıkarma.
- [Inference] Eğitim nesneleri sınıflandırıcıya tanıdık olabilir. Nihai bağımsız doğrulama eksik. Aynı sahne veya örnek sızıntısını denetle. [581 test nesnesi](scan_publication_audit_20261219.md) daha önce incelendi. Yeni ayarı bu testte seçme. Bugünkü sonuçlar tek başına genel üstünlük veya yayına hazır olma kanıtı sağlamıyor.

## Sıradaki testler

### 1. İlk adımın PCA'ya etkisi

[Plan] [Tam tasarım ve hipotezin yanlışlanma koşulları](plans/submission_20261218.md#ilk-deneyde-pca-girdisini-başlangıç-gürültüsünden-ayır). Gözlenen giriş zaten bozulmuş olabilir. t80 ilk rastgele durum, t50 dönüşün uygulandığı an. Sıfır başlangıçta ilk durum $z_{80}=\alpha_{80} x$. Ağın ilk temiz kestirimi bundan farklı olabilir. [Geometri denetimi](scan_retention_20261219.md#pca-için-neyi-seçtik) 180 nesnede Rotation'ın şekli ve göreli özdeğer ayrımını koruduğunu gösteriyor. Yön güvenilirliğini ilk ağ adımının kendiliğinden iyileştirdiğini varsayma.

- [Plan] Tekrar panelinin 120 satırının tamamı. Özgün, Rotation, Uniform, Gaussian, Impulse, Upsampling. Sadece 18 hataya göre alt küme seçme. Önce eski koşulları yeniden üret. İlk duman testinde bir tam sınıflandırıcı bloğu ve 24 örneklik son bloğu kontrol et. Satır, etiket, girdi özeti ve model farkı varsa düzeltmeden karşılaştırma yapma. Donanım kaynaklı karar uyuşmazlıklarını kaydet ve yeni kolları aynı donanımda yeniden üretilmiş referansa göre eşleştir.
- [Plan] Olağan ilk gürültü 0/1/2 ve sıfır çekim bir kez. Her birinde gözlenen $x$ (F), ilk ağ tahmini $q_{80}$, ilk SCD sonrası ve t50 SCD öncesi $q_{50}$ (D). Ayrıca PCA kapalı kontrolü. İlk gürültülü durumu geometrik teşhis için kaydet. Öneri ne zaman hesaplanırsa hesaplansın kabul edilen dönüş aynı t50 adımında uygulanacak. t80'de dönmeyi ayrı tut. 5–30°, yüzey denetimi, N8/K80, τ=0,1, tutma oranı %95 ve t20/t10/t0 olasılık ortalaması sabit.
- [Plan] B1 geometri, önceki referans için 32/32/32/24 sınıflandırıcı grupları. Bu düzen korunur ve sabit kollar yalnız tohum 0 bloklarına yazılırsa 6 × 3 × 4 = 72 blok. Her nesne ve koşulun sıfır kararı üç ayrı örnek sayılmaz. Ağır işlemlerden önce en uzun girdiyle ısınmayı ve tepe belleği ölç.
- [Plan] **Kritik eşleme.** [Rastgele anahtar](evidence/scan_development_20261219/pilot.py#L170-L188) önceki 11 koşulun sırasına bağlı. Altı koşulu yeniden numaralandırma. `key = (seed * 11 + original_index) * 2309 + H5_row`. Özgün 0, Uniform 1, Gaussian 2, Impulse 3, Upsampling 4, Rotation 6. [Tekrar manifestini](evidence/scan_development_20261219/repeat/development.json) esas al. `SCAN_DEV_PANEL=orientation` ilk 60 satırı kullanır.
- [Plan] t80 ve t50 için ağ çıkışından hemen sonraki ve SCD sonrasındaki hareketi ayrı al. [Örnekleyicide](../cloudfixer_diffusion.py#L136-L161) t50'de gözlemciye giden son bulut dönüşü de içerir. SCD etkisini ayırmak için düzeltme sonucunu dönüş uygulanmadan kaydet. t20/t10/t0 ve PM kararlarıyla eşleştir. İlk hata zamanı, sınıf geçişleri, açı kalanı, eksen aralığı, yarılar arası tutarlılık, retler ve kabul edilen açı kaydedilsin. Özgün eş, bilinen dönüş ve etiketler yalnız değerlendirme için.
- [Plan] İlk karar CurveNet Rotation'da ilk ağ tahmini ile F'nin farkı. Olağan ve sıfır çekimdeki bu farkları eşleştir. SCD katkısını ve t50 etkisini ayrı göster. Nesne seviyesinde 10.000 bootstrap, tohum 20261219. DGCNN ve PointNeXt, temiz kayıp ve gürültü kazanımları rapora dahil. Yalnız sınıflandırma artışı, geometrik yönün iyileştiğini göstermez.

### 2. Sonraki kararlar

1. [Plan] İlk zarar kaynağı belirlendikten sonra etiketsiz bir koruma kuralını önceden kaydet. Sınıf ve bozulma adına göre kol seçme. Geliştirme verisinde tek kuralı 15 tür ve temiz girdilerde karşılaştır. Geri kazanılan doğru kadar kaybedilen düzeltmeyi de bildir.
2. [Plan] Aynı fiziksel gözlem ve sınıflandırıcı düzeninde XYZ ile LION'u karşılaştır. Zaman indekslerinin iki önselde aynı gürültü düzeyine denk geldiğini varsayma. [Tarihsel LION sonuçları](scan_development_20261219.md#1403-utc--önceki-lion-ve-curvenet-sonuçlarının-ayrıştırılması) yeni eşli deneyi karşılamıyor.
3. [User report/Plan] Bağımsız nesne ve sahne doğrulamasını ayır. Sürüm kilitlenince 581 Scan test tekrarını tarihsel karşılaştırma olarak raporla. [PointDA-10 Tablo 5](transfer_validity_20261219.md) için dört saklı geçişi ancak son sürüme aç. Altı yön tamamlanmadan Avg. üretme. ModelNet40-C P1 en son. [Gönderim kararı](plans/submission_20261218.md) bu kanıtlara bağlı.

## Colab'de güvenli devam

[Code] [Mevcut örnekleyici](evidence/scan_development_20261219/pilot.py#L140-L167), [öneri işlevi](../scripts/run_publication_tests.py#L158-L171), [donmuş sınıflandırıcılar](../scripts/scan_gsd_readouts.py), [girdi hazırlığı](../scripts/prepare_scan_development.py) ve [ek beş tür](../scripts/prepare_scan_completion.py) depoda. [Eski çalıştırıcı](evidence/scan_development_20261219/pilot.py#L284-L311) doğrudan L4, eski Drive dizini ve panel sözleşmesini kontrol eder. Yeni karşılaştırma için ayrı sürüm hazırla. A100 doğrulamasını, VM kimliğini, beklenen yapılandırmayı ve yeni çıktı adını açıkça tanımla. Eski arşiv okuyucularını ve GPU denetimlerini koru.

[User report/Plan] Kullanıcı araştırma kapsamında yeni hipotezler için ayrı GPU onayı istemiyor. Bu devir adımında yeni deney başlatılmadı. Devam isteğinde önce bütün fazı, geçerli kaynak commit'ini, kurulum süresini, çalışma kimliğini, tahmini CU'yu, durma sınırlarını ve kurtarma planını kaydet. Önceki L4 süresi ve 3,5 CU sınırı bitmiş faza aitti. Kullanıcının hesap onayını ve tahsis kapatma iznini ayrı tut. Bu A100'ü yeni sohbet için açık bırakma talimatı var.

- [Plan] [Kurulum kaydına](colab_cli_setup_20261017.md) ve [on hücreye](../scripts/colab_environment_setup.ipynb) göre ilerle. İlk hücre ayrı, Conda yeniden başladıktan sonra aynı VM'ye bağlan. 2–10 sıralı, her adımda proje dizinini ve başarısını doğrula. İlk etkileşim Drive onayı. Kullanıcı hesabı onayladıktan sonra gerçek mount ve geçerli makbuzu denetle. Yalnız hücre 2'deki bilinen fastrlock hatası ertelendi. CUDA, yerel uzantılar, veri ve ağırlık kontrolleri geçmeden GPU deneyi başlatma. Scan hazırlığı ayrı.
- [Plan] Ön tahmin için önceki L4 tekrarındaki 3.960 girdinin blok süresi 6.754 sn idi. Bu süre A100 tahmini veya yeni deneyin ölçülen süresi olarak kullanılmamalı. Mevcut tarife sürerse 30 dk yaklaşık 4,80 CU. İlk eşleme ve en ağır blok sonrası kalan zamanı ölçülen süreyle yeniden hesapla. Beklenen GPU, bütçe, Drive erişimi, model, veri veya eşleme kontrolü bozulursa dur ve durumu kaydet.
- [Plan] Her blokta kimlik, tohum, ham girdi ve ayar özetleriyle puanları Drive'a yaz, geri oku ve onayla. Kesintide sunucu, VM, süreç ve tamamlanmış blokları doğrula. Aynı işe ikinci süreci başlatma. Geçerli makbuzlu blokları yeniden hesaplama. Son ZIP'i Drive ve yerelde SHA-256 ile eşleştir, raporu arşivden yeniden üret. Her sonuç, olumsuz veya yarım kalmış olsa da [günlüğe](findings_log.md), [açık sorulara](open_questions.md) ve ilgili deney notuna girsin.

**[Open] İlk teslim** yeni t80 karşılaştırmasının kodu, yerel şekil ve anahtar testleri ve doğrulanmış küçük eşleme çalışmasıdır. Bunların hiçbiri önceki yedi işin tamamlanmış sonuçları arasına yazılmamalı.
