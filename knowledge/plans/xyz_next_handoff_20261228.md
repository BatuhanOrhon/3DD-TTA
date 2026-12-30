# 3DD-TTA · Yeni Codex oturumuna devir

28 Aralık 2026 · [Ayrıntılı deney planı](xyz_next_experiments_20261228.md) · [Literatür ve yöntem kaynağı](../xyz_sor_rotation_noise_sources_20261228.md)

## Yeni sohbete verilecek metin

> 3DD-TTA tez araştırmasını yeni Codex oturumunda Türkçe devral. İlk komutundan itibaren yalnız /Users/batuhan/Desktop/projects/3DD-TTA-worktrees/xyz-contribution-audit-20261226 dizininde ve research/xyz-contribution-audit-20261226 dalında çalış. Kökü ve dalı doğrula, ilk güncellemede bildir. Yeni worktree veya dal oluşturma. AGENTS.md ve knowledge/plans/xyz_next_handoff_20261228.md dosyasını tamamen oku, bağlı planı uygula. İlk iş CPU'da Aşama 0, SOR2 entegrasyonu ve maske eşliği, ardından 3A çevrimdışı kontrolü. Sonuç ve kararları knowledge'a işle. Ayrılmış örnekleri açma. Önceki L4 artık listede yok. Başka GPU'ya bağlanma, GPU açma veya kapatma. Bu bir sohbet devridir. Yeni sohbet daha başlatma.

## 1. İlk işlem ve sınırlar

[User report] Kullanıcı aynı fiziksel çalışma ağacını ve aynı dalı açıkça istedi. Başlangıç dizini ana depo olabilir. Aşağıdaki dizini bütün komutlara çalışma dizini olarak ver. Yeni dal oluşturma, başka dala geçme, farklı checkout'a taşıma veya başkasının değişikliğini silme. Burada yazanlar devralan sohbet içindir. İkinci bir sohbet daha başlatma.

```sh
cd /Users/batuhan/Desktop/projects/3DD-TTA-worktrees/xyz-contribution-audit-20261226 || exit 1
test "$(git rev-parse --show-toplevel)" = "$PWD" || exit 1
test "$(git branch --show-current)" = research/xyz-contribution-audit-20261226 || exit 1
git merge-base --is-ancestor 0b9b1fd115a108f3ad7395205c9d5b1233c5a710 HEAD || exit 1
git status --short --branch
git log -3 --oneline
```

Kök veya dal eşleşmezse otomatik checkout yapma. Doğru dizini bul ve orada yeniden doğrula. Kanıt tabanı `0b9b1fd`. Devir ve daha yeni kayıtların commit'leri onun üstündedir. **Bu commit'e geri dönme.** Uygun dizin, dal ve ilk açık görevi Türkçe bildir.

[Run] Devredilen `tta-xyz-setup-l4-20261228-r1`, uç nokta `gpu-l4-s-usw4c0-1meszhfcr99xp`, açılış `462de78b-c3a4-4b5f-b648-d34a9cb000a1`. [Kurulum 10/10](../xyz_setup_20261228.md) ve [12 koşunun tamamı](../evidence/xyz_l4_20261228/runs.csv) tamamlandı. 15.36 UTC'de açık bırakıldı. 20.04 UTC'de iki envanterde atama yoktu. 20.43 UTC'de görülen başka uç nokta eski atamayla eşleşmedi. Ona bağlanılmadı. Eski oturumun neden sonlandığı bilinmiyor. [Eski kurulum devri](xyz_l4_handoff_20261228.md) tarihsel kayıttır. Hücre 4 ve eski PID'ler üzerinde işlem yapma. Devredilen çalışan GPU işi yok.

[User report] Yeni Codex sohbeti için verilen izin Colab ataması içermez. Eski L4 kaybolduğu için şimdilik yerel CPU'da ilerle. Başka bir L4'ü adına veya türüne bakıp devralma. Yeni bir GPU açma, atama kapatma, başka bir işçinin makinesine komut gönderme. Kullanıcı ileride başka bir atamayı açıkça yetkilendirirse bu yeni talimatı uygula. Onaylı araştırma kapsamındaki her deney için tekrar izin istenmez. Kapatma ayrı açık yetki gerektirir. Hesap ve Drive onayını kullanıcı verir.

## 2. Okuma sırası

1. Depo `AGENTS.md`, `/Users/batuhan/.codex/RTK.md`, [araştırma becerisi](../../.agents/skills/iterative-thesis-researcher/SKILL.md) ve [knowledge dizini](../README.md) bütünü. Ardından [tez kapsamı](../thesis_scope.md), [protokol](../experiment_protocol.md), [sapma](../reproduction_gap.md), [kod haritası](../repository_map.md), [yöntem](../method_synthesis.md), [bulgular](../findings_log.md) ve [sorular](../open_questions.md).
2. [Yeni planı](xyz_next_experiments_20261228.md) ve [kaynak notunu](../xyz_sor_rotation_noise_sources_20261228.md) tamamen oku. [L4 sonuçları](../xyz_l4_20261228.md) ve [T4 karar kuralı](../xyz_session_20261227.md#L34) öncelikli. Eski “henüz çalışmadı” kayıtlarını güncel makbuzlarla uzlaştır.
3. Filtre için [ilk pilot](../xyz_repair_20261226.md#L117), [başarı ve sınırlar](../xyz_karsilastirma_20261227.md#L82), [maske sayımları](../evidence/xyz_l4_20261228/sor2_counts.csv). Dönüş için [t50](../xyz_pose_20261227.md), [t52](../xyz_pose52_20261228.md). Gürültü için [önceki literatür](../xyz_initialization_literature_20261227.md), [zaman](../xyz_time_20261227.md), [sabitler](../xyz_short_20261227.md). LION, SHREC ve XYZ'yi tek tablo ortalamasında birleştirme.
4. GPU işi yetkilendirildiğinde önce [Colab becerisi](../../.codex/skills/colab-research-operator/SKILL.md), [kurulum bilgisi](../colab_cli_setup_20261017.md), [çıktı şeması](../../result/README.md). Colab CLI kullan. Yeni VM yetkilendirilirse [10 hücreli defter](../../scripts/colab_environment_setup.ipynb) ile hücre 1 tek başına, aynı VM'ye dönüş, 2–10 sırasıyla. Sadece hücre 2'deki bilinen fastrlock pip sorunu ertelenebilir. Geçersiz Drive makbuzunu, CUDA/derleme, veri veya ağırlık hatasını atlama. Scan hazırlığı ayrı.

## 3. Tamamlanan işler ve yeniden başlatılmaması gerekenler

- [Run] DGCNN, şiddet 5, aynı koşullu k=8 filtresi, 120'şer eğitim nesnesi. Sıfır t60, t52 yüzey onaylı PCA, sekiz SCD adımı ve son t0. XYZ eksi CF30 ilkinde +0,56/+2,28, tekrarda +1,33/+2,17 puan. Kalan 80 ModelNet nesnesinde −0,92 ve −0,33. Scan'in kalan 105'inde +2,48 ve +2,22. [SHREC](../xyz_l4_20261228.md#L132) ayrı 32 eğitim nesnesinde +1,04. Bunlar doğrulama sonucu değil. Öncelik küçük de olsa aynı ön işlemle ortak artış. İki kalan panelde sabitler aşılmadan ve tek aday dondurulmadan ayrı 120'şer doğrulama nesnesine veya resmî teste geçme.
- [Code] [SCD gradyanı](../xyz_l4_20261228.md#L238) temiz XYZ tahmini q'ya uygulanıyor. Orijinal gözleme kalıcı kayma ve denoiser üzerinden geri yayılım iki ayrı açık soru. [Filtreli CF30'daki 236 karar sapması](../reproduction_gap.md#L3) çözülmedi. İlk iş özgün uygulamayı değiştirmeden işlemi izlemek.
- [Run] SOR2 eski F pilotunda Background için ölçüldü. Yeni t60/t52 ile 15 tür ve eş filtreli CF30 karşılaştırması henüz yok. [Önceki 6B](../xyz_pose_20261227.md#L21) sabit t50 tahminine kaymasız 1/8 Adamax adımıydı. Orijinal CF30 son R aktarımı yapılmadı. Arşiv logits'inden R üretme. Eski ayırt edici, çiftler, yön, ilk düzeltme ve ters işaret başarısızlıklarını yeni fikir diye tekrar çalıştırma.
- [Run] Yerel makbuz doğrulaması 12/12, 291 blok, 87.792 karar, 692.760 XYZ ve 178.560 LION sorgusu. Üç eşleme/rapor testi geçti. CPU'da 40 ve 60 başlangıçları için planlanan 4/7/8/9 geçiş çizelgelerinde azalan indisler ile float32 zaman dönüşü geçti. Yeni ağ tahmini, GPU ölçümü veya eşik taraması yapılmadı.

## 4. İlk çalışılabilir görev

[Plan] İlk uygulama paketini `$development-agent` becerisiyle bu çalışma ağacında ele al. İlgili testleri ve kullanıcıya etkileri incele. Aşağıdaki komutlar bu makinede çalışan çevrimdışı Python ortamını kullanır. Yerel arşivleri üzerine yazmadan denetle.

```sh
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
xyz_tez_python() {
  uv run --offline --no-project --python 3.11 --with numpy==2.4.6 --with scipy==1.17.1 --with torch==2.15.0 --with h5py==3.16.0 python -B "$@"
}
test -f knowledge/evidence/xyz_l4_20261228/runs.csv || exit 1
xyz_tez_python -m knowledge.evidence.xyz_l4_20261228.ledger || exit 1
xyz_tez_python -m unittest knowledge.evidence.xyz_l4_20261228.test_tables knowledge.evidence.xyz_l4_20261228.test_report || exit 1
sayim="$(mktemp)" || exit 1
xyz_tez_python -m knowledge.evidence.xyz_l4_20261228.sor2_counts > "$sayim" || exit 1
cmp "$sayim" knowledge/evidence/xyz_l4_20261228/sor2_counts.csv || exit 1
```

**Sırayla devam et.**

1. [Aşama 0](xyz_next_experiments_20261228.md#L36). `knowledge/evidence/xyz_l4_20261228/audit.json` içindeki `parity` seçiminin 12 + 14 kaydını ve üç yerel arşivi doğrula. `result/preparation/xyz_l4_20261228/` altındaki `20261228T065208Z_xyz_full5`, `20261228T093714Z_xyz_shape5`, `20261228T105251Z_xyz_cross5`. ZIP ve blok özetleri ilgili [makbuzlarla](../evidence/xyz_l4_20261228/runs.csv) eşleşmeli. Eksik arşivi sıfırdan üreterek kanıt sayma.
2. [SOR2](xyz_next_experiments_20261228.md#L44). Eski maskelere dokunmadan yeni deney yolunda SOR2'yi tek maske olarak iki kola ver. 4.352 girdi × maske içeriği, 48 özet satırı, geçerlilik, okuyucu ve altı kol için CPU testleri. Aynı ham girdiler `result/preparation/xyz_joint_classify_20261226/unpacked/{modelnet,scan}_dev.zip` ve `result/preparation/xyz_l4_20261228/shapenet_5.npz`. Hazır olan yalnız sayım. SOR2'li 15 tür sınıflandırmasını tamamlanmış sayma.
3. [Aşama 3A](xyz_next_experiments_20261228.md#L84). Önceden tanımlanan H seçimini mevcut çapraz kayıtta değerlendir. Girdiden gelen kararları skorları okumadan kaydet. Karıştırma, temiz, 15 tür, kalanlar, eşli aralıklar ve olumsuz sonucu yaz. Etiketi kullanan teorik sınır başka bir hesap. Önceki rakamı optimize etme.
4. GPU gerekmeyen hazırlığı ilerlet. CF30 dönüş kaydı, yön/determinant ve kayma yeniden kurma testi, R0–R5 için ayrık komut planı, gürültü/adım seçici çizelge ve gerçek çağrı sayaçları. [İş yükü ve kurtarma](xyz_next_experiments_20261228.md#L121) ile gerçek yetkiyi kontrol et. Yetkili GPU geldikten sonra önce 26 girdilik sapma deneyi, sonra eş filtreli SOR2, ardından dönüş ve uyarlanabilir örnekleme. Yeni veri gerektiren işleri mevcut etiketsiz seçimle karıştırma.
5. Yeni çalışma alanları `knowledge/evidence/xyz_next_20261228/` ve `knowledge/xyz_next_20261228.md`. Bunları ilk uygulama sırasında oluştur. Her sonuçta kimlikler, komutlar, ortam, değişiklik, doğrulama, maliyet, başarısızlıklar, belirsizlik ve sonraki kararı kaydet. [Günlük](../findings_log.md), [açık sorular](../open_questions.md) ve gerekirse [dizin](../README.md). Kullanıcıya neyin ölçüldüğünü ve GPU'ya kalan işi Türkçe bildir.

## 29 Aralık 2026 · Devir uygulandı

[Run/Decision] Bu tarihsel görev `c872576` üzerinden aynı dalda tamamlandı. [Sonuçlar ve karar](../xyz_next_20261228.md) · [Arşivler](../evidence/xyz_next_20261228/runs.csv). Kullanıcının ayrıca yetkilendirdiği L4 r2'de sekiz paket tamamlandı, yedekler doğrulandı ve oturum koşullu izinle kapatıldı. Devredilen çalışan iş veya yeni GPU izni yok. Ayrılmış satırlar kapalı.
