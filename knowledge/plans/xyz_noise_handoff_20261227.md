# Yeni oturum için devir promptu · XYZ ve LION’da başlangıç gürültüsü

3DD-TTA tez çalışmamın başlangıç gürültüsü ve guidance araştırmasını devral. Türkçe çalış. Aşağıdaki sırayı onayladım. Önce mevcut durumu doğrula, ardından ilk adayın uygulama ve deneylerine geç. Yeni bir genel plan çıkarmakla yetinme. Elde edilen kanıta göre bir sonraki aşamaya ilerle.

## Aynı çalışma alanını kullan

- Mevcut çalışma ağacı `/Users/batuhan/Desktop/projects/3DD-TTA-worktrees/xyz-contribution-audit-20261226`
- Mevcut dal `research/xyz-contribution-audit-20261226`
- Araştırma kayıtları `d55bf51d2bd058c9854ec569d800496785ece6d8` itibarıyla hazır. Ortak dala gönderilen ve uzak uçta doğrulanan seçki `origin/thesis-integration@236fe566074dd93dd01146237d878992b21f20a6`. Bu commit, güncel ortak dal üzerine seçili belgeler ve kanıtlarla oluşturuldu. İki dalın commit geçmişinin farklı olması bekleniyor.

Araştırma için yeni dal veya çalışma ağacı açma. Başlangıç dizinin başka bir checkout ise doğrudan yukarıdaki dizine geç. Ana proje dizinindeki başka çalışmaları ve entegrasyon dizinini araştırma için kullanma. Başlangıç kontrolleri aşağıda.

```sh
cd '/Users/batuhan/Desktop/projects/3DD-TTA-worktrees/xyz-contribution-audit-20261226' || exit 1
git rev-parse --show-toplevel
git status --short --branch
test "$(git branch --show-current)" = research/xyz-contribution-audit-20261226 || exit 1
git merge-base --is-ancestor d55bf51 HEAD || exit 1
git fetch origin
git merge-base --is-ancestor 236fe566074dd93dd01146237d878992b21f20a6 origin/thesis-integration || exit 1
git log -3 --oneline origin/thesis-integration
```

Kullanıcı değişikliklerini koru. Ortak dal ilerlediyse ilgili belgeleri `git show origin/thesis-integration:knowledge/...` ile incele. Yerel araştırma dalını sıfırlama, ortak dalı üzerine topluca yazma. Başka oturumun LION çalışmasına, VM’sine veya çalışan süreçlerine müdahale etme.

## İlk okuma

`AGENTS.md`, işaret ettiği RTK yönergeleri ve `.agents/skills/iterative-thesis-researcher/SKILL.md` ile başla. `knowledge/README.md` ve tez araştırma kurallarını uygula. Özellikle şu kayıtları oku.

1. `knowledge/plans/xyz_noise_initialization_20261227.md` güncel ve onaylanmış sıra, ayırt edici modelin makale ve kod karşılaştırması.
2. `knowledge/xyz_initialization_literature_20261227.md` literatür, 4. bölümde iki adayın denklemleri ve 5. bölümde poz kıyası.
3. `knowledge/xyz_karsilastirma_20261227.md` ve `knowledge/xyz_repair_20261226.md` üç veri kümesindeki eşit filtreli sonuçlar, başarısız kontroller ve özgünlük sınırları.
4. `knowledge/xyz_joint_20261226.md`, `knowledge/xyz_joint_classify_20261226.md`, `knowledge/xyz_transfer_20261226.md`, `knowledge/xyz_contributions_20261226.md` ve `knowledge/evidence/xyz_noise_20261227/README.md` önceki ölçümler, ham arşiv yolları ve tekrar komutları.
5. Ortak daldaki `knowledge/lion_kaggle_results_20261227.md`, `knowledge/lion_legacy_20261227.md` ve `knowledge/shapenet_flow_20261226.md`. LION’da N, PM ve SCD etkisini başlangıçla karıştırma.

## Nerede kaldık?

Amacım, sınıf etiketine, bozulma adına, şiddete veya veri üreticisinin kamerasına ihtiyaç duymadan XYZ ile LION’da işe yarayan bir başlangıç ya da guidance mekanizması bulmak. Sistem hedefim ModelNet40-C, ScanObjectNN-C ve ShapeNet-C’nin **her birinde** 15 bozulma ortalamasında aynı ön işlemli CF30’u tercihen 2–3 yüzde puan geçmek. Bu hedef henüz gösterilmedi.

- DGCNN geliştirme örnekleminde 120’şer eğitim nesnesi var. t50 yüzey onaylı PCA, gradyanlı SCD ve t0 ile sıfır / yarım / tam Gauss sırasıyla ModelNet40’ta %68,50 / %69,50 / %68,11, Scan’de %71,22 / %69,61 / %62,39. **Poz kapalı ilk kontrol** aynı sırayla %67,72 / %68,56 / %67,06 ve %71,00 / %69,50 / %62,39.
- Temiz kaynak yüzey yüzdeliğine göre üç genlikten birini seçme denendi, iki alanda da en iyi sabitin altında kaldı. Tek bir geometrik özetten genlik seçimiyle yeni kovaryans adayını karıştırma.
- Tek yönlü filtreli XYZ PM eksi aynı filtreli CF30, ModelNet ve Scan geliştirmede +0,11 / −0,17 puan. ShapeNet-C’de aynı 64 test nesnesinde ShapeNet önseliyle −1,56, ModelNet önseliyle +1,35. Belirsizlikler geniş. Bu 64 nesne ve incelenmiş eski testler keşif verisi. ModelNet ve Scan’de ayrılmış 120’şer doğrulama kimliğini seçimde kullanma.
- Sabit ters kamera yönü, 8. komşu filtresi, proksimal formül ve PM için bağımsız özgünlük iddiasını sonuçlar desteklemiyor. SCD ve başlangıç ayarlarını ayrı değerlendir. CF9 ve CF30’da denoiser her yinelemede yeniden gürültülü bulut alır. Bizim kısa XYZ zinciri ilk gürültüyü bir kez seçer.

## Şimdi uygulanacak sıra

1. **Geometriye göre başlangıç.** Önce `cloudfixer_diffusion.py`, `knowledge/evidence/xyz_joint_classify_20261226/inference.py` ve `knowledge/evidence/cf9_components_20261223/geometry.py` yollarını incele. Eski sonuç üreten kodu ve arşivleri koru. Küçük, ayrı bir deneyde karşılıklı tek en yakın komşu çiftlerinin ortak ve göreli hareketine temiz kaynak ikinci momentlerine göre ayrı varyans ver. İlk iş CPU’da tekillik, maske, permütasyon, eşit katsayı, sıfır norm, çift kapsamı ve kırpılma testleri. Kalibrasyon kimliklerini değerlendirmeden ayır. Ardından eğitim geliştirme pilotu. t80/500, sekiz ters adım, dokuz denoiser çağrısı, %95 SCD ve 0,1/1,2 gradyan, t0. Poz, PM, filtre, ikinci kamera ve kaynak güveni kapalı. Sıfır, yarım, tam, tek katsayılı moment, aynı normda izotropik ve karıştırılmış çiftleri karşılaştır.
2. **Kaynak önselinden yön.** Sıfırdaki ilk temiz tahminden girdi farkını al. Her iki işareti, aynı normda rastgele yönü, eşdeğer ön düzeltmeyi ve kısa inversion’ı karşılaştır.
3. **Guidance kontrolü.** Aynı yönü ilk temiz tahmine uygula. SCD referansı değişmesin. Ön sorgu maliyetini say. Dokuz ve on çağrılı eş bütçeli kontrolleri ayır.
4. **Ek karşılaştırma olarak Discriminator-Guided Adaptive Diffusion.** [Makaleyi](https://arxiv.org/html/2604.23636) ve [yazar kodunu](https://github.com/fmolivato/dgadiffusion/tree/2782710ae9e1ba16d2dab4aff02fb6d94fbfc740) incele. 3B uyarlamada gürültülü bulutun hedef alanına ait olma olasılığıyla zamanı seç. Eşik 0,5. Kaynak sınıflandırıcının eski kararına dönülmüyor. Yazar kodunun eksik veri yükleyicisini, eşik geçilmediğinde ilk indise dönüşünü ve önceki pilot önerilerimizi onaylı plandan oku. Zaman seçimini aynı zaman histogramının karıştırıldığı kontrolle ve sabit zamanlarla sına. Eğitimi ve veri erişimini ayrı raporla. Önceki üç adımdaki eğitimsiz adaylara bir eğitim maliyeti yükleme.
5. **Dönüş deneyi.** Aynı t50 hedefiyle poz kapalı, PCA, yüzey onaylı PCA, yalnız CloudFixer tipi 6B dönüş ve 6B + aynı yüzey onayı. Özgün CF9/30 dış referans. Rotation ve diğer 14’ü ayrıca ver.
6. **LION’a aktarım.** Aynı kuralı yerel latent noktaların ilk üç kanalında sına. Dördüncü kanal, VAE çekimi, stil, adım ve okuma eşleşsin. Diğer oturumun araştırmasını devralmadan ayrı hipotezi ölç.
7. **Doğrulama.** Adayı, kabul sınırlarını ve istatistik planını kilitle. Ayrılmış nesneler, ikinci sınıflandırıcı, şiddet 1–5, temiz veri, farklı üretici ve ShapeNet’te 64 kimliğin dışında daha geniş örneklem. Ortak tohumlar, eşli nesne bootstrap aralıkları, düzelen ve bozulan kararlar, gerçek B1 süresi, bellek ve ağ çağrıları. Yeni adayın daha basit kontrolleri geçmediği sonuçları da sakla.

## Çalıştırma ve raporlama

Önceki GPU çalışmaları tamamlandı. Son envanterde aktif Colab ataması görülmedi. Güncel durumu kontrol et. Colab için proje becerisini ve güncel kurulum kaydını oku, CLI kullan. Aşamanın süresini, maliyetini, sınır ve kurtarma planını kaydet. İstenen araştırma kapsamında GPU çalıştırmak için yeniden izin isteme. Yeni VM’de kurulumun on hücresini proje yönergesine göre ayrı aşamalarda doğrula. Etkileşimli hesap ve Drive onayları kullanıcıya ait. Oturumu ayrı açık kapatma talimatım olmadan sonlandırma.

Aynı girdi, önsel, sürüm, sınıflandırıcı, tohum ve protokol için zaten doğrulanmış kaynak ve CF9/30 çıktılarını kullan. Yeni koşul için eşleşmeyen sonuçları taşıma. Ham ZIP’leri ve eski logları değiştirme. Her aşamada knowledge kayıtlarını güncelle. Bana karşılaştırmaları kısa Türkçe tablolarla, kanıt düzeyi ve bir sonraki kararla bildir.

İlk somut hedef, birinci adayın CPU kontrolleri ve iki eğitim panelindeki eş bütçeli pilotudur. Sadece tasarıma bakarak başarı veya özgünlük ilan etme.
