# Gradyan hesaplamadan Chamfer ile nokta güncelleme

**[Paper/Inference] 27 Aralık 2026.** Üç boyutlu veride CD ile gradyansız optimizasyon örnekleri var. İki yönlü en yakın komşularla tek tek noktaları gradyansız taşıyan bir öncül de var. İncelediğim yayınlarda LION'un temiz yerel tahminine iki yönlü kırpılmış eşleşmelerle bu kapalı düzeltmeyi uygulayıp aynı gürültü tahminiyle ters zincire taşıyan bir yöntem bulamadım. Bu sonuç ilk olma kanıtı sağlamıyor.

[User report] Soruyu iki kapsamda inceledim. CD/SCD bir güncellemenin hesabını veya aday seçimini belirliyor mu? Belirliyorsa hangi parametre değişiyor ve hangi türev hesapları kalkıyor? Sadece son skorunu CD ile raporlayan yayınları örnek saymadım. Ağın eğitimi, test zamanı dönüşüm optimizasyonu, denoiser geri yayılımı ve doğrudan nokta güncellemesini ayrı değerlendirdim.

## Doğrudan öncüller

| Kaynak ve kontrol edilen yer | CD'nin rolü | Güncelleme ve sınır |
|---|---|---|
| [Saha vd., IEEE CEC 2021, Denklem 2, PDF s.4–7](https://www.honda-ri.de/pubs/pdf/4704.pdf#page=4) | İki referans şekle karşı iki yönlü karesel CD, hedef fonksiyonudur. | VAE'nin ürettiği 3B şekli latent değişkenlerinde evrimsel aramayla değiştiriyorlar. CMA-ES ve çok amaçlı yöntemler CD'nin gradyanını gerektirmiyor. Nokta başına yerel çözüm veya difüzyon yok. |
| [Yue vd., EMTR-SSC, Algoritma 1, §III-C.1, Denklem 6–9](https://arxiv.org/html/2212.05679v2) | Görev α iki yönlü CD artıklarına sağlam bir M-kestirici uyguluyor. | Sürüdeki adayların dönme ve öteleme parametreleri uygunluk puanına göre güncelleniyor. Her noktaya ortak rijit dönüşüm uygulanıyor. Eşik üstünde ceza doygunluğa ulaşıyor. Biz her yönde artıkların en küçük %95’ini tutuyoruz. |
| [Ling vd., I-Scene, Robust ICP eki, v1](https://arxiv.org/html/2512.13683v1) ve [Mira-Scene, Ek E.3](https://arxiv.org/html/2609.23796v1) | Kırpılmış simetrik Chamfer, hizalamanın başlangıç açısını seçmeye katılıyor. | I-Scene varsayılan 8 açının en iyi 3'ünü kısa ICP'ye gönderiyor. Son seçimin ayrı ölçütü var. Bu, değerlendirme öncesi poz seçimi. Kırpılmış CD'yi yalnızca sonuç tablosunda kullanan yayınlardan daha yakın, doğrudan yerel güncellemeden daha uzak. |
| **[Quach, Valenzise ve Dufaux, ICIP 2020, §3.1–3.2, Denklem 2–3](https://arxiv.org/pdf/2002.04439#page=3)** | Eğitimde CD ve itme kaybı. Ayrı bir geometri düzeltmesinde çift yönlü en yakın komşu bilgisi ile noktalar hareket ediyor. | Tek tek 3B noktaları iteratif ve doğrudan güncelleyen en yakın örneklerden. Bu düzeltmede türev gerekmiyor. Yazarlar bunu kırpılmış CD'nin proksimal çözümü olarak sunmuyor. |

### En yakın noktasal yöntemle fark

[Paper] Quach vd. Denklem 3'te \(a_i\) tahmini noktaya en yakın orijinal nokta, \(B_i\) ters yönde o tahmini noktaya atanan orijinal noktalar, \(g_i\) yoğunlukla ağırlıklandırılan ızgara komşuluğu olsun. Ters küme doluyken güncelleme

\[
 x'_i=\alpha g_i+(1-\alpha)(a_i+\operatorname{mean} B_i)/2 .
\]

[Code] Yazarların [değerlendirme çağrısı](https://github.com/mauriceqch/pcc_attr_folding/blob/master/src/21_eval_folding.py#L196) ile [komşuluk hesabı](https://github.com/mauriceqch/pcc_attr_folding/blob/master/src/utils/adj.py#L22-L109) incelendi. `cKDTree` ile ileri ve geri komşular bulunuyor. Seyrek matrislere mesafeler yazılıyor, geri eşleşme matrisinin transpozu ekleniyor. Toplanan ağırlıklar yeniden ölçekleniyor ve satırlar normalize ediliyor. Izgara terimiyle birleştirilen matrisin koordinatlarla çarpımı ve grafiğin yeniden kurulması varsayılan 100 kez tekrarlanıyor. Makaledeki iki yönü eşit tartan ifadenin açık kodda tüm durumlarda aynen çalıştığını varsayma. İki Git nesne özeti sırasıyla `244f56de9f673a942cf2922296b314d2a95e9a72` ve `0d063ef146596dd4255f8c00058c3775da8a7187`. Kaynak kodu okudum, çalıştırmadım.

[Code] Bu projede [çözüm](../lion_guidance_pilot.py#L7-L21) ve [ters adım](../lion_guidance_pilot.py#L150-L187), `research/lion-paper-20261226@6ee8e74`. LION'un temiz yerel latentinin ilk üç kanalı \(q_i\), bozuk bulutun kodlanmış referansı \(r_j\). Her yönde en düşük karesel uzaklıklı 1.945/2.048 kenar tutulur. Karşılıklı çift iki kez sayılır. Bir adım için seçilen çoklu küme \(E_i\), sayısı \(m_i\). Kapalı çözüm

\[
 p_i=\frac{q_i+\tau\sum_{j\in E_i}r_j}{1+\tau m_i},
 \qquad h_{t-1}^{xyz}\leftarrow h_{t-1}^{xyz}
 +\sqrt{\bar\alpha_{t-1}}(p_i-q_i),\quad\tau=0{,}1.
\]

[Inference] İki yöndeki bütün eşleşmeleri tek tek ağırlıklandırıyoruz. Örneğin ileri eşleşme ve üç geri eşleşme kalırsa çekim merkezinde ağırlıklar Quach vd. denkleminde yön başına 1/2, burada 1/4 ve 3/4. \(m_i=0\) olduğunda konum korunur. \(m_i>0\) iken referansların ortalamasına doğru gidilen pay \(\tau m_i/(1+\tau m_i)\). Bu, sabit eşleşmeli karesel veri terimi ve yer değiştirme cezasının tam çözümü. Bir sonraki adımda eşleşmeler yenilenir. [Tek adımlık azalma güvencesi](lion_backprop_20261227.md) sınıflandırma garantisi vermez.

[Inference] \(m_i\) eğitilecek veya aranacak bir hiperparametre değil. Sabit katsayı kontrolü çokluğu yalnız paydada 2 kabul ediyor ve artık toplamını koruyor. Bu değişiklik de geri yayılımsız. Aynı hız çıkması geri yayılım maliyeti savıyla tutarlı. Eşleşme sayısını çıkarınca ek bir hız kazanımı beklemek için kanıt yok. \(\tau\) ayrı bir skaler. [Önceki denetim](lion_paper_20261226.md) ve [pilot](lion_pilot3_20261227.md) nedeniyle ana katkıyı ek bir katsayının doğruluk üstünlüğü olarak yazma. Bu taramada katsayılar sabit kaldı.

## Difüzyon ve benzer optimizasyonlar

| Kaynak | Türev ve değişken |
|---|---|
| [3DD-TTA, §3.3, Denklem 11–12 ve Algoritma 1](https://arxiv.org/html/2411.14495v1) | SCD'yi tanıtan en yakın alan çalışması. Yönlendirmede gürültülü latente ve şekil latentine göre gradyan alıyor. Bizim karşılaştırmamızdaki %95 kod ayarı ile makaledeki %96'yı ayır. |
| [CloudFixer, §4.2, Ek A Algoritma 1](https://arxiv.org/html/2407.16193v1) | Denoiser için geri yayılım yok. CD kullanan amaç, öteleme vektörleri ve dönüşe göre türevle, AdaMax üzerinden optimize ediliyor. Tek başına “3B TTA'da difüzyon modelinden geri yayılımı kaldırdık” öncelik iddiası geçersiz. |
| [Bouzeid vd., IEEE SSP 2025, §2.2–2.3](https://www.tesa.prd.fr/documents/26/article_ssp.pdf#page=2) | Chamfer veri terimi ve gürültü giderici önseliyle kayıt. Noktalarda açık gradyan, harekette Gauss–Newton. |
| [Vedrenne vd., Denklem 15 ve Joint gradient descent](https://arxiv.org/html/2504.21467v1) | Aykırı noktalar en yakın komşu uzaklığıyla maskeleniyor. Kayıt hatası kodlanmış uzayda hesaplanıyor. Latent ve poz parametreleri için otomatik türev ve AdamW. |
| [PointDPS, ana yöntem ve ek S1–S2](https://arxiv.org/html/2612.24048v1) | Ana yönlendirmede enerji uzaklığı. CD içeren ADMM-TV karşılaştırmasında beş iç gradyan adımı, PnP-ADMM'de Newton-CG. |
| [Fast and Robust ICP, Denklem 1–4](https://arxiv.org/pdf/2007.07627#page=3) ve [CPD, Şekil 4](https://arxiv.org/pdf/0905.2635#page=7) | En yakın komşuları sabitleyip yardımcı problemi çözme ve yumuşak atamalı nokta kaydı eski fikirler. CPD'nin rijit olmayan M-adımı doğrusal sistem çözüyor. Bu ikisini de doğrudan aynı SCD uygulaması saymadım. |
| [DiffPIR §3.2](https://arxiv.org/pdf/2305.08995#page=4) ve [Guess & Guide §3 ve Ek B.2](https://arxiv.org/html/2603.07860v1) | Görüntü problemlerinde veri tutarlılığı için temiz tahmine düzeltme uygulama öncülleri. Chamfer noktaları veya LION kullanmıyorlar. |

[Inference] CPD ile cebirsel yakınlık da var. Şekil 4'teki M-adımını satır kütleleri \(D=\operatorname{diag}(P\mathbf1)\) ile soldan çarparsak \((DG+\lambda\sigma^2 I)W=PX-DY\). Yalnızca cebirsel karşılaştırma için \(G=I\), \(P\) kırpılmış iki yönlü kenar çoklukları ve \(\lambda\sigma^2=1/\tau\) seçilirse \(Y+W=(I+\tau D)^{-1}(Y+\tau PX)\) çıkar. CPD'nin gerçek E-adımı yumuşak olasılıklar ve G Gauss çekirdeği kullanıyor. Bu özel ikame bizim yorumumuz. Bu nedenle paydanın tek başına yeni bir optimizasyon algoritması olduğu iddiası riskli.

## Makale için karar

[Inference] **Savunulabilir katkı, gradyan hesaplamadan SCD yönlendirmesini LION'un ters difüzyonuna taşımak.** Ağ gradyanı, Chamfer otomatik türevi ve iç optimizasyon döngüsü gerekmiyor. Düzeltme terimi sabit eşleşmeli SCD'nin elle yazılmış, nokta bazında ölçeklenmiş gradyan adımı biçiminde de ifade edilebilir. “Hiçbir matematiksel gradyanla ilişkisi yok” ve “guidance-free” demek yanıltır. Hız ile doğruluk iddialarının sınırları [doğrudan süre ölçümü](lion_pilot3_20261227.md) ve [adil karşılaştırmalarda](lion_adaptive_pm_20261227.md).

> We replace backpropagation through LION for Selective Chamfer guidance with a closed-form correction of predicted clean latent points. At each reverse step, we fix the retained bidirectional matches, solve the resulting regularized quadratic per point, and propagate the correction through DDIM using the existing noise prediction.

[Open] Aynı ters adımda bu dört işlemi birlikte gerçekleştiren daha erken bir kaynak bulunursa iddiayı uygulama ve kontrollü maliyet karşılaştırması düzeyine indir. Katsayı taraması ilk öncelik değil. Böyle bir tarama yapılırsa yalnız geliştirme nesnelerinde ve eşit arama bütçesinde sabit ve proksimal kolları yeniden karşılaştır.

## Kapsam ve iz

[Paper/Code] Başlangıç kayıtları [8 Kasım](lion_integration_originality_audit_20261108.md), [21 Kasım](cloudfixer_gradient_free_rotation_20261121.md), [22 Aralık](geometry_originality_20261222.md) ve [23 Aralık](proximal_scd_origin_20261223.md). 27 Aralık taraması web, arXiv tam metin araması, konferans/yazar PDF'leri ve Quach'ın resmî kodu. Aranan ifadeler arasında `selective chamfer distance`, `trimmed symmetric Chamfer`, `Chamfer distance gradient-free point cloud`, `CMA-ES Chamfer`, `proximal Chamfer ADMM`, `closed-form point cloud update`, `bidirectional attraction point cloud`, `point cloud diffusion guidance data consistency` ve `LION DDIM Chamfer` var. [Bayesçi 3B yeniden kurma](https://arxiv.org/html/2412.14897v1), [Guiding Image-to-3D](https://arxiv.org/html/2609.10531v1) ve [LiDPM](https://arxiv.org/html/2504.17791v1) gibi örneklerde CD raporlanmasını gradyansız CD güncellemesi saymadım. Bu, erişilebilir metinlerle sınırlı hedefli bir taramadır. Yeni GPU deneyi veya araştırma parametresi değişikliği yapılmadı.
