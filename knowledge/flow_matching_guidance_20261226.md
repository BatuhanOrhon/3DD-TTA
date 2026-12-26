# Flow Matching’de seçili adımlarda proksimal SCD ile hız yönlendirmesi

26 Aralık 2026 · [Literatür taraması](flow_matching_20261226.md) · [60 kaynak](evidence/flow_matching_20261226/references.bib) · [Bu ekin dört yeni kaynağı](evidence/flow_matching_20261226/guidance.bib) · [Çalışma referansı](current_baseline.md)

**[User report] Araştırma önceliği.** Kullanıcının seçtiği fikir, akışın yalnızca bazı adımlarında tahmin edilen hız vektörlerini proksimal seçici Chamfer (SCD) ile yönlendirmek. **[Open]** Aynı nesnenin sınıfını korumak için hangi adımlarda ölçüme dönmek değerli? Daha az eşleştirmeyle doğru kararları koruyabilir miyiz? Bu hipotez deneyle sınanmayı bekliyor. Sıfır XYZ PM çalışma referansı olarak kalıyor.

**[Inference] İlk karar.** Önce mevcut gürültü tahmincisini dondurup yönlendirme kuralını sınayalım. Sonra temiz ModelNet40 eğitim bölümünde, sınıf etiketi istemeyen bir XYZ hız ağı ile aynı kaynaktan eğitilmiş difüzyonu karşılaştıralım. İki deney farklı sorular soruyor. Birincisi SCD’nin zamanlamasını, ikincisi FM eğitiminin katkısını ölçer.

**[Run/Open] Sonraki kontrol.** Bölüm 6 aynı noktada anlık hızla ve kalan adımları çalıştırarak iki farklı düzeltme hesaplıyor. Bölüm 7, Hui ve WFM ağırlıklarına erişimi ve test sınıfını bilmeden aktarımı ele alıyor.

**[Run/Inference] [CloudFixer XYZ katman denetimi](#9--cloudfixer-ağırlıklarını-hız-ağına-aktarma)** sonrasında önerilen öncelik, donmuş kontrol ve ModelNet40 ağırlıklarından kısmi ince ayar. Sıfırdan FM eğitimi karşılaştırma kolu olarak kalıyor.

**[User report/Inference, 26 Aralık 2026]** [Ortak açısal hız ve yerel hız birlikteyken](flow_matching_pilot_20261226.md#proksimal-scd-ile-birleşim) uç kestirimi ve gözlem aynı çerçeveye getirilir. Büyük açıda SCD'yi atlamak ve küçük açıda dönüşü bastırmak ayrı kontroller. Tek eğitim için bölüm 5 ve 9'daki çoklu eğitim sırası güncellendi.

## 1 · Hız vektörünü nerede ve nasıl değiştiriyoruz?

**[Inference]** Zaman gürültüden veriye doğru artıyor. Şekil başına tek bir `s` değeri, her nokta için üç bileşenli ayrı bir hız kullanıyoruz. `s < s′ ≤ 1`, `h = s′ − s`. Doğrusal eğitim yolunda tek ağ çağrısı aşağıdaki iki ucu tahmin etmeye yeter.

- `v = vθ(z,s)`, `q = z + (1−s)v`, `e = z − sv`. Burada `q` temiz uç, `e` başlangıç ucu tahmini. `z = s q + (1−s)e`.
- Adım seçilmediyse doğrudan `z′ = z + h v`. Mesafe matrisi oluşturma. Adım seçildiyse `q` ile aynı koordinat sistemindeki geçerli gözlem noktalarını eşleştir.
- [Kodda](../cloudfixer_diffusion.py#L40-L78) iki yönde en yakın çiftlerin en kısa %95'i ayrı tutuluyor. Bir öneri noktasına düşen çift sayısı `n`, gözlenen koordinatların toplamı `S`. [Sabit eşleşmeli çözüm](../pointcloud_proximal.py#L5-L16) `q* = (q + τ S)/(1 + τ n)`, `δ = q* − q`. Başlangıç değeri `τ = 0,1`. `n = 0` ise hareket yok. Çiftler sonraki seçili adımda yeniden bulunur. Bu çözüm yalnız sabit çiftlerin karesel amacı için tamdır.

### Önerilen kural ve mevcut kod arasındaki fark

**[Inference]** Adım seçimini `m ∈ {0,1}`, düzeltme payını `λ ∈ [0,1]` göstersin. İlk kontrol için `λ = 1`. Mevcut `z` konumundan baktığımızda hızın işaret ettiği temiz ucun `q + mλδ` olmasını istiyoruz. `z + (1−s) v_g = q + mλδ` denklemini çözersek

**`v_g = v + mλ δ/(1−s)`**

**`z′ = z + h v + mλ [h/(1−s)] δ`**

Durum güncellemesinde ikinci denklemi doğrudan kullanabiliriz. Sonlu adımda `0 < h/(1−s) ≤ 1`. `s = 1` anında hız hesaplanmaz. Bu kural başlangıç ucu tahminini de değiştirir. Düzeltilen nokta bir sonraki ağ çağrısının girdisini etkiler. Daha sonraki tahminlerin aynı uca varması garanti edilmez.

**[Code/Inference]** [Mevcut XYZ](../cloudfixer_diffusion.py#L134-L165) gürültü tahminini koruyor. [Tarama §10 ve §13](flow_matching_20261226.md#10--mevcut-xyz-zinciriyle-matematiksel-bağ) bu yolu açıklıyor. `s = α/(α+σ)` ve `z = x/(α+σ)` ile, aynı çerçevede ve aynı seçili adımda üç kuralı ayırabiliriz.

| Tek adım | Normalleştirilmiş yeni durum | Ne korunur? |
| --- | --- | --- |
| Önerilen hız yönlendirmesi | `z + h v + mλ [h/(1−s)] δ` | Şimdiki konum ve düzeltilmiş temiz uca uzanan doğru |
| XYZ'nin temiz uç düzeltmesi | `s′(q + mλδ) + (1−s′)e = z + h v + mλ s′δ` | Başlangıç ucu `e` ve düzeltilmiş temiz uç |
| Yalnız `v = q*−e` yazmak, seçili ve tam düzeltme | `z + h v + h δ` | Eski konumdan yeni uç farkıyla ilerler. XYZ'ye göre `sδ` eksik kalır. |

**[Inference] Kritik kontrol.** Aynı `q` ve çiftlerle ilk iki kuralın tek adımlık farkı düzeltmenin katsayısıdır. XYZ kolunda `λ_XYZ = λ h / [(1−s)s′]` seçilirse sonuçlar çakışır. Başlangıç `s=0` veya bitiş `s′=1` olduğunda da katsayılar kendiliğinden eşittir. Bu nedenle sadece son adımı karşılaştırarak iki kuralı ayıramayız. Katsayı eşitlemesi sonrası fark kalırsa önce uygulamada zaman, maske ve dönüş denetimi yap. Bu cebir tek başına yeni bir öğrenme yöntemi iddiası taşımaz.

**[Run] Tek koordinatla kontrol.** `s=0,50`, `s′=0,75`, `z=1` ve `v=4`. Böylece `q=3` ve `e=−1`. İki yönde de 1,8 tutulsun. `S=3,6`, `n=2`, `τ=0,1` için `q*=2,8` ve `δ=−0,2`. Yönlendirmesiz sonuç 2,00. Önerilen hız 3,6 olduğu için yeni konum 1,90. Mevcut XYZ kuralı 1,85, yalnız uç farkını değiştirmek 1,95 verir. Bu örnek tutulan çiftlerden başlar. Tek noktalı bulutla %95 kırpma çalıştırılmaz.

## 2 · Difüzyona göre ne kazanabiliriz?

**[Paper]** [Hui vd., ICLR 2025, s. 6–9, Şekil 6 ve 8](https://arxiv.org/pdf/2502.12456#page=8) ShapeNet üretiminde uygun nokta eşleştirmesiyle az adımda güçlü kalite, yaklaşık 20 adımda bazı difüzyon karşılaştırmalarına karşı avantaj bildiriyor. Ölçtükleri üretim kalitesi. Tezdeki bozuk nesne sınıflandırmasını veya dört adımı doğrulamıyor. [DDIM, Denklem 12](https://arxiv.org/pdf/2010.02502#page=5) de deterministik ve kısa çalışabilir.

**[Run]** [Önceki eşli kayıt, §11](flow_matching_20261226.md#11--mevcut-deneyler-neyi-çözmemizi-istiyor) ScanObjectNN-C, DGCNN, şiddet 5, tohum 0, 581 × 15 karar. PM ile SCD kapalı %52,92, proksimal %58,28, sabit adımlı gradyan %58,34. Proksimal eksi kapalı +5,36 puan, eşli %95 aralık [+4,26, +6,51]. Proksimal eksi gradyan −0,06 [−0,42, +0,32]. L4, B1, 16 × 15 süre panelinde kapalı 255,82 ms ve proksimal 266,16 ms. Yerel denetim `b65116b:knowledge/xyz_contributions_20261226.md`, ham kayıtların [konumları](flow_matching_20261226.md#tekrar-kontrol-etmek-için). Bunlar difüzyon bulguları.

**[Inference]** Sekiz adımın yalnız ikisinde SCD kullanmak eşleştirme sayısını %75 azaltır. Önsel yine dokuz kez çalışır. Bu panelde tüm SCD yolunu kapatmanın ölçülen farkı 10,34 ms, yaklaşık %3,9. Toplam gecikmenin %75 azalması beklenemez. Daha büyük kazanç için yoğun ağ çağrılarının azalması gerekir. FM'nin sınanacak avantajı bu bütçede ölçümü yeterince koruyabilmesi. Aynı ε ağını hız olarak ifade etmek tek başına hesap kazandırmaz.

## 3 · Bu veri kümelerinde önceden eğitilmiş FM var mı?

**[Paper/Code/Open]** 26 Aralık 2026 tarihli ek tarama. Bir veri kümesinde üretim için eğitim, o veri kümesinde değerlendirme ve yayımlanmış bir modelin bu deneyde kullanılabilmesi ayrı kanıtlar. Özellikle testte doğru sınıfı, temiz çifti veya ikinci bir parçayı veremeyiz.

| Veri ve yayın | Gerçekte ne öğrenilmiş? | Hazır kullanım kararı |
| --- | --- | --- |
| ShapeNet · [Hui vd., s. 6–9](https://arxiv.org/pdf/2502.12456#page=6) | Sandalye, uçak ve otomobil için ayrı 2.048 noktalı modeller. Üretim ve tamamlama. | Doğrudan XYZ tasarımı için örnek. Testte sınıfı bilmeden bu üç modelden hangisini kullanacağımız belirsiz. [Proje](https://research.nvidia.com/labs/genair/not-so-ot-flow/index.html). |
| ShapeNet · [MFM-point, s. 6, 12–13](https://arxiv.org/pdf/2511.20041#page=6) | Tek kategorili deneylerin yanında 55 sınıfla çok ölçekli üretim. Objaverse-XL ayrıca inceleniyor. | Geniş kapsamlı aday. Bizdeki ShapeNet-C nesne ayrımıyla uyumlu, çalışmaya hazır ağırlık doğrulanmadı. |
| ShapeNetPU · [ControlFlow3D](https://github.com/I2-Multimedia-Lab/ControlFlow3D/blob/f4102e6e49e8b71a2226f1fd9d49bbec969b819a/README.md#L230-L240) | ShapeNet türevinde gizil uzayda nokta yoğunlaştırma. | Depo `ControlFlow3D_ShapeNetPU.pth` için bağlantı veriyor. Girdi ve amaç farklı. |
| ModelNet40 · [Haviv vd., ICML 2025](https://proceedings.mlr.press/v267/haviv25a.html), [Şekil 3, §4.2.1](https://arxiv.org/pdf/2411.00698#page=5), [ek s. 20–21](https://arxiv.org/pdf/2411.00698#page=20) | **Wasserstein Flow Matching** tüm 40 sınıfı kullanıyor. 2.048 noktalı şekillerden sınıf koşullu 1.000 noktalı üretim. ShapeNet'te de üç ayrı sınıf. | [JAX/Flax kodu ve eğitim örneği](https://github.com/DoronHav/WassersteinFlowMatching/tree/9a90030ca739d892c2973bbcdfc9fbaced974154) açık. Bu sürümün dosyalarında ve GitHub sürümlerinde hazır ModelNet40 ağırlığı doğrulanmadı. Önce boş koşulla eğitim olup olmadığını denetle. Bölüm 7 bu seçeneği ve tahmini sınıfla ayrı deney olasılığını açıklıyor. |
| ModelNet40 · [Rectified Point Flow, Tablo 1, s. 6 ve 8](https://arxiv.org/pdf/2506.05282#page=6) | ModelNet40 dahil altı veri kümesinde ortak akış, parçaların pozunu ve birbirine hizalanmasını öğreniyor. | [Yazarların yayımladığı dosyalar](https://huggingface.co/gradient-spaces/Rectified-Point-Flow/tree/7f49747a59b2c26245d69ced6c6b42768fde2ea8) arasında `RPF_base_full_ep2000.ckpt` var. [Tam model](https://github.com/GradientSpaces/Rectified-Point-Flow/blob/9f076bee4cd77655ddffc48b45c724d36d30b8b9/README.md) parça girdisi bekliyor. |
| ScanObjectNN · [AnchorFlowNet, s. 5, Tablo 5](https://arxiv.org/pdf/2612.12213#page=5) | ShapeNet'ten aktarılan yoğunlaştırma, 581 ScanObjectNN test taraması. Yazarlar eğitimde ve model seçiminde kullanmadıklarını belirtiyor. | ScanObjectNN üzerinde öğrenilmiş bir önsel için kanıt sağlamıyor. |
| ScanObjectNN · [PointFM, IEEE RA-L 2025](https://doi.org/10.1109/LRA.2025.3575996) | [Erişilen özette](https://api.openalex.org/works/W4410949842) temsillerle ScanObjectNN sınıflandırma başarısı raporlanıyor. | Tam eğitim protokolü doğrulanamadı. Sınıflandırma sonucu tek başına XYZ hız ağının hangi nesnelerde eğitildiğini göstermiyor. |

**[Open]** Üç veri kümesinden birinde eğitilip doğrudan tek etiketsiz ölçümü kullandığımız XYZ biçiminde düzelten, bizim bölümlerimizle çakışmadığı doğrulanmış bir ağırlık bulamadım. Bu, böyle bir modelin bulunmadığını kanıtlamaz. Yukarıdaki ağırlık kayıtlarında dosya listesi veya dağıtım bağlantısı kontrol edildi. Modeller yüklenmedi. İlk 60 kaynaklık tarama ayrı duruyor. Ek incelemede veri kümesi isimlerini `flow matching`, `rectified flow`, `pretrained` ve `checkpoint` ile arayıp tam metin, yazar kodu ve model depolarını karşılaştırdım.

## 4 · ModelNet40-C neden eğitim kaynağı olarak kullanılmıyor?

**[Paper/Code] Önce nesne kimliği.** Burada [Sun vd., §4, s. 4–5](https://arxiv.org/pdf/2201.12296#page=5) tarafından tanımlanan 15 bozulmalı ModelNet40-C'yi kastediyoruz. [Üretici](https://github.com/jiachens/ModelNet40-C/blob/fad786c430c007cfbb7b4fe90ed1c9873d960921/data/generate_c.py#L329-L348) `test_files.txt` dosyasını okuyor. [CAD yüzeylerini kullanan kol](https://github.com/jiachens/ModelNet40-C/blob/fad786c430c007cfbb7b4fe90ed1c9873d960921/data/generate_c.py#L205-L217) de test nesnelerini alıyor. Yazarlar veri kümesini değerlendirme için tanımlıyor ve başka veya benzer bozulmalarla veri artırmaya açıkça bildirilmesi koşuluyla izin veriyor. Arşiv adından eğitim bölümünün içeriği çıkarılamaz.

**[Code] CloudFixer'ın adlandırması.** [Ek s. 5](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/04603-supp.pdf#page=5) ön eğitim kaynakları arasında ModelNet40-C adını kullanıyor. Yazar kodu `f043e24` üzerinde veri yolu şöyle.

1. [Eğitim komutu](https://github.com/shimazing/CloudFixer/blob/f043e24414fcf4165fdc892abff21215c9989141/scripts/train_dm.sh#L9-L35) `dataset=modelnet40` ve `modelnet40_ply_hdf5_2048` seçiyor. Transformer, `unit_std`, 500 difüzyon zamanı, 5.000 dönem, 32 örnek ve 2 gradyan birikimi tanımlı. 500 eğitim zamanı testte yapılan çağrı sayısını vermez.
2. [Veri yükleyicide](https://github.com/shimazing/CloudFixer/blob/f043e24414fcf4165fdc892abff21215c9989141/datasets/dataloader.py#L22-L54) bu ad `original` olur. Bozulma varsa `partition == "test"` şartı aranır. [Okunan kaynak](https://github.com/shimazing/CloudFixer/blob/f043e24414fcf4165fdc892abff21215c9989141/datasets/dataloader.py#L112-L141) eğitim için `ply_data_train*.h5`. Eğitim içi artırma seçenekleri ile hazır bozulmuş test dizileri ayrıdır.
3. **Önemli sınır.** [Eğitim betiği](https://github.com/shimazing/CloudFixer/blob/f043e24414fcf4165fdc892abff21215c9989141/train_dm.py#L184-L193) temiz `test` bölümünü doğrulama için alır. [Daha düşük doğrulama NLL'si kaydetme koşuluna girer](https://github.com/shimazing/CloudFixer/blob/f043e24414fcf4165fdc892abff21215c9989141/train_dm.py#L331-L359). Bu gözlem yayımlanan belirli ağırlığın seçim geçmişini kanıtlamaz. Kendi doğrulamamızı eğitim kimliklerinden ayırmalıyız.

**[Run] Projedeki dosyalar.** Yerel `result/preparation/dgcnn_gate_20261220/modelnet40_ply_hdf5_2048.zip`, SHA-256 `f01b8189281fae5790e39deb9f3eca86e446b771bdc665c6ad05f28d039b20e7`. [Mevcut okuyucunun](evidence/dgcnn_gate_20261220/modelnet_train.py#L21-L43) eğitim denetimini test listesine de uyguladım. Her iki bölümde 40 sınıf, sonlu 2.048 × 3 koordinat ve etiketle uyumlu adlar var. Beş eğitim parçasında 9.840 ve iki test parçasında 2.468 tekil ad, ortak ad sıfır. Bu denetim farklı isimli benzer geometrileri elemez.

- [Colab doğrulayıcısı](../scripts/verify_colab_environment.py#L34-L45) `modelnet40_c.zip` içinden 2.468 satırlı `data_original.npy` ve aynı satır sayılı şiddet 5 bozuk dizilerini denetler. Buradaki “original” temiz **test** karşılığıdır.
- Bizim [LION geliştirme hazırlığımız](../scripts/prepare_lion_paper.py#L35-L89) eğitimden seçilmiş 80 ModelNet ve 80 Scan nesnesini ayrıca bozar. Yerel `result/preparation/lion_paper_20261226/modelnet40_c.zip` bu özel paneldir. İsim benzerliği nedeniyle bu dosyayı standart test paketiyle karıştırma.

**[Inference] Gerekçe.** Temiz şekil önseli, olası temiz geometrileri öğrenir. Difüzyonun kontrollü Gauss gürültüsü ve FM'nin rastgele başlangıcı eğitim yolunun parçasıdır. Bozuk şekilleri koşulsuz hedef havuzuna koymak modelin arka plan noktalarını ve eksik yüzeyleri de üretmesi için teşvik yaratır. `y_bozuk → x_temiz` çiftleriyle eğitim ise belirli bozulmaların tersini öğrenebilir. İkincisi yararlı ve farklı bir bilgi bütçesidir. İki protokol de test anında uyarlamayla birleştirilebilir.

Aynı test nesnesinin başka şiddetini veya temiz eşini çevrimdışı eğitime almak, etiketler saklansa bile nesneyi önceden gösterir. Test anında yalnız eldeki ölçümle SCD hesaplamak bu bilgiyi gerektirmez. Eğer başka bir paket gerçekten bozuk eğitim dizileri içeriyorsa, önce üretici ve özgün nesne kimliklerini denetle. Yalnız ayrık eğitim nesnelerinden üretilenleri, kullanılan bozulma bilgisini açıklayarak ayrı restorasyon kolunda değerlendir.

## 5 · Eğitim ve sınama sırası

**[Run/Inference]** [Eğitim çiftleri, üç gürültü eşlemesi ve açısal hız](flow_matching_training_20261226.md). Bölüm 9'daki kısmi ince ayardan önce ilk kontrol bağımsız Gauss eşlemesidir. Poz eğitiminin sentetik dönüş hedefleri ayrı değerlendirilir.

1. **[Inference] Önce öğrenme gerektirmeyen kontrol.** Dondurulmuş ε ağını [tarama §10](flow_matching_20261226.md#10--mevcut-xyz-zinciriyle-matematiksel-bağ) dönüşümüyle kullan. Mevcut XYZ kolu aynı zamanlarda her ara durum, maske ve son sınıf skorunu yeniden vermeli. Sonra yalnız SCD zamanını ve yukarıdaki katsayıyı değiştir. FM eğitiminin faydası için sonraki deneyi bekle.
2. **[Inference] Temiz kaynak.** ModelNet40 eğitim kimliklerini önce sınıfa göre dengeli biçimde eğitim ve doğrulamaya ayır. Örneğin %90/%10, bölüm tohumu 20261226. Daha önce kullanılan geliştirme panellerini yeni doğrulama kanıtı sayma. Tüm türevler aynı kimlikle aynı bölümde kalsın. ModelNet40'ta öğrenip Scan üzerinde doğrudan sınamayı kaynaklar arası aktarım olarak raporla. Scan'de ayrı önsel için [OBJ_BG kaynağı](scan_priors_20261220.md) 2.309 eğitim ve 581 test nesnesi içeriyor. Ham listelerde 230 ortak sahne var, sahne bağımsızlığı açık. [55 sınıflı ShapeNet-C paketi](shapenet_flow_20261226.md) temiz ve bozuk test örnekleri içeriyor. Eğitim için ayrıca ShapeNet eğitim kimlikleri ve CAD çakışma denetimi gerekir. PointDA-10'daki ScanNet ve ShapeNet bölümleri bu kümelerin yerine geçmez.
3. **[Inference] Gerçek FM eğitimi.** İlk model tüm sınıflar için ortak olsun ve sınıf koşulu istemesin. Temiz `X` için aynı merkezleme, ölçek, eksen ve 2.048 nokta düzenini iki eğitim kolunda da sabitle. Başlangıçta rastgele nokta sırası ve bağımsız `A ∼ N(0,I)` yeterli. Nesne başına `s ∼ U[0,1]` çek, `z = (1−s)A + sX` üret. `vθ(z,s)` ile `X−A` arasındaki kare hatayı geçerli XYZ bileşenlerinde ortala. Ağa sınıf veya bozulma verme. İlk karşılaştırmada Transformer kapasitesi, kaynak örneklemesi, EMA ve güncelleme bütçesi eşit olsun. Her iki modeli 0, 1 ve 2 tohumlarıyla eğit. Difüzyon kolu aynı temiz örneklerde ε öğrenir. Nokta eşleştirmesini yaklaşık optimal taşımaya çevirmek ayrı deneydir. Eşleme maliyetini de kaydet.
4. **[Inference] Test başlangıcı.** Gözlem `y` için `z₀ = s₀ y` ve `z₀ = s₀ y + (1−s₀) A` başlangıçlarını yalnız kaynak doğrulamada karşılaştır. `s₀` sinyal/gürültü oranına göre seçilir. XYZ'deki `t80` otomatik olarak FM'de `s=0` olmaz. Koşulsuz modelde tamamen rastgele bir başlangıç, ilk SCD'ye kadar nesnenin kimliğini taşımaz. Bozuk gözlem de eğitimdeki temiz ara dağılımla tam eşleşmez. Ağırlıkları ve BN istatistiklerini sabitle.
5. **[Inference] Eşli alternatif.** Yalnız eğitim kimliklerinden bozuk `Y` üret. Kimliği koruyan temiz örnekleri de ekle. Önce eşleşmesi bilinen, nokta sayısını koruyan bozulmalarla başla. `z=(1−s)Y+sX`, hedef `X−Y`, koşul `Y`. Nokta silme veya eklemede satır indeksleri geçerli eşleme sağlamaz. Sabit çıkış desteği ve gözlem maskesi ya da açık taşıma kuralı belirle. Aynı çiftleri gören tek adım artık regresyonu ve koşullu difüzyonu karşılaştır. En az bir bozulma ailesini ve belirlenmiş şiddetleri eğitimden ve seçimden uzak tut.

### Hangi adımları seçeceğiz?

**[Open]** Pilot için dört güncellemede içteki **2 ve 3. adımlar** ilk aday. Erken 1–2 ve geç 3–4 ile eşit sayıda karşılaştır. Sekiz güncellemede örnek adaylar 1–2, 4–5 ve 7–8. En uygun zamanları henüz bilmiyoruz. İlk deneyde PCA ve PM kapalı kalsın, sınıflandırıcı yalnızca son şekli görsün. Aynı girdilerde SCD yok, her adım, seçili adımlar ve aynı seçili adımlarda sabit katsayılı gradyan kollarını karşılaştır. Kırpma, eşleşme ve τ sabit kalsın. `h/(1−s)` sonlara doğru büyüyebildiği için eşit sayı eşit etki vermez. Her adımın uyguladığı yer değiştirme normunu kaydet, ayrıca katsayı toplamı eşleştirilmiş kontrolü göster.

**[Code/Inference]** [XYZ kodunda](../cloudfixer_diffusion.py#L134-L165) dört ve sekiz güncelleme son ε okumasıyla 5 ve 9 önsel çağrısı yapar. Doğrusal FM'de dört Euler adımı doğrudan son durumu veriyorsa 4 çağrı say. Aynı çağrı bütçesi için ayrıca FM 5 ve 9'u karşılaştır. Sıfır XYZ PM'de t50 poz kararı, t20/t10 düzeltme öncesi ve t0 son okuma korunur. Başlangıç referansı 9 önsel ve 3 sınıf görünümü. Yeni FM'ye bu indeksleri doğrudan kopyalama.

**[Open] Karar ölçütü.** İlk ağ DGCNN, ikinci ağ CurveNet. Her veri kümesinde şiddet 5 için 15 türün makro top-1'i, temiz doğruluk, düzelen ve yeni bozulan kararlar, B1 uçtan uca süre, önsel çağrısı, sınıflandırılan görünüm ve eşleştirme sayısı. Aynı donanım, ısınma, senkronizasyon ve alt örnekleme. Nesneleri eşli yeniden örnekle, tüm türleri bir arada tut. [Önceki sınama ölçütlerini](flow_matching_20261226.md#14--hipotezi-yanlışlayacak-deney) koru. İlerlemek için önerilen eşik iki kümede de doğruluk farkının %95 alt sınırının −0,5 puanı aşması, temiz kaybın artmaması ve sürenin en az %25 düşmesi. Önceden incelenmiş testler keşif niteliğinde. Eşit erişimle kısa difüzyon aynı süre ve doğruluğu sağlarsa FM üstünlüğü iddiasını bırak. Kazanç yalnız eğitimdeki bozulmalarda çıkarsa sonucu o restorasyon senaryosuyla sınırla.

**[Run/Open] Bu ekin sınırı.** Zaman düğümleri `i/16 < j/16`, `0 ≤ i < j ≤ 16`, iki maske değeri ve `λ ∈ {0, ½, 1}` ile 816 tek adımlık durum tam kesirlerle denetlendi. Uç ilişkisi, katsayı eşitlemesi ve sayısal örnek geçti. Eğitilmiş bir ağın çıktıları veya GPU süreleri bu kontrolde ölçülmedi. Yeni deney dizini yok.

## 6 · Son şekli iki farklı yoldan tahmin etme

**[User report]** Hız tahmininden sonra akışın biteceği şekil ile referans arasındaki proksimal düzeltmeyi bul, hızın üzerine ağırlıklı olarak ekle ve yalnız bir adım ilerle. Buradaki referans, test sırasında elimizdeki bozuk ölçüm `Y`. Temiz eşini kullanmıyoruz.

**[Inference]** İki yorum arasındaki tek farkı son şeklin kestirimi olarak tutalım.

| Tahmin | Seçili adımda hesaplanan `Q` | Ek hız ağı çağrısı |
| --- | --- | --- |
| A · Şimdiki hız sabit kalırsa | `Q_A = z + (1−s)v`. Bölüm 1'deki öneriyle aynı. | 0 |
| B · Kalan adımları geçici olarak yürütürsek | `Q_B` için mevcut konumun kopyasını SCD kapalı halde sona kadar götür. Her adımda hızı yeniden hesapla. | K adımlı Euler'de, mevcut hız tekrar kullanılırsa 1'den sayılan i. adımda `K−i` |

İki kolda da `δ = ProxSCD(Q,Y) − Q`, `v_g = v + λ δ/(1−s)`, `z′ = z + h v_g`. B'de geçici yörüngeyi at. Sadece son noktadaki düzeltmeyi taşı. `(Q_B*−z)/(1−s)` değerini doğrudan hız olarak almak, SCD kapalıyken de yolu değiştirebilir. Eğer doğrudan `v + γ δ` düşünülüyorsa aynı adımdaki karşılık `γ = λ/(1−s)`. Sabit γ ve sabit λ farklı zaman ağırlıkları verir.

**[Paper/Inference, 26 Aralık 2026]** [UBone3D, ECCV 2026, Denklem 10–13](https://arxiv.org/pdf/2609.11506#page=9) A ile aynı son şekil kestirimini kullanıyor. Düzeltmeyi öğrenilmiş ultrason simülatörü üzerinden yönlü Chamfer gradyanıyla hesaplıyor. [Yöntem karşılaştırması](flow_matching_20261226.md#5-ubone3d-ile-son-şekilden-hız-düzeltmesi). Son şekli tahmin edip akışı geç adımlarda yönlendirme tek başına özgünlük iddiası taşıyamaz.

**[Inference]** B'de son düzeltmeyi bugünkü hıza eklemek sezgisel bir kural. Gelecekteki hızlar da değişeceği için gerçek sonucun düzeltmeyi aynen izlemesini garanti etmez. Kopyada nokta sırasını, sayısını ve çerçeveyi koru. Ara adımlarda yeniden örnekleme veya poz değişimi varsa düzeltmeyi aynı noktalara ve eksenlere geri taşı. Dört Euler adımında A toplam 4 ağ çağrısı kullanır. B yalnız 2. ve 3. adımlarda 4 + 2 + 1 = 7, her adımda 10 çağrı kullanır. B ile aynı maliyeti ölçmek için A’yı yedi adımda da karşılaştır.

**[Run] Aynı durumdan iki düzeltme.** Önce 20 sentetik noktada CPU kontrolü. `s=0,5`, `h=0,25`, `v=4`, `z=1` ve referans 1,8. Noktaların ikinci koordinatı `10i`, son referansın ilk koordinatı 6. Çift yönlü %95 seçimde 19 çiftin her iki yönü kaldı. Sonraki hız da 4 ise iki öneri 1,90. Sonraki hız −2 olursa A'nın temiz uç tahmini 3, B'nin 1,5 olur. İlk adım önerileri 1,90 ve 2,025. Örnek yön değişiminin mümkün olduğunu gösteriyor.

**[Run] Tek gerçek bulutta CPU kontrolü.** [Kod](evidence/flow_matching_20261226/endpoint_check.py) · [Sayısal çıktı](evidence/flow_matching_20261226/endpoint_check.json) · [Önceki ShapeNet-C girdisi ve paket](shapenet_flow_20261226.md). Level 0, Gaussian şiddet 5, satır 0, B1, tohum 0. Dondurulmuş CloudFixer ShapeNetCore ε ağı, sıfır ek gürültü, PCA ve PM kapalı, `80 → 60 → 40 → 20 → 0`, son ε ile toplam 5 çağrı. SCD'siz tek yörüngede her adımın anlık temiz tahmini A, aynı yörüngenin t0 temiz okuması B. Dört duruma da aynı kuyruk ait olduğu için B'yi bir kez hesaplamak yeterli. Gerçek yönlendirmede yörünge değiştiğinde bu tasarruf geçerli olmaz.

| Başlangıç indeksi | t80 | t60 | t40 | t20 |
| --- | ---: | ---: | ---: | ---: |
| İki durum düzeltmesinin kosinüsü | 0,723 | 0,794 | 0,876 | 0,981 |

`τ=0,1`, tutma %95, `λ=1`. Her satırda iki `h δ/(1−s)` vektörü tüm XYZ koordinatları üzerinden karşılaştırıldı. İki CPU çalıştırmasında aynı sayılar elde edildi. Önerileri uygulayıp sınıflandırma yapmadık. Tek izden ideal adım seçilemez. Bu ölçüm FM eğitimi veya doğruluk karşılaştırması içermiyor.

`shapenet_flow_20261226.md` içindeki doğrulanmış ortam ve pakette yeniden çalıştırma komutu

```bash
.cache/shapenet/bin/python -B -m knowledge.evidence.flow_matching_20261226.endpoint_check .cache/shapenet_c
```

## 7 · Hazır ağırlıkla başlama kararı

**[User report/Inference]** Eğitim maliyeti nedeniyle öncelik indirilebilir ve göreve uygun önsel. [Hui vd., §4 ve Ek B](https://arxiv.org/pdf/2502.12456#page=17) koşulsuz model için dört A100 ile yaklaşık dört gün, 600.000 güncelleme ve 256 örnekli gruplar bildiriyor. Bu onların eğitim hesabı. Bizim asgari maliyetimiz bilinmiyor. PVCNN tabanlı üretim modeli ve kısmi bulutu kodlayan tamamlama modeli farklı. [NVIDIA projesi](https://research.nvidia.com/labs/genair/not-so-ot-flow/index.html), [yazarın listesi](https://edward1997104.github.io/khhui/publications.html), [ICLR kaydı](https://proceedings.iclr.cc/paper_files/paper/2025/hash/f4dcb743e41af10d860562367a564bcd-Abstract-Conference.html), GitHub ve Hugging Face aramalarında bu OT akışına ait hazır ağırlık doğrulanmadı. Yazarın PVD, LION ve DiT-3D depolarında atıf yapılan ağırlıklar başka modeller için.

**[Code/Paper] WFM için önemli ayrıntı.** [Makaledeki ModelNet40 modeli](https://arxiv.org/pdf/2411.00698#page=20) sınıf koşullu. Güncel kodun [varsayılan ayarında](https://github.com/DoronHav/WassersteinFlowMatching/blob/9a90030ca739d892c2973bbcdfc9fbaced974154/src/wassersteinflowmatching/wasserstein/DefaultConfig.py#L17-L20) `p_uncond=0.1` var. [Eğitim yolu](https://github.com/DoronHav/WassersteinFlowMatching/blob/9a90030ca739d892c2973bbcdfc9fbaced974154/src/wassersteinflowmatching/wasserstein/WassersteinFlowMatching.py#L348-L357) bazı sınıfları gizleyebiliyor. Bu, makaledeki ağırlığın bu şekilde eğitildiğini göstermiyor. [Örnekleyici](https://github.com/DoronHav/WassersteinFlowMatching/blob/9a90030ca739d892c2973bbcdfc9fbaced974154/src/wassersteinflowmatching/wasserstein/WassersteinFlowMatching.py#L596-L683) ayrık sınıf verilmezse rastgele sınıf seçebiliyor. Etiketsiz kullanım için eğitilmiş boş koşulu ve gerçek ağ çağrısını doğrula. Kodda saat 1'den 0'a iniyor. Bizim `s = 1−t` ve hız işareti dönüşümü gerekiyor. Orta nokta çözücüsü her adımda tek kol için iki, iki kollu yönlendirmede dört hız değerlendirmesi kullanıyor.

**[Code/Open]** [Örnek defter](https://github.com/DoronHav/WassersteinFlowMatching/blob/9a90030ca739d892c2973bbcdfc9fbaced974154/tutorials/tutorial_point_cloud_wfm.ipynb) ShapeNet uçak verisinden eğitim gösteriyor. Sekiz açık dalın dosya adlarında, [GitHub sürümlerinde](https://github.com/DoronHav/WassersteinFlowMatching/releases) ve Hugging Face model aramalarında ModelNet40 ağırlığı doğrulanmadı. 26 Aralık 2026 kontrolü kamuya açık dağıtımla sınırlı. Yazarlarla iletişime geçilmedi.

**[Run/Inference]** Hui'nin üç uzmanı içinde [ShapeNet-C aday etiketleri](evidence/shapenet_20261226/label_candidates.csv), ModelNet40 ve [ScanObjectNN](evidence/scan_origin_audit_20261202/audit.py#L20) arasında ortak kategori sandalye. ShapeNet-C etiket 14 için 1.317/10.261, ModelNet40 etiket 8 için 100/2.468, ScanObjectNN etiket 4 için 78/581. İkinci ve üçüncü dizilerin etiket sıraları özgün test H5'leriyle aynı. ShapeNet aday eşlemesi ve eğitim CAD çakışması açık.

**[Open]** Hui'nin sandalye modeline erişirsek aynı modeli sınıf bilgisi vermeden tüm girdilerde sabit tut. Sandalye geri çağırmasını, diğer sınıfların yanlışlıkla sandalyeye dönüşme oranını ve tüm sınıflarda doğruluğu ölç. Gerçek sınıfla uzman seçmek bilgi sızıntısı yaratır. WFM için doğrulanmış boş koşul mevcutsa ModelNet40-C'de öncelik ver. Sadece sınıf koşulu varsa dondurulmuş ağın tahminini kullanmak ayrı bir deneydir ve ilk yanlışı güçlendirebilir. Her iki model de erişilemezse önce mevcut ε ağıyla A ve B'nin ek maliyetini ve faydasını ölç. Ardından temiz ModelNet40 üzerinde sınıfsız küçük bir FM pilotunu değerlendir. Bu kayıt tam eğitimi başlatmıyor.

## 8 · WFM deposu ve ince ayar kararı

**[Code/Run, 26 Aralık 2026]** [DoronHav/WassersteinFlowMatching](https://github.com/DoronHav/WassersteinFlowMatching/tree/9a90030ca739d892c2973bbcdfc9fbaced974154) yerelde `projects/WassersteinFlowMatching` altında tam klonlandı. `git fsck --full --no-dangling` geçti. Sekiz uzak dal, 107 erişilebilir commit, bu geçmişe dahil 16 çekme isteği ucu ve 364 farklı dosya içeriği denetlendi. Git LFS işaretçisi, etiket veya [GitHub sürümü](https://github.com/DoronHav/WassersteinFlowMatching/releases) yok. `dist/` içindeki üç pakette eğitimli ağırlık bulunmadı. Kod, açıklamalar, notebook kaynakları ve açık bağlantılarda ShapeNet veya ModelNet40 için WFM parametre dosyası ya da indirme adresi doğrulanmadı. Bu sonuç yazarların özel olarak sakladığı veya başka yerde dağıttığı dosyaları kapsamaz.

**[Code]** [Nokta bulutu defterinin](https://github.com/DoronHav/WassersteinFlowMatching/blob/9a90030ca739d892c2973bbcdfc9fbaced974154/tutorials/tutorial_point_cloud_wfm.ipynb) üç sürümü de uçak şekillerini okuyor ve 500.000 güncelleme istiyor. `sample_weights` [üretilen nokta ağırlıkları](https://github.com/DoronHav/WassersteinFlowMatching/blob/9a90030ca739d892c2973bbcdfc9fbaced974154/src/wassersteinflowmatching/wasserstein/WassersteinFlowMatching.py#L685-L690). Paylaşılan defterin `warmup_steps` argümanı mevcut [train imzasında](https://github.com/DoronHav/WassersteinFlowMatching/blob/9a90030ca739d892c2973bbcdfc9fbaced974154/src/wassersteinflowmatching/wasserstein/WassersteinFlowMatching.py#L397-L408) yok.

**[Inference] Karar sırası.** Uyumlu bir ağırlık olmadan ince ayar yapılamaz. Eğitim gerekirse küçük bir koşulsuz ModelNet40 modeli sıfırdan eğitim koludur. Ağırlık sağlanırsa önce eğitim nesneleri, koordinat ölçeği, mimari ve sınıfsız çalışma yolu doğrulanır. Kaynak doğrulamasında dondurulmuş ağı SCD kapalı ve açık ölç. İyi çalışıyorsa ağırlıkları koru. Kaynak uyumsuzluğu görülürse şu ince ayarı sınamak mümkün.

1. ModelNet40 eğitim nesnelerinden kimlik bazında doğrulama ayır. Temiz kaynak bulutları ve gürültü arasında [özgün OT eşlemesini ve hız kaybını](https://github.com/DoronHav/WassersteinFlowMatching/blob/9a90030ca739d892c2973bbcdfc9fbaced974154/src/wassersteinflowmatching/wasserstein/WassersteinFlowMatching.py#L330-L379) koru. Sınıf koşullu ağırlıkta, mimariyi koruyarak boş koşulun eğitildiğini ve çıktısının çalıştığını doğrula. Koşulu API'de atlamak yeterli olmayabilir.
2. [Yükleyici](https://github.com/DoronHav/WassersteinFlowMatching/blob/9a90030ca739d892c2973bbcdfc9fbaced974154/src/wassersteinflowmatching/wasserstein/WassersteinFlowMatching.py#L489-L510) güvenilir dosyadan parametreleri alır. Kurduğu geçici eğitim durumunun öğrenme oranı 1. [Eğitim döngüsü](https://github.com/DoronHav/WassersteinFlowMatching/blob/9a90030ca739d892c2973bbcdfc9fbaced974154/src/wassersteinflowmatching/wasserstein/WassersteinFlowMatching.py#L428-L446) `saved_state` verilmezse yeni parametreler başlatır. Düşük öğrenme oranlı yeni Adam durumunu yüklenen parametrelerle kurup `saved_state` olarak aktar. İlk güncellemeden önce aynı girdi ve zamanda hız çıktısını dondurulmuş kopyayla eşleştir.
3. Aynı başlangıç ve SCD zamanlarıyla kaynak doğrulamasında ince ayarlı ve donmuş modelleri karşılaştır. Eğitimde tutulmayan bozulmalarda fayda yoksa veya temiz kayıp artıyorsa donmuş modeli koru. Testte ağlar sabit kalır. SCD yalnız o nesnenin hızını değiştirir. ModelNet40-C test çiftleri çevrimdışı eğitime girmez.

**[Open]** Kontrol statik kod ve dosya denetimidir. WFM eğitilmedi, herhangi bir checkpoint yüklenmedi.

## 9 · CloudFixer ağırlıklarını hız ağına aktarma

**[Code/Run/Inference, 26 Aralık 2026]** İlk deneme için **CloudFixer XYZ ağının tüm ModelNet40 ağırlıklarını yükleyip son iki bloğu, son LayerNorm'u ve çıkışı güncellemeyi** öneriyoruz. Önce tamamen donmuş karşılığı ölç. Bölüm 5'teki rastgele başlangıç aynı mimaride kontrol olarak kalsın. Bu güncelleme [eğitim kaynağı denetimini](cloudfixer_denoiser_transfer_audit_20261112.md) tamamlıyor. CloudFixer'dan bir WFM modeline doğrudan ağırlık aktarımı yapılmadı.

### Hangi katmanlar hazır?

**[Paper/Code]** [CloudFixer §5.1](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/04603.pdf#page=8) ve [kurucu](https://github.com/shimazing/CloudFixer/blob/f043e24414fcf4165fdc892abff21215c9989141/diffusion/build_model.py#L7-L23). [Point-E türevi base40M-uncond](https://github.com/shimazing/CloudFixer/blob/f043e24414fcf4165fdc892abff21215c9989141/diffusion/transformer.py#L41-L51) XYZ girişi ve XYZ gürültü hedefi kullanıyor. Sınıf, metin ve görüntü koşulu yok. Özellikler her nokta için 12 blokta oluşuyor. Bağımsız bir sınıflandırma kodlayıcısı yok.

| Bileşen | İşlem | Ağ parametresi |
|---|---|---:|
| Giriş | `[B,N,3] → [B,N,512]`, her nokta bir token | 2.048 |
| Zaman | 512 sinüzoidal bileşen, 512 → 2.048 → 512 GELU MLP, başa bir token | 2.099.712 |
| Giriş LayerNorm | `[B,N+1,512]` | 1.024 |
| 12 Transformer bloğu | İki artık bağlantı, her dalda önce LayerNorm. Global self-attention 8 × 64, birleşik QKV 512 → 1.536, çıkış 512 → 512. GELU MLP 512 → 2.048 → 512 | 37.828.608 |
| Son LayerNorm | Sonrasında zaman tokenı ayrılır | 1.024 |
| Çıkış | 512 → 3, her noktada ε tahmini | 1.539 |
| **Toplam** | **Yalnız `dynamics`, sabit gürültü çizelgesi hariç** | **39.933.955** |

[Bloklar ve ileri geçiş](https://github.com/shimazing/CloudFixer/blob/f043e24414fcf4165fdc892abff21215c9989141/diffusion/transformer.py#L149-L341) ile [zaman dönüşümü](https://github.com/shimazing/CloudFixer/blob/f043e24414fcf4165fdc892abff21215c9989141/diffusion/diffusion.py#L300-L307) kontrol edildi. Nokta sıra numarasına bağlı konum gömmesi yok. `n_ctx=1024` yazsa da dikkat işleminde gerçek boyut kullanılıyor. `phi`, `node_mask` değerini bloklara iletmiyor. Dolgu noktaları kendiliğinden gizlenmez.

### Yayınlarla uyum

**[Paper/Code/Inference]** Çalışmaların görevleri ve ölçütleri farklı. Tablo mimari uyumu gösteriyor. Ortak bir TTA başarı sıralaması çıkarmıyoruz.

| Çalışma | Örtüşme ve sınır |
|---|---|
| [Wasserstein Flow Matching, ek s. 18](https://arxiv.org/pdf/2411.00698#page=18), [kod](https://github.com/DoronHav/WassersteinFlowMatching/blob/9a90030ca739d892c2973bbcdfc9fbaced974154/src/wassersteinflowmatching/wasserstein/_utils_Transformer.py#L9-L143) | Nokta başına giriş, 512 genişlik, norm, self-attention, MLP ve üçlü çıktı. Yayında 6 blok ve 4 başlık. [Kod varsayılanı](https://github.com/DoronHav/WassersteinFlowMatching/blob/9a90030ca739d892c2973bbcdfc9fbaced974154/src/wassersteinflowmatching/wasserstein/DefaultConfig.py#L18-L26) MLP iç genişliği 512. LeakyReLU, her blokta eklenen zaman ve isteğe bağlı etiket. Tam ağırlık eşleşmesi yok. OT eşleştirmesini CloudFixer gövdesi üzerinde ayrıca sınamak mümkün. |
| [Point-MF, s. 11](https://arxiv.org/pdf/2604.24586v2#page=11) ve [Ek Şekil S1](https://arxiv.org/pdf/2604.24586v2#page=24) | Doğrudan XYZ tokenları, 12 blok, 512 genişlik ve 8 başlık ortak. Tek görüntüden 3B yeniden oluşturma için Mean Flow, aralığın ortalama hızını öğreniyor. Görüntüye çapraz dikkat, aralık koşulu ve AdaLN-Zero gibi ek bileşenleri var. Boyut eşleşmesi doğrudan yüklenebilirlik sağlamıyor. |
| [Hui vd., Ek B](https://arxiv.org/pdf/2502.12456#page=17) ve [MFM-Point, s. 13](https://arxiv.org/pdf/2511.20041#page=13) | İlki PVCNN, ikincisi her ölçekte ayrı PVCNN kullanıyor. Transformer gövdesi doğrudan taşınamaz. |
| [TokenFlow, s. 6](https://arxiv.org/pdf/2610.27418#page=6) | Transformer gizil tokenlarda çalışıyor. XYZ alanında MLP, uyarlamalı normalizasyon ve çapraz dikkat var. Nokta başına gizli durumların işlevi farklı. |

### Çıkışı koruyan dönüşüm ve sınama

**[Inference]** Doğrusal yolda `z=(1−s)A+sX`. Kontrol için gerçek gürültü tablosundan `s=α/(α+σ)` al. Ağ girişini `x_t=(α+σ)z` olarak ölçekle. [Mevcut XYZ adımının](flow_matching_20261226.md#10--mevcut-xyz-zinciriyle-matematiksel-bağ) hız karşılığı `v=(z−εθ(x_t,t))/s` olur. Zamanı ters çevirip doğrudan `1−s` vermek genellikle yanlış gürültü seviyesini seçer. `s=0` tanımsız ve küçük `s` tahmin hatasını büyütür. İlk kısa yol deneyini doğrulanmış ara zamanlarda tut.

**[Inference]** Aynı uç çifti için `v−(X−A)=(A−εθ)/s`. Dolayısıyla hız kaybı `||εθ−A||²/s²` olur. [Kayıp ağırlıkları](https://diffusionflow.github.io/) ve zaman örneklemesi açıkça raporlanmalı. Bu değişken dönüşümü, bağımsız Gauss eşleştirmesi ve aynı eğitim çiftleriyle yeni bir taşıma yolu öğrenildiğini göstermez. OT ile eşleştirme değişirse hedef çiftler de değişir.

**[Run]** [CPU denetimi](evidence/flow_matching_20261226/cloudfixer_velocity.py) ve [tek tek sonuçlar](evidence/flow_matching_20261226/cloudfixer_velocity.json). Yazar kodu `f043e24`, [sabitlenmiş ModelNet40 ağırlığı](../cfgs/cloudfixer_transfer_assets.json), yalnız ağırlıkları yükleyen okuyucu ve `strict=True`. `verify_gamma` yayınlanan EMA çizelgesini doğruladı. Tohum 20261226. İki bağımsız süreç aynı JSON'u üretti.

- Sentetik XYZ ve Gauss gürültüsü, B1, 1.024 veya 2.048 nokta, 80→70, 40→30 ve 250→240. Yönlendirme kapalı. Tek Euler adımını özgün koordinatlara döndürünce en büyük mutlak fark 5,01 × 10⁻⁶. 250→240 kontrolündeki hız kaybından son iki blok, son LayerNorm ve çıkıştaki 28 tensörün her birine sonlu ve sıfırdan farklı gradyan ulaştı. 6.307.331 parametre açık (%15,79), kalanlar kapalı. Optimizasyon adımı yapılmadı.
- Ayrı kontrol, 1.024 sentetik nokta ve 80. zaman. 12 blokta girişlerin gerçek ara değerlerini yakaladık. CloudFixer QKV ağırlıklarını başlık içi sıralamadan PyTorch sırasına çevirdik. İlk bağımsız rastgele token denemesinde sabit 10⁻⁵ mutlak eşik aşılmıştı. Son kontrolde mutlak ve ölçeğe göre bağıl hatayı birlikte kaydettik. Sekiz başlıkta en büyük mutlak fark 0,00122, en büyük bağıl L2 farkı 1,18 × 10⁻⁶ altında. Aynı ağırlıkları dört başlığa bölünce en küçük bağıl fark %2,22 üzerinde. Bu ölçüm başlık sayısını yalıtıyor. WFM'nin gerçek ağırlıklarını ve sınıflandırma başarısını ölçmüyor.

Proje kökünde Python 3.11+, PyTorch ve NumPy ile tekrarlama komutu aşağıda. İlk argüman temiz yazar klonu, ikincisi yayımlanan ModelNet40 dosyası.

```bash
python -B -m knowledge.evidence.flow_matching_20261226.cloudfixer_velocity \
  "$CLOUDFIXER_ROOT" "$MODELNET40_XYZ_WEIGHTS"
```

**[Open]** Temiz ModelNet40 eğitim kaynağında önce donmuş dönüştürülmüş ağı, sonra son iki blok ve çıkış ince ayarını ölç. Rastgele başlangıçta aynı mimarinin tümünü eğit. Ön eğitim maliyetini ayrı göster. Aynı veri, zaman, çağrı bütçesi ve SCD kuralında doğruluğu, temizde kaybı ve gecikmeyi karşılaştır. SCD kapalı kolu da tut. Eski ağırlıkların eğitimde görmüş olabileceği kaynak nesneleri yalnız geliştirme kanıtı say. [Yazarın temiz test verisini model seçiminde kullanma olasılığı](cloudfixer_denoiser_transfer_audit_20261112.md) sürüyor. Eğitim geçmişi belgelenmiş ayrı bir kol olmadan testten tam bağımsızlık iddiası kurma. Testte çıkarıcı ve sınıflandırıcı donmuş kalır.
