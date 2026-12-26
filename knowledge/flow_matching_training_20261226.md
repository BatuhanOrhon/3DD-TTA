# CloudFixer ile hız eğitimi ve dönüş düzeltmesi

**26 Aralık 2026 · [Mimari ve yükleme](flow_matching_guidance_20261226.md#9--cloudfixer-ağırlıklarını-hız-ağına-aktarma) · [Önceki literatür](flow_matching_20261226.md) · [Tez referansı](current_baseline.md)**

**[User report/Run/Open, 26 Aralık 2026] Güncel karar.** [Tek eğitim adayı ve doğrulama](flow_matching_pilot_20261226.md) · [Ayrı literatür taraması](tta_augmentation_20261226.md). Aşağıdaki bağımsız Gauss önceliği donmuş denetim için korunuyor. Tek uzun ince ayar bütçesinde önce temiz, gürültülü, eğik ve birleşik çiftleri içeren bir modeli değerlendir. Bu notun 40 nesnelik ölçümleri geliştirme verisidir.

**[User report/Inference]** Amaç, sınıf etiketini girdi olarak almayan bir XYZ modeline hız öğretmek ve tek nesnedeki dönme hatasını açısal hızla düzeltebilmek. Öncelik, temiz kaynaktan her güncellemede üretilen bağımsız Gauss çifti ve ayrı bir rijit dönüş deneyi. İlkinde gözlemle bağ testte proksimal SCD üzerinden kurulur. İkincisinde eğitimde yapay dönüş bilgisi kullanılır. Bu iki bilgi koşulunu ayrı raporla.

**[Paper/Inference, 26 Aralık 2026]** [Difüzyonsuz TTA ve bozulma şiddetiyle eğitim](tta_training_20261226.md). Bağımsız Gauss, hazır ε ağını sınamak için ilk kontrol olarak kalıyor. Farklı şiddetlerde eğitim nesnesinden üretilen `Y` ile temiz `X` çiftini ayrı bir onarım deneyi olarak ekle. Nokta eşliği varken hız hedefi `X−Y`. Resmî test nesnelerinin daha hafif sürümlerini eğitimde kullanma.

## Eğitim örneği nasıl oluşturulur?

**[Code]** [CloudFixer'ın ModelNet40 eğitim komutu](https://github.com/shimazing/CloudFixer/blob/f043e24414fcf4165fdc892abff21215c9989141/scripts/train_dm.sh#L9-L34), [veri yükleyici](https://github.com/shimazing/CloudFixer/blob/f043e24414fcf4165fdc892abff21215c9989141/datasets/dataloader.py#L307-L316) ve [Gauss yolu](https://github.com/shimazing/CloudFixer/blob/f043e24414fcf4165fdc892abff21215c9989141/diffusion/diffusion.py#L486-L505) incelendi.

1. ModelNet40'ın beş temiz eğitim dosyasındaki 9.840 nesneyi kullan. [Önceki bölüm planını](flow_matching_guidance_20261226.md#5--eğitim-ve-sınama-sırası) CAD kimliğiyle uygula. Ayrılan doğrulama nesnelerinden üretilen bütün türevler doğrulamada kalır. Bu nottaki 40 nesne geliştirmede kullanıldı. Ön eğitim bunları görmüş olabilir. [CloudFixer'ın model seçimi geçmişini](cloudfixer_denoiser_transfer_audit_20261112.md) açıkla. Resmî bozulma paketlerindeki test nesneleri ve temiz eşleri eğitim ya da seçim verisi olmasın.
2. Her 2.048 × 3 buluttan XYZ merkezini çıkar, merkezlenmiş tüm bileşenlerin [tek standart sapmasına böl](https://github.com/shimazing/CloudFixer/blob/f043e24414fcf4165fdc892abff21215c9989141/utils/pc_utils.py#L574-L584). Yazarın [eksen dönüşünü](https://github.com/shimazing/CloudFixer/blob/f043e24414fcf4165fdc892abff21215c9989141/utils/pc_utils.py#L345-L350) uygula. Varsayılan eğitim okuyucusu [Z etrafında rastgele dönüş](https://github.com/shimazing/CloudFixer/blob/f043e24414fcf4165fdc892abff21215c9989141/datasets/dataloader.py#L40-L52) kullanıyor. Eğitim komutunda jitter kapalı. [Sınıf dengeli örnekleme](https://github.com/shimazing/CloudFixer/blob/f043e24414fcf4165fdc892abff21215c9989141/train_dm.py#L184-L203) sınıfı ağa vermeyi gerektirmiyor.
3. Her gösterimde temiz hedef `X` ile aynı boyutta yeni `A ∼ N(0,I)` üret. İlk deneyde satırları bağımsız eşleştir. Her nesneye bir zaman, tüm noktalarına aynı zaman düşer. Doğrusal [koşullu hız hedefi](https://arxiv.org/abs/2210.02747) `V* = X − A`, ara konum `Z_s = (1−s)A+sX`. Eğitim örneği `(Z_s, s, V*)` çevrimiçi hesaplanır. Tüm yolun çalıştırılması veya bozuk dosyalar kaydedilmesi gerekmez.
4. Doğrudan hız ağı için `s ∼ U(0,1)` bir başlangıç seçeneği. Eski ε ağı korunuyorsa [zaman tablosu ve dönüşüm](flow_matching_guidance_20261226.md#çıkışı-koruyan-dönüşüm-ve-sınama) gerekli. Pilot için kullanılacak ara zamanların gerçek `k` indekslerinden örnekle. `t=k/500`, `s=α/(α+σ)`. Önce `(α+σ)Z_s` ve özgün `t` ile ε tahmini al. `v=(Z_s−ε)/s` hesapla. Mevcut yolun dışına genelleme iddiası kurma. Eşit olasılıklı k ve eşit olasılıklı s farklı ağırlıklar verir.
5. Geçerli koordinatlarda ortalama `||v−V*||²` kaybı kullan. Bağımsız çift ve eski parametrelemeyle bu tam olarak `||ε−A||²/s²`. `s→0` bölgesi hassastır. Dönüşümü uygulamak tek başına yeni bir önsel öğrenildiğini göstermez. Donmuş kontrol, aynı örneklerle son iki blok ve çıkışın ince ayarı, ardından ayrı eşleme deneyi. Eğitim dışında ağlar sabit. Test gözlemi `Y` için kısa yola `s₀Y` veya `s₀Y+(1−s₀)A` ile girme kararını kaynak doğrulamada karşılaştır.

## Noktaların eşleştirilmesi

| Birincil kaynak | Eğitim çifti | Tez için karşılığı |
|---|---|---|
| [Haviv vd., WFM s. 18, 20–21](https://arxiv.org/pdf/2411.00698#page=20) | ModelNet deneyinde standart Gauss, sınıf koşullu 1.000 noktalı üretim, nesneler arası toplu eşleme kapalı. [Nokta eşlemesi](https://arxiv.org/pdf/2411.00698#page=18) entropik taşıma ve yuvarlama kullanabiliyor. | Bulut içi nokta atamasını farklı nesnelerin eşlenmesinden ayır. ModelNet deneyini koşulsuz model sayma. |
| [Hui vd., ICLR 2025 §3.3–3.4](https://arxiv.org/html/2502.12456v1) | Yoğun Gauss ve yüzey kümelerinde atama önceden hazırlanıyor. Eşli alt örnekleme sonrası `Aβ=√(1−β)A_OT+√β B`, `B` bağımsız Gauss. | [Tablo 1](https://arxiv.org/pdf/2502.12456#page=10) sandalye üretiminde β≈0,2'yi destekliyor. TTA için doğrulanmış değer yok. Bizde hazır 2.048 noktalı H5 var. Aynı nokta sayısında tam atama bu yöntemin sadeleştirilmiş bir kontrolüdür. |
| [UBone3D, Denklem 2 ve 6](https://arxiv.org/pdf/2609.11506#page=7) | Gauss → temiz şekil, kısmi ultrason ölçümü ayrı koşul. | Temiz önseli ve eğitimde eşli bozuk ölçüm gören koşullu modeli ayır. İkinci yaklaşım için kaynak eğitim nesnesinden sentetik gözlem üretilebilir. |
| [MFM-Point, Algoritma 1](https://arxiv.org/pdf/2511.20041#page=4) | Çok ölçekli eğitimde çözünürlükler arasında ilişkili gürültü ve alt örnekleme. | Birden fazla çözünürlük gerekmeyen ilk kontrol için bu karmaşıklığı ertele. |

**[Run] Donmuş başlangıç kontrolü.** [Kod](evidence/flow_matching_20261226/coupling_probe.py) ve [240 eşli ölçüm](evidence/flow_matching_20261226/coupling_probe.csv). Aşağıdaki sayılar 40 nesnenin eşit ağırlıklı ortalaması. Enerji `E=mean((X−A)²)`, girdi ölçeği ε ağına giren `αX+σA` dizisinin standart sapması. Hata `M=mean((v−V*)²)`. Son sütun nesne başına `M/E` ortalaması. M/E = 1, sıfır hız tahmininin hata düzeyidir. Bu oran sınıflandırma başarısı veya üretilen şeklin kalitesi değildir.

| k, s | Eşleme | E | Girdi ölçeği | M | Ortalama M/E |
|---|---|---:|---:|---:|---:|
| 80 · 0,813 | Bağımsız | 1,994 | 1,000 | 1,031 | 0,517 |
| 80 · 0,813 | Tam OT | 0,286 | 1,173 | 0,808 | 3,534 |
| 80 · 0,813 | Hibrit | 0,468 | 1,156 | 0,801 | 1,838 |
| 250 · 0,531 | Bağımsız | 1,994 | 1,001 | 1,568 | 0,787 |
| 250 · 0,531 | Tam OT | 0,286 | 1,360 | 0,274 | 1,222 |
| 250 · 0,531 | Hibrit | 0,468 | 1,326 | 0,371 | 0,856 |

**[Inference]** Aynı Gauss kümesi içindeki bire bir atama yolu kısaltıyor. Aynı zamanda `αX+σA` varyansına `2ασ cov(X,A)` terimi ekleniyor. Başlangıç modeli bağımsız gürültüyle eğitilmiş. Daha düşük mutlak hata, hedef büyüklüğü de değiştiği için tek başına daha iyi uyum kanıtı vermiyor. İlk ince ayarda bağımsız eşleme, sonraki kontrollü karşılaştırmada hibrit ve tam OT öneriyoruz. `k=250` orta bölgeyi sınar, mevcut 80 başlangıçlı yolun parçası değildir. Testte gerçek temiz hedefe karşı OT hesaplanamaz.

## Açısal hızla dönüş düzeltme

**[Paper/Inference]** [Riemannian Flow Matching](https://arxiv.org/abs/2302.03660) eğri uzaylarda hız öğrenme temelini, [Equivariant Flow Matching for Point Cloud Assembly, s. 5–6](https://arxiv.org/pdf/2505.21539#page=6) rijit pozda logaritma ve üstel haritayla ilerlemeyi gösteriyor. [Flow6D, s. 4](https://arxiv.org/pdf/2606.23293#page=4) pozda artık dönüş tahmin ediyor. Bu yayınlar sınıflandırma TTA sonucu sağlamıyor.

**[User report/Inference]** Yönü bilinen temiz eğitim bulutunu kullan. İlk deneyde yalnız eğimi öğren. X ve Y eksenlerinde küçük dönüşler, sıfır dönüş ve yönü koruyan gürültülü örnekler ekle. Z çevresinde serbest dönüş veri artırımı, yatay yönü belirsiz bırakır. Z düzeltmesi için güvenilir ortak yönü olan nesneleri ayrı değerlendir. Tam simetride veya güvensiz tahminde gereksiz hareketi bastır. [ModelNet40-C üreticisi](https://github.com/jiachens/ModelNet40-C/blob/fad786c430c007cfbb7b4fe90ed1c9873d960921/data/generate_c.py#L17-L31) üç eksende dönüşleri birleştirir. Aşağıdaki tek eksenli tanı testi bu kıyasın yerine geçmez.

**Sütun vektörüyle eğitim tarifi.** Merkez çıkarıldıktan sonra `Y=R X`, `R=Exp([r]×)`. `u∈[0,1]` için `P_u=Exp((1−u)[r]×)X`. Poz hedefi `ω*=−r` radyan / birim zaman. Her noktanın rijit hızı `ω×p_i`, sonlu adımı `p_i'=Exp(h[ω]×)p_i`. Bu ifade her noktaya aynı dönüşü uygulayarak uzaklıkları korur. Satır vektöründe matrisi sağdan transpoze ederek uygula. Örnekte +15° eğimi birim sürede geri almak için −15°/birim zaman gerekir. Ortak açıyı her küçük adımda yeniden eklemek aşırı düzeltir. Gürültüyü temizlemeyi ve pozu aynı anda öğrenirken tek bir yer değiştirmeyi iki kere hedefleme.

**[Inference/Open]** İlk karşılaştırmada temiz şekle yakın XYZ özelliklerini zaman tokenını ayırarak havuzla. Küçük bir başlıkla her bulut için üç bileşenli açısal hız öngör. Poz zamanını ve XYZ gürültü zamanını ayır. Önce ayrı bir poz adımı dene. Birleştirilirse yerel hızdaki küresel dönüş bileşenini çıkar veya temizleme ile pozu sıralı uygula. [Var olan XYZ zincirindeki gibi](../cloudfixer_diffusion.py#L145-L161) SCD referansını aynı koordinat sistemine döndür. Aksi halde SCD nesneyi yanlış yönüne geri çekebilir. Döndürülmüş hedefleri yalnız eğitim kimliklerinden oluştur. Dönüş bilgisi üretilen bir gözetim sinyalidir. Testte açı, sınıf, bozulma adı veya temiz eş kullanılmaz.

**[Run] Mevcut ağda dönüş bilgisi.** [Kod](evidence/flow_matching_20261226/angular_probe.py) ve [120 ölçüm](evidence/flow_matching_20261226/angular_probe.csv). Aynı 40 nesneye yazarın sabit eksen dönüşünden sonra ek rastgele Z döndürmesi uygulamadan temiz veya tek eksende ±15° verdik. `k=80` ve sıfır ek Gauss ile tek temiz uç tahmini `q` aldık. Merkezli gözlem `Y` için `q−Y` farkını en küçük karelerle `ω×Y` biçimine yansıttık, bir defa üstel haritayı uyguladık. Bu yalnızca donmuş ağdaki mevcut işareti ölçer. Bilinen dönme hızıyla işaret ve ters dönüş her nesnede ayrıca kontrol edildi.

| Girdi | Önce | Sonra, ortalama açısal hata | Başlangıca göre hata azaldı |
|---|---:|---:|---:|
| Temiz | 0° | 0,173° | 0/40 |
| X çevresinde eğim | 15° | 13,883° | 40/40 |
| Z çevresinde dönüş | 15° | 15,015° | 16/40 |

**[Inference/Open]** X düzeltme sinyali küçük ama tutarlı. Z'de işe yarayan bir ortalama düzeltme gözlenmedi. Bu farkın tek nedeninin veri artırımı olduğu gösterilmedi. Pilotun sonraki kontrolünde açı başlığı kapalı, doğrudan açı regresyonu, açısal FM ve mevcut PCA önerisini aynı kaynak nesnelerinde karşılaştır. Dönme geodezik hatası, simetriler, temiz sürüklenme, yeni sınıflandırma hataları, düzeltilen kararlar ve süre birlikte raporlanmalı. Çoklu adım aynı bütçede tek regresyonu geçmiyorsa ek maliyeti savunma.

## Denetim kaydı

**[Code/Run]** Keşif amaçlı CPU deneyi. [Kimliği sabit eğitim arşivi](dgcnn_gate_20261220.md#modelnet40-eğitim-örneklemi), [önceki okuyucu](evidence/dgcnn_gate_20261220/modelnet_train.py), [CloudFixer ağırlıkları](../cfgs/cloudfixer_transfer_assets.json) ve [yükleyici](evidence/flow_matching_20261226/cloudfixer_velocity.py) kullanıldı. Yazar kodu `f043e24`. Önceki 16 ve 80 nesnelik paneller hariç. Python 3.11.17, PyTorch 2.16.0, NumPy 2.4.6, SciPy 1.17.1 ve h5py 3.16.0. 20261226 ile her sınıftan bir eğitim nesnesi seçildi. Eşlemede nesne başına tohum 20261226 + eğitim sırası, bir gürültü çekimi. Tam atama kareli Öklid maliyetli, 2.048 × 2.048. Dönüş denetiminde her eksende 20 pozitif, 20 negatif örnek. Her iki çalışmada B1 ve dört CPU iş parçacığı. Model güncellenmedi, test dizileri okunmadı ve sınıflandırma çalıştırılmadı.

Proje kökünden komutlar aşağıda. `PANEL` ve `ANGLES` yeni çıktı yollarıdır. `CF` temiz yazar klonu, `WEIGHTS` ModelNet40 dosyası ve `TRAIN_ZIP` özgün H5 eğitim arşividir. Mevcut okuyucu Open3D'yi içe aktarıyor.

```bash
python -B -m knowledge.evidence.flow_matching_20261226.coupling_probe "$CF" "$WEIGHTS" "$TRAIN_ZIP" > "$PANEL"
python -B -m knowledge.evidence.flow_matching_20261226.angular_probe "$CF" "$WEIGHTS" "$TRAIN_ZIP" "$PANEL" > "$ANGLES"
```
