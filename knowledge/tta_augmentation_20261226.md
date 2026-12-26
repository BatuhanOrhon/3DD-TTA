# 3B test zamanı uyarlaması ve veri artırma

**26 Aralık 2026** · [Yedi yöntemin kaynak ve test bilgisi](tta_training_20261226.md) · [Tek uzun eğitim için öneri ve kontroller](flow_matching_pilot_20261226.md) · [FM taraması](flow_matching_20261226.md)

**[User report]** Uzun bir ince ayar için tek fırsat olabilir. Kullanıcı, eğitimde temiz kaynak nesnelerinden bağımsız rastgele gürültü ve dönüş üretmeyi, ModelNet40-C dosyaları ve bozulma kodunu dışarıda tutmayı istiyor.

**[Inference]** Bu koşullarda eşli onarım öğrenmek bilimsel olarak savunulabilir. Gürültü ve dönüş aileleri biliniyor. Yeni nesnede aynı aile, aynı ailenin bağımsız üretimi ve yeni bozulma ailesi üç ayrı genelleme sorusu. Başarıyı her biri için ayrı göster. Eğitimin sınıf etiketi istememesi, temiz eş ve sentetik dönüş bilgisi kullandığımız gerçeğini değiştirmiyor.

## İncelemenin kapsamı

[Paper] 26 Aralık 2026 tarihli hedefli tarama 21 çalışmayı kapsıyor. arXiv, CVF, PMLR ve yazar depolarında `3D point cloud test-time adaptation augmentation`, `MATE TTT-Rot`, `corruption robustness unseen augmentation`, `point cloud denoising unseen noise`, `orientation estimation symmetry` ve `test-time adaptation model selection` sorgularını ve ilgili yayınların atıflarını izledik. Eğitimdeki dönüşümü, testte erişilen bilgiyi, bozulma örtüşmesini veya model seçimini açıklayan birincil çalışmaları aldık. Görüntü çalışmalarından yalnız deney tasarımı çıkarımı yapıyoruz. Çalışmaları ortak bir başarı sıralamasına koymadık.

## Aynı isimle anılan iki farklı kıyas

| [Paper] Kıyas | Eğitim kuralı ve sonuç | Bizim yorumumuz |
|---|---|---|
| [Sun vd., ModelNet40-C, s. 5, §5.3–5.4 ve Tablo 5](https://arxiv.org/pdf/2201.12296#page=5) | 15 tür. Benzer bozulmalarla veri artırma açıkça beyan edilirse kabul ediliyor. [Tablo 5](https://arxiv.org/pdf/2201.12296#page=8) PointCutMix-R ile eğitimi TENT ile testte uyarlamayla birleştiriyor. | Bizim ana 15 tür raporumuz bu kıyası izliyor. Eşli temiz hedefle onarım ek gözetim sağlıyor. Hangi dönüşümlerin kullanıldığını belirt. |
| [Ren vd., ModelNet-C, s. 4](https://arxiv.org/pdf/2202.03377#page=4) | 7 tür. Benzer bozulma işlemleri eğitim sırasında yasaklanıyor. | Kendi kodumuzla üretmemiz bu kuralı karşılamaya yetmez. Gürültü ve dönüşle eğitilen modeli bu sıkı protokole uygun diye sunma. |
| [Mirza vd., MATE, §3.6, s. 5 dipnot 1 ve Tablo 1](https://arxiv.org/pdf/2211.11432#page=5) | Ortak eğitimde jitter ve dönüşten, kıyasla örtüşüp avantaj sağlayabileceği için kaçınıyorlar. [Tablo 1](https://arxiv.org/pdf/2211.11432#page=6) ayrı TTT-Rot kontrolünde öğrenilen yardımcı görev dönüş tahmini. | Yazarlar olası avantajı tartışıyor. Bu dipnot, belirli bir üreticinin ezberlendiğini ölçmüyor. [Makale ve kod ayrımı](tta_training_20261226.md) saklı. |

[Code] [ModelNet40-C üreticisinin veri kaynağı](https://github.com/jiachens/ModelNet40-C/blob/fad786c430c007cfbb7b4fe90ed1c9873d960921/data/generate_c.py#L329-L348) test kimlikleri. Aynı nesnenin farklı şiddetlerini bölmek sızıntı yaratır. Birbirinden ayrık eğitim nesnelerine aynı üreticiyi uygulamak başka bir sorun yaratır. Model kıyasa özgü ipuçlarından yararlanabilir. Bu çalışmada ikisi de dışarıda.

## Kaynak eğitiminde hangi sinyal öğreniliyor?

| [Paper/Code] Kaynak | Bulgular | [Inference] Çalışmamıza etkisi |
|---|---|---|
| [Uni3D, s. 4–5](https://arxiv.org/pdf/2310.06773#page=5) ve [Uni-Adapter, Algoritma 1](https://arxiv.org/pdf/2511.15311#page=10) | [Uni3D yükleyicisinde](https://github.com/baaivision/Uni3D/blob/64e03c3c42c196e8cb5ed03857810af9fc9ac39c/data/datasets.py#L371-L379) ölçek, öteleme ve dönüş var. Uni-Adapter [testte sınıf belleği güncelliyor](https://github.com/Mehran-TAM/Uni-Adapter/blob/cf0d8b17aefccbb8860643a24f3df050c7c2d844/Uni_Adapter.py#L195-L293). | Dönüşten etkilenmeyen sınıf temsili ile dönüşün tersini kestiren başlık farklı hedefler öğrenir. Uni-Adapter'ın kazancı, eşli onarımın veya ek bozulma eğitiminin etkisini ölçmüyor. |
| [Point-DAE, s. 1, 4, 8–9, Tablo V](https://arxiv.org/pdf/2211.06841#page=8) | 14 bozulmayı araştırıyor. Son modelin ön eğitiminde Scale, Rotate ve Drop-L benzerleri var. Jitter, Drop-G, Add-G ve Add-L saklanıyor. DGCNN ile yedi türde mCE 1,000 → 0,835. Yazarlar temiz yama konumunun modele açık olmasından doğan bilgi sızıntısını da tartışıyor. | En yakın eğitim örneği. Her test ailesinin ön eğitim ve ince ayardaki durumunu kaydet. Temiz merkez, komşular ve maskeler model girdisine girmesin. Sonuç ön eğitim ve sınıflandırmaya ait. |
| [AdaptPoint, §3.2 ve §5](https://arxiv.org/pdf/2309.10431#page=5) | Artırma zorluğunu nesneye ve sınıflandırıcının durumuna göre ayarlıyor. | Aynı koordinat gürültüsü ince bacaklı bir sandalye ile kalın yüzeyli nesnelerde farklı sonuç verir. Zorluğu nokta aralığı ve sınıf bazında denetle. |
| [Score-Based Point Cloud Denoising, s. 5–6](https://arxiv.org/pdf/2107.10981#page=5) | Birim kürede eğitim gürültüsü standart sapması yarıçapın %0,5–2'si, değerlendirmede %1–3. Yoğun bulutlardan yama örnekliyorlar. | Ölçeği ve çözünürlüğü birlikte belirt. Bu sayıları birim standart sapmalı 2.048 noktaya doğrudan taşıma. |
| [PD-Flow, ek s. 25–26, Tablo 11](https://arxiv.org/pdf/2203.05940#page=25) | Gauss ile eğitilen modeli anizotropik, tek yönlü, düzgün ve ayrık gürültülerde ayrıca test ediyor. | Yalnız yeni rastgele tohumun ötesinde farklı gürültü yasaları kullan. Çalışma normalizing flow tabanlı denoising. |
| [Poursaeed vd., §3, s. 3–4](https://arxiv.org/pdf/2008.00305#page=3) | Yapay yön değişiminden denetim üretiyor, ortak yukarı ve ön yön varsayımını belirtiyor. | Önce yukarı yönünün tutarlılığını denetle. Eğim ve yatay yönü ayrı ölç. |
| [ConDor, s. 4, 6–7](https://arxiv.org/pdf/2201.07788#page=4) | Simetri ve eksiklik nedeniyle birden fazla yön makul olabiliyor. Koordinat hatası ile yüzey uzaklığı ayrışabiliyor. | Gövdeyi doğru tutan eşdeğer dönüşü cezalandırma. Eksik veya simetrik bulutlarda gereksiz hareketi ayrıca ölç. |
| [Lipman vd., §3–4](https://arxiv.org/abs/2210.02747) ve [Equivariant Flow Matching for Point Cloud Assembly, §4.3–4.4](https://arxiv.org/pdf/2505.21539#page=5) | Koşullu yolun hızını öğrenme ve rijit hareketleri dönüş grubu üzerinde ilerletme temelleri. | Yerel nokta hareketini ortak açısal hareketten ayırabiliriz. Önerdiğimiz birleşim henüz bir TTA sonucu vermedi. |

## Test sırasında veri artırma ne zaman yararlı?

| [Paper] Çalışma | Gözlem ve sınırı |
|---|---|
| [SMART-PC, Şekil 4](https://arxiv.org/pdf/2505.19546#page=8) | ScanObjectNN çevrimiçi koşulunda B1, tek uyarlama adımı. Test sırasında rastgele dönüşle %46,42 → %47,36. [Kaynak eğitimi](https://arxiv.org/pdf/2505.19546#page=12) temiz veri ve iskelet görevini kullanıyor. |
| [Bahri vd., Şekil 3](https://arxiv.org/pdf/2411.01116#page=9) ve [ek s. 12](https://arxiv.org/pdf/2411.01116#page=12) | Ağırlık ortalaması deneyinde B128 ve tek adım. Dönüş ve yatay çevirme kaynak doğruluğunun altına inebiliyor. Farklı nokta örneklemeleri en iyi sonucu veriyor. Jitter eklemek, tek başına örnekleme çeşitliliğini geçmiyor. |
| [Vu vd., 3DV 2024](https://arxiv.org/abs/2311.13152) | Seyrek girdiden ek örnekler elde ederek test sırasında veri artırmayı inceliyor. Burada TTA kısaltmasının açılımı test-time augmentation. Ek örnek üretimiyle ağırlık güncellemeyi ayır. |
| [Sun vd., TTT, §4](https://arxiv.org/pdf/1909.13231#page=7) ve [MEMO, §3](https://arxiv.org/pdf/2110.09506#page=3) | Görüntülerde ilk çalışma yardımcı ve ana görevin gradyan uyumunu, ikincisi artırılmış görünümlerde tahmin tutarlılığını inceliyor. İlk çalışmanın kuramsal koşulları donmuş 3B girdideki SCD için otomatik geçerli olmaz. |

[Inference] Bir dönüşü sınıflandırma için tolere etmek, bir dönüşü geri almak ve testte birden fazla döndürülmüş kopyayı sınıflandırmak üç farklı deney. SMART-PC ve Bahri vd. farklı ağ, görev ve toplu işlem boyutu kullandığından bu iki sonucu tek bir etki büyüklüğüne toplama. Bizim varsayımımız, güvenilir eğim düzeltmesi sonrası yerel SCD'nin gözleme göre yeniden hizalanmasının fayda sağlayabileceği.

## Üreticiye uyumu nasıl sınayacağız?

- **[Paper]** [Mintun vd., §5 ve Tablo 1](https://arxiv.org/pdf/2102.11273#page=8) görüntülerde artırma ve bozulma benzerliğiyle başarı arasında ilişki buluyor. Farklı bozulma ailelerinde kazançlar azalıyor ve yöntem sıralaması değişebiliyor. Bu mekanizma bizim 3B modelimizde henüz ölçülmedi.
- **[Paper]** [TTAB, Zhao vd.](https://proceedings.mlr.press/v202/zhao23d.html) ve [Cygert vd., s. 1, 4](https://arxiv.org/pdf/2407.14231#page=4) uyarlamada model ve hiperparametre seçiminin sonucu etkilediğini gösteriyor. Kaynak doğrulaması, örnek sırası, bellek sıfırlama ve karar eşiği görünür olmalı.
- **[Inference]** Üretici değişince performans düşerse önce zorluğu eşleştir. Nokta sayısı, ölçek, RMS yer değiştirme, açı ve donmuş kaynak modelin hata düzeyini raporla. Yalnız daha zor bir paneldeki düşüş ezber kanıtı sayılmaz. Aynı dağılımı farklı kodla üretmek uygulama denetimidir. Gerçek genelleme için gürültü korelasyonu, eksen dağılımı veya gözlem süreci de değişmeli.
- **[Open]** [Tek eğitim tasarımındaki](flow_matching_pilot_20261226.md) saklı sınamaları model ve politika kilitlendikten sonra bir kez aç. Yalnız eğitim üreticisinde kazanç çıkarsa iddiayı o dağılımla sınırla. Doğrudan FM ve çoklu eğitim karşılaştırmaları bütçe olmadan açık kalır.
