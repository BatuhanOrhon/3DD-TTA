# XYZ ve CloudFixer karşılaştırması

**27 Aralık 2026 · Sonuç ve makale kararı**

Üreticinin sabit kamera dönüşünü kullanmayan filtreli XYZ, standart 30 adımlı CloudFixer’ı (CF30) üç panelin 15 bozulma ortalamasında geçti. Kazancın önemli kısmı Background temizliğinden geliyor. Aynı ön işlem CloudFixer’a uygulandığında dört eşli farkın da belirsizlik aralığı sıfırı içeriyor. Beş şiddetli eğitim deneyinde koşullu filtre daha basit temizleme seçeneklerinin gerisinde kaldı. İkinci yön, üreticinin kullandığı kamera açısına duyarlı. İki bileşeni de şu aşamada özgün, genel geçer birer katkı olarak sunmayı önermiyorum.

## 1. Eşit ön işlemle karşılaştırma

Bütün yüzdeler top-1 doğruluğu. Her nesne için şiddet 5’teki 15 bozulmayı eşit ağırlıkla saydık. Temiz nesneleri ayrı inceledik. İlk iki satır 120’şer geliştirme nesnesi ve DGCNN ile ölçüldü. Son iki satır aynı 64 ShapeNet-C test nesnesini, aynı 55 sınıflı Point-MAE’yi ve iki ayrı diffusion ağırlığını kullanıyor. SH, ShapeNetCore üzerinde eğitilmiş modeli, MN ise ModelNet40 üzerinde eğitilmiş modeli gösteriyor. DGCNN’de her iki veri setinde de MN kullanıldı.

İlk tabloda bütün XYZ sütunları tek yön kullanıyor. “PM” sütunu proksimal SCD ve olasılık ortalamasını birlikte içerir. “Gradyan” sütunu son adım tahminini gösteriyor. İki XYZ yoluna aynı geometrik filtreyi ekledik. Yüzey onaylı PCA, ikinci kamera görünümünden bağımsız olarak iki yolda da açık. “Kaynak + filtre” sütununda diffusion çalışmaz.

| Veri ve ağırlık | Hizalı kaynak | CF30 | Kaynak + filtre | CF30 + filtre | Gradyan + filtre | PM + filtre |
|---|---:|---:|---:|---:|---:|---:|
| ModelNet40 | %59,50 | %69,61 | %63,33 | %71,94 | %71,39 | %72,06 |
| ScanObjectNN | %72,39 | %71,39 | %77,11 | %75,44 | %75,06 | %75,28 |
| ShapeNet-C · SH | %58,65 | %62,08 | %63,96 | %65,42 | %64,27 | %63,85 |
| ShapeNet-C · MN | %58,65 | %65,83 | %63,96 | %67,81 | — | %69,17 |

Aşağıda tek yönlü filtreli PM eksi ilgili CF30 sonucu yüzde puan olarak veriliyor. Farkları yuvarlamadan önce doğru sayılarından hesapladık. Köşeli parantezler eşli %95 aralığı gösteriyor.

| Veri ve ağırlık | Standart CF30’a karşı | Aynı filtreli CF30’a karşı | Background hariç, standart CF30’a karşı |
|---|---:|---:|---:|
| ModelNet40 | +2,44 [+0,28 ile +4,67] | +0,11 [−2,06 ile +2,28] | +0,24 [−1,90 ile +2,32] |
| ScanObjectNN | +3,89 [+1,06 ile +6,56] | −0,17 [−2,89 ile +2,39] | +0,24 [−2,50 ile +2,80] |
| ShapeNet-C · SH | +1,77 [−2,81 ile +6,04] | −1,56 [−6,25 ile +2,81] | −1,34 [−6,03 ile +3,13] |
| ShapeNet-C · MN | +3,33 [−0,42 ile +7,19] | +1,35 [−2,19 ile +5,10] | +1,67 [−1,90 ile +5,47] |

**Nerede fark kaldı?** ModelNet40 ve ScanObjectNN’de aynı filtreli CF30’a karşı tek yönlü PM sırasıyla 2 doğru önde ve 3 doğru geride. ScanObjectNN’de tek başına filtreli kaynak 1.388/1.800 doğruyla hem filtreli CF30’u (1.358) hem filtreli PM’yi (1.355) geçiyor. Bu panelde diffusion uygulamanın ek değerini gösteremedik. ModelNet40’ta kaynak + filtre 1.140 doğru ile her iki uyarlamanın gerisinde.

### Eğitimde seçilen sürüm ve sonradan ayrıştırılan yöntemler

Adayları 40 ModelNet40, 45 ScanObjectNN ve ayrı 32 SHREC eğitim nesnesinde sıraladık. Ortak koşullar Background, Cutout, Occlusion, LiDAR, Distortion RBF, Gaussian ve Rotation. İlk iki paneldeki ek ters RBF bu ortalamada yok. Temiz girdi kaybını sınırlayıp en düşük alan kazancını en yükseğe çıkaran birleşik PM sürümünü önceden sabitledik. Bu seçimde kaynak tahminine geri dönüş yok. Bilinen ikinci yönü kaldırmak daha sonra yapılan bir hassasiyet kontrolü. İlk seçimi aynen raporluyoruz. “İkinci yön” sütununda bu işlem her nesnede zorunlu değil, yalnız geometrik koşul sağlandığında yapıldı.

| Veri ve ağırlık | 9 adımlı CF9 | Standart CF30 | İlk gradyanlı XYZ | Filtresiz PM | Filtreli PM | Filtreli PM + ikinci yön |
|---|---:|---:|---:|---:|---:|---:|
| ModelNet40 | %61,78 | %69,61 | %68,44 | %69,00 | %72,06 | %72,11 |
| ScanObjectNN | %66,89 | %71,39 | %70,94 | %71,00 | %75,28 | %74,61 |
| ShapeNet-C · SH | %58,44 | %62,08 | %60,52 | %59,79 | %63,85 | %64,38 |
| ShapeNet-C · MN | — | %65,83 | — | — | %69,17 | %70,10 |

MN ile ShapeNet-C’de yalnız aktarım için gerekli CF30 ve önceden sabitlenmiş yöntem hesaplandı. Boş hücreler ölçülmedi. Sonradan eksik ilk yön skorları tamamlandı. Kaynakla güven karşılaştırması sadece tanı amaçlı yapıldı ve bu adaylar arasına girmedi. Kaynak sütunu ortak hizalama sonrası tahminleri kullanır. ShapeNet-C’de hizasız doğrudan kaynak %57,60, hizalı kaynak %58,65’tir.

### En büyük kayıp ve kazanç nereden geliyor?

ShapeNetCore ağırlığıyla ilk gradyanlı XYZ 581/960, CF30 596/960 doğru verdi. Filtreyi eklemek 36 doğru kazandırdı. Bu artışın tamamı Background’da 15/64’ten 51/64’e çıkılmasından kaynaklandı. Aynı filtre CF30’u Background’da 21/64’ten 53/64’e taşıdı. Filtreye ikinci yönü de ekleyince gradyanlı XYZ 621 doğruya çıktı. Occlusion’da +2, LiDAR’da +3 ve Gaussian’da −1 doğru değişti. Başlangıçtaki farkı kapatan ana unsur filtreydi.

Filtreli tek yönlü PM’nin standart CF30’a göre Background hariç farkı ilk iki alanda yalnız +0,24’er puan. ShapeNetCore ağırlığıyla Cutout ve Distortion RBF zayıf kalıyor. Tüm türler Ek A’da. Sadece en iyi bozulma ya da her veri setindeki en iyi adayı seçerek genel sonuç üretmedik.

## 2. ShapeNet-C’ye aktarım ne gösteriyor?

64 nesne 10.261 test nesnesinin yaklaşık %0,62’sini ve 55 sınıfın 21’ini kapsıyor. 32 + 32 grupları yalnızca çalışma ve yedekleme için kullanıldı. Toplam 960 bozuk girdi 64 bağımsız nesneye karşılık geliyor. Her iki diffusion ağırlığını aynı nesne, şiddet, sınıflandırıcı, koordinat düzeni, zaman çizelgesi ve tohumla eşleştirdik. Ölçüm, düzeltme ağının eğitim alanını değiştirmeye odaklanıyor. ShapeNet sınıflandırıcısının başka bir veri setine aktarımını veya eğitim ağlarındaki CAD modellerinin bütünüyle ayrık olduğunu göstermiyor.

| Karşılaştırma | SH ağırlığıyla fark | MN ağırlığıyla fark | Avantajdaki değişim ve %95 aralık |
|---|---:|---:|---:|
| İki yönlü PM − standart CF30 | +2,29 | +4,27 | +1,98 [−0,94, +5,52] |
| Tek yönlü PM − standart CF30 | +1,77 | +3,33 | +1,56 [−1,46, +5,11] |
| Tek yönlü PM − aynı filtreli CF30 | −1,56 | +1,35 | +2,92 [−0,10, +6,56] |

MN’ye geçiş, tek yönlü PM’ye 51, standart CF30’a 36, aynı filtreli CF30’a 23 ek doğru sağladı. Tek yönlü PM ile aynı filtreli CF30 arasındaki fark MN’de 13 doğru. Modelin aktarımla kazandığı göreli avantaj için üç aralık da sıfırı içeriyor. Yeni ve sınıf dengeli bir panelde doğrulanmaya değer bir işaret var. Bu pilot tek başına daha iyi genelleme iddiasını desteklemiyor.

## 3. Üç alanda Background ve beş şiddet

**Uzaklık kuralı.** Benzersiz her noktanın 8. en yakın farklı komşusuna mesafesini hesaplıyoruz. Her mesafeyi bulut medyanına bölüyoruz. Oranı 4’ü aşan noktalar en az %2, 2’yi aşanlar en çok %10 ve tekrar oranı %10’un altındaysa oranı 2’den büyük noktaları çıkarıyoruz. Filtre diffusion öncesinde çalışıyor. Temiz referansı, gerçek sınıfı veya bozulma etiketini bu kararda kullanmıyoruz.

**Şiddete duyarlılık.** 1.024 noktaya birinci şiddette 22 gürültü noktası ekleniyor. Gerçek nesne noktalarının hiçbiri dört kat eşiğini aşmadığında, kuralı açmak için 22’den en az 21’inin bu eşiği aşması gerekiyor. Beşinci şiddette 51’den 22’si yeterli. Bu durum şiddete bağlı etkinleşme yaratıyor.

Üç gürültü örneklemesi ve 117 eğitim nesnesinde toplam nokta sayılarını topladık. Etkinleşme paydası her şiddet için 351 bulut. Gürültü ve gerçek nokta yüzdelerini kendi toplamlarına böldük. Bu tabloda sınıflandırma doğruluğu bulunmuyor.

| Şiddet veya üretim | Kural açıldı | Gürültü yakalandı | Gerçek nokta silindi | SOR2 gürültü yakaladı |
|---|---:|---:|---:|---:|
| 1 | %27,07 | %25,49 | %0,08 | %85,60 |
| 2 | %43,87 | %43,07 | %0,13 | %84,90 |
| 3 | %54,13 | %55,13 | %0,15 | %84,26 |
| 4 | %72,08 | %70,81 | %0,19 | %83,42 |
| 5 | %86,04 | %81,97 | %0,21 | %81,22 |
| Üç küme | %0,00 | %0,00 | %0,00 | %1,11 |
| Yüzeye yakın | %0,00 | %0,00 | %0,00 | %4,66 |

Üç küme ve yüzeye yakın eklemeler şiddet 5’le aynı sayıda nokta içeriyor. İlkinde merkezler küpten örneklendi. İkincisinde özgün yüzey noktaları merkez alındı. Ek noktaların eksen başına standart sapması uzun kenarın %1’i. Bunlar kontrollü sentetik örnekler. Temiz nesnelerin hiçbirinde filtre açılmadı.

**Sınıflandırma kontrolü.** İlk üretim tohumu ile sabit gradyanlı XYZ’nin son okumasını kullandık. Diğer ayarlar aynı. Koşulsuz yarıçap, 8. komşu uzaklığı medyanın iki katını geçen noktaları doğrudan çıkarıyor. SOR1 ve SOR2 sekiz komşunun ortalama uzaklığını kullanıyor. Kesme düzeyi, bu ortalama uzaklıkların bulut ortalamasının sırasıyla bir ve iki standart sapma üstünde. Aynı noktalar kaldığında önceden hesaplanmış aynı skorları kullandık.

| Beş şiddet ortalaması | Filtresiz | Koşullu k=8 | Koşullu k=6 | Koşulsuz yarıçap | SOR1 | SOR2 | Aynı koşulla SOR1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| ModelNet40 | %57,00 | %76,00 | %80,50 | %95,00 | %95,00 | %95,00 | %76,00 |
| ScanObjectNN | %33,78 | %88,44 | %89,33 | %93,33 | %96,44 | %96,44 | %90,67 |
| ShapeNet eğitimi | %26,88 | %73,13 | %78,13 | %93,75 | %93,13 | %92,50 | %72,50 |

Her hücrede aynı nesnenin beş şiddeti birlikte değerlendirildi. Koşullu k=8’in SOR2’ye göre yüzde puan farkı ve eşli %95 aralığı aşağıda.

| Eğitim paneli | Koşullu − SOR2 | Koşullu − koşulsuz yarıçap | Koşullu − filtresiz |
|---|---:|---:|---:|
| ModelNet40 | −19,00 [−28,00 ile −10,50] | −19,00 [−28,00 ile −10,50] | +19,00 [+11,50 ile +27,50] |
| ScanObjectNN | −8,00 [−13,78 ile −2,67] | −4,89 [−9,33 ile −1,33] | +54,67 [+41,33 ile +68,00] |
| ShapeNet eğitimi | −19,38 [−27,50 ile −11,25] | −20,63 [−28,13 ile −13,73] | +46,25 [+34,38 ile +58,13] |

Üç panelde de SOR2 ve koşulsuz yarıçap, k=8 koşullu filtreden daha yüksek ortalamaya ulaştı. Bu kontrollerin maliyeti temiz veri ve farklı gürültüde görülebiliyor. Örneğin SOR2’nin temiz doğru sayısı ScanObjectNN’de 44’ten 43’e, ShapeNet eğitiminde 30’dan 29’a düştü. Koşullu yöntem temiz girdileri değiştirmedi. Temiz veriyi korumak yararlı, ancak bu kuralı koşulsuz temizlemeye göre genel bir doğruluk katkısı olarak sunmak için kanıt yetersiz.

### Komşu sayısı

Aynı şiddet 5 eğitim örneklerinde 7.599 ek ve 152.576 gerçek noktayı izledik. En yakın k. noktanın mesafesi çevredeki k komşuyu kapsayan yarıçapı ölçüyor. Tek bir k seçmek matematiksel bir zorunluluk değil. 8 başlangıçtaki tasarım tercihiydi. Tarama sonrasında 8’i değiştirmedik.

| k | Filtrelenen nesne / 117 | Ek nokta silindi | Gürültü yakalandı | Gerçek nokta silindi | Gerçek kayıp |
|---|---:|---:|---:|---:|---:|
| 1 | 99 | 6193 | %81,50 | 1392 | %0,91 |
| 2 | 112 | 6892 | %90,70 | 726 | %0,48 |
| 4 | 109 | 6697 | %88,13 | 377 | %0,25 |
| 6 | 104 | 6424 | %84,54 | 314 | %0,21 |
| 8 | 100 | 6179 | %81,31 | 339 | %0,22 |
| 12 | 96 | 5916 | %77,85 | 310 | %0,20 |
| 16 | 90 | 5563 | %73,21 | 429 | %0,28 |
| 24 | 74 | 4710 | %61,98 | 444 | %0,29 |
| 32 | 69 | 4458 | %58,67 | 591 | %0,39 |

İlk gürültü tohumunda k=6, k=8’e göre 245 ek gürültü noktası yakaladı ve 25 daha az gerçek nokta sildi. Beş şiddetteki doğrulukta da daha yüksek sonuç verdi. Bu, tek bir en iyi k olduğunu veya bu değerin bağımsız veride aynı sonucu vereceğini göstermiyor.

## 4. İkinci yön hangi koşulda işe yaradı?

Filtre devrede değilken tekrar eden noktaların oranı en az %10 ise veya noktaların en az %2’sinde 8. komşu uzaklığı medyanın iki katını aşıyorsa ikinci görünüme izin verdik. Mevcut noktaları önce olduğu gibi, sonra veri üreticisinden alınmış ters kamera dönüşüyle düzelttik. Dönüş, (x, y, z) koordinatını (−x, z, y) yapıyor. İki uyarlanmış tahminden en büyük sınıf olasılığı daha yüksek olanı aldık. Tüm bu işlemler aynı gözlemde yapıldı. Görünmeyen yüzeylerden yeni bir ölçüm gelmedi.

Üç eğitim panelinde Occlusion ve LiDAR’ı birlikte ele aldık. Aşağıdaki hücreler doğru sayısı / girdi sayısı. Her iki koşul aynı nesnelerden türedi. Tek yön sütunları gradyanlı XYZ sonucunu gösteriyor. “Bilinen açı” girişinde veri üreticisinin dönüşü hâlâ var. “Yeni açı” girişlerinde önce üretici dönüşünü geri alıp nesne başına bağımsız, düzgün dağılımlı rastgele bir 3B dönüş uyguladık. İkinci görünüm için ya önceki sabit dönüşü ya da rastgele başka bir yönü kullandık.

| Eğitim paneli | Bilinen açı, tek | Bilinen açı, iki | Yeni açı, tek | Yeni açı, sabit ikinci | Yeni açı, rastgele ikinci |
|---|---:|---:|---:|---:|---:|
| ModelNet40 | 5/80 | 8/80 | 8/80 | 3/80 | 4/80 |
| ScanObjectNN | 4/90 | 14/90 | 7/90 | 9/90 | 10/90 |
| ShapeNet eğitimi | 2/64 | 3/64 | 0/64 | 0/64 | 0/64 |

| Eğitim paneli | Bilinen açıda değişim | Yeni açıda değişim | Yeni açıda sabit − rastgele ikinci |
|---|---:|---:|---:|
| ModelNet40 | +3,75 [−1,25 ile +8,75] | −6,25 [−12,50 ile −1,25] | −1,25 [−3,75 ile 0,00] |
| ScanObjectNN | +11,11 [+4,44 ile +18,89] | +2,22 [−4,44 ile +8,89] | −1,11 [−7,78 ile +6,67] |
| ShapeNet eğitimi | +1,56 [−3,13 ile +7,81] | 0,00 [0,00 ile 0,00] | 0,00 [0,00 ile 0,00] |

Yeni açılarda hiçbir panelde sabit ikinci görünüm rastgele ikinci görünümü geçmedi. ShapeNet eğitiminde yeni açıdaki başlangıç da 0/64. Bu taban düzeyi güçlü çıkarımı kısıtlıyor. İkinci yönü üreticiye duyarlı bir tanı olarak tutuyoruz. Kaynak tahmine dönmek bu deneyin parçası değildi.

## 5. SCD ve Probability Mean etkisini ayırma

Sıfır başlangıç, zaman planı, %95 eşleşme ve yüzey onaylı PCA politikası sabit. Gradyan adımı 0,1 / 1,2. Proksimal sürümde τ=0,1. PM, t20, t10 ve t0’daki softmax olasılıklarını ortalıyor. t0 tek terminal okuması. Ölçümler aynı sınıflandırma çağrısı boyutunda ve filtre öncesi yapıldı. DGCNN için 7 ortak bozulma, ShapeNet-C için 15 bozulma. Tablodaki farklar yüzde puan.

| Panel | Proksimal − gradyan, t0 | Proksimal − gradyan, PM | PM − t0, gradyan | PM − t0, proksimal |
|---|---:|---:|---:|---:|
| ModelNet40 | −1,43 [−3,21 ile 0,00] | −0,36 [−1,07 ile 0,00] | 0,00 [−1,43 ile +1,43] | +1,07 [−0,36 ile +2,50] |
| ScanObjectNN | 0,00 [−1,90 ile +1,90] | +0,95 [−0,32 ile +2,22] | 0,00 [−1,27 ile +1,27] | +0,95 [0,00 ile +2,22] |
| ShapeNet-C · SH | +0,31 [−1,35 ile +1,98] | 0,00 [−0,94 ile +1,04] | −0,73 [−2,08 ile +0,83] | −1,04 [−2,29 ile +0,10] |

ShapeNet-C’de iki SCD yolu PM ile aynı 574/960 doğruya ulaştı. On hata düzeldi, on yeni hata oluştu. Bu sonuç tek başına iki yöntemin eşdeğerliğini kanıtlamıyor. Önceki 581 nesnelik ScanObjectNN-C incelemesinde PM sabitken proksimal eksi sabit gradyan −0,06 puan [−0,42, +0,32] ve yaklaşık +2,09 ms ölçüldü. Bu ayrı çalışmada süreler L4’te 16 nesneye aitti. Yeni T4 blokları farklı yöntemlerin hesaplarını paylaşıyor. Bu süreler tek bir yöntemin uçtan uca gecikmesi olarak kullanılamaz.

ShapeNet-C’de sabit gradyanlı t0 okumasında PCA kapalı %60,00, onaysız PCA %57,60, yüzey onaylı PCA %60,52. Onaylı PCA’nın kapalıya göre getirdiği beş ek doğru Rotation’dan geldi. PM ile aynı sıralamada %58,75, %56,88 ve %59,79 ölçüldü.

### Önceki katkı iddiaları için sınır

SCD’nin kapalı sürüme katkısı ve proksimal güncellemenin gradyana göre farkı ayrı sorulardır. Eski ScanObjectNN-C ölçümünde PM açıkken SCD kapalı %52,92, sabit gradyan %58,34 ve proksimal %58,28. Kısa zincirin hız kazancını bu güncellemeye yazmıyoruz. Sıfır başlangıç bu çalışmanın tüm XYZ karşılaştırmalarında sabit kaldı. Bu koşular tek başına sıfır başlangıcın kazancını ölçmüyor.

## 6. Özgünlük ve makalede savunulabilecek sonuç

- K. komşu mesafesiyle aykırılık belirlemenin öncülleri var. [Ramaswamy ve arkadaşları, SIGMOD 2000, özet ve bölüm 1](https://webdocs.cs.ualberta.ca/~zaiane/pub/check/ramaswamy.pdf#page=1) bu uzaklığı aykırılık sıralaması için kullanıyor. [Open3D yarıçap filtresi](https://www.open3d.org/html/tutorial/Advanced/pointcloud_outlier_removal.html) az komşulu noktaları ayıklıyor. Bizim adayda yarıçap nesneye göre değişiyor, ayrıca tüm bulut için açılma koşulu var.
- Sınıflandırma öncesi komşuluk temelli temizleme için [DUP-Net, ICCV 2019, denklemler 6–9](https://arxiv.org/pdf/1812.11017#page=4) ve [PCL örneği](https://pointclouds.org/documentation/statistical__outlier__removal_8h_source.html) ilgili öncüller. [CloudFixer, ECCV 2024, s. 7 ve 14](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/04603.pdf#page=7) seyrek noktaların hareket cezasını komşuluk üzerinden düzenliyor. Başlangıçtan önce nokta silmek farklı bir uygulama. Bu uygulamanın ayırt edici koşulu beş şiddet denetiminde daha basit alternatiflere kaybetti.
- Birden çok açının tahminlerini kullanmaya [PointNet’in değerlendirme kodu, satır 106–125](https://github.com/charlesq34/pointnet/blob/master/evaluate.py#L106-L125) örnek verilebilir. Orada döndürülmüş girdilerin skorlarını toplama seçeneği var. Biz iki uyarlanmış tahmin arasında seçim yaptık. Üretici dönüşünden gelen önbilgi ve yeni açılardaki sonuçlar, bunu genel bir Occlusion çözümü olarak sunmayı desteklemiyor.
- **Savunulabilir bulgu** bu deney düzeninde karşılaştırmanın ön işleme ve diffusion ağırlığının kaynağına duyarlı olmasıdır. Olumlu aktarım farkını bir hipotez olarak raporlamak mümkün. Doğrudan yeni bir algoritmanın genel üstünlüğü, proksimal adımın hız üstünlüğü veya bu iki eklentinin bağımsız özgünlüğü gösterilmedi. İlgili öncüllerin incelenmesi eksiksiz bir öncelik taraması değildir.

### Kanıt düzeyi

Nesne kimlikleri bütün eşli yöntemlerde aynı. Nominal %95 aralıklar her nesnenin bütün bozulmalarını aynı anda taşıyan 10.000 yeniden örneklemle hesaplandı. Tohum 20261230. Çoklu karşılaştırma düzeltmesi yok. Aralıklar farklı eğitim, cihaz veya test verisi üretim tohumlarının belirsizliğini kapsamıyor. Geometrik denetimde üç gürültü tohumu kullanıldı, doğrulukta bir tohum kullanıldı. Ana başarım karşılaştırmasında tek oylu CF30, CF9 ve dokuz gürültü giderici çağrılı XYZ kullanıldı. İki yönde işlem yapılan nesneler ikinci bir uyarlama gerektiriyor. DGCNN’in kayıtlı ana sonuçlarında sınıflandırıcı çağrıları ModelNet40 için en çok 4, ScanObjectNN için en çok 2 örnek içerdi. Yeni ölçümlerde tek örnek kullanıldı. DGCNN’in iki SCD karşılaştırmasında aynı tek örnekli okuma tekrar denetlendi.

Geliştirme panellerinin içinde yöntem seçimine katılan 40 ve 45 kimlik de var. ShapeNet eğitim denetimi 8 sınıftan 32 SHREC nesnesiyle sınırlı. Önceki 64 test nesnesindeki bazı hatalar tasarımdan önce görülmüştü. İki alanın ayrılmış doğrulama nesneleri açılmadı. Bu rapor keşifsel. Yeni bir yayında genelleme iddiası için kararları sabitleyip bağımsız, sınıf dengeli nesnelerde sınamak gerekir. Gerçek tarama, farklı yoğunluk ve bilinmeyen pozlar ayrıca önem taşıyor.

## Ek A. Bozulma başına doğruluklar

G sütunu tek yönlü gradyanlı XYZ + koşullu filtre. PM tek yönlü proksimal XYZ + aynı filtre. Son sütun PM eksi aynı filtreli CF30, yüzde puan. Eksi değer CF30’un önde olduğunu gösterir. Tablodaki her yüzde aynı satırdaki nesne sayısına göre hesaplandı. 15 tür ortalamasında temiz girdiler yok.

### ModelNet40

| Koşul | Kaynak | CF30 | Kaynak + filtre | CF30 + filtre | G | PM | PM farkı |
|---|---:|---:|---:|---:|---:|---:|---:|
| Temiz | %94,17 | %95,00 | %94,17 | %95,00 | %91,67 | %93,33 | −1,67 |
| Uniform | %78,33 | %92,50 | %78,33 | %92,50 | %91,67 | %95,00 | +2,50 |
| Gaussian | %65,83 | %94,17 | %65,83 | %94,17 | %92,50 | %94,17 | 0,00 |
| Impulse | %54,17 | %90,00 | %55,83 | %90,00 | %95,00 | %95,00 | +5,00 |
| Upsampling | %85,00 | %91,67 | %85,00 | %91,67 | %91,67 | %92,50 | +0,83 |
| Background | %20,83 | %55,00 | %76,67 | %90,00 | %88,33 | %88,33 | −1,67 |
| Rotation | %57,50 | %77,50 | %57,50 | %77,50 | %75,83 | %74,17 | −3,33 |
| Shear | %85,83 | %80,83 | %85,83 | %80,83 | %79,17 | %80,00 | −0,83 |
| Cutout | %52,50 | %55,83 | %52,50 | %55,83 | %55,00 | %55,00 | −0,83 |
| Density | %52,50 | %54,17 | %52,50 | %54,17 | %55,83 | %55,83 | +1,67 |
| Density Increase | %85,83 | %83,33 | %85,83 | %83,33 | %82,50 | %85,00 | +1,67 |
| Distortion | %83,33 | %85,00 | %83,33 | %85,00 | %84,17 | %84,17 | −0,83 |
| Distortion RBF | %80,83 | %83,33 | %80,83 | %83,33 | %85,00 | %85,00 | +1,67 |
| Distortion RBF Inverse | %83,33 | %90,00 | %83,33 | %90,00 | %85,83 | %89,17 | −0,83 |
| Occlusion | %5,00 | %5,00 | %5,00 | %5,00 | %4,17 | %4,17 | −0,83 |
| LiDAR | %1,67 | %5,83 | %1,67 | %5,83 | %4,17 | %3,33 | −2,50 |
| 15 tür | %59,50 | %69,61 | %63,33 | %71,94 | %71,39 | %72,06 | +0,11 |
| Background hariç | %62,26 | %70,65 | %62,38 | %70,65 | %70,18 | %70,89 | +0,24 |

### ScanObjectNN

| Koşul | Kaynak | CF30 | Kaynak + filtre | CF30 + filtre | G | PM | PM farkı |
|---|---:|---:|---:|---:|---:|---:|---:|
| Temiz | %100,00 | %97,50 | %100,00 | %97,50 | %95,00 | %95,00 | −2,50 |
| Uniform | %69,17 | %86,67 | %69,17 | %86,67 | %83,33 | %82,50 | −4,17 |
| Gaussian | %60,00 | %83,33 | %60,00 | %83,33 | %80,00 | %85,00 | +1,67 |
| Impulse | %89,17 | %94,17 | %91,67 | %95,00 | %95,00 | %95,00 | 0,00 |
| Upsampling | %78,33 | %81,67 | %78,33 | %81,67 | %78,33 | %76,67 | −5,00 |
| Background | %28,33 | %37,50 | %96,67 | %97,50 | %92,50 | %92,50 | −5,00 |
| Rotation | %90,00 | %80,83 | %90,00 | %80,83 | %75,00 | %78,33 | −2,50 |
| Shear | %100,00 | %85,83 | %100,00 | %85,83 | %91,67 | %92,50 | +6,67 |
| Cutout | %92,50 | %83,33 | %92,50 | %83,33 | %85,83 | %85,83 | +2,50 |
| Density | %87,50 | %79,17 | %87,50 | %79,17 | %84,17 | %80,83 | +1,67 |
| Density Increase | %93,33 | %78,33 | %93,33 | %78,33 | %86,67 | %85,00 | +6,67 |
| Distortion | %95,83 | %88,33 | %95,83 | %88,33 | %86,67 | %88,33 | 0,00 |
| Distortion RBF | %94,17 | %85,83 | %94,17 | %85,83 | %82,50 | %83,33 | −2,50 |
| Distortion RBF Inverse | %95,00 | %90,00 | %95,00 | %90,00 | %89,17 | %87,50 | −2,50 |
| Occlusion | %8,33 | %8,33 | %8,33 | %8,33 | %9,17 | %10,00 | +1,67 |
| LiDAR | %4,17 | %7,50 | %4,17 | %7,50 | %5,83 | %5,83 | −1,67 |
| 15 tür | %72,39 | %71,39 | %77,11 | %75,44 | %75,06 | %75,28 | −0,17 |
| Background hariç | %75,54 | %73,81 | %75,71 | %73,87 | %73,81 | %74,05 | +0,18 |

### ShapeNet-C · SH

| Koşul | Kaynak | CF30 | Kaynak + filtre | CF30 + filtre | G | PM | PM farkı |
|---|---:|---:|---:|---:|---:|---:|---:|
| Temiz | %85,94 | %82,81 | %85,94 | %82,81 | %81,25 | %79,69 | −3,13 |
| Uniform | %71,88 | %76,56 | %71,88 | %76,56 | %79,69 | %81,25 | +4,69 |
| Gaussian | %65,63 | %79,69 | %65,63 | %79,69 | %78,13 | %81,25 | +1,56 |
| Impulse | %53,13 | %79,69 | %54,69 | %79,69 | %79,69 | %81,25 | +1,56 |
| Upsampling | %78,13 | %79,69 | %78,13 | %79,69 | %82,81 | %82,81 | +3,13 |
| Background | %4,69 | %32,81 | %82,81 | %82,81 | %79,69 | %78,13 | −4,69 |
| Rotation | %51,56 | %54,69 | %51,56 | %54,69 | %53,13 | %53,13 | −1,56 |
| Shear | %78,13 | %62,50 | %78,13 | %62,50 | %62,50 | %65,63 | +3,13 |
| Cutout | %85,94 | %85,94 | %85,94 | %85,94 | %76,56 | %78,13 | −7,81 |
| Density | %89,06 | %82,81 | %89,06 | %82,81 | %82,81 | %79,69 | −3,13 |
| Density Increase | %78,13 | %71,88 | %78,13 | %71,88 | %70,31 | %67,19 | −4,69 |
| Distortion | %67,19 | %67,19 | %67,19 | %67,19 | %65,63 | %62,50 | −4,69 |
| Distortion RBF | %71,88 | %68,75 | %71,88 | %68,75 | %62,50 | %59,38 | −9,38 |
| Distortion RBF Inverse | %76,56 | %71,88 | %76,56 | %71,88 | %68,75 | %65,63 | −6,25 |
| Occlusion | %4,69 | %7,81 | %4,69 | %7,81 | %14,06 | %14,06 | +6,25 |
| LiDAR | %3,13 | %9,38 | %3,13 | %9,38 | %7,81 | %7,81 | −1,56 |
| 15 tür | %58,65 | %62,08 | %63,96 | %65,42 | %64,27 | %63,85 | −1,56 |
| Background hariç | %62,50 | %64,17 | %62,61 | %64,17 | %63,17 | %62,83 | −1,34 |

### ShapeNet-C · MN

| Koşul | Kaynak | CF30 | Kaynak + filtre | CF30 + filtre | G | PM | PM farkı |
|---|---:|---:|---:|---:|---:|---:|---:|
| Temiz | %85,94 | %85,94 | %85,94 | %85,94 | — | %81,25 | −4,69 |
| Uniform | %71,88 | %78,13 | %71,88 | %78,13 | — | %82,81 | +4,69 |
| Gaussian | %65,63 | %78,13 | %65,63 | %78,13 | — | %81,25 | +3,13 |
| Impulse | %53,13 | %82,81 | %54,69 | %82,81 | — | %81,25 | −1,56 |
| Upsampling | %78,13 | %78,13 | %78,13 | %78,13 | — | %82,81 | +4,69 |
| Background | %4,69 | %56,25 | %82,81 | %85,94 | — | %82,81 | −3,13 |
| Rotation | %51,56 | %67,19 | %51,56 | %67,19 | — | %64,06 | −3,13 |
| Shear | %78,13 | %67,19 | %78,13 | %67,19 | — | %75,00 | +7,81 |
| Cutout | %85,94 | %79,69 | %85,94 | %79,69 | — | %79,69 | 0,00 |
| Density | %89,06 | %79,69 | %89,06 | %79,69 | — | %82,81 | +3,13 |
| Density Increase | %78,13 | %78,13 | %78,13 | %78,13 | — | %82,81 | +4,69 |
| Distortion | %67,19 | %71,88 | %67,19 | %71,88 | — | %67,19 | −4,69 |
| Distortion RBF | %71,88 | %71,88 | %71,88 | %71,88 | — | %73,44 | +1,56 |
| Distortion RBF Inverse | %76,56 | %79,69 | %76,56 | %79,69 | — | %76,56 | −3,13 |
| Occlusion | %4,69 | %10,94 | %4,69 | %10,94 | — | %14,06 | +3,13 |
| LiDAR | %3,13 | %7,81 | %3,13 | %7,81 | — | %10,94 | +3,13 |
| 15 tür | %58,65 | %65,83 | %63,96 | %67,81 | — | %69,17 | +1,35 |
| Background hariç | %62,50 | %66,52 | %62,61 | %66,52 | — | %68,19 | +1,67 |

## Ek B. Şiddet ve gürültü denetimlerinin tamamı

Her satırda doğru sınıflandırılan nesne sayısı var. İlk iki panelde 40 ve 45, son panelde 32 nesne. Üç küme ve yüzeye yakın üretim aynı temel nesneler üzerinde denendi. SOR1 koşullu sürümü yalnız uzaklık kuralı açıldığında temizlik yapıyor.

### ModelNet40

| Koşul | Filtresiz | Koşullu 8 | Koşullu 6 | Yarıçap | SOR1 | SOR2 | Koşullu SOR1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Temiz | 38 | 38 | 38 | 38 | 34 | 38 | 38 |
| 1 | 26 | 28 | 28 | 38 | 38 | 38 | 28 |
| 2 | 26 | 28 | 28 | 38 | 38 | 38 | 28 |
| 3 | 23 | 26 | 31 | 38 | 38 | 38 | 26 |
| 4 | 21 | 33 | 37 | 38 | 38 | 38 | 33 |
| 5 | 18 | 37 | 37 | 38 | 38 | 38 | 37 |
| Üç küme | 33 | 33 | 33 | 32 | 29 | 31 | 33 |
| Yüzeye yakın | 38 | 38 | 38 | 38 | 36 | 39 | 38 |

### ScanObjectNN

| Koşul | Filtresiz | Koşullu 8 | Koşullu 6 | Yarıçap | SOR1 | SOR2 | Koşullu SOR1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Temiz | 44 | 44 | 44 | 42 | 43 | 43 | 44 |
| 1 | 16 | 38 | 38 | 42 | 43 | 43 | 38 |
| 2 | 14 | 37 | 38 | 42 | 44 | 44 | 38 |
| 3 | 16 | 41 | 41 | 42 | 44 | 44 | 43 |
| 4 | 15 | 42 | 43 | 42 | 43 | 44 | 43 |
| 5 | 15 | 41 | 41 | 42 | 43 | 42 | 42 |
| Üç küme | 27 | 27 | 27 | 26 | 21 | 23 | 27 |
| Yüzeye yakın | 43 | 43 | 43 | 43 | 43 | 42 | 43 |

### ShapeNet eğitimi

| Koşul | Filtresiz | Koşullu 8 | Koşullu 6 | Yarıçap | SOR1 | SOR2 | Koşullu SOR1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Temiz | 30 | 30 | 30 | 30 | 29 | 29 | 30 |
| 1 | 11 | 15 | 16 | 30 | 30 | 30 | 15 |
| 2 | 9 | 19 | 24 | 30 | 30 | 30 | 19 |
| 3 | 9 | 25 | 27 | 30 | 30 | 30 | 25 |
| 4 | 8 | 28 | 28 | 30 | 29 | 29 | 27 |
| 5 | 6 | 30 | 30 | 30 | 30 | 29 | 30 |
| Üç küme | 23 | 23 | 23 | 23 | 21 | 22 | 23 |
| Yüzeye yakın | 30 | 30 | 30 | 30 | 29 | 30 | 30 |

## Tekrar hesaplama

Çalışma dalı `research/xyz-contribution-audit-20261226`. Deney planı ve arşiv kimlikleri `knowledge/xyz_repair_20261226.md`, ilk panel `knowledge/xyz_transfer_20261226.md`. Sonuçlar `knowledge/evidence/xyz_repair_20261226/` altında. Ortak tabloyu `summary.py`, aktarım ayrımını `without_camera.py`, SCD etkilerini `ablation.py`, sağlamlık deneylerini `stress.py` ve `stress_eval.py` üretiyor. Kimlikler ve ağırlıklar `receipt_*.json` dosyalarında doğrulanabilir. Ham nokta bulutları veya model ağırlıkları paylaşılan tablo paketinde bulunmuyor.
