# PointDA-10 ScanNet’te merkezleme ve ölçeklemenin tam A100 sonucu

[Run, 2 Aralık 2026] Difüzyon girdisini merkezleyip birim standart sapmaya ölçeklemek, aynı t50 + geç PM yönteminin doğruluğunu **ModelNet → ScanNet’te %7,46’dan %50,14’e, ShapeNet → ScanNet’te %6,11’den %44,43’e** yükseltti. Uyarlamasız DGCNN sırasıyla %52,97 ve %44,88 verdi. Böylece ModelNet kaynağında uyarlamasız modele göre 50, ShapeNet kaynağında 8 doğru tahminlik açık kaldı.

[Code/Run] Her yönde aynı 1.769 test nesnesi, donmuş kaynak DGCNN ve o kaynağın XYZ prior’ı kullanıldı. Özgün kol 1 Aralık yöntemini tekrarladı. İkinci kolda hazırlanan 1.024 noktanın eksen başına ortalaması çıkarıldı ve merkezlenmiş XYZ, tüm koordinatların karelerinin ortalamasının kareköküne (RMS) bölündü. Her DGCNN okumasından önce dönüşüm geri alındı. Seed 2, batch 1, yörünge ayarları ve nesne başına Gauss gürültüsü ortaktı. [Uygulama ve sabitler](preparation.md)

| Kaynak → ScanNet | Ham DGCNN | Özgün PM | Merkezli/birim std PM | Özgün t0 | Merkezli/birim std t0 |
|---|---:|---:|---:|---:|---:|
| ModelNet | 937 (%52,97) | 132 (%7,46) | 887 (%50,14) | 141 (%7,97) | 885 (%50,03) |
| ShapeNet | 794 (%44,88) | 108 (%6,11) | 786 (%44,43) | 120 (%6,78) | 782 (%44,21) |

| Kaynak → ScanNet | Ölçekli − özgün PM (puan, %95 aralık) | Düzelen / bozulan | Ölçekli PM − ham DGCNN (puan, %95 aralık) | Düzelen / bozulan |
|---|---:|---:|---:|---:|
| ModelNet | +42,68 [+40,42, +44,88] | 781 / 26 | −2,83 [−4,47, −1,13] | 92 / 142 |
| ShapeNet | +38,33 [+36,12, +40,53] | 733 / 55 | −0,45 [−1,87, +0,90] | 78 / 86 |

[Run] Testte 801 sandalye ve 25 bitki var. Makro recall her sınıfa eşit ağırlık verdiğinde merkezleme ve ölçeklemenin kazancı ModelNet yönünde +27,06, ShapeNet yönünde +22,10 puan. Her iki yönde de bitki sınıfına yığılan tahminler azaldı.

| Kaynak | Ham DGCNN makro recall | Özgün PM | Merkezli/birim std PM | PM’de bitki tahmini, özgün → ölçekli |
|---|---:|---:|---:|---:|
| ModelNet | %48,26 | %17,14 | %44,19 | 1.572 → 159 |
| ShapeNet | %37,60 | %14,43 | %36,53 | 1.369 → 11 |

[Run] Her yüzde puan farkının %95 aralığı, iki kararı aynı nesneyle birlikte tutan, gözlenen sınıf desteklerini sabitleyen 10.000 yüzdelik bootstrap çekiminden hesaplandı (NumPy seed 20261202). Ham PM ve t0, her iki ölçekli okuma ve ham DGCNN arasındaki eşli düzelme/bozulmalar ile makro recall farklarının aralıkları kayıttadır. [Sınıf başına doğru ve tahmin sayıları](per_class.csv) · [Ham tekrar ve eşli aralıklar](paired_recount.json)

[Run] Özgün kol her iki yönde de 1 Aralık arşivindeki uyarlamasız kaynak logitlerini ve üç adayın tüm sınıf logitlerini 1.769/1.769 nesnede bit düzeyinde tekrarladı. PM ve t0 olasılıklarındaki en büyük mutlak fark sıfırdı. Yörünge ve üç DGCNN okumasının CUDA-senkronlu toplam süresi ModelNet’te özgün/ölçekli kollar için 469,27/471,93 s, ShapeNet’te 434,96/438,04 s oldu.

[Artifact] 112 bağlı blok, iki yön × 1.769 nesne × iki kol toplam 7.076 yörünge ve 3.538 yeni kaynak okuması doğrulandı. Tüm özgün girdi, etiket, maske/indeks ve nesne başına gürültü kimlikleri kontrol edildi. Blok günlüklerinde görülen en yüksek birleşik tahsis 271,54 MiB. Kaynak ve tek başına terminal için ayrı süre ölçülmedi. Ham ve ölçekli PM’yi aynı tek seed’de karşılaştıran bu deney, merkezleme ile RMS ölçeğinin ayrı katkılarını ve seed’ler arası değişkenliği belirlemez. [Drive ve yerel ZIP makbuzu](receipt.json) · [Çalıştırıcının özeti](full_summary.json)
