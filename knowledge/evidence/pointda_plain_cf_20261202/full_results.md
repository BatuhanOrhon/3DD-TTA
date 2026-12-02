# PointDA-10 ScanNet’te plain CloudFixer ve merkezlenmiş t50

[Run, 2 Aralık 2026] Her kaynak yönünde aynı 1.769 nesne, 10 sınıf ve seed 2 kullanıldı. Özgün CF kolu hazırlanmış ScanNet noktalarını kendi merkez ve ölçeğinde alır. İkinci CF ve düzeltilmiş t50 kolları difüzyon girdisini nesne başına merkezleyip birim standart sapmaya ölçekler. PM, t50 yörüngesinin t20, t10 ve gerçek terminal olasılıklarının eşit ortalamasıdır.

| Kaynak → ScanNet | Ölçüm | Doğru / 1.769 | Top-1 (%) | Makro recall (%) |
|---|---|---:|---:|---:|
| Modelnet | Ham DGCNN (CF koşusu) | 937 | 52,97 | 48,26 |
| Modelnet | Plain CF, özgün girdi | 224 | 12,66 | 22,71 |
| Modelnet | Plain CF, merkezli/birim std | 924 | 52,23 | 45,90 |
| Modelnet | t50 + PM, merkezli/birim std | 887 | 50,14 | 44,19 |
| Modelnet | t50 terminali, merkezli/birim std | 885 | 50,03 | 44,23 |
| Shapenet | Ham DGCNN (CF koşusu) | 794 | 44,88 | 37,60 |
| Shapenet | Plain CF, özgün girdi | 406 | 22,95 | 17,74 |
| Shapenet | Plain CF, merkezli/birim std | 758 | 42,85 | 36,86 |
| Shapenet | t50 + PM, merkezli/birim std | 786 | 44,43 | 36,53 |
| Shapenet | t50 terminali, merkezli/birim std | 782 | 44,21 | 36,63 |

| Kaynak | Plain CF − düzeltilmiş t50 PM | Düzelen / bozulan | Fark (puan) | %95 aralık (puan) |
|---|---|---:|---:|---:|
| Modelnet | Plain CF, özgün girdi | 37 / 700 | −37,48 | −39,74 ile −35,22 |
| Modelnet | Plain CF, merkezli/birim std | 109 / 72 | +2,09 | +0,62 ile +3,56 |
| Shapenet | Plain CF, özgün girdi | 67 / 447 | −21,48 | −23,69 ile −19,28 |
| Shapenet | Plain CF, merkezli/birim std | 60 / 88 | −1,58 | −2,94 ile −0,23 |

[Run] Aşağıdaki farklar aynı CF koşusundaki uyarlamasız DGCNN kararlarına göre hesaplandı.

| Kaynak | Yöntem | Düzelen / bozulan | Fark (puan) | %95 aralık (puan) |
|---|---|---:|---:|---:|
| Modelnet | Plain CF, özgün girdi | 17 / 730 | −40,31 | −42,45 ile −38,21 |
| Modelnet | Plain CF, merkezli/birim std | 71 / 84 | −0,73 | −2,04 ile +0,57 |
| Modelnet | t50 + PM, merkezli/birim std | 92 / 142 | −2,83 | −4,47 ile −1,13 |
| Shapenet | Plain CF, özgün girdi | 63 / 451 | −21,93 | −24,14 ile −19,73 |
| Shapenet | Plain CF, merkezli/birim std | 48 / 84 | −2,04 | −3,34 ile −0,79 |
| Shapenet | t50 + PM, merkezli/birim std | 78 / 86 | −0,45 | −1,87 ile +0,90 |

[Run] Aralıklar, sınıf desteklerini sabit tutarak her nesnenin iki kararını birlikte örnekleyen 10.000 yüzdelik bootstrap çekimine dayanır (NumPy seed 20261202). Aralıklar bu tek deney seed’inde nesne seçimine duyarlılığı gösterir. Plain CF’nin iki kolu her nesnede aynı başlangıç RNG durumunu kullanır. t50 ayrı bir B1 koşusundan gelir ve farklı bir sırayla gürültü çeker. [Sınıf bazında sayımlar](per_class.csv) · [Eşli sayımlar ve makro recall farkları](paired.csv)

[Run/Paper] Modelnet → ScanNet’te bu deneyin uyarlamasız DGCNN top-1 kararı, önceki B1 koşusunda 1769/1.769 nesnede eşleşti. CloudFixer Tablo 5 aynı yönde kaynağı %52,23, plain CF’yi %53,12, K=3 oylamayı %53,47 olarak raporladı. Bu çalışmanın özgün ve ölçekli plain CF doğruluklarının yayımlanmış plain CF’den farkı −40,46 ve −0,89 puan. Yayında nesne kararları verilmediğinden farklar toplu doğruluklara dayanır. [CloudFixer, Tablo 5](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/04603.pdf#page=11)

[Run/Paper] Shapenet → ScanNet’te bu deneyin uyarlamasız DGCNN top-1 kararı, önceki B1 koşusunda 1769/1.769 nesnede eşleşti. CloudFixer Tablo 5 aynı yönde kaynağı %44,83, plain CF’yi %43,30, K=3 oylamayı %43,64 olarak raporladı. Bu çalışmanın özgün ve ölçekli plain CF doğruluklarının yayımlanmış plain CF’den farkı −20,35 ve −0,45 puan. Yayında nesne kararları verilmediğinden farklar toplu doğruluklara dayanır. [CloudFixer, Tablo 5](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/04603.pdf#page=11)

[Artifact] İki arşivin SHA-256 değerleri, blok sayıları ve kaynak kararlarının eşleşmesi yerel yeniden sayımda kaydedildi. [Doğrulama kaydı](audit.json)
