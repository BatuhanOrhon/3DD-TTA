# ScanObjectNN-C'de sınıflandırma öncesi merkez ve yarıçapın etkisi

Aynı düzeltilmiş geometriler iki koordinat sisteminde aynı A100'de yeniden sınıflandırıldı. Doğruluklar yüzde, farklar yüzde puan.

| Sınıflandırıcı | Karar | CF birim | t50 birim | Fark | CF özgün | t50 özgün | Fark |
|---|---:|---:|---:|---:|---:|---:|---:|
| point2vec | 8715 | 56,67 | 46,06 | 10,61 | 56,67 | 46,06 | 10,61 |
| pointmae | 8715 | 40,39 | 31,62 | 8,77 | 39,44 | 31,18 | 8,26 |
| dgcnn | 8715 | 41,32 | 38,84 | 2,48 | 38,91 | 37,34 | 1,57 |
| curvenet | 8715 | 58,85 | 53,22 | 5,63 | 58,85 | 53,22 | 5,63 |
| pointnext | 8715 | 53,30 | 44,57 | 8,73 | 51,27 | 43,29 | 7,97 |
| Tümü | 43575 | 50,11 | 42,86 | 7,24 | 49,03 | 42,22 | 6,81 |

Özgün merkez ve yarıçap geri verilince CF ile t50 arasındaki fark -0,43 puan değişti. Aynı 581 nesnenin tüm bozulma ve sınıflandırıcıları birlikte tutularak hesaplanan %95 aralık -0,77 ile -0,09 puan.

A100 birim çerçeve tekrarında tarihsel top-1 kararıyla ayrışma sayısı CloudFixer için 92, t50 için 0. Çerçeve etkisi A100 üzerinde ölçülen iki kol arasındaki eşli farktır. Tek üretim seed'i kullanıldı.

[Nesne bazında doğrulanmış sayımlar](verified.json) · [Bozulmalara göre sonuçlar](per_corruption.csv)
