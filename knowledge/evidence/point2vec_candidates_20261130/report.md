# Point2Vec · ModelNet40-C

Şiddet 5, seed 2. Her bozulmada 2.468 özgün test nesnesi ve yöntem başına toplam 37.020 tahmin. Her satırda en yüksek iki doğruluk ve bunlarla eşit olan değerler koyu gösterildi.

| Bozulma | CloudFixer (arşiv) | Pozsuz XYZ N8 + PM (arşiv) | XYZ N8/K80/t50 + eşit PM (arşiv) | N6/K80/t53 + eşit PM | N8/K80/t40 + ağırlıklı PM | N8/K80/t60 + ağırlıklı PM | N8/K80/t40 + eşit PM | N8/K80/t60 + eşit PM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| uniform | **%90,96** | %90,44 | %90,52 | %90,80 | **%90,84** | **%90,84** | %90,56 | %90,52 |
| gaussian | **%91,57** | %90,84 | %91,37 | **%91,41** | %91,29 | %91,29 | %90,96 | %90,96 |
| background | **%76,09** | %65,32 | %64,26 | %63,45 | %65,88 | %65,88 | **%66,37** | **%66,37** |
| impulse | %91,57 | %91,94 | %91,53 | %91,13 | %92,02 | %91,98 | **%92,10** | **%92,10** |
| upsampling | %89,06 | %90,11 | %90,19 | %90,19 | **%90,24** | **%90,24** | %90,11 | %90,11 |
| distortion_rbf | **%80,75** | %79,38 | **%80,02** | %79,78 | %78,81 | %78,77 | %78,73 | %78,69 |
| distortion_rbf_inv | **%83,43** | %81,97 | **%82,13** | %81,97 | %81,48 | %81,48 | %81,69 | %81,73 |
| density | %79,34 | %79,66 | %80,47 | %79,25 | %82,09 | %82,13 | **%82,41** | **%82,37** |
| density_inc | %87,76 | %86,91 | %87,12 | %86,02 | %87,28 | %87,28 | **%88,53** | **%88,53** |
| shear | **%78,97** | %75,89 | %76,94 | %75,77 | %77,31 | %77,43 | %77,67 | **%77,84** |
| rotation | **%69,49** | %48,06 | **%64,95** | %64,47 | %64,47 | %64,91 | %64,30 | %64,59 |
| cutout | %81,44 | %85,25 | %85,17 | %84,56 | %85,29 | %85,29 | **%85,94** | **%85,94** |
| distortion | **%78,69** | %76,34 | **%77,39** | %76,70 | %76,78 | %76,94 | %76,78 | %76,82 |
| occlusion | %41,17 | %41,37 | %41,82 | %41,98 | %41,82 | %41,82 | **%42,02** | **%42,06** |
| lidar | %38,37 | %40,84 | **%41,21** | **%41,25** | %40,44 | %40,52 | %39,30 | %39,38 |
| **Tümü** | **%77,24** | %74,95 | %76,34 | %75,92 | %76,40 | %76,45 | %76,50 | **%76,53** |

## Tam panelde birincil aday farkları

| Aday | CloudFixer’a fark (puan) | %95 GA | t50’ye fark (puan) | Düzeltilmiş %95 GA | B1 çıkarım (saat) |
|---|---:|:---:|---:|:---:|---:|
| N6/K80/t53 + eşit PM | -1,33 | [-1,71; -0,95] | -0,42 | [-0,63; -0,22] | 2,25 |
| N8/K80/t40 + ağırlıklı PM | -0,84 | [-1,21; -0,48] | +0,06 | [-0,17; +0,29] | 2,69 |
| N8/K80/t60 + ağırlıklı PM | -0,79 | [-1,16; -0,42] | +0,11 | [-0,12; +0,35] | 2,69 |

Arşivlenen B1 çıkarım süresi CloudFixer için 8,06 saat, t50 için 2,66 saat. Arşiv süreleri ayrı GPU oturumlarında ölçüldü. CloudFixer, aynı nesnelerde sıra temelli RNG kullanmıştı.

t40 ve t60 için SCD 0,20, tutulan oran 0,95. Birincil PM ağırlıkları 9/1/0 ve sıcaklık 0,75. Eşit PM aynı ham logitlerden hesaplandı ve ilk tabloda gösterildi. Terminal sonuçları ayrıntılı CSV’de yer alıyor.

[Bozulma CSV’si](per_corruption.csv) · [Eşli doğruluk CSV’si](accuracy.csv) · [Süre CSV’si](timing.csv) · [Doğrulama alındısı](audit.json)
