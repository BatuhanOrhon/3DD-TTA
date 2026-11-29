# ModelNet40-C • Yüzey onaylı PCA, severity 5, seed 0

Her model 15 bozulmada aynı 2.468 özgün nesneyi değerlendirir. PM, t20/t10/gerçek t0 sınıf olasılıklarının eşit ortalamasıdır. Tüm sayımlar indirilen bloklar içindeki logitlerden üretildi. Tarihsel CF ve SCD ile karşılaştırmalar özgün ID ve etiket üzerinden eşlidir. Batch ve rastgele sayı akışı protokolleri farklıdır.

## dgcnn

| Bozulma | Aday PM | Aday t0 | Plain CF | PM−CF (yp) | SCD PM | PM−SCD PM (yp) | SCD t0 | Kabul |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| uniform | 2189/2468 (88.70%) | 2184/2468 (88.49%) | 2176/2468 (88.17%) | +0.53 | 2188/2468 (88.65%) | +0.04 | 2172/2468 (88.01%) | 8/2468 (0.32%) |
| gaussian | 2191/2468 (88.78%) | 2168/2468 (87.84%) | 2166/2468 (87.76%) | +1.01 | 2198/2468 (89.06%) | -0.28 | 2169/2468 (87.88%) | 8/2468 (0.32%) |
| background | 1085/2468 (43.96%) | 1054/2468 (42.71%) | 1366/2468 (55.35%) | -11.39 | 1066/2468 (43.19%) | +0.77 | 1031/2468 (41.77%) | 15/2468 (0.61%) |
| impulse | 2183/2468 (88.45%) | 2188/2468 (88.65%) | 2170/2468 (87.93%) | +0.53 | 2194/2468 (88.90%) | -0.45 | 2194/2468 (88.90%) | 12/2468 (0.49%) |
| upsampling | 2213/2468 (89.67%) | 2201/2468 (89.18%) | 2183/2468 (88.45%) | +1.22 | 2210/2468 (89.55%) | +0.12 | 2199/2468 (89.10%) | 12/2468 (0.49%) |
| distortion_rbf | 2003/2468 (81.16%) | 1982/2468 (80.31%) | 2024/2468 (82.01%) | -0.85 | 2010/2468 (81.44%) | -0.28 | 1998/2468 (80.96%) | 27/2468 (1.09%) |
| distortion_rbf_inv | 2071/2468 (83.91%) | 2058/2468 (83.39%) | 2061/2468 (83.51%) | +0.41 | 2068/2468 (83.79%) | +0.12 | 2060/2468 (83.47%) | 32/2468 (1.30%) |
| density | 1389/2468 (56.28%) | 1384/2468 (56.08%) | 1247/2468 (50.53%) | +5.75 | 1388/2468 (56.24%) | +0.04 | 1366/2468 (55.35%) | 13/2468 (0.53%) |
| density_inc | 2106/2468 (85.33%) | 2106/2468 (85.33%) | 2073/2468 (84.00%) | +1.34 | 2117/2468 (85.78%) | -0.45 | 2105/2468 (85.29%) | 16/2468 (0.65%) |
| shear | 1916/2468 (77.63%) | 1919/2468 (77.76%) | 1918/2468 (77.71%) | -0.08 | 1917/2468 (77.67%) | -0.04 | 1925/2468 (78.00%) | 163/2468 (6.60%) |
| rotation | 1730/2468 (70.10%) | 1710/2468 (69.29%) | 1875/2468 (75.97%) | -5.88 | 1435/2468 (58.14%) | +11.95 | 1422/2468 (57.62%) | 916/2468 (37.12%) |
| cutout | 1720/2468 (69.69%) | 1700/2468 (68.88%) | 1463/2468 (59.28%) | +10.41 | 1739/2468 (70.46%) | -0.77 | 1732/2468 (70.18%) | 15/2468 (0.61%) |
| distortion | 1969/2468 (79.78%) | 1975/2468 (80.02%) | 1990/2468 (80.63%) | -0.85 | 1950/2468 (79.01%) | +0.77 | 1951/2468 (79.05%) | 98/2468 (3.97%) |
| occlusion | 991/2468 (40.15%) | 980/2468 (39.71%) | 895/2468 (36.26%) | +3.89 | 981/2468 (39.75%) | +0.41 | 970/2468 (39.30%) | 51/2468 (2.07%) |
| lidar | 869/2468 (35.21%) | 857/2468 (34.72%) | 780/2468 (31.60%) | +3.61 | 875/2468 (35.45%) | -0.24 | 872/2468 (35.33%) | 57/2468 (2.31%) |
| Overall accuracy | 26625/37020 (71.92%) | 26466/37020 (71.49%) | 26387/37020 (71.28%) | +0.64 | 26336/37020 (71.14%) | +0.78 | 26166/37020 (70.68%) | 1443/37020 (3.90%) |

Rotation dışındaki 14 bozulmada PM 24895/34552 (72.05%), plain CF 24512/34552 (70.94%), SCD PM 24901/34552 (72.07%).
Plain CF ile eşlenen 15 bozulmada aday PM gerilemesi background, distortion_rbf, shear, rotation, distortion.
SCD PM ile eşlenen 15 bozulmada aday PM gerilemesi gaussian, impulse, distortion_rbf, density_inc, shear, cutout, lidar.

## curvenet

| Bozulma | Aday PM | Aday t0 | Plain CF | PM−CF (yp) | SCD PM | PM−SCD PM (yp) | SCD t0 | Kabul |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| uniform | 2179/2468 (88.29%) | 2164/2468 (87.68%) | 2183/2468 (88.45%) | -0.16 | 2177/2468 (88.21%) | +0.08 | 2167/2468 (87.80%) | 8/2468 (0.32%) |
| gaussian | 2181/2468 (88.37%) | 2164/2468 (87.68%) | 2184/2468 (88.49%) | -0.12 | 2181/2468 (88.37%) | +0.00 | 2178/2468 (88.25%) | 8/2468 (0.32%) |
| background | 765/2468 (31.00%) | 754/2468 (30.55%) | 1232/2468 (49.92%) | -18.92 | 766/2468 (31.04%) | -0.04 | 733/2468 (29.70%) | 15/2468 (0.61%) |
| impulse | 2206/2468 (89.38%) | 2196/2468 (88.98%) | 2177/2468 (88.21%) | +1.18 | 2188/2468 (88.65%) | +0.73 | 2180/2468 (88.33%) | 12/2468 (0.49%) |
| upsampling | 2198/2468 (89.06%) | 2189/2468 (88.70%) | 2204/2468 (89.30%) | -0.24 | 2194/2468 (88.90%) | +0.16 | 2188/2468 (88.65%) | 12/2468 (0.49%) |
| distortion_rbf | 2080/2468 (84.28%) | 2070/2468 (83.87%) | 2093/2468 (84.81%) | -0.53 | 2067/2468 (83.75%) | +0.53 | 2054/2468 (83.23%) | 27/2468 (1.09%) |
| distortion_rbf_inv | 2117/2468 (85.78%) | 2096/2468 (84.93%) | 2134/2468 (86.47%) | -0.69 | 2093/2468 (84.81%) | +0.97 | 2094/2468 (84.85%) | 32/2468 (1.30%) |
| density | 1924/2468 (77.96%) | 1900/2468 (76.99%) | 1827/2468 (74.03%) | +3.93 | 1920/2468 (77.80%) | +0.16 | 1907/2468 (77.27%) | 13/2468 (0.53%) |
| density_inc | 2117/2468 (85.78%) | 2116/2468 (85.74%) | 2131/2468 (86.35%) | -0.57 | 2114/2468 (85.66%) | +0.12 | 2114/2468 (85.66%) | 16/2468 (0.65%) |
| shear | 1968/2468 (79.74%) | 1970/2468 (79.82%) | 2009/2468 (81.40%) | -1.66 | 1983/2468 (80.35%) | -0.61 | 1982/2468 (80.31%) | 163/2468 (6.60%) |
| rotation | 1904/2468 (77.15%) | 1896/2468 (76.82%) | 2056/2468 (83.31%) | -6.16 | 1777/2468 (72.00%) | +5.15 | 1742/2468 (70.58%) | 916/2468 (37.12%) |
| cutout | 2020/2468 (81.85%) | 2026/2468 (82.09%) | 1970/2468 (79.82%) | +2.03 | 2022/2468 (81.93%) | -0.08 | 2019/2468 (81.81%) | 15/2468 (0.61%) |
| distortion | 2029/2468 (82.21%) | 2036/2468 (82.50%) | 2049/2468 (83.02%) | -0.81 | 2021/2468 (81.89%) | +0.32 | 2010/2468 (81.44%) | 98/2468 (3.97%) |
| occlusion | 987/2468 (39.99%) | 988/2468 (40.03%) | 924/2468 (37.44%) | +2.55 | 999/2468 (40.48%) | -0.49 | 993/2468 (40.24%) | 51/2468 (2.07%) |
| lidar | 973/2468 (39.42%) | 963/2468 (39.02%) | 937/2468 (37.97%) | +1.46 | 983/2468 (39.83%) | -0.41 | 975/2468 (39.51%) | 57/2468 (2.31%) |
| Overall accuracy | 27648/37020 (74.68%) | 27528/37020 (74.36%) | 28110/37020 (75.93%) | -1.25 | 27485/37020 (74.24%) | +0.44 | 27336/37020 (73.84%) | 1443/37020 (3.90%) |

Rotation dışındaki 14 bozulmada PM 25744/34552 (74.51%), plain CF 26054/34552 (75.41%), SCD PM 25708/34552 (74.40%).
Plain CF ile eşlenen 15 bozulmada aday PM gerilemesi uniform, gaussian, background, upsampling, distortion_rbf, distortion_rbf_inv, density_inc, shear, rotation, distortion.
SCD PM ile eşlenen 15 bozulmada aday PM gerilemesi background, shear, cutout, occlusion, lidar.

## pointnext

| Bozulma | Aday PM | Aday t0 | Plain CF | PM−CF (yp) | SCD PM | PM−SCD PM (yp) | SCD t0 | Kabul |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| uniform | 2202/2468 (89.22%) | 2183/2468 (88.45%) | 2171/2468 (87.97%) | +1.26 | 2195/2468 (88.94%) | +0.28 | 2176/2468 (88.17%) | 8/2468 (0.32%) |
| gaussian | 2201/2468 (89.18%) | 2183/2468 (88.45%) | 2168/2468 (87.84%) | +1.34 | 2204/2468 (89.30%) | -0.12 | 2174/2468 (88.09%) | 8/2468 (0.32%) |
| background | 1599/2468 (64.79%) | 1572/2468 (63.70%) | 1866/2468 (75.61%) | -10.82 | 1605/2468 (65.03%) | -0.24 | 1578/2468 (63.94%) | 15/2468 (0.61%) |
| impulse | 2230/2468 (90.36%) | 2225/2468 (90.15%) | 2197/2468 (89.02%) | +1.34 | 2229/2468 (90.32%) | +0.04 | 2226/2468 (90.19%) | 12/2468 (0.49%) |
| upsampling | 2217/2468 (89.83%) | 2202/2468 (89.22%) | 2179/2468 (88.29%) | +1.54 | 2209/2468 (89.51%) | +0.32 | 2206/2468 (89.38%) | 12/2468 (0.49%) |
| distortion_rbf | 1983/2468 (80.35%) | 1971/2468 (79.86%) | 1974/2468 (79.98%) | +0.36 | 1969/2468 (79.78%) | +0.57 | 1962/2468 (79.50%) | 27/2468 (1.09%) |
| distortion_rbf_inv | 2020/2468 (81.85%) | 2007/2468 (81.32%) | 2016/2468 (81.69%) | +0.16 | 2015/2468 (81.65%) | +0.20 | 2013/2468 (81.56%) | 32/2468 (1.30%) |
| density | 2001/2468 (81.08%) | 2004/2468 (81.20%) | 1911/2468 (77.43%) | +3.65 | 1994/2468 (80.79%) | +0.28 | 1984/2468 (80.39%) | 13/2468 (0.53%) |
| density_inc | 2148/2468 (87.03%) | 2156/2468 (87.36%) | 2110/2468 (85.49%) | +1.54 | 2163/2468 (87.64%) | -0.61 | 2177/2468 (88.21%) | 16/2468 (0.65%) |
| shear | 1849/2468 (74.92%) | 1850/2468 (74.96%) | 1865/2468 (75.57%) | -0.65 | 1832/2468 (74.23%) | +0.69 | 1834/2468 (74.31%) | 163/2468 (6.60%) |
| rotation | 1532/2468 (62.07%) | 1513/2468 (61.30%) | 1555/2468 (63.01%) | -0.93 | 1091/2468 (44.21%) | +17.87 | 1077/2468 (43.64%) | 916/2468 (37.12%) |
| cutout | 2091/2468 (84.72%) | 2095/2468 (84.89%) | 2019/2468 (81.81%) | +2.92 | 2097/2468 (84.97%) | -0.24 | 2090/2468 (84.68%) | 15/2468 (0.61%) |
| distortion | 1891/2468 (76.62%) | 1875/2468 (75.97%) | 1904/2468 (77.15%) | -0.53 | 1898/2468 (76.90%) | -0.28 | 1894/2468 (76.74%) | 98/2468 (3.97%) |
| occlusion | 1015/2468 (41.13%) | 1018/2468 (41.25%) | 952/2468 (38.57%) | +2.55 | 1003/2468 (40.64%) | +0.49 | 1013/2468 (41.05%) | 51/2468 (2.07%) |
| lidar | 995/2468 (40.32%) | 987/2468 (39.99%) | 885/2468 (35.86%) | +4.46 | 994/2468 (40.28%) | +0.04 | 986/2468 (39.95%) | 57/2468 (2.31%) |
| Overall accuracy | 27974/37020 (75.56%) | 27841/37020 (75.21%) | 27772/37020 (75.02%) | +0.55 | 27498/37020 (74.28%) | +1.29 | 27390/37020 (73.99%) | 1443/37020 (3.90%) |

Rotation dışındaki 14 bozulmada PM 26442/34552 (76.53%), plain CF 26217/34552 (75.88%), SCD PM 26407/34552 (76.43%).
Plain CF ile eşlenen 15 bozulmada aday PM gerilemesi background, shear, rotation, distortion.
SCD PM ile eşlenen 15 bozulmada aday PM gerilemesi gaussian, background, density_inc, cutout, distortion.

## pointmae

| Bozulma | Aday PM | Aday t0 | Plain CF | PM−CF (yp) | SCD PM | PM−SCD PM (yp) | SCD t0 | Kabul |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| uniform | 2204/2468 (89.30%) | 2196/2468 (88.98%) | Eksik referans | — | Eksik referans | — | Eksik referans | 8/2468 (0.32%) |
| gaussian | 2218/2468 (89.87%) | 2193/2468 (88.86%) | Eksik referans | — | Eksik referans | — | Eksik referans | 8/2468 (0.32%) |
| background | 897/2468 (36.35%) | 854/2468 (34.60%) | 1270/2468 (51.46%) | -15.11 | Eksik referans | — | Eksik referans | 15/2468 (0.61%) |
| impulse | 2224/2468 (90.11%) | 2214/2468 (89.71%) | Eksik referans | — | Eksik referans | — | Eksik referans | 12/2468 (0.49%) |
| upsampling | 2200/2468 (89.14%) | 2191/2468 (88.78%) | Eksik referans | — | Eksik referans | — | Eksik referans | 12/2468 (0.49%) |
| distortion_rbf | 1838/2468 (74.47%) | 1783/2468 (72.24%) | Eksik referans | — | Eksik referans | — | Eksik referans | 27/2468 (1.09%) |
| distortion_rbf_inv | 1893/2468 (76.70%) | 1858/2468 (75.28%) | Eksik referans | — | Eksik referans | — | Eksik referans | 32/2468 (1.30%) |
| density | 1932/2468 (78.28%) | 1922/2468 (77.88%) | Eksik referans | — | Eksik referans | — | Eksik referans | 13/2468 (0.53%) |
| density_inc | 2126/2468 (86.14%) | 2120/2468 (85.90%) | Eksik referans | — | Eksik referans | — | Eksik referans | 16/2468 (0.65%) |
| shear | 1717/2468 (69.57%) | 1688/2468 (68.40%) | Eksik referans | — | Eksik referans | — | Eksik referans | 163/2468 (6.60%) |
| rotation | 1453/2468 (58.87%) | 1439/2468 (58.31%) | Eksik referans | — | Eksik referans | — | Eksik referans | 916/2468 (37.12%) |
| cutout | 2016/2468 (81.69%) | 2032/2468 (82.33%) | Eksik referans | — | Eksik referans | — | Eksik referans | 15/2468 (0.61%) |
| distortion | 1775/2468 (71.92%) | 1729/2468 (70.06%) | Eksik referans | — | Eksik referans | — | Eksik referans | 98/2468 (3.97%) |
| occlusion | 1026/2468 (41.57%) | 1008/2468 (40.84%) | Eksik referans | — | Eksik referans | — | Eksik referans | 51/2468 (2.07%) |
| lidar | 1048/2468 (42.46%) | 1010/2468 (40.92%) | Eksik referans | — | Eksik referans | — | Eksik referans | 57/2468 (2.31%) |
| Overall accuracy | 26567/37020 (71.76%) | 26237/37020 (70.87%) | Eksik referans | — | Eksik referans | — | Eksik referans | 1443/37020 (3.90%) |

Rotation dışındaki 14 bozulmada PM 25114/34552 (72.68%), plain CF Eksik referans, SCD PM Eksik referans.
Plain CF ile eşlenen 1 bozulmada aday PM gerilemesi background.

## Point-MAE • 128 özgün nesne üzerinde eşli karşılaştırma

Üç CF sütunu aynı 128 nesneyi tekrar kullanır. Her bozulmada 128 farklı karar vardır. All15 için 1.920 nesne–bozulma çifti ve 5.760 CF operasyonel tahmini vardır.

| Bozulma | Eşli karar | Aday PM | Aday t0 | CF tekrar 0 | CF tekrar 1 | CF tekrar 2 | CF ort. % | PM−CF ort. (yp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| uniform | 128 | 111/128 | 112/128 | 105/128 | 105/128 | 104/128 | 81.77 | +4.95 |
| gaussian | 128 | 114/128 | 115/128 | 110/128 | 109/128 | 110/128 | 85.68 | +3.39 |
| background | 128 | 44/128 | 45/128 | 61/128 | 62/128 | 62/128 | 48.18 | -13.80 |
| impulse | 128 | 117/128 | 117/128 | 106/128 | 106/128 | 106/128 | 82.81 | +8.59 |
| upsampling | 128 | 113/128 | 113/128 | 100/128 | 99/128 | 103/128 | 78.65 | +9.64 |
| distortion_rbf | 128 | 92/128 | 86/128 | 85/128 | 86/128 | 85/128 | 66.67 | +5.21 |
| distortion_rbf_inv | 128 | 89/128 | 86/128 | 88/128 | 88/128 | 88/128 | 68.75 | +0.78 |
| density | 128 | 88/128 | 88/128 | 84/128 | 84/128 | 85/128 | 65.89 | +2.86 |
| density_inc | 128 | 110/128 | 110/128 | 100/128 | 100/128 | 100/128 | 78.12 | +7.81 |
| shear | 128 | 81/128 | 81/128 | 75/128 | 73/128 | 75/128 | 58.07 | +5.21 |
| rotation | 128 | 76/128 | 75/128 | 66/128 | 66/128 | 67/128 | 51.82 | +7.55 |
| cutout | 128 | 98/128 | 99/128 | 82/128 | 83/128 | 85/128 | 65.10 | +11.46 |
| distortion | 128 | 83/128 | 82/128 | 81/128 | 81/128 | 80/128 | 63.02 | +1.82 |
| occlusion | 128 | 42/128 | 43/128 | 34/128 | 35/128 | 35/128 | 27.08 | +5.73 |
| lidar | 128 | 51/128 | 48/128 | 43/128 | 40/128 | 41/128 | 32.29 | +7.55 |
| other14 | 1792 | 1233/1792 | 1225/1792 | 1154/1792 | 1151/1792 | 1159/1792 | 64.43 | +4.37 |
| all15 | 1920 | 1309/1920 | 1300/1920 | 1220/1920 | 1217/1920 | 1226/1920 | 63.59 | +4.58 |

## A100 ölçüm süreleri

Seçilen batch boyutları 1. Ortak geometri 7016.45 s. Dört head ile ölçülen çıkarım 36630.56 s, 1.01 nesne/s. Örnek başına amorti p50/p95 980.81/1091.98 ms, gerçek batch p50/p95 980.81/1091.98 ms. Tepe CUDA allocation 615.1 MiB.
Ölçüm protokolü: synchronized shared geometry incl. RNG/PCA/SCD; synchronized per-head three B1 adapters, softmax/mean; batch inference wall excludes input loading, host serialization and Drive. Rastgelelik protokolü: seed=0; NumPy input and Torch B1 noise use 100003*seed+original_ID; 501 CPU randint draws identify t20/t10/t0 seeds shared across heads; each B1 head resets Python/NumPy/Torch.
Yukarıdaki süreler farklı GPU kampanyalarında tamamlanan blokların ortak ölçümüdür. Aşağıdaki süreler yalnız ilgili kampanyanın doğrulanmış bloklarını kapsar.

| GPU / kampanya | Model | Seçilen B | PM doğru/n | t0 doğru/n | Kabul | Ortak geometri (s) | Head (s) | Dört head (s) | Nesne/s | Amorti p50/p95 (ms) | Batch p50/p95 (ms) | Tepe (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NVIDIA A100-SXM4-80GB / 9875e07edbcf | dgcnn | 1 | 917/1024 | 913/1024 | 3/1024 | 183.62 | 20.86 | 1003.37 | 1.02 | 975.75/1009.50 | 975.75/1009.50 | 410.8 |
| NVIDIA A100-SXM4-80GB / 9875e07edbcf | curvenet | 1 | 908/1024 | 898/1024 | 3/1024 | 183.62 | 710.85 | 1003.37 | 1.02 | 975.75/1009.50 | 975.75/1009.50 | 410.8 |
| NVIDIA A100-SXM4-80GB / 9875e07edbcf | pointnext | 1 | 905/1024 | 898/1024 | 3/1024 | 183.62 | 22.91 | 1003.37 | 1.02 | 975.75/1009.50 | 975.75/1009.50 | 410.8 |
| NVIDIA A100-SXM4-80GB / 9875e07edbcf | pointmae | 1 | 916/1024 | 914/1024 | 3/1024 | 183.62 | 65.12 | 1003.37 | 1.02 | 975.75/1009.50 | 975.75/1009.50 | 410.8 |
| NVIDIA A100-SXM4-40GB / 39f1558fb443 | dgcnn | 1 | 25708/35996 | 25553/35996 | 1440/35996 | 6832.83 | 747.01 | 35627.19 | 1.01 | 980.95/1092.61 | 980.95/1092.61 | 615.1 |
| NVIDIA A100-SXM4-40GB / 39f1558fb443 | curvenet | 1 | 26740/35996 | 26630/35996 | 1440/35996 | 6832.83 | 24943.00 | 35627.19 | 1.01 | 980.95/1092.61 | 980.95/1092.61 | 615.1 |
| NVIDIA A100-SXM4-40GB / 39f1558fb443 | pointnext | 1 | 27069/35996 | 26943/35996 | 1440/35996 | 6832.83 | 808.65 | 35627.19 | 1.01 | 980.95/1092.61 | 980.95/1092.61 | 615.1 |
| NVIDIA A100-SXM4-40GB / 39f1558fb443 | pointmae | 1 | 25651/35996 | 25323/35996 | 1440/35996 | 6832.83 | 2295.38 | 35627.19 | 1.01 | 980.95/1092.61 | 980.95/1092.61 | 615.1 |

NVIDIA A100-SXM4-80GB (79.25 GiB, `9875e07edbcf`), 32 doğrulanmış blok, 4096 model–nesne–bozulma kaydı. Bitişi doğrulanan 1 komutun toplamı 163.47 s.
Bitiş kaydı eksik 1 komut için gerçek duvar süresi bilinmiyor.
NVIDIA A100-SXM4-40GB (39.49 GiB, `39f1558fb443`), 1138 doğrulanmış blok, 143984 model–nesne–bozulma kaydı. Bitişi doğrulanan 2 komutun toplamı 38222.57 s.
Tamamlanan komutların duvar süresi toplamı 38386.04 s.

| Model | Aday head, üç okuma (s) | Eski CF B64, geometri + head (s) | Eski SCD PM B96, geometri + head (s) |
|---|---:|---:|---:|
| dgcnn | 767.87 | 9312.62 | 2971.85 |
| curvenet | 25653.85 | 9362.74 | 3171.07 |
| pointnext | 831.56 | 9296.51 | 2913.18 |
| pointmae | 2360.50 | — | — |

Point-MAE background için tarihsel B32 plain CF 652.31 s (CPU girdi hazırlığı ve H2D dahil). Adayda ortak geometri 442.95 s ve Point-MAE okumaları 156.71 s sürdü.

Aday sürelerinde ortak geometri dört model için bir kez ölçüldü. Tarihsel CF ve SCD satırları üç head paylaşımıyla ölçülen ortak geometri ve ilgili head süresidir. Batch boyutu, okuma sayısı ve RNG düzeni koşullara özeldir. Tek seed üzerindeki farklar bu donmuş modeller ve bu 2.468 nesne için betimseldir.
