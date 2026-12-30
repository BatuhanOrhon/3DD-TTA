# Ters işareti yön pilotunun dışındaki eğitim nesnelerinde tekrarlama

[Run/Plan, 27 Aralık 2026 16.23 UTC] [İlk pilot](xyz_direction_20261227.md#beklenmedik-ters-işaret) ceed084. İlk tahminden uzaklaşma on çağrıda +1,83 ve +1,78 puan verdi, iki güven aralığı da sıfırı içeriyor. Bu kontrolü sonuç sonrası aday yaptık. [Kullanıcının verdiği kapsam ve çalışma penceresi](xyz_extension_20261227.md) içinde, planlı zaman ve poz kıyaslarından sonra bu ek deneyi tamamla. LION'a taşınacak başlangıç kararı bundan etkilenecek. Yeni ayar aramak için ayrılmış doğrulamayı açma. Üretilen ilk pilot kararlarını ana tekrara katma.

- [Örneklem ve kollar](evidence/xyz_reverse_20261227/worker.py). Aynı 120 + 120 geliştirme kimliğinden ilk 40 + 15 çıkarılıyor. ModelNet40'ta sınıf başına iki, toplam 80. Scan'de sınıf başına yedi, toplam 105. Bu nesneler ilk pilotun dışında, önceki sabit ve çift taramalarında görüldü. Bağımsız test iddiası yok. Şiddet 5, 15 tür, temiz ayrı. Sınıf ve tür adı seçime girmez. DGCNN başlık ağırlıkları 8cbefb80 ve 322179e9, önsel b06cec8f, giriş ZIP'i 60c5f4bd. Tohum 20261226, Gauss anahtarı satır + sıra × 9840/2309, B1. [İlk deneyin işaret ve çizelgeleri](evidence/xyz_direction_20261227/direction.py) aynen kullanılıyor.
- Birincil ters işaret, ilk sıfır sorgusunun ε'sinin +0,5 katını ekler. SCD referansı sabit. Aynı normda rastgele kontrol ile birlikte 1 ön sorgu + 9 ters çağrı. Sıfır ve yarım Gauss 10 ters çağrı. Ek mekanizma kontrolü, sıfırda ilk temiz tahmini q − 0,5(q−y) ile gözleme yaklaştırır, 10 çağrı. Sekiz ya da dokuz ters güncelleme, t80/500, %95 SCD, gradyan 0,1/1,2, t0. Poz, PM, güven ve filtre kapalı.
- Asıl fark aynı 10 çağrıda ters işaret eksi önceki iyi sabit (ModelNet yarım, Scan sıfır) ve aynı normlu rastgele. Aynı ters çizelgedeki sıfır / yarım / tam dokuz çağrılı başlatmalar [a8ecc194 T4 arşivinden](xyz_pairs_20261227.md), kaynak ve CF9/30 [3592870f arşivinden](xyz_transfer_20261226.md). Bu harici başlıklar toplu. Eski sıfır kararı iki arşivde de aynı olmalı. İki veri kümesinde iyi sabit, rastgele yön ve aynı çizelgedeki iyi sabit karşısında artı fark arıyoruz. Yalnız farklı ters çizelgedeyken üstünlüğü işarete atfetme. 10.000 nesne bootstrap, 20261227, nominal %95, düzelen/bozulan, Rotation, diğer 14 ve temiz ayrı. Geliştirmede tekrarlanmazsa bu kontrolü aday sayma.
- 185 × 16 × 5 = 14.800 karar, 148.000 denoiser çağrısı. 118–135 dk, 4,27–4,88 CU. Tek T4, sert sınır 160 dk ya da kalan çalışma penceresi. Diğer kollarla aynı makine, Drive ve sonluluk koşulları. Her blokta SHA ve Drive kontrolü, hata halinde kısmi ZIP ve yalnız aynı oturumda kurtarma. Yeni çalıştırma kimliği, zaman ve komut gönderimden önce eklenecek. 50 dosyalı `xyz_reverse.zip` 473ca77f5b91a935d8aa0fec10a61e962a86b3b72661e805463397c77956f035.
- [Code/Run] `result/preparation/xyz_reverse_20261227/`, `control.log`, `check_cpu.py`, `check_cpu.log`. İlk tahmine tek müdahale, değişmeyen referans, yedi kontrol ve iki gerçek eğitim girdisinde toplam 100 çağrı geçti. [Yeniden sayım ve önceki arşivleri bağlama](evidence/xyz_reverse_20261227/verify.py). Henüz tekrar sonucu yok.

[Plan, 19.34 UTC] Aynı T4. Yerel 48dadf02, kaynak 473ca77f5b91a935d8aa0fec10a61e962a86b3b72661e805463397c77956f035. `REQUEST_TIMEOUT=120 colab exec -s tta-xyz-pairs-t4-20261227-r1 -f result/preparation/xyz_reverse_20261227/20261227T193430Z_xyz_reverse.py --timeout 1200`. Hücre SHA-256 5a2284b53eac23fb6d0db131ca0b75d30df8526e486f3d2acb5bf60ac05507b6. Sert sınır 27 Aralık 22.14.30 UTC. Yerel result/preparation/xyz_reverse_20261227/20261227T193430Z_xyz_reverse ve MyDrive/thesis/result/xyz_reverse_20261227/20261227T193430Z_xyz_reverse/. Bağlantı koparsa aynı çekirdeği ve blokları kontrol et. Oturum kaybolursa yeni atama açma.

[Run/Open, 19.43 UTC] PID 31892. İki temiz blokta 925 karar, 9.250 çağrı, B1 ortalama 485–489 ms, tepe 376,31 MiB. CLI ile alınan blokların imza, kimlik, girdi anahtarı ve bütçeleri geçti. `result/preparation/xyz_reverse_20261227/preview/20261227T193430Z_xyz_reverse/`. Bozuk bloklar sürüyor. [Karar ve betimsel birleştirme kaydı](xyz_session_20261227.md) 96a0334.

## Karar · Ters işaretin tekrarı

[Run, 27 Aralık 2026 UTC] [Makbuz](evidence/xyz_reverse_20261227/t4/receipt.json). 19.34.48–21.40.13 UTC, 2 sa 5 dk 26 sn, yaklaşık 4,54 CU. 32 blok, 14.800 karar, 148.000 çağrı. T4, Drive ve yerel ZIP 53.164.517 bayt, SHA-256 `1ea122ab98751625023f55a303c05260b3396b92f0fcf80060a2745e9ebf9110`. İndirme, kaynak ve blok kontrolleri, ilk temiz kopyalar, eski arşivlerle eşleme ve yeniden sayım geçti. Bağımsız test sonucu yok.

[Run] 15 tür, 1.200 ve 1.575 bozuk girdi, şiddet 5, DGCNN top-1 yüzdesi. B1 gecikmesi bütün girdilerin ortalaması. En yüksek ayrılan bellek 500,77 / 489,89 MiB. [ModelNet eş bütçe](evidence/xyz_reverse_20261227/t4/modelnet_paired.csv), [Scan eş bütçe](evidence/xyz_reverse_20261227/t4/scan_paired.csv). [ModelNet önceki](evidence/xyz_reverse_20261227/t4/modelnet_previous_paired.csv), [Scan önceki](evidence/xyz_reverse_20261227/t4/scan_previous_paired.csv) arşivlerde başlık toplu.

| Kol | ModelNet | Scan | Temiz MN / Scan | B1 ms MN / Scan |
|---|---:|---:|---:|---:|
| Ters yön, 1 + 9 | 67,25 | 72,95 | 95,00 / 100 | 502,4 / 501,0 |
| Eş norm rastgele, 1 + 9 | 67,83 | 70,41 | 96,25 / 99,05 | 504,0 / 502,9 |
| Sıfır 10 | 67,75 | 71,87 | 93,75 / 98,10 | 504,7 / 503,9 |
| Yarım 10 | 68,67 | 69,90 | 93,75 / 97,14 | 504,9 / 504,0 |
| İlk tahmini gözleme yaklaştır, 10 | 67,42 | 73,02 | 96,25 / 100 | 504,9 / 504,0 |
| Sıfır 9 | 68,25 | 70,92 | 92,50 / 98,10 | — |
| Yarım 9 | 69,08 | 69,46 | 92,50 / 97,14 | — |
| Tam 9 | 67,75 | 62,48 | 93,75 / 95,24 | — |
| Kaynak | 60,83 | 72,06 | 93,75 / 100 | — |
| CF9 | 62,17 | 66,29 | 91,25 / 95,24 | — |
| CF30 | 71,25 | 71,05 | 95,00 / 97,14 | — |

| Ters yön eksi | ModelNet puan [%95] | Düzelen / bozulan | Scan puan [%95] | Düzelen / bozulan |
|---|---:|---:|---:|---:|
| Önceden iyi sabit, 10 çağrı | −1,42 [−2,92, +0,08] | 38 / 55 | +1,08 [−0,63, +2,86] | 70 / 53 |
| Eş norm rastgele | −0,58 [−2,33, +1,17] | 47 / 54 | +2,54 [+0,63, +4,51] | 97 / 57 |
| Önceden iyi sabit, aynı 9 ters çağrı | −1,83 [−3,42, −0,25] | 37 / 59 | +2,03 [+0,25, +3,94] | 83 / 51 |
| İlk tahmini gözleme yaklaştır | −0,17 [−1,00, +0,67] | 14 / 16 | −0,06 [−1,02, +0,89] | 28 / 29 |
| CF30 | −4,00 [−5,92, −2,00] | 39 / 87 | +1,90 [−0,57, +4,44] | 119 / 89 |

[Run/Inference] On çağrılı iyi sabite göre Rotation +1,25 / +4,76, diğer 14 tür −1,61 / +0,82 puan. İki alanda da ilk tahmini doğrudan gözleme yaklaştırma ile ters işaret yakın, girdiden girdiğe değişen kazançlar var. Scan'de eş norm rastgele ve dokuz çağrılı sıfıra karşı artı görüldü, on çağrılı sıfıra göre aralık sıfırı içeriyor.

[Decision] İlk pilotta +1,83 / +1,78 puan olan fark ModelNet'te işaret değiştirdi. Ters yönü ayrılmış doğrulamaya taşıma. Gözleme yaklaştırma da ModelNet'te iyi sabitten 1,25 puan geride. [LION](xyz_lion_20261227.md) iki ailede aynı kontrolleri kıyaslar. [Sıfır t60](xyz_short_20261227.md) ayrı soru.
