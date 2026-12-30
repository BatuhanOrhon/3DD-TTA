# XYZ araştırmasında 30 Aralık kararı

[Decision] **Geliştirme kontrolü yüzey onaylı PCA ile sürüyor.** Dondurulmuş DGCNN ve XYZ önseliyle koşullu k=8, T60, ek gürültü sıfır, sekiz geçiş ve son t0 okuması, %95 SCD ve t52'de PCA kullanılıyor. Hibrit ×2 bir araştırma adayı. Son büyütme yalnız bir ScanObjectNN sınıf kararını düzeltti. [Çalışma referansı](current_baseline.md) ve üretim kodu değişmedi.

## Aynı pilotta dönüş ne kazandırdı?

[Run] [Üç L4 deneyi](xyz_r5_l4_20261230.md) · [Eşli farklar](evidence/xyz_r5_20261230/paired_cf30.csv) · [Dönüş kolları](evidence/xyz_r5_20261230/20261230T094611Z_xyz_direction5_live.csv). Tek oy, B1, iki sistemde de koşullu k=8. Eğitimden 40 ModelNet40 ve 15 ScanObjectNN nesnesi, şiddet 5, 15 bozulma. Doğruluk paydalarında temiz girdiler yok. Son iki sütun **hibrit ×2 eksi satırdaki yöntem** olarak yüzde puan verir.

| Yöntem | ModelNet40, doğru / 600 | ScanObjectNN, doğru / 225 | ModelNet40 farkı | ScanObjectNN farkı |
|---|---:|---:|---:|---:|
| Dönüş kapalı | 429 (%71,50) | 179 (%79,56) | +1,67 | +2,67 |
| Onaylı PCA | 435 (%72,50) | 180 (%80,00) | +0,67 | +2,22 |
| R5 | 433 (%72,17) | 184 (%81,78) | +1,00 | +0,44 |
| Hibrit | 439 (%73,17) | 184 (%81,78) | 0,00 | +0,44 |
| Hibrit ×2 | 439 (%73,17) | 185 (%82,22) | 0,00 | 0,00 |
| CloudFixer 30, ilk | 411 (%68,50) | 176 (%78,22) | +4,67 | +4,00 |
| CloudFixer 30, tekrar | 412 (%68,67) | 177 (%78,67) | +4,50 | +3,56 |

[Code/Run] [R5 ve maliyet](xyz_r5_20261230.md) · [İlk yön](evidence/xyz_r5_20261230/hybrid.py) · [Son açı](evidence/xyz_r5_20261230/pose_live.py). İlk önerinin sekiz tekrarı yalnız yönü sınar. Yüzey desteklerse R5 sekiz Adamax güncellemesi yapar. Aksi halde t52'de onaylı PCA denenir. R5 yolunda son açıyı aynı eksende iki katına, en çok 30°'ye çıkarmak için iki yarıda da 0,015 üzerinde ek destek gerekir. Hibrit ×2 yaklaşık 262 ms, CF30 yaklaşık 790 ms sürdü. Bu süreler filtreyi dışarıda bırakan pilot ölçümleridir. Temiz ModelNet40'ta hibrit ×2 37/40, R5 38/40. Aynı çekimlerle yinelenen CF30 ölçümlerini [sayısal sapma](reproduction_gap.md) nedeniyle ayrı tutuyoruz.

## Genelleme sınırı

- [Run] [Eşli CPU kontrolünde](xyz_r5_sensitivity_20261230.md) k=8 ile +21/600 ve +10/225 doğru elde edildi. +3,50 ve +4,44 puanın tamamı Background'dan geldi. 44 değişen çift yeniden çalıştırıldı. CPU farkından L4 için mutlak filtresiz doğruluk türetilmedi. Ön işlem ortak kontrol olarak kalıyor.
- [Run/Inference] Aynı fiziksel önerinin koordinat çerçevesi değişince ilk yön kararlarının %33,82'si, son büyütme kararlarının %39,22'si değişti. Bunlar sınıf değişim oranı değildir. Yeni eksenlerde 10°'de onaylanan iki büyütme de açısal hatayı artırdı. Doğru açı karar girdisi olmasa da yüzey ölçütü veri eksenlerine duyarlı. Standart okuyucu bazı tekrar maskelerinde bozulma adını kullanıyor.
- [Run/Decision] [27 Aralık başlangıç taraması](xyz_session_20261227.md), [eş filtreli geliştirme karşılaştırması](xyz_l4_20261228.md) ve [29 Aralık deneyleri](xyz_next_20261228.md) pilot dışında iki alanda ortak üstünlük göstermedi. SOR2 ve uyarlanabilir başlangıç ortak şartları geçmedi. Yedi çağrılık birleşik SCD dönüş kapalıyken yaklaşık %22 hızlandı, temiz ModelNet40'ta bir doğru kaybetti. Hibrit ile birlikte denenmedi.
- [Open] İlk soru, daha önce seçilen eşikleri değiştirmeden farklı eksenlerde ve temiz nesnelerde güvenilir dönüş seçilip seçilemeyeceği. İki bağımsız alt örneklemede yön tutarlılığını ve koordinat eksenlerinden bağımsız yüzey eşleşmesini karşılaştır. 80/105 pilot dışı geliştirme nesnesi önceki deneylerde görüldü. [Tam veri tahminleri](xyz_r5_l4_20261230.md#30-aralık--tam-veri-için-koşullu-tahmin) koşullu senaryolardır. Ayrılmış 120+120 nesne ve resmî test kapalı.

[Run] Kaynak dalı `research/xyz-contribution-audit-20261226`, son deney kaydı `6fd9cf5`. [Çalıştırma planı](evidence/xyz_r5_20261230/live_design.md), [CPU dosya özetleri](evidence/xyz_r5_20261230/sensitivity.sha256) ve üç L4 makbuzu raporlara bağlı. 30 Aralık saat 17.42 UTC'deki son envanterde L4 yoktu. 27–28 Aralık devirlerindeki oturum ve deney talimatları tarihsel kayıttır.
