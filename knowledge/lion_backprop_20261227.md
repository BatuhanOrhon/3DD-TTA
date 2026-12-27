# LION'da geri yayılımsız SCD hangi maliyeti azaltıyor?

**[Run] Güncelleme, 27 Aralık 2026 · [Doğrudan CUDA ölçümü tamamlandı](lion_pilot3_20261227.md).** Aşağıdaki önceki hesap, düzeltmesiz kontrolü çıkaran dolaylı tahmindir. Yeni üç küme pilotunda doğrudan G8 geri yayılımı 873–878 ms, proksimal yolun tüm SCD düzeltmesi 10,80–11,21 ms, eşit N8 ve PM'de uçtan uca süre azalması %48,36–48,81.

27 Aralık 2026 · [Ön kayıt](lion_paper_protocol_20261226.md) · [Deney](lion_kaggle_results_20261227.md) · [Süreler](evidence/lion_paper_20261226/t4_20261227/timing.csv) · [Eşli doğruluk farkları](evidence/lion_paper_20261226/t4_20261227/effects.csv)

**[User report/Inference] Araştırma sorusu, SCD ile yönlendirmeyi koruyup denoiser üzerinden geri yayılımı kaldırmanın değeri.** Önceki [yayın değerlendirmesindeki](lion_legacy_20261227.md) iki ayrı yenilik iddiasıyla bu soruyu ayırıyoruz. Ana karşılaştırma aynı adım ve okuma sayısında gradyanlı ve geri yayılımsız SCD. İkinci soru, bu aile içinde çokluğa duyarlı proksimal adımın sabit katsayıya ne eklediği. İlk sorunun yanıtı ikinci soruda doğruluk farkı çıkmasına bağlı değil. Bu yorum daha önce kaydedilen N5 birincil sonucu veya r2 eşiklerini değiştirmez.

## Üç farklı ölçü

1. **[Code] Denoiser geri yayılım sayısı 8 → 0.** [Yerel gradyanlı yol](../tta.py#L153-L236) ters adım başına SCD'yi geri yayar. [Proksimal yol](../lion_guidance_pilot.py#L123-L185) her adımda aynı iki yönlü %95 kırpma kuralıyla eşleşme kurar. Temiz tahminin üç yerel kanalını kapalı formda düzeltip DDIM durumuna taşır. Her ikisi de sekiz denoiser ileri çağrısı yapar. Yeni yol orijinal gradyanı aynen üretmez. Burada uygun ad **backpropagation-free SCD guidance**. `unguided` kolunda SCD tamamen devre dışı.
2. **[Run] Uçtan uca kazanç.** [Zamanlayıcı](../scripts/run_lion_paper.py#L275-L290) taze girdiden karara kadar eşzamanlanmış süreyi ölçtü. [Gözlemcinin](../scripts/run_lion_guidance_speed.py#L36-L48) ara zaman işaretleri boş. Sadece `backward()` çağrısının milisaniyesi bu kayıtta yok.
3. **[Inference] Yönlendirmenin ek maliyeti.** Aynı örnekleyicide düzeltmesiz N8 PM süresi ortak referans alınırsa iki uygulamanın üstüne eklediği süre tahmin edilebilir. Bu fark gradyan takibi, SCD eşleştirme, düzeltme, DDIM'e aktarım ve yörünge değişimini de içerir. Tek bir CUDA işleminin süresi olarak raporlanamaz.

### Aynı sekiz adım, aynı karar kuralı

[Run] T4, Point-MAE, B1. Her kümede 15 bozulma × üç tekrarda her türün ilk örneği, tohum 0. Isınma ve dosya yazımı hariç. Doğruluk ayrı geliştirme panelinde her küme için 80 eğitim nesnesi × 15 tür × üç tohum, şiddet 5, temiz ayrı. Fark proksimal eksi gradyan, yüzde puan, %95 nesne bootstrap. Tek okuma doğruluğu eşli yörüngenin son kararından, zaman ayrı tek okumalı çalıştırmadan.

| Karar | Küme | Gradyan → proksimal, ms | Kazanç, ms | Süre azalması | Hız oranı | Doğruluk farkı [%95] |
|---|---|---:|---:|---:|---:|---:|
| Yalnız son | ModelNet40-C | 1527,83 → 646,94 | 880,89 | %57,66 | 2,36× | −0,25 [−0,92, +0,39] |
| Yalnız son | ScanObjectNN-C | 1552,69 → 663,42 | 889,27 | %57,27 | 2,34× | +0,08 [−0,50, +0,61] |
| PM | ModelNet40-C | 1782,42 → 903,25 | 879,17 | %49,32 | 1,97× | +0,31 [−0,25, +0,86] |
| PM | ScanObjectNN-C | 1815,66 → 924,02 | 891,64 | %49,11 | 1,96× | +0,47 [−0,11, +1,06] |

[Run/Inference] İki karar kuralı arasında mutlak kazanç ModelNet'te 1,72 ms, Scan'de 2,37 ms değişti. Dört satırın her birinde 45 eşli süre kaydının tamamı proksimal lehine. B16'da girdi başına süre yalnız sonda %56,60/%54,88 ve PM ile %49,25/%47,39 azaldı. [ModelNet B128 tam taramasında](lion_guidance_uniform_horizon_results_20261108.md) N8 PM ile kazanç %27,67 ve fark −0,014 [−0,181, +0,154] puan. T4'te yalnız son kararda iki güven aralığı da −0,30 sınırının altına uzanıyor. Benzer nokta tahminleri eşdeğerlik kanıtı sağlamaz. PM ile aynı hız ve kabul edilebilir kayıp ölçütü Point-MAE'de iki kümede de sağlandı.

### Düzeltmesiz süre çıkarıldığında

[Run/Inference] Aynı örnekleyicinin dört okumalı N8 kolları. `full` tam gradyan, `local_only` stil sabit ve stil türevi kapalı, `cheap` proksimal, `unguided` düzeltmesiz. Tabloda ms/girdi. Ek maliyet her kolun süresinden U çıkarılarak hesaplanır. Son sütun \(100[1-(P-U)/(L-U)]\). Önce eşli süreleri ortalayıp sonra oran aldık.

| Küme ve batch | Düzeltmesiz U | Tam gradyan ek | Yerel gradyan ek L−U | Proksimal ek P−U | Tahmini ek süre azalması |
|---|---:|---:|---:|---:|---:|
| ModelNet B1 | 895,48 | 901,85 | 868,53 | 7,77 | %99,11 |
| Scan B1 | 916,68 | 907,63 | 875,09 | 7,34 | %99,16 |
| ModelNet B16 | 504,89 | 491,41 | 481,63 | 0,65 | %99,87 |
| Scan B16 | 517,70 | 466,28 | 453,26 | 0,24 | %99,95 |

[Run/Inference] B1'de L → P, toplam sürede %48,80 ve %48,43 azalma. Bu geçiş tam örnekleyicideki toplam kazancın %96,27 ve %96,39'unu oluşturuyor. Yalnız şekil güncellemesini kapatmak kazanç sağlamadı. B1'de P−U üç tekrar ortalamasında ModelNet 5,45/10,60/7,26 ms, Scan 9,38/1,44/11,19 ms. 45 çiftin sırasıyla 15 ve 12'sinde P−U negatif. Bu, küçük ek maliyetin ölçüm gürültüsüne duyarlılığını gösteriyor. %99 bir fark tahmini. Makalenin ana hız sayısı için doğrudan zamanlanmış uçtan uca kıyası kullan.

[Run] P−U doğruluk farkı PM ile Point-MAE'de +0,64 [−0,22, +1,53] ve +2,39 [+1,31, +3,53] puan. DGCNN'de +1,19 [+0,44, +1,92] ve +1,25 [+0,25, +2,33]. Geometrik yönlendirmenin ayrı faydası dört hücrenin üçünde destekleniyor. Sabit adımın yakın performansı bu bulguyu ortadan kaldırmıyor.

## Yöntem katkısı ve sınırı

[Paper/Inference] [3DD-TTA §3.3](https://arxiv.org/html/2411.14495v1) yerel ve şekil latentlerini SCD gradyanıyla güncelliyor. [CloudFixer §4.2](https://arxiv.org/html/2407.16193v1) difüzyon modelinden geri yayılımı zaten atlıyor, Chamfer ile fiziksel dönüşüm parametrelerini optimize ediyor. [Guess & Guide §3, Ek B.2](https://arxiv.org/html/2603.07860v1) piksel uzayında veri tutarlılığı uyguluyor. Savunulabilir özgül katkı, iki yönlü kırpılmış eşleşmelerden LION'un temiz yerel latentinde kapalı çözüm üretip ek bir denoiser çağrısı veya geri yayılım gerektirmeden DDIM'e aktarmak. PM ayrı bir okuma seçimi. Büyük difüzyon modellerinin tamamında hız veya doğruluk genellemesi için ek kanıt gerekir.

**[Inference] Tek güncelleme için nicel güvence.** \(C(u)\) yeniden eşlenip kırpılmış iki yönlü karesel uzaklıkların normalize edilmemiş toplamı. \(C_E\), temiz tahmin \(q\) üzerinde seçilmiş sabit kenarlarla aynı toplamdır. \(C(q)=C_E(q)\) ve \(C(u)\le C_E(u)\). \(p\), \(Q(u)=\|u-q\|^2/2+\tau C_E(u)/2\) fonksiyonunun kapalı çözümüdür. [Karesel fark özdeşliği](lion_paper_20261226.md#düzeltme-hangi-problemi-çözüyor) \(Q(q)-Q(p)=\sum_i(1+\tau m_i)\|p_i-q_i\|^2/2\) verir. \(\tau>0\) için yerine koyunca

\[
 C(q)-C(p)\ \ge\ \sum_i(2/\tau+m_i)\|p_i-q_i\|^2 .
\]

Burada \(m_i\) tutulan iki yönlü kenarların çokluğudur. Güvence yalnız o adımın temiz tahminiyle ve sabit referansla ilgilidir. Sonraki DDIM adımı, doğruluk veya sabit adımdan daha düşük SCD garanti edilmez. [Önceki karşı örnek](proximal_scd_origin_20261223.md) küresel minimum iddiasını da dışlar.

[Run] [Yeni CPU kontrolü](evidence/lion_paper_20261226/descent.csv) 7 Kasım pilotundaki dört ModelNet nesnesi × dört bozulmanın ilk temiz tahminlerini kullandı. 2.048 nokta, yön başına 1.945 kenar, \(\tau=0{,}1\). Eski Background t340, diğerleri t70. Yalnız cebirsel denetim, güncel tek çizelgeli hız deneyine katılmadı. Komşular ve kırpma düzeltmeden sonra yeniden hesaplandığında 16/16 durumda alt sınır sağlandı. Sabit adım da 16/16 SCD düşürdü ve 15/16 daha düşük ham SCD verdi. Proksimal adımın [sabit eşleşmeli amaçta](evidence/lion_paper_20261226/fixed.csv) önde olması hareket cezasını da içerir.

## Tekrar ve sonraki ölçüm

[Code/Run] `research/lion-paper-20261226@236fe566074dd93dd01146237d878992b21f20a6`. `result/preparation/lion_paper_20261226/kaggle/delivery-submission/analysis/timing_blocks.csv` içindeki 2.688 satırın [SHA-256 kaydı](evidence/lion_paper_20261226/t4_20261227/report.json) ve [yayımlı ortalamalar](evidence/lion_paper_20261226/t4_20261227/timing.csv) denetlendi. Her küme ve batch için `original` hariç aynı tür ve tekrarın 14 kolu eşleşti. İlk tabloda `T8 → prox_terminal` ve `gradient → cheap`. İkinci tabloda stil farkını dışlamak için `local_only → cheap`. [CPU betiği](evidence/lion_paper_20261226/descent.py) için [mevcut ortamda](evidence/lion_paper_20261226/README.md) çalıştır.

```sh
set -eu
P=result/preparation/lion_paper_20261226
E=knowledge/evidence/lion_paper_20261226
W="$HOME/Desktop/projects/3DD-TTA-worktrees/lion-guidance-pilot-20261107/result/modelnet40_c/lion_guidance_pilot/raw"
O=$(mktemp -d "$P/descent.XXXXXX")
PYTHONPATH=. "$P/venv/bin/python" "$E/descent.py" "$W" "$O/descent.csv"
cmp "$E/descent.csv" "$O/descent.csv"
```

[Open] Yeni bir GPU ölçümünde eşli durum ve aynı rastgelelik ile ileri geçiş ve grafik kaydı, komşu arama ve kırpma, `backward()`, düzeltme ve DDIM aktarımını ayrı CUDA olay çiftleriyle ölç. Tek tek aşamaları eşzamanlayıp akışı bozmadan, toplamı ayrıca işaretsiz uçtan uca çalıştırmayla doğrula. Çıkarımda sınıf ve bozulma bilgisi yok. Aynı N8, PM açık ve kapalı, yönlendirmesiz, tam gradyanlı, yalnız yerel türevli, sabit katsayılı ve proksimal kolları koru. Bağımsız nesnelerde B1 süre azalması iki kümede de ≥%15 ve doğruluk farkının alt ucu >−0,30 koşulunu geçmezse bu kapsamda doğruluğu koruyan hız iddiasını bırak. Yeni GPU işi başlatılmadı.
