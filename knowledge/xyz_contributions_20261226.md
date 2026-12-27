# Sıfır XYZ PM'de doğruluk ve hız nereden geliyor?

**[Güncelleme, 27 Aralık 2026]** [Üç alan, iki önsel ve eşit ön işlem karşılaştırması](xyz_karsilastirma_20261227.md) tamamlandı. Aşağıdaki tarihlenmiş ilk plan ve ölçümler korundu.

**[Inference] 26 Aralık 2026.** En güçlü bulgu, kısa XYZ zincirinde gözleme bağlı SCD düzeltmesinin doğruluğa katkısı. Proksimal formülün sabit katsayılı güncellemeye göre hız üstünlüğünü bu ölçüm desteklemiyor. [Güncel referans](current_baseline.md) ve kod korunuyor. Bulgular önceden incelenmiş test verisinde keşif amaçlıdır.

## Aynı girdilerdeki sonuçlar

[Run] ScanObjectNN-C, DGCNN, şiddet 5, tohum 0. Doğrulukta 581 nesne × 15 bozulma, temiz veri ayrı. Sürede L4 üzerinde tek nesnelik bağımsız çalıştırmalar, aynı 16 nesne × 15 bozulma. [Tüm karşılaştırmalar](evidence/xyz_contributions_20261226/scan.csv) ilk yöntem eksi ikinci yöntem yönünde. Süreye sınıflandırma dahil.

| Yöntem | Doğru / 8.715 | Doğruluk | Temiz doğru / 581 | Ortalama ms/girdi |
|---|---:|---:|---:|---:|
| CloudFixer 30 | 5.057 | %58,03 | 436 | 821,72 |
| CloudFixer 9 | 4.607 | %52,86 | 413 | 264,36 |
| XYZ, SCD kapalı, PM | 4.612 | %52,92 | 401 | 255,82 |
| XYZ, sabit adımlı gradyan, PM | 5.084 | %58,34 | 431 | 264,08 |
| XYZ, proksimal SCD, PCA kapalı, yalnız t0 | 5.043 | %57,87 | 436 | Ölçülmedi |
| XYZ, proksimal SCD, PCA kapalı, PM | 5.068 | %58,15 | 430 | 261,20 |
| XYZ, proksimal SCD, yüzey onaylı PCA, yalnız t0 | 5.047 | %57,91 | 437 | 254,38 |
| Sıfır XYZ PM, tam yöntem | 5.079 | %58,28 | 430 | 266,16 |

### Proksimal adım ve süre

- [Run] Tam yöntemde SCD'yi etkinleştirmek **+5,36 [+4,26, +6,51] puan** ve **+10,34 [+9,71, +10,97] ms** getiriyor. Aynı [eşleşme kuralıyla](evidence/cf9_components_20261223/geometry.py) sabit katsayılı gradyan yerine proksimal adıma geçince fark **−0,06 [−0,42, +0,32] puan** ve **+2,09 [+1,56, +2,60] ms**. t0 sınıfı tek başına kullanıldığında aynı iki doğruluk farkı +4,97 ve −0,03 puan.
- [Code/Inference] İki güncelleme de gürültü gidericiden geri yayılım gerektirmiyor. Sabit adım 0,1/1,2. SCD yolu değişince t50 poz önerisi de değişebilir. Süre farkı tüm yürütümü kapsar. [LION'daki %27,67 tasarruf](publication_risk_20261223.md#2-hız-kazancının-kaynağı) stil gradyanının da kaldırıldığı farklı bir karşılaştırma.
- [Run] CloudFixer 30'dan 9'a geçince ortalama süre 557,37 ms kısalıyor. Tam XYZ ile CloudFixer 30 farkı 555,56 ms. CloudFixer 9'a göre tam XYZ +5,42 puan ve +1,81 [−0,05, +3,71] ms. Bu karşılaştırmalardan proksimal işlemin tekil hız payı hesaplanamaz.

### PCA ve Probability Mean birlikte gerekli mi?

- [Run] Aynı proksimal yolda tam yöntem eksi PCA ve PM kapalı sürüm **+36 doğru, +0,41 [−0,05, +0,88] puan**. 226 hata düzeldi, 190 yeni hata oluştu. Bu aralık eşdeğerlik göstermiyor. Sadece PM eklenince PCA açıkken +0,37 puan ve +11,78 [+11,13, +12,39] ms, PCA kapalıyken +0,29 puan.
- [Run] PM açıkken PCA'nın farkı Rotation'da **+2,75 [+1,20, +4,30]**, kalan 14 türde **−0,06 [−0,27, +0,15]** puan. Yalnız t0'da sırasıyla +2,75 ve −0,15 puan. PM açıkken yüzey onayının onaysız PCA'ya göre +2,18 puanı, modülün PCA kapalıya göre +0,13 puanından ayrı raporlanmalı.
- [Run] PCA açık, yalnız t0 kullanan XYZ ile CloudFixer 9'un ikisi de dokuz gürültü giderici çağrısı ve tek sınıf tahmini kullanıyor. XYZ **+5,05 [+3,52, +6,53] puan** ve **−9,97 [−12,20, −7,68] ms**. CloudFixer 30'a karşı −0,11 [−1,11, +0,90] puan. Temizde hizalı giriş 450, XYZ t0 437 doğru. PCA da kapatıldığında CloudFixer 9'a fark +5,00 [+3,49, +6,48] puan, tek başına gecikme ölçümü yok.

### İddia sınırı ve sonraki karar

[Run/Inference] [Sıfır başlangıca geçiş](paired_final_20261220.md#d-ve-sıfır-xyz-pm) DGCNN ve CurveNet'te Scan'de +6,24 ve +7,13, ModelNet'te −1,15 ve −0,68 puan. [Beş ağda PM eksi t0](plans/xyz_next_20261223.md#beş-ağda-t0-pm-ve-koşullu-karar) aynı veri sırasıyla +0,01 ve +0,12 puan. Başlangıç tercihi veri kümesine duyarlı. Bu bulgular dört ayrı üstünlük iddiasını desteklemiyor.

[Open] Öncelik, XYZ t0 ve CloudFixer 9 karşılaştırmasını seçimde kullanılmamış veride ve ikinci mimaride doğrulamak. Aynı donanım, okuma, nokta sayısı ve çağrı sayısı kullanılmalı. Tam yöntemi, PCA kapalı t0'ı, sabit gradyanı, SCD kapalı sürümü ve CloudFixer 30'u kontrol olarak koru. Hız iddiası için hedef karşılaştırmayı ve doğruluk kaybı toleransını önceden sabitle. Geri yayılımı kaldırmanın etkisi soruluyorsa aynı XYZ ağı ve aynı adım sayısıyla geri yayılımlı SCD kontrolü ekle. Yeni veride doğruluk kazancı veya süre tasarrufu kaybolursa ilgili üstünlük iddiasını daralt. Temiz veri kaybını ve Rotation dışını ayrı göster.

## Tekrar hesabı

[Code/Run] Taban `origin/thesis-integration@8261054`. Kaynak `research/paired-final-20261220@46b3eb66383ce94337d3c20d90c90e1d58283f7e` içindeki `knowledge/evidence/cf9_pair_20261223/history.py` ve `knowledge/evidence/cf9_components_20261223/scan_receipts.json`. Ham konum `result/scanobjectnn_c/cf9_components_20261223/20261223T095700Z_cf9_components_scan_*.zip`, etiketler `result/preparation/paired_final_20261220/scan_labels.npy`. Kaynak ağacındaki 16 ZIP ve 304 blok denetlendi. Sekiz ters adım, t80, sıfır ek Gauss gürültüsü, %95 SCD, τ=0,1, t50, PM t20/10/0. [Hesap kodu](evidence/xyz_contributions_20261226/audit.py) kayıtlı üçlü sınıf skorlarından son adımı alıyor. Tam yolda bu karar 9.296 girdinin tamamında bağımsız t0 ile uyuştu. Aynı kontrol, bağımsız t0 ölçümü olmayan kollarda yapılamıyor.

[Inference] %95 aralıklar eşli nesne bootstrap'ı ile 10.000 örnekleme, tohum 20261227. Her nesnenin bozulmaları birlikte tutuldu. Süre aralıkları yalnız seçilmiş 16 nesneyi kapsıyor. GPU oturumu, tohum ve cihaz değişkenliği dahil değil. Aralıklar karşılaştırma başına nominal, çoklu sınama düzeltmesi yok.

Denetim ağacının kökünde `SOURCE` değişkenini ham verileri içeren yukarıdaki kaynak çalışma ağacına ayarla.

```sh
PYTHONPATH="$SOURCE" uv run --no-project --python 3.11 --with numpy==2.4.6 python -B knowledge/evidence/xyz_contributions_20261226/audit.py | cmp - knowledge/evidence/xyz_contributions_20261226/scan.csv
```

[Run] Çıktı iki kez bayt düzeyinde aynıydı. Önceki kayıtlardaki 18 eşli doğruluk farkı ve güven aralığı ile 14 ortalama süre farkı altı ondalığa kadar doğrulandı. Yeni eğitim veya çıkarım yapılmadı.

### Arşivle eşleme · 27 Aralık 2026

[Code/Run] `audit.py` eski ölçümün okuyucusunu ve verisini kullanır. Okuyucu yalnızca `research/paired-final-20261220@46b3eb66383ce94337d3c20d90c90e1d58283f7e` arşiv ağacında bulunuyor. Kodu XYZ çalışma ağacından çağır, bağımlılığı özgün ağaçtan yükle. Aşağıdaki denetim 27 Aralık'ta [scan.csv](evidence/xyz_contributions_20261226/scan.csv) ile birebir aynı baytları verdi.

```sh
set -eo pipefail
ROOT="$PWD"
cd ../paired-final-20261220
test "$(git rev-parse HEAD)" = 46b3eb66383ce94337d3c20d90c90e1d58283f7e
PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  uv run --no-project --python 3.11 --with numpy==2.4.6 python -B \
  "$ROOT/knowledge/evidence/xyz_contributions_20261226/audit.py" | \
  cmp - "$ROOT/knowledge/evidence/xyz_contributions_20261226/scan.csv"
```
