# 22 Aralık 2026 · PM, geometri ve hız hesabının dayanakları

[Code/Run] Kaynak `research/cloudfixer-frozen-review-20261222@349a74b` ve yerel git geçmişindeki tamamlanmış deneyler. Bu dizin yeni CPU sayımlarını içeriyor. Yeni ağ çalıştırılmadı. [Atıflar](../../gsd_trajectory_attribution_20261025.md) · [Cebir](../../geometry_originality_20261222.md) · [Yöntem karşılaştırması](../../adapter_accuracy_speed_20261222.md).

## Veri ve sınırlar

1. [inputs.csv](inputs.csv) ilk iki veri sütunuyla [AAAI 2026, Tablo 1 ve 3](https://ojs.aaai.org/index.php/AAAI/article/download/37888/41850#page=5) için küme ve türü, sonraki dört sütunla basılı doğrulukları veriyor. Tablo 1 ve 3'teki toplam 120 hücre her satırın [önceki toplam ve ortalamasıyla](../cloudfixer_frozen_20261222/means.csv) eşleşti. Son sütun ilgili yerel deney ZIP'inin SHA-256 kimliği. Tür isimleri eşleştirildi, makale ve yerel sayımların sütun sırası farklı. Yayında tekil tahmin yok. Makale ile yerel sonuçlar arasında eşli örnek testi yapılmadı.
2. [paired.py](paired.py) iki veri kümesi ve iki modelde 15'er tam bozulma arşivini okur. Deney dalı `research/paired-final-20261220`, başlangıç kodu `a31e679`, tamamlanmış sonuç `7118875ab706e9a57dbedcbdeae78775f0bb9dc4`. Sonuçlar okunduğu sırada ortak daldaki son durum kısmi kalmıştı. Sadece tamamlanmış kayıtlar kullanıldı. Girdiler `result/{modelnet40_c,scanobjectnn_c}/paired_final_20261220/20261220T182000Z_paired_final_{modelnet,scan}_<tür>.zip` ve `result/preparation/paired_final_20261220/{modelnet,scan}_labels.npy`. ZIP kimlikleri ilgili commit'in `knowledge/evidence/paired_final_20261220/{modelnet,scan}_receipts.json` dosyalarından. Aynı [doğrulama ve karar kodu](../paired_final_20261220/protocol.py) kullanıldı. 1.170 ModelNet ve 285 Scan bloğu, 45.735 bozuk girdi, iki başlıkta toplam 548.820 kayıtlı ana karar. Temiz veriler hariç. Her blokta etiket, örnek sırası, koşul, ayar kimliği ve logitlerden ana kararlar doğrulandı. 360 doğru sayısı ve 48 oturum/yöntem/model ortalama süresi önceki kayıtlarla uyuştu.
3. [full.csv](full.csv) çiftleri **ref eksi method** sırasıyla verir. [correct.csv](correct.csv) sütunları doğru sayılarıdır. `source` yerel ham yol, `frame` ortak sınıflandırıcı ön işlemesiyle hizalanmış giriş, `D0` gürültülü D terminali, `XYZ0` sıfır başlangıcın PM için okunan terminali. XYZ t0'ın ayrıca tek başına ölçüldüğü geçiş farklı bir çağrıdır. `+` iki softmax vektörünün eşit ortalamasından alınan sınıfı gösterir. `frame+D0` bir karar kuralı kontrolüdür. DDA'nın tam uyarlama yordamı çalıştırılmadı. [timing.csv](timing.csv) birimler ms ve nesne/sn. Her başlıkta ve yöntemde 240 tekil zamanlama. r1 L4, r5/r6 A100-SXM4-40GB. Scan tamamen r1, ModelNet 42/170/28. Giriş topluluğu ve çalışma ortamları farklı olduğundan bu üç süre ayrı kaldı.
4. [readouts.py](readouts.py) ve [readouts.csv](readouts.csv) önceki B1 geliştirme panellerini [özgün doğrulayıcıyla](../../../scripts/report_publication_tests.py#L146-L165) yeniden sayar. 64 nesne × 15 tür × 3 deney tohumu (0, 1, 2). Her panelin önceki sıra ve blok kimlikleri korunur. `CF` tek oy 30 adım, `terminal3` kaydedilen üç terminal oyu. [Plan ve kontrol kolları](../../publication_pilots_20261217.md). İkinci ve üçüncü panel aynı kimliklerde. Tam değerlendirmeden bağımsız değiller.
5. [scan_three.csv](scan_three.csv) yerel `ae5f9f0` içindeki `knowledge/evidence/xyz_three_20261222/scan_summary.csv` dosyasının altı tamamlanmış `all15` satırı. Kaynak kodu `1718d3d`, tohum 0, `result/scanobjectnn_c/xyz_three_20261222/20261222T091900Z_xyz_three_scan_<tür>.zip`. Bu üç ek başlık için raporlanmış toplamlardan yararlanıldı. Bu çalışmada bunların ZIP'leri yeniden açılmadı. Eksik beş modelli ModelNet paneli kullanılmadı.
6. [Tam B96 özeti](../submit_controls_20261217/full_s0_summary.csv) ve [PM eşli kontrolü](../submit_controls_20261217/full_s0_paired.csv) `ce4e1a2`, `result/modelnet40_c/submit_controls_20261217/20261217T215645Z_full_s0.zip`, tohum 0. Bu referansın CSV değerleri kullanıldı. Süre, geometri ve ilgili sınıflandırıcı için toplam GPU eşzamanlı sürenin tüm örneklere bölümüdür.

[Inference/Open] PM çiftlerinde fark önce nesne başına 15 türde ve varsa üç deney tohumunda ortalandı. 10.000 eşli bootstrap örneği, NumPy tohumu 20261222, %2,5 ve %97,5 yüzdelikleri. Tekrarlı ölçümlerde gözlem birimi orijinal nesne. Tam panellerde deney tohumu 0. Dört mimari/veri sonucuna veya çoklu kontrollere düzeltme uygulanmadı. Sonradan yapılan sayımlar yeni bir test verisi seçme kuralı veya üstünlük kanıtı oluşturmaz.

## CPU ile yeniden üretim

[Run] Python 3.11.17, NumPy 2.4.6 ve yalnız geometri denetiminde PyTorch 2.16.0 kullanıldı. Aşağıdaki komutlar inceleme anındaki yerel çalışma ağacı düzenini gösteriyor. İlk üç ZIP'in bitişik `.sha256` dosyaları gerekiyor. Tekrar hesabı geçici klasöre yazar.

```sh
e=knowledge/evidence/pm_geometry_cost_20261222
w=/Users/batuhan/Desktop/projects/3DD-TTA-worktrees
a="$w/publication-tests-20261215/result/modelnet40_c/publication_tests_20261215/modelnet40_base_pilot.zip"
b="$w/reviewer-confirm-20261217/result/modelnet40_c/publication_confirm_l4_20261217_r2/pose/modelnet40_base_confirm.zip"
c="$w/reviewer-confirm-20261217/result/modelnet40_c/publication_confirm_l4_20261217_r3/controls/dgcnn/modelnet40_base_confirm.zip"
out=$(mktemp -d)
uv run --python 3.11 --with numpy==2.4.6 python "$e/readouts.py" "$a" "$b" "$c" > "$out/readouts.csv"
uv run --python 3.11 --with numpy==2.4.6 python "$e/paired.py" "$w/paired-final-20261220/result" "$out"
for name in readouts full timing correct
do
    cmp "$e/$name.csv" "$out/$name.csv" || exit 1
done
uv run --python 3.11 --with numpy==2.4.6 --with torch==2.16.0 python "$e/geometry.py"
```

[Code] A100 pilotu `2efd972`, L4 Point2Vec `20d16aa`, L4 DGCNN `9680764`. Arşiv özetleri komut sırasıyla

```text
3e869cedd1ed10fa18934593132e51227c40667a3666145622842aec726612f6
87785404f81a9f2cc7306b75bddd34c3fe6bc6f84a84785e693ab899c22cae70
854b0c33812b4ab75e8b6a87d1324978030e52d19403a9d0a6f2e21022a10163
```
