# DRN-PnP değerlendirmesi için CPU denetimi

[İddialar ve sonuçlar](../../drn_review_20270101.md) · [Ham dizi sayımı](counts.csv) · [Sıfır başlangıcı izi](trace.csv) · [EMA katsayıları](schedule.txt) · [Karşı örnek ve denetim](check.py)

[Code/Run] 1 Ocak 2027, taban `c360e89`. Yalnız geliştirmede kullanılan eğitim nesneleri. Dondurulmuş ModelNet40 XYZ önseli `b06cec8f25456e182c469304d9bfac98ea673db693fe3f92e7a3ed2251aa5574`. [Girdi paketi](../xyz_joint_classify_20261226/README.md) SHA-256 `60c5f4bd501a5be026a3d20e81eab8aaf4a32506cd88d3872c42d44a6221cb44`. `inputs` işlevi her iki eğitim paketinin özetini ve kimlik ayrımını, `load` paket ve model imzalarını denetler. Yerel ham çıktılar bu çalışma ağacında `result/preparation/drn_review_20270101/` ve `replay/` altında. İki çalıştırmada CSV'ler ve iz günlükleri bayt düzeyinde aynı. macOS arm64, Python 3.11.17, tek iş parçacığı. GPU eşliği çıkarılmaz.

## Tekrar

[Code] Depo kökünden, kullanılabilir yerel girdilerle, yeni bir geçici çıktı klasörüne çalıştır. Bu denetim için ayrılmış veri veya resmî test indirmeye gerek yok.

```sh
set -eu
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONPATH="$PWD"
xyz_audit_python() {
  uv run --offline --no-project --python 3.11 --with numpy==2.4.6 --with scipy==1.17.1 --with torch==2.15.0 --with h5py==3.16.0 python -B "$@"
}
P="$(cd ../xyz-contribution-audit-20261226 && pwd)/result/preparation/xyz_joint_classify_20261226"
E=knowledge/evidence/drn_review_20270101
M=knowledge.evidence.drn_review_20270101
D=$(mktemp -d)
xyz_audit_python -m "$M.check"
xyz_audit_python -m "$M.counts" "$P/unpacked" > "$D/counts.csv"
xyz_audit_python -m "$M.audit" "$P/unpacked" "$D" > "$D/trace.log"
cmp "$D/counts.csv" "$E/counts.csv"
cmp "$D/trace.csv" "$E/trace.csv"
sed -n '3,12p' "$D/trace.log" | cmp - "$E/schedule.txt"
```

[Run] [27–30 Aralık test komutu](../../plans/xyz_handoff_20261230.md#cpu-ile-tekrarlama) 59/59 geçti. İlk izole kurulumda imzalı `unpacked/official` eksik olduğu için dokuz, ardından `result/preparation/xyz_l4_20261228/20261228T105251Z_xyz_cross5/source.zip` eksik olduğu için üç test hata verdi. Beklenen yerel konumlara aynı kaynaklar kondu. [İkinci kaynağın özeti](../xyz_l4_20261228/runs.csv) `0d58c1a5dcd37f7aaab1c1941a23f62c1bdd16d9e64cbe9b52f187c711d1c5bd`. Test ya da uygulama kodu değiştirilmedi.

## Ölçüler

- [counts.py](counts.py) 120 + 120 eğitim geliştirme nesnesinde orijinal ve 15 bozulmayı işler. `unique` tam koordinat eşitliği, `median_shift` tüm satır ve tekil satır ortalamalarının uzaklığının merkezlenmiş bulut std'sine bölümü. `filtered_` sütunları koşullu k=8 sonrasıdır. `filtered_near_1e6` ve `filtered_near_1e4` tam kopyalar silindikten sonra en az bir farklı nokta çifti sırasıyla 10⁻⁶ ve 10⁻⁴'ten yakın olan bulut sayılarıdır.
- [audit.py](audit.py) `half_missing` kimlik listelerindeki 40 + 15 nesnenin LiDAR ve Cutout durumlarını, ayrıca ModelNet40 189 ve Scan 44'ün temiz, Uniform, Background, Density_inc ve Occlusion durumlarını çalıştırır. B1, k=8, a=0, t60→52→45→38→30→22→15→8→0. Okuyucu anahtarı kimlik + koşul sırası × kaynak boyutu (9.840 / 2.309). PCA yarıları 20261122. Yörüngede Gauss çekimi yok. İki çalıştırmanın her biri 120 × 9 = 1.080 ağ çağrısı. [PCA ve SCD](../xyz_next_20261228/rotation.py) kodu aynen çalışır. Yalnız açık adımın girdi ve çıktısı gözlenir.
- `anchors` okuyucunun geçerli gözlem sayısı. `unique` tüm ağ girdisinin farklı koordinat sayısı. `forward/reverse` ilk adımda tutulan eş sayıları. `split_pre/post/final` ilk temiz tahminde, ilk SCD'den sonra ve t0'da başlangıç grubunun ilk satırından >10⁻⁴ uzak olan satır sayısı. `terminal_unique` tam eşitlik kullanır. `max_degree` ve `above_12` sekiz SCD adımındaki en yüksek toplam derece ve 12'yi geçen satır-adım sayısı. Noktalar bağımsız örnek değildir.
- [schedule.txt](schedule.txt) sütunları t, α, σ ve σ/α. t80 yalnız çift deneyinin karşılaştırması için okundu.

## Önceki ölçümlerin kimliği

[Run] Aşağıdaki yollar `research/xyz-contribution-audit-20261226` çalışma ağacının `result/preparation/` klasörüne göredir. Arşivler değiştirilmedi.

| Denetim | Girdi ve denetlenen alan |
|---|---|
| Karşılıklı çiftler | [T4 makbuzu](../xyz_pairs_20261227/t4/receipt.json), `xyz_pairs_20261227/20261227T111815Z_xyz_pairs_complete.zip`. SHA doğrulandı. Her alanın 15 bozuk NPZ'sindeki [diagnostics](../xyz_pairs_20261227/report.py#L6-L10) birleştirildi. `rho_diff` ortalaması, `rho_all≥0.999` sayısı, `e_diff` ve `abs(var_diff−1)/18.780973434` medyanı, `pair_norm/base_norm` ve `2*pairs/ham_satır` ortalaması alındı. |
| LION | [T4 makbuzu](../xyz_lion_20261227/t4/receipt.json), `xyz_lion_20261227/20261227T214125Z_xyz_lion_complete.zip`. SHA doğrulandı. Temiz hariç `diagnostics[:,5]` değerlerinin 0'dan küçük ve 1'den büyük olanları ayrı sayıldı. |
| Yarım kesim | `xyz_completion_20261231/20261231T172440Z_xyz_completion_summary.zip`, SHA-256 `fc8b6e77fac41a14f3cde3d5d60affb35a82511d83660f52c5e1a691888b110e`. `20261231T172440Z_readout_warmab/{objects.csv,summary.csv,gate.json}` arşivle bayt eş. `directional` altında aynı kilitte `b60_full_scd_*` ve `b60_zero_scd_*` nesne ve alan ortalamaları karşılaştırıldı. H azalışı `1−H_full/H_zero`, F farkı `F_full−F_zero`. Ön kayıtlı aralık `gate.json`, 10.000 eşli nesne bootstrap, tohum 20261231. |
| Ara adım gürültüsü | `xyz_noise15_20270101/20270101T200042Z_xyz_noise15_summary.zip`, SHA-256 `a7c61f664d1771224c1ef23e4c07045dc048db2064053b43504006ef0fb081e9`. `20270101T195816Z_readout_warmpairddim/{predictions.csv,contrasts.csv,accuracy.csv,receipt.json}` arşivle bayt eş. Her `ds,uid` için 15 tür ve üç çekim ortalaması, deterministik `zero` aynı çekimlere yayınlandı. `fresh−zero` ve `fresh−repeat` için panel sırası `36004a7:scripts/xyz_orient_20270101/layout.py`. `default_rng(20270101).integers(0,8,(3,10000,8))` ile her alanda nesne örneklemesi, eş alan ortalaması ve %2,5–97,5 yüzdelikleri. SHREC kimlikleri sayısal olarak sıralanırsa aynı sonlu çekimler başka nesneleri seçer. |
