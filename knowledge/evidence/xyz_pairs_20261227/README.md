# XYZ başlangıcında karşılıklı çiftler

[Deney kaydı ve sınırlar](../../xyz_pairs_20261227.md) · [Geometri, 120 + 120 eğitim nesnesi](geometry.csv) · [Temiz eğitim referansı, ayrı 120 + 120](reference.json)

## Tekrar

Aynı araştırma ağacının kökünden çalıştır. Yerel ortam Python 3.11, CPU. [Önceden paketlenmiş veriler ve ağırlıklar](../xyz_joint_classify_20261226/README.md) yerelde kalır. Değişmeyen ZIP 60c5f4bd. Aşağıdaki nesne kimlikleri H5 satırlarıdır. Aynı fiziksel sahneden taramaların bağımsızlığı gösterilmedi. Önsel ve DGCNN ağırlıkları sabit.

```sh
set -eo pipefail
export PYTHONPATH="$PWD" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
E=knowledge/evidence/xyz_pairs_20261227
P=result/preparation/xyz_joint_classify_20261226
R=result/preparation/xyz_pairs_20261227
py=(uv run --no-project --python 3.11 --with numpy==2.4.6 --with scipy==1.17.1 --with torch==2.15.0 --with h5py==3.16.0 python -B)
"${py[@]}" -m unittest -v knowledge.evidence.xyz_pairs_20261227.test_pairs knowledge.evidence.xyz_pairs_20261227.test_report
"${py[@]}" -m knowledge.evidence.xyz_pairs_20261227.diagnose "$P/unpacked" | cmp - "$E/geometry.csv"
```

Referansı yeniden oluşturmak için [ilk kaynak arşivleri](../xyz_joint_20261226/README.md) gerekir. Program yalnız eğitim H5'lerini açar. `ids`, panelin eski denetimlerinde kullanılmış, geliştirme veya ayrılmış doğrulama satırlarını içermez. Temiz havuzda eksiksiz 2.048 nokta koşulu en büyük gözlemle tam eşleme içindir. Girdi başına gereken nokta sayıları sadece hesaplanacak tablonun anahtarlarını belirler. Kalibrasyon değerleri yalnız temiz kaynaklardan gelir. Yeni nokta sayısı geldiğinde temiz veriden yeni satırı oluşturmak gerekir.

```sh
W=/Users/batuhan/Desktop/projects/3DD-TTA-worktrees
M="$W/dgcnn-gate-20261220/result/preparation/dgcnn_gate_20261220/modelnet40_ply_hdf5_2048.zip"
S="$W/scan-development-20261219/result/preparation/scan_development_20261219/sources/training_objectdataset.h5"
D=$(mktemp -d)
"${py[@]}" -m knowledge.evidence.xyz_pairs_20261227.calibrate "$P/unpacked" "$D/reference.json" "$M" "$S"
cmp "$D/reference.json" "$E/reference.json"
```

## Sayım ve kapsam

`pair` ortak ve göreli hareketi ayrı ölçekler. `iso` aynı tam çekime tek çarpanla çift kolunun normunu verir. `shuffle` aynı üyeleri aynı iki katsayı ile rastgele yeniden çiftler. `single` tüm uygun noktaların tek momentini kullanır. `zero`, `half` ve `full` aynı koordinat çekiminin 0, 0,5 ve 1 katlarıdır. Noktalarla birlikte gürültü de taşınır. Eşit iki katsayı çiftlerde izotropik, eşleşmeyen noktalarda ise sabit 0,5 uygulanır. Tüm bulutta izotropi ancak tüm noktalar eşleşirse veya katsayı da 0,5 ise geçerlidir. Tekrarların ilk kopyası eski maske tarafından geçerli bırakılmışsa kalan tek kopya değerlendirilebilir. Yeni hesapta geçerli kalan tam tekrarların hiçbiri çifte girmez.

[CPU kontrolü](diagnose.py) sınıf etiketlerini karara dahil etmez. `geometry.csv` içindeki `coverage` oran, `*_low` ve `*_high` kırpılan girdi sayısı, `equal` eşit katsayılı girdi sayısıdır. Tanı çekimi NumPy, [model deneyi](worker.py) önceki Torch çekimidir. Kayıtlı ara süre yalnız ters zincir, çerçeve ve hizalama süresidir. İlk gürültüyü hesaplama ve başlık dahil bağımsız yöntem gecikmesi değildir.

`verify.py` işlem sürerken yalnız mühürlenmiş bloklara bakar. Tamamlandığında son argüman olarak yeni bir dizin kullan. L4 koşulunda önceden doğrulanmış sıfır, yarım, tam ve kaynak skorları ancak eşleşen protokolle eklenir. T4 ve CPU'da yedi başlangıç aynı koşuda ölçülür. Bu iki deneyin tablolarına eski kaynak skorları eklenmez. T4 için iki tam geliştirme paneli, CPU için panel başına üç örnek kullanılır. Kimlik, etiket, anahtar, 9 çağrı, iki norm, yöntemler, günlük ve skorları denetler. Sonuç birimi yüzde, farklar yüzde puan, 15 tür eşit ağırlıklı. Nesne başına tüm bozulmalar birlikte, 10.000 tekrar ve 20261227 tohumu. Üç nesne ile elde edilen aralıklar kararlı etki kestirimleri değildir.

```sh
run="$R/20261227T094702Z_pairs_cpu"
"${py[@]}" -m knowledge.evidence.xyz_pairs_20261227.verify "$run" "$P" --partial
```

`near_full_single` tek standart sapma katsayısı en az 0,999 olan girdi sayısıdır. `count_*` ve `scale_*` sütunları, 15 bozulmada geçerli tekil nokta sayısının ve ham girişin eksen ortalamaları çıkarıldıktan sonraki standart sapmasının ilgili katsayılarla Spearman korelasyonudur. Çok sayıda eşit değer ve aynı nesnenin tekrarı nedeniyle yalnız betimsel kullanılır.

## Yerel kontrolün tam arşivi

[Çalıştırma ve dosya makbuzu](cpu/receipt.json) · [ModelNet, eşli](cpu/modelnet_paired.csv) · [Scan, eşli](cpu/scan_paired.csv). Sıkıştırılmış ham arşivde ve çıkarılan dizinin kökünde iki veri kümesi için ortak `stdout.log` var. ZIP ayrıca bu günlüğün her bir veri kümesi altındaki kopyasını içerir. Yedi kolun hepsi aynı CPU deneyinden. Kod, `34b407e` içindeki `pairs.py`, `worker.py`, `report.py` ve kaynaklarıyla birebir eşleşti. Aşağıdaki kontrol eski kayıtları değiştirmez.

```sh
shasum -a 256 "${run}_complete.zip"
"${py[@]}" -m knowledge.evidence.xyz_pairs_20261227.verify "$run" "$P" "$E/cpu"
```

Çıkarılan dizin mevcut değilse, önceki bloktaki `run` ile makbuzdaki SHA-256 ve arşiv adını karşılaştır. [Önceki güvenli açma](../xyz_joint_classify_20261226/retrieve.py) yordamını boş dizinde kullan. Tam yerel tekrar için `34b407e` sürümünde arşivlenen kaynakları kullan. Aşağıdaki komut bu kaynakları yeni UTC dizinine açar. Örnek komut ana deneydeki CPU kontrolünün tamamını yeniden çalıştırır. Zaman ve makine yükü değişebilir.

```sh
export OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4
out="$R/$(date -u +%Y%m%dT%H%M%SZ)_pairs_cpu"
mkdir "$out"
cp "$run/source.zip" "$out/source.zip"
src=$(shasum -a 256 "$out/source.zip" | cut -d' ' -f1)
test "$src" = a3e9240aec35f20eb074b8a72c32a64921175f5db525ab96f1c13c7a020073a0
"${py[@]}" -c 'from pathlib import Path
from sys import argv
from zipfile import ZipFile
from knowledge.evidence.xyz_joint_classify_20261226.retrieve import extract
out = Path(argv[1])
extract(out/"source.zip", out/"source")
with ZipFile(out/"source.zip") as z:
    assert all(z.read(f)==(out/"source"/f).read_bytes() for f in z.namelist())' "$out"
rc=0
base="$PWD"
(cd "$out/source" && PYTHONPATH="$PWD" "${py[@]}" -u -m knowledge.evidence.xyz_pairs_20261227.worker "$base/$P/unpacked" "$base/$out" --source "$src" --cutoff "$(($(date +%s)+5400))" --device cpu) >"$out/stdout.log" 2>&1 || rc=$?
echo "$rc" >"$out/exit.txt"
test "$rc" = 0
"${py[@]}" -m knowledge.evidence.xyz_pairs_20261227.verify "$out" "$P" "$(mktemp -d)"
```

## Aynı T4'te yedi kol

Deneyin kaynak paketi `t4_1.zip`, SHA-256 `ab8697cb98f74dc56278ab34524ce9dd24886d14f16cf711af76d1542dcfd319`. [Önceki yarım Gauss](../xyz_joint_classify_20261226/README.md) paketinden 45 dosya ve bu klasörün üst düzeyindeki sekiz Python dosyası ile `reference.json`. Dosya özeti değişirse eski paketin sonuçlarını o sürüme atfetme. Her iki veri kümesinde de 120 eğitim satırının aynı 16 görünümü, görünüm başına yedi ayrı dokuz çağrılı zincir. Geometri tek nesneyle çalışıyor. Sınıflandırıcı için önceki [kalibrasyon](../xyz_joint_classify_20261226/worker.py) geçerli. Seçilen boyut üst sınır, bir nesnenin yedi son nokta bulutu bu sınıra göre bölünüyor. Ortak günlüğün kopyası iki veri dizininde de yer alıyor. `status=partial` [geliştirme örnekleminin kapsamını](../../experiment_protocol.md) ifade eder. İşlemin tamamlanması ayrı çıkış kodu, son satır, arşiv ve 32 blokla doğrulanır.

[T4 makbuzu](t4/receipt.json) ve [yorum](../../xyz_pairs_20261227.md#karar--eş-bütçeli-t4-geliştirme-pilotu). Kaynak sürümü db490d5. Aynı kökten, ilk bloktaki değişkenlerle sayımı yeniden üret. ZIP'in SHA-256 değerini makbuzla karşılaştır. Açılmış ham dizin yoksa [güvenli açma](../xyz_joint_classify_20261226/retrieve.py) fonksiyonunu yalnızca yeni bir dizin için kullan. `verify` var olan türetilmiş tablolara yazmadan karşılaştırır.

```sh
id=20261227T111815Z_xyz_pairs
test "$(shasum -a 256 "$R/${id}_complete.zip" | cut -d' ' -f1)" = a8ecc194763c115c344f4f71aed7e4893c530f3d55e9608a65cde1e787f06e5a
"${py[@]}" -m knowledge.evidence.xyz_pairs_20261227.verify "$R/$id" "$P" "$E/t4"
```
