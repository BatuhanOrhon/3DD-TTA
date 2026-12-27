# Kaynak geometrisi ve başlangıç gürültüsü

[Plan] 27 Aralık 2026 · Araştırma tabanı ec77414. Geriye dönük geliştirme analizi. Önceki toplu sonuçlar görüldü. Yeni kuralların sayılarına bakılmadan tek seçim kuralı belirlendi. ModelNet40 ve ScanObjectNN için 120'şer eğitim nesnesi. Ayrılmış doğrulama ve test yok. Yeni model veya GPU çıkarımı yok.

1. [Girdiler ve anahtarlar](../xyz_joint_classify_20261226/README.md) ile üç genliği eşle. Ana karşılaştırma onaylı t50 PCA ve t0 okuma. Aynı kuralı PCA kapalıyken de uygula. Şiddet 5, 15 bozulma eşit ağırlıklı. Temiz ayrıca.
2. Her girdide nokta başına merkez ve 16 komşusunun kovaryansında en küçük özdeğerin ize oranını hesapla. Aynı koordinattaki tekrarları önce kaldır. Nokta oranlarının medyanı s olsun. Bu, yüzeyden yerel sapmanın ölçekten bağımsız bir göstergesi. Sabit 16 bir keşif tercihidir, ayarlanmayacak. Kuralda ağ, tahmin, sınıf, renk, bozulma, şiddet veya yön bilgisi kullanma.
3. Aynı nesneyi hariç tutarak ilgili sınıflandırıcının eğitim kümesindeki 119 temiz s değeriyle ampirik yüzdelik F(s) hesapla. Ek Gauss katsayısını 1−F(s)'ye en yakın 0, 0,5 veya 1 seç. Yüzey sapması yüksekse daha az gürültü ekleme hipotezi. Scan'e aktarım kontrolü olarak yalnız 120 temiz ModelNet nesnesiyle de değerlendir. Bu, yayımlanmış bir TTA yönteminin tekrarı veya ölçülmüş gürültü varyansı değil.
4. Sıfıra ve yarıma karşı farkı ve aynı atama sayılarını her bozulma içinde rastgele dağıtmanın beklenen sonucunu raporla. Eşli nesne bootstrap, 10.000 tekrar, tohum 20261227. Birincil analiz sabit seçimlerin koşullu belirsizliği. Temiz kalibrasyon ve tek Gauss çekiminin belirsizliği hariç.
5. Ayrı bir iyimser tanı olarak her türde doğru sayısı en yüksek sabit genliklerin toplamını hesapla. Bu ölçüm etiket ve tür bilgisine bakar. Yalnız tek tip için tek genlik seçen üç ayarlı kuralların bu tablodaki tavanıdır. Örnek başına seçim, yeni yön veya sürekli katsayı için üst sınır değildir. Başarı iddiası için iki alanda sabit genliklere ve eşit sıklıklı rastgele seçime karşı ek katkı ve bağımsız tekrar gerekli.

## Tekrar ve ölçüm

[Run] [Literatür ve karar](../../xyz_initialization_literature_20261227.md) · [Tablo](selection.csv) · [Ana kod](score.py) · [Kontroller](test_score.py)

- Taban `research/xyz-contribution-audit-20261226@ec774146e305a868a6336f975c0c52f0c64f816b`. Ana ve yarım ölçümün [makbuzları](../xyz_joint_classify_20261226/receipt.json) [ayrı](../xyz_joint_classify_20261226/receipt_half.json). Girişler `result/preparation/xyz_joint_classify_20261226/unpacked/{modelnet,scan}_dev.zip`. ModelNet SHA-256 c6a51320e9496b411a3cadb835884d68b547221c0b0d72671631112eaf6f6d79, Scan a8775bcf477b8b60bd06b3e483a3fb06a64801f4e47a177c3facc60543dd4342.
- Sonuç klasörleri `result/preparation/xyz_joint_classify_20261226/20261226T095535Z_xyz_joint/` ve `result/preparation/xyz_joint_classify_20261226/20261226T104509Z_xyz_half/`. Aynı kökte son eki `_complete.zip` olan arşivler mevcut. Girdi, etiket, sıra, anahtar, hareket ve tüm kaynak logitleri doğrulanır. [Doğrulama adımları](../xyz_joint_classify_20261226/README.md). Şekil aktarımındaki eski PCA sayıları ayrıca `result/preparation/xyz_transfer_20261226/20261226T144609Z_xyz_shapenet_pca_complete.zip` ve [eşli CSV](../xyz_transfer_20261226/shapenet_pca_paired.csv) içinde. Bu üçüncü arşiv katsayı seçimine girmez.
- L4, ModelNet40 XYZ önseli b06cec8f, DGCNN başlıkları 8cbefb80 ve 322179e9. Tam ve yarım Gauss için CPU üreteci nesne anahtarı ile tohumlandı. Anahtar, özgün eğitim satırı + koşul sırası × (9.840 ya da 2.309). Şiddet 5, tek çekim, aynı eşleşmelerde açık gradyan adımı 0,1/1,2, t80, dokuz çağrı, %95 SCD, t0. Onaylı F/I/C ve kapalı D/G/A. Arşivdeki esas yöntemin aralıkları için nesne bootstrap tohumu 20261229, yeni seçici için 20261227.
- Seçim, her koşulda tek başına verilebilen bir karardır. Skorlama önceden alınmış tahminler üzerinde yapılır. Kullanılacak varyantı seçmek için üç model çıktısı gerekmez. Ham nesnelerdeki koordinat tekrarları yüzey özetinden önce silinir. Komşu mesafesi tam eşit olduğunda ağaçtaki eşitlik çözümü sonuçları etkileyebilir. Temiz referansın her defasında aynı nesne dışarıda kalacak şekilde hesaplanması operasyonel bir test kuralı değildir. Gelecek yeni nesnelerde kalibrasyon sabitlenmelidir.
- Tabloda selected, zero, half, full ve oracle doğru sayısı. uses_* seçilen girdi sayısı. shuffled, her tür içindeki genlik atamaları rastgele karıştırılsa beklenen doğru sayısı. Her türde ilgili genliğin kullanım oranı, o genlikteki doğru sayısıyla çarpılıp toplanır. oracle her türün en yüksek doğru sayısının toplamı. diff_*, lo_* ve hi_* seçilen eksi ilgili sabit ayar, yüzde puan. Aralıklar nominal, çokluğa göre düzeltilmedi. Aynı nesnenin tüm bozulmaları birlikte yeniden örneklendi. Kalibrasyon ve gürültü çekimi sabit.
- Yerel CPU üzerinde deponun bu dalının kökünde çalıştır. Ham arşivleri veya kayıtlı tabloyu değiştirmez.

```sh
set -eo pipefail
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
E=knowledge/evidence/xyz_noise_20261227
replay=(uv run --no-project --python 3.11 --with numpy==2.4.6 --with scipy==1.17.1 python -B)
"${replay[@]}" -m unittest knowledge.evidence.xyz_noise_20261227.test_score
"${replay[@]}" "$E/score.py" | cmp - "$E/selection.csv"
```

[Run/Inference] Üç kontrol geçti. İki yerel hesap bayt düzeyinde aynı çıktı. Kendi sınıflandırıcısının temiz eğitim örneklerinden kalibrasyon ile t50 onaylı seçim eksi sıfır, ModelNet +0,56 [−0,44 … +1,56] ve Scan −0,83 [−2,39 … +0,61] puan. ModelNet referansı ile Scan −2,61 [−4,56 … −0,72]. Temiz kaynakla bu genlik seçici elendi. Yeni eş enerjili kovaryans ve dönüş kolları öneri aşamasında.
