# Hazır ShapeNet-C ile CloudFixer ve Sıfır XYZ

26 Aralık 2026 · [Veri kökeni ve sınırlar](shapenet_integration_20261226.md) · [Yerel deneme kaydı](evidence/shapenet_flow_20261226/smoke.json) · [Çalıştırıcı](../scripts/run_shapenet_c.py)

[Run] **Tek nesne için yerel akış geçti.** Hazır ShapeNet-C'nin 55 sınıflı, 10.261 satırlı sürümündeki Gaussian şiddet 5, satır 0, tohum 0, B1. Ham dizin ve doğrulanmış ZIP'ten açılan dosyalarla aynı 385 skor elde edildi. Etiket ve altı karar 14. Bu bir Level 0 çalıştırma denetimidir. Yöntem seçimi veya başarı oranı çıkarmıyoruz. Bu satır artık görülmüş bir test örneği.

## Drive'daki paket ve temiz veri

[User report] Kullanıcı ZIP'i **Drive'ım → thesis → dataset** altına yükledi. [Run] Yerel kaynak `feature/shapenet-flow-20261226` çalışma ağacında `result/preparation/shapenet_flow_20261226/shapenet_c_10261_s5.zip`. [Open] Drive kopyasının baytları ilk Colab çalıştırmasında doğrulanacak. Paylaşım kısıtlı kalmalı.

[Run] **Temiz test verisi ve etiketler pakete dahil.** ZIP'teki `data/shapenet_c/data_original.npy` dosyası 10.261 × 2.048 × 3 sonlu float32 XYZ koordinatı içeriyor. `data/shapenet_c/label.npy` dosyası 10.261 × 1 int64, tüm 0–54 sınıfları mevcut. Aynı satır indeksleri temiz veri ve 15 şiddet-5 bozulma için tek etiket dosyasına başvuruyor. Paket eğitim ve doğrulama bölümlerini içermiyor. CAD kimlikleri ve tüm türlerde satır eşliği için [veri denetimindeki sınırlar](shapenet_integration_20261226.md) geçerli.

| Alan | Değer |
|---|---|
| ZIP boyutu | 4.005.459.416 bayt |
| Açılmış dosyalar | 26 dosya, 4.538.929.259 bayt |
| ZIP SHA-256 | `6b7dbd83f57ec1b170df8542e054b1bde213c4a490256c66446e6c56b795a933` |
| Varsayılan Colab yolu | `/content/drive/MyDrive/thesis/dataset/shapenet_c_10261_s5.zip` |

[Code] [Paketleyici ve doğrulayıcı](../scripts/shapenet_assets.py) hazır veri kaynağından seçilen 17 NPY'yi, `shapenet_jt.pth` ve `diffusion_model_transformer_shapenetcore.npy` ağırlıklarını, [CloudFixer f043e24](https://github.com/shimazing/CloudFixer/tree/f043e24414fcf4165fdc892abff21215c9989141) içinden altı Python dosyasını ve MIT lisansını içerir. Temiz veri `data_original.npy`, diğerleri `data_<tür>_5.npy`. Dosya adları ve boyutlar denetlenir. [Dizi ve ağırlık kimlikleri](evidence/shapenet_20261226/audit.json) ile kod özetleri uyuşmadan geçici klasör hedefe taşınmaz. Hedef mevcutsa üzerine yazılmaz. Çalıştırıcı seçilen girdi, etiket, iki ağırlık ve yazar dosyalarının özetlerini tekrar doğrular. Eski Point-MAE kayıt biçimi ancak sabit SHA-256 kontrolünden sonra açılır.

## Yerelde tekrar

[Code] Komutlar bu çalışma ağacının kökünden çalışır. `.cache/shapenet` Python 3.11 ortamı ve `.cache/shapenet_c` açılmış paket burada hazır.

```bash
.cache/shapenet/bin/python -B -m scripts.run_shapenet_c \
  --assets .cache/shapenet_c --device cpu \
  --corruption gaussian --start 0 --count 1 --seed 0
```

[Code] Yeni bir macOS arm64 çalışma ağacında gerekirse önce şu adımları çalıştır. `ZIP` mevcut dosyanın yoludur. İlk kurulumda `uv` kullanıldı.

```bash
uv venv --python 3.11 .cache/shapenet
uv pip install --python .cache/shapenet/bin/python torch==2.1.2 torchvision==0.16.2 \
  timm==0.4.5 numpy==1.26.4 scipy easydict pyyaml termcolor matplotlib
ZIP=result/preparation/shapenet_flow_20261226/shapenet_c_10261_s5.zip
.cache/shapenet/bin/python -B -m scripts.shapenet_assets unpack "$ZIP" .cache/shapenet_c
```

[Code] Paket yeniden üretilecekse `python -m scripts.shapenet_assets pack "$S" "$CF" "$NEW_ZIP"` kullanılır. `S` ilk denetimdeki `result/preparation/shapenet_20261226` dizinini, `CF` doğrulanmış CloudFixer kaynak kökünü, `NEW_ZIP` yeni bir dosyayı gösterir. Üye zaman damgaları ZIP özetini değiştirebilir. Yukarıdaki özet burada üretilen ZIP içindir.

## Bağlı Drive'dan çalıştırma

[Code/Open] [Standart Colab kurulumu](colab_cli_setup_20261017.md) ve [on hücre](../scripts/colab_environment_setup.ipynb) aynı VM'de tamamlandıktan sonra, Drive bağlı ve tek GPU görünürken aşağıdaki adım CLI üzerinden uygulanabilir. Ayrı çalışma ağacı mevcut `dev` çalışma dizinini ve derlenmiş uzantıları korur. Aynı revizyonda bir çalışma ağacı zaten hazırsa Git adımlarını atlayıp o dizini kullan. GPU'da henüz sınanmadı.

```bash
set -eu
cd /content/3DD-TTA
git fetch origin thesis-integration
git worktree add --detach /content/shapenet_flow 9acf693851dddcef9ad4dc765455284119892b6e
cd /content/shapenet_flow
export CUBLAS_WORKSPACE_CONFIG=:4096:8
conda run --no-capture-output -n 3dd_tta_env python -B -u -m scripts.run_shapenet_c \
  --drive-zip --device cuda \
  --corruption gaussian --start 0 --count 1 --seed 0
```

[Code] `--drive-zip` tek başına tablodaki yolu seçer. İlk kurulumda ZIP yerel diske geçici olarak kopyalanır. ZIP ve açılmış içerik birlikte yaklaşık 8,55 GB yer gerektirir. Boyut, SHA-256 ve 26 dosya doğrulandıktan sonra yerel veri `/content/shapenet_c` altında görünür. Geçici ZIP silinir. Aynı seçenek tekrar verilirse arşiv ve mevcut dosyalar yeniden doğrulanır. Uyuşmazlıkta işlem durur, var olan dizin korunur. `config.json` içinde `archive` kaydı yolu, boyutu, özeti ve dizinin tekrar kullanılıp kullanılmadığını gösterir.

[Code] Aynı VM'de sonraki çalışmalar için `--drive-zip` yerine `--assets /content/shapenet_c` kullanmak ZIP'i tekrar okumaz. Seçilen veri ve modeller yeniden doğrulanır. Temiz kontrol için `--corruption original` seçilir ve şiddet 0 olarak kaydedilir. Sonuçlar çalışma ağacının `result/` dizinine yazılır. CLI ile geri alınmalıdır. CPU ve GPU'da eşit uzaklıkların sıralaması ve rastgele sayılar farklılaşabilir.

## Karşılaştırmanın kapsamı

[Code] [Model bağlantısı](../scripts/shapenet_inference.py) her iki yöntemde aynı dondurulmuş ShapeNetCore Transformer önselini ve [55 sınıflı Point-MAE](../cfgs/tta_shapenet.yaml) kullanır. Katı yükleme yapılır. Girdi, etiket olmadan işlenir. Noktalar son sınıflandırma öncesine kadar dosyadaki uzunlukta tutulur. Sınıflandırıcıya FPS ile 1.024 nokta ve tüm belirteçler gider. Etiketler yalnız dizi denetimi ve karar sonrası sayımda kullanılır.

| Çıktı | Hesap |
|---|---|
| `source` | Dosyadan doğrudan FPS ve sınıflandırma |
| `aligned` | Uyarlama olmadan diğer kollarla ortak merkezleme, birim yarıçap, N noktalı FPS, tekrar birim yarıçap ve son FPS |
| `CF9`, `CF30` | Yazarın [CloudFixer fonksiyonu](https://github.com/shimazing/CloudFixer/blob/f043e24414fcf4165fdc892abff21215c9989141/adapt.py#L72) ile tek oy, sırasıyla 9 ve 30 Adamax güncellemesi. Her ikisi aynı satır anahtarıyla tekrar başlar |
| `XYZ_t0`, `XYZ_PM` | Tek [Sıfır XYZ](../cloudfixer_diffusion.py) yolu. t80'den t0'a 8 adım ve 9 ağ çağrısı, τ=0,1, %95 koruma, [t50 yüzey onaylı PCA](../cloudfixer_rotation.py). Son karar veya t20, t10, t0 olasılıklarının float64 aritmetik ortalaması |

[Code] [Önceki sıra](evidence/paired_final_20261220/protocol.py) ile anahtar `(seed × 16 + tür_indeksi) × 10261 + satır`. Gaussian örneğinde 20522. CloudFixer ve XYZ için ortak girişte standart sapmaya göre ölçekleme ve x ekseninde −90° dönüş uygulanır. Sınıflandırmadan önce +90° ters dönüş ve ortak hizalama yapılır. Uyarlamasız gidiş dönüşü 3×10⁻⁵ mutlak ve göreli toleransla kontrol edilir. Maskede en fazla 2.048 geçerli nokta var. `occlusion`, `density_inc`, `lidar` için tekrar belirlemede bozulma adı kullanılır. [Önceki rapordaki](shapenet_integration_20261226.md#cf-ve-sıfır-xyz-için-eklenecekler) P×P tekrar tablosu yerine `np.isin` kullanılıyor. N×N uzaklık hesabı kalır.

[Code] Her çağrı tek koşulu işler. `--corruption original` temiz kontrolü, diğer 15 seçim şiddet 5'i kullanır. `--start` sıfır tabanlı, `--count 1` varsayılan, `--count 0` kalan bütün satırlardır. Kesilmiş bir işi devam ettiren otomatik kayıt yok. Her çağrıda yeni bir sonuç dizini açılır. Standart yedi dosyaya ek olarak `rows.jsonl` satır kimliği, tohum anahtarı, maske özeti, dönüş kararı ve tahminleri, `predictions.npz` ise skorlar, kararlar, etiketler ve tanı sürelerini içerir. t0 ve PM süreleri üç sınıflandırmayı da içeren aynı yola aittir. CF9 ile PM eşit sayıda difüzyon çağrısı yapar. Toplam çalışma süreleri ayrıca ölçülmelidir.

## Kanıt ve açık sınırlar

[Run] Temel `295daf3`, dal `feature/shapenet-flow-20261226`, [denenen kod](https://github.com/BatuhanOrhon/3DD-TTA/commit/88cc038a933a17af8b4e5e14645b6f1fe7903f9a). İlk geliştirme denemesinde `20261226-091222_gaussian_0_1` farklı koşul sırasındaki 10261 anahtarını kullandı. Aynı nesnede altı karar da 14 çıktı. Son doğrulamada önceki iki veri kümesinin sıra kuralı kullanıldı. Aşağıdaki iki dizin bu son koddandır.

```bash
R=result/shapenet_c/pointmae_xyz_cf
.cache/shapenet/bin/python -B knowledge/evidence/shapenet_flow_20261226/verify.py \
  "$R/20261226-092019_gaussian_0_1" "$R/20261226-092116_gaussian_0_1" \
  "$R/20261226-094237_gaussian_0_1"
```

[Run] [Yeniden sayım](evidence/shapenet_flow_20261226/verify.py) iki CPU koşusunda yöntem sırasını, PM hesabını, kimlikleri, günlük ve CSV'leri karşılaştırır. Yedi adet 55 boyutlu skor vektöründe en büyük fark 0. Dönüş önerisi yüzey kontrolünü geçmedi, 2.048 noktadan 1.945'i korundu. Ağırlıklar değişmedi. Kapsam `partial`, yürütme `complete`. 105 ilgili test ve 43 alt test geçti. Sentetik yedi girdide koordinatlar, maskeler ve indeksler özgün okuyucuyla eşleşti. LiDAR 5163'te yalnız ön işleme ve kNN sınandı. 1.536 konum, dört geçerli nokta ve sonlu mesafeler elde edildi. Bu satırda model çalıştırılmadı.

[Run] Üçüncü dizin [Drive seçeneğinin eklendiği kodun](https://github.com/BatuhanOrhon/3DD-TTA/commit/9acf693851dddcef9ad4dc765455284119892b6e) yerel sınamasıdır. Saat 09.42 UTC'de `--drive-zip` parametresine yerel ZIP, `--assets` parametresine boş bir hedef yolu verildi. Aynı CPU örneğinde 385 skor, girdi kimliği, altı karar ve iki ağın durumları önceki iki çalıştırmayla aynı. Mevcut dizinin tekrar doğrulanması geçti. Eksik ZIP, yanlış boyut, yanlış SHA-256, yetersiz disk ve değişmiş yerel dosya denemelerinde işlem durdu. Önceki iki dizini tek başına denetlemek için son argüman atlanabilir.

[Open] CUDA yolu, LiDAR uç örneğinde tüm işlem, diğer koşullarda model çıktıları, temiz kontrol ve tam karşılaştırma açık. Aynı CPU ortamında veri, karar veya skor farkı tek örnekteki yerel paket eşliğini geçersiz kılar. Yazarların birebir test satırları doğrulanmadı. Bu 55 sınıflı kıyas, CloudFixer makalesindeki 10 sınıflı PointDA hedefinden ayrı tutulur. 3DD-TTA/LION, ek sınıflandırıcılar, eğitim ve tam kıyas bu görevin dışında. Veri, ağırlıklar, yerel sanal ortam ve ham sonuçlar özel kalır. Git'te kod, bu kılavuz ve küçük denetim kayıtları bulunur.
