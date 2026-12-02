# PointDA-10 ScanNet’te difüzyon girdisinin merkezi ve ölçeği

[Code/Plan, 2 Aralık 2026] Aynı 1.769 ScanNet test girdisi iki kaynak yönünde (ModelNet ve ShapeNet) değerlendirilecek. Her yönde o kaynağa ait yayımlanmış XYZ prior ve 10 sınıflı DGCNN birlikte kullanılacak. Her nesne için iki B1 yörüngesi, deney seed’i 2, N8/K80, t50 yüzey onayı, t20/t10/gerçek t0 ile eşit olasılık ortalaması. İlk kol 1 Aralık deneyinin özgün XYZ girdisini kullanır. İkinci kol hazırlanan 1.024 noktanın eksen başına ortalamasını çıkarır ve merkezlenmiş XYZ’nin tek bir popülasyon RMS değerine böler. Her DGCNN okumasından önce bu işlemi tersine çevirir. Nokta sırası, dolgu, maske ve indeksler korunur. Bu karşılaştırma merkezleme ve ölçeklemenin birleşik etkisini ölçer. [1 Aralık protokolü ve ham sonuçlar](../../pointda10_scannet_t50_20261201.md)

[Code] Her nesnenin iki kolunda ve her iki yönde aynı CUDA Gaussian çekimi kullanılır. Her çağrıdan önce seed `2*100003+özgün_id` geri yüklenir. Gaussian’ın SHA-256 değeri kaydedilir. Her nesne için uyarlamasız 10 logit, her kolun üç probundan 30 logit, PCA kararı, süre, merkez, ölçek, etiket, özgün kimlik ve girdi SHA-256 değeri saklanır. Yeniden sayım ham kaynak, her iki PM ve t0 doğrularını, sınıf bazlı doğru/tahmin sayılarını ve eşli düzelme/bozulmaları verir. Eski A100 arşiviyle kaynak, PM ve üç probun top-1 uyuşması ayrıca sayılır. Birbirine eşit tüm logitleri olan nesneler de kaydedilir. İki kolu karşılaştırmak için tarihsel tahmin ikamesi kullanılmaz.

[Artifact/Run, yerel] Bilimsel kaynağın 1 Aralık arşivindeki on dosyası ve kurtarılmış PCA yardımcısı, önceki dağıtımdaki resmî kaynakla birlikte 525 üyeli `worker.zip` paketinde. Paket 1.947.478 bayt, SHA-256 `95cdeaae8fc83b95f969f369a08ecb12abd28f20cbbcbec43d0531b835b3e93a`. Önceki sonuç ZIP’i (`d3a85e90…`) 1.769 girdinin ve iki yönün özgün logitlerinin kaynağıdır. Çalıştırıcı dört ağırlığın her birinin boyutunu, SHA-256 değerini ve yüklenmiş model durumunu doğrular. Yerel CPU testinde dört strict yükleme ve önceki model hash’leri geçti. Tüm girdilerde normalleştirip geri dönüşün en büyük mutlak hatası 3,58×10⁻⁷, resmî NumPy `unit_std` çıktısıyla PyTorch eşdeğerinin farkı en çok 5,01×10⁻⁶. Önceki sonucu iki kola kopyalayan tam 112 blokluk yerel arşiv testinde tarihsel PM ve terminal sayımları yeniden üretildi, tekrar edilen bloklar bir kez sayıldı ve yanlış etikete sahip blok reddedildi. [Girdi ve resmî checkpoint kimlikleri](../pointda10_scannet_t50_20261201/official_assets.json) · [Yürütme ve ham yeniden sayım](worker.py)

[Plan] Çalışma `tta-lion-scan-pm-a100-20261202-r9` isimli hazırlanmış A100’e atanmıştır. Önceki senkronlu B1 süreleriyle toplam 7.076 yörünge yaklaşık 23,2 dakika saf hesap gerektirir. Aktarım, sayaçlar, 112 Drive makbuzu ve arşiv denetimiyle tahmin 35–60 dakika, 8,16 CU/saat üzerinden yaklaşık 4,8–8,2 CU. Duvar saati sınırı 90 dakika, B1 başlangıcında en az 8 GiB boş bellek gerekir. Bir blokta tepe tahsis 8 GiB sınırını geçerse blok yazılmaz. Her iki kaynak için 32’şer nesnelik bloklar (son blok dokuz) içerik hash’iyle mühürlenir. Aynı çalışma kimliğinden devam edilirken kaynak kimliği, mevcut bloklar, ID, etiket ve girdi hash’leri yeniden doğrulanır. Nihai paket, geçmiş sonuç ZIP’ini ve bu çalışmanın kaynak paketini de içerir.

## Çalıştırma ve arşiv doğrulama

Paket bu çalışma ağacında `result/preparation/pointda_native_scale_20261202/worker.zip`. A100’e `/content/pointda_scale_worker.zip` olarak aktarılır, SHA-256 doğrulandıktan sonra `/content/pointda_scale_20261202` altına açılır. Dört doğrulanmış ağırlık aşağıdaki dizindedir. Başlatma anı +90 dakikanın Unix zamanını `DEADLINE` olarak geçir. Kurtarmada ilk bitiş zamanı aynen kullanılır.

```sh
CUBLAS_WORKSPACE_CONFIG=:4096:8 conda run --no-capture-output -n 3dd_tta_env \
  python -u /content/pointda_scale_20261202/worker.py run \
  --weights /content/pointda_native_scale_inputs/weights \
  --history /content/drive/MyDrive/thesis/result/pointda10_scannet_t50_20261201/20261201-161226_pointda10_scannet_t50_seed2.zip \
  --release /content/pointda_scale_worker.zip \
  --store /content/drive/MyDrive/thesis/result/pointda_native_scale_20261202/pointda-scale-20261202-seed2 \
  --deadline "$DEADLINE"
```

`POINTDA_SCALE_ARCHIVE` satırı nihai ZIP’in yolunu, bayt sayısını ve SHA-256 değerini verir. Drive’dan alınmış kopyanın tüm bloklarını ve ham sonuçlarını yerel çalışma ağacında tekrar doğrulamak için aşağıdaki komut kullanılır.

```sh
uv run --offline --no-project --with numpy python \
  knowledge/evidence/pointda_native_scale_20261202/worker.py verify "$ARCHIVE" "$SHA256"
```
