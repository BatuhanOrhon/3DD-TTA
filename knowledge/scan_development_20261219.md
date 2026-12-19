# ScanObjectNN geliştirme bölmesi ve gözlemi koruma

**[Run/Decision, 19 Aralık 2026]** Üç geliştirme deneyi tamamlandı. CurveNet'te 10 türde başlangıçta ek Gauss gürültüsü vermemek mevcut D'ye göre pilotta +12,28 ve tekrarda +12,03 puan sağladı. Üç ayrı deformasyonda en çok kaynak doğrusunu ilk SCD hareketini yarıya indirmek korudu. D referansı, 5–30° t50 dönüşü ve geç PM korunuyor. Yeni birleşik sürüm ölçülmedi. Ayrı geliştirme nesneleri sınıflandırıcının eğitiminde görülmüş olabilir. Bu deneylerin hiçbiri 581 nesnelik ScanObjectNN-C test sonucu değildir.

[Sıfır başlangıcın formülü](#1541-utc--sıfır-çekim-neyi-değiştiriyor) · [Geometri ve sınıflandırma](#1558-utc--son-geometri-ile-sınıf-kararı) · [Hareket yönü](#1715-utc--tahmin-edilen-hareket-gerçek-bozulmayı-geri-alıyor-mu) · [60 nesne](#1512-utc--60-nesnelik-pilot-ve-tohum-tanısı-tamamlandı) · [120 nesne](#1709-utc--120-nesnede-tekrar-tamamlandı) · [Deformasyonlar](#1719-utc--ayrı-deformasyon-deneyi-tamamlandı) · [Yeniden sayım](#arşivden-cpu-ile-sonuç-denetimi)

![Üç sınıflandırıcıda D, yarım ilk hareket, sıfır başlangıç ve yerel CloudFixer'ın kendi kaynağına göre eşli doğruluk farkları](evidence/scan_development_20261219/effects.png)

[Code] [Grafik kodu](evidence/scan_development_20261219/plot.py) üç özet dosyasını kullanıyor. Her nokta kendi kaynak sınıflandırıcısıyla eşli farkı gösterir. İki aday arasındaki aralıklar için aşağıdaki doğrudan eşleştirilmiş karşılaştırmaları kullan.

## 19 Aralık 2026 · 13.05 UTC · Kurulum ve veri denetimi

[User report/Plan] Kullanıcı yeni Colab oturumunda [önerilen sırayı](plans/submission_20261218.md) ve ilk etkileşim olarak Drive onayını istedi. Atanacak tek A100, sahibi bu çalışma, dal `research/scan-development-20261219`, çalışma ağacı `3DD-TTA-worktrees/scan-development-20261219`. Temiz kaynak `91e277e3d013624ae670c437aa656055b79b00e8`. Ad `tta-scan-development-a100-20261219-r1`. CLI 0.8.1, başlangıç bakiyesi 505,42 CU, sunucuda sıfır tahsis. `colab start -s tta-scan-development-a100-20261219-r1 --gpu A100`. Kapasite yoksa sunucuyu inceleyip tekil A100 denemeleri yap. Başka oturuma bağlanma veya GPU türünü değiştirme.

[Code/Plan] Yerel `result/preparation/scan_development_20261219/pose/` altında `setup.sha256` özeti `594863fc4c75261bbe1a58b1c24fc0da74ed59a5d55404a79dc064694af92aa7`. `scripts/colab_environment_setup.ipynb` SHA-256 `f60db956118c25196f43ae02a00667485ddffbc73691e601134cb194f885559b`. Önceki doğrulanmış on hücrenin kaynak ve çalıştırma dosyası özetleri birebir eşleşti. `python3 -u setup.py` ile 1 tek başına, Conda yeniden başlatmasından sonra aynı makineyi denetle, 2, 3 kullanıcı Drive onayı, ardından sırayla 4–10. Yalnız 2’deki bilinen fastrlock hatası ertelenebilir. Ortam, CUDA, kaynak, veri, kontrol noktası, tekerlek kimliği veya Drive doğrulaması bozulursa dur. Kesintide makine ve uzak işaretleri denetlemeden tekrar başlatma.

[Plan] İlk faz kurulum ve gerçek tarama geliştirme verisi envanteri. Önce ScanObjectNN ana bölmesinin eğitim dosyalarını ve testle nesne/örnek çakışmasını doğrula. Model veya ayar seçimi yok. 581 test kimliği, yeni PointDA yönleri ve P1 geliştirme dışında. Tohum, ağırlık, parti ve bozulma bu ilk envanterde uygulanmaz. Takip eden aşamalar için CurveNet birincil, DGCNN ve PointNeXt ikincil. N8/K80, SCD, D ve CF30 korunacak. Tohumlar 0/1/2, B1 geometri, sınıflandırma yeterli bellek ve ısınma denetimiyle B32 başlangıç. Her aşamanın kimliği, kapsamı, başarısızlık sınırları ve ayarları puanlamadan önce burada sabitlenir.

[Plan] Kurulum ve envanter 45–80 dk, ~7–18 CU. Veri uygunsa sınırlı ilk geliştirme deneyleri dahil aynı A100 için tahmin 90–200 dk, 14–45 CU. Etkin işler için tahsisten itibaren en çok 240 dk, 54 CU, 13,5 CU/saat. Daha geniş aşamalar için gözlenen hızla planı güncelle. Hedef `MyDrive/thesis/result/scan_development_20261219/`, yerel `result/preparation/scan_development_20261219/` ve `result/scanobjectnn_c/scan_development_20261219/`. Girdi ve durum özetleriyle eşli devam, her blokta Drive doğrulaması. ZIP içinde kod, komut, ortam, kimlikler, ham çıktılar ve durum. Biten ve yarım arşivleri SHA-256 ile iki konumda denetle. Kapatma izni bu yeni makineye verilmedi.

## 13.06 UTC · Kullanıcının atadığı L4

[User report/Run] A100 talebi önkoşul hatasıyla sonlandı. Kullanıcı açtığı L4’ü bu işe atadı. Yeni A100 talebi yok. Tek oturum `tta-scan-development-l4-20261219-r1`, `gpu-l4-s-ass1a1-2aw0ihv0m6zcw`, 2,73 CU/saat, ilk gözlem 13.06.02 UTC. Boş Python çekirdeği kimliği `b96694ab5bbe`. CLI üzerinden atama başarılı. Yerel `setup_l4.sha256` SHA-256 `8dc073756b08608959a97837748ae54d5ac8b70a8c0df4dcc8eff799f71c98d6`. Aynı hücreler, oturum ve donanım denetimi L4’e göre düzenlendi. Kurulum ve envanter 45–95 dk, ~2,1–4,4 CU. İlk geliştirme deneyleri dahil tahmini 100–220 dk, ~4,6–10,1 CU. Etkin süre üst sınırı 17.06.02 UTC, 12 CU ve 3,1 CU/saat. L4 sürelerini A100 ile doğrudan karşılaştırma.

[Run] 13.07.10 UTC, yerel başlatıcı PID 48705, `result/preparation/scan_development_20261219/pose/setup.log`, aynı dizinde hücre günlükleri. Atanmış NVIDIA L4 23.034 MiB, VM `ad6eaa3e-73f6-4d8a-bc40-0d98ff8aac52`. İlk hücrenin bitiş işareti ve Conda yeniden başlatması doğrulandı. İki yeniden bağlantı girişimi CLI ön adımında koptu. Sunucu kimliği ve boş çekirdek denetlenerek sadece hata vermiş yerel istemciler sonlandırıldı. 13.09.23 girişimi `SAME_VM_AFTER_CONDA` verdi. İlk hücre tekrarlanmadı. 13.09.29 UTC’de ikinci hücre başladı. Ortam kurulurken 3. hücre ve Drive bekliyor.

[Code/Run] Ön inceleme, yalnız [önceki denetimin sabit sürümlü listeleri](evidence/scan_origin_audit_20261202/audit.json). Dört SHA-256 doğrulandı. `main_split.txt` içinde 2.315 ham eğitim ve 587 ham test dosyası, aynı dosya adı sıfır ama iki tarafta da görülen 230 sahne var. ScanObjectNN ve PointDA ScanNet test sahnelerini dışarıda bırakınca ham düzeyde 306 sahnede 1.083 eğitim nesnesi adayı kalıyor. H5’e aktarımda sayılar farklı olabiliyor. H5 sırasını kimlik kabul etme. Deney verisi henüz oluşturulmadı. Sonraki adım Drive'daki `MyDrive/thesis/dataset/scanobjectnn/h5_files/main_split/` altında asıl dosyaların kimlik ve şemasını kontrol etmek.

[Run] 13.16.07 UTC hücre 2 tamamlandı. Conda ve Python denetimi geçti. Yalnız kayıtlı fastrlock tekerleği istisnası görüldü. 13.16.10 hücre 3 Terminal’de başladı. `drive_consent_pending` bu L4’ün adını taşıyor. Google onayı ve Enter kullanıcıya bırakıldı. Kalan hücreleri başlatmadan önce 3. hücrenin uzak `.done` işareti, bağlama ve KNN tekerleği gereklidir.

[Run/Plan] 13.18 UTC. İlk izin istemi sırasında hücre 3 uzak `03_160c33b3dd83.failed`, `ValueError: mount failed` verdi. Her iki çekirdek boş, Drive bağlı değil. Uzak hata SHA-256 `ee72587000123dee85d0a57c3923205cd964c6381c90186c3836ffded370b5e4`. Başarısız istemin Terminal istemcisi durduruldu, dosyalar `pose/drive_attempt_01/` altında. Kesin neden doğrulanmadı. Uzak Colab paketinde varsayılan zaman sınırı 120.000 ms. İkinci denemede yalnız bu sınır 600.000 ms yapıldı. Yeni anahtar `03_bdba62242141`, `drive_retry2.sha256` özeti `a26ef1bde988e4dccbdf4b133a8a6a9d475e9289edc581bc1e98d337697d3e0c`. `python3 -u setup_retry2.py` aynı VM ve hücre 2 makbuzundan devam eder. 4–10 aynı kurulum dosyaları.

[Run/Open] 13.19.27 UTC `setup_retry2.py` yerel PID 50134, kayıt `result/preparation/scan_development_20261219/pose/setup.log`. İlk iki hücreyi atladı, hücre 2 makbuzunu doğruladı. Terminal’de “YENİ ONAY 2” istemi geldi. 13.21.07 itibarıyla `03_bdba62242141.start` var. Sonraki kontrol `drive_exit` 0, uzak `03_bdba62242141.done` ve `Drive and canonical third cell confirmed`. Başlatıcı bu denetimlerden sonra 4–10’a otomatik devam eder. Açık süreç varken tekrar hücre çağırma. Kapatma yetkisi yok.

[User report/Run/Plan] 13.39 UTC. Kullanıcı tekrar Drive onayı istedi. İkinci istemin Terminal çıkışı 0 olsa da uzak hücre 3 `mount failed` ile başarısız olmuştu, Drive bağlı değildi. Yerel `pose/drive_attempt_02/`, hata SHA-256 `fca87e2b5e0579528003845d18379802b861679f026f712a4376ac24515bc61a`. Aynı atama, bitmiş ilk iki hücre ve önceki bütçe korunuyor. `python3 -u setup_retry3.py` ile sadece hücre 3'ün bağlanma sınırı 25 dakikaya uzatıldı, yeni kimlik `03_a11c34e6a877`. `drive_retry3.sha256` özeti `8060a0676ab9865793a239d1904d9d34b61caa202d3edbf7ff9596e3b966282c`. Kuruluma devam için doğrulanmış uzak makbuz bekleniyor.

[User report/Run] 13.41.11 UTC kullanıcı yeni Google erişim iznini ve Enter’ı doğruladı. Terminal çıkışı 0, uzak `03_a11c34e6a877.done` doğrulandı. Drive bağlı, tekerlek 5.717 bayt. İlk iki başarısız işaret saklandı. `setup_retry3.py` PID 51310. 13.41.42 hücre 4 başladı. CLI ile `/content/drive/MyDrive/thesis/dataset/scanobjectnn/h5_files/main_split` altında `training_objectdataset.h5` ve `test_objectdataset.h5` görüldü. Orijinalleri salt okunur biçimde `result/preparation/scan_development_20261219/sources/` dizinine alıp SHA-256, kimlik, sınıf ve bulut çakışmasını denetle. Bu denetim testte yöntem ayarlamaz.

## Geliştirme kimliklerini kilitleme · 13.45 UTC

[Plan] Ölçümleri açmadan önce yalnız özgün OBJ_BG `training_objectdataset.h5` satırlarından seçim. [Yazarın biçim tarifi](https://github.com/hkust-vgd/scanobjectnn/tree/533e7e3bdca5a53825807136e5b9edd13f1cf34b#h5-files) ile uyumlu. H5’te sahne veya nesne anahtarı yok. Ham listeleri H5’e satır numarasıyla bağlama. Bu evrede **ayrı geliştirme nesneleri**, yalnız sınıflandırıcının eğitiminde görülmüş olabilecek örnekler. Hiçbir sonuca bağımsız test muamelesi yapma. Sınıf sayıları dengeli. NumPy PCG64, 20261219, sınıf 0–14 sırası, her sınıftaki eğitim satırlarını karıştır. İlk dört satırı geliştir (60), sonraki sekizi sonraki kontrol için ayır (120). Kalanlara yöntem uygulama. H5 satırı bütün bozulma ve tohumlarda tek bölümde tutulsun. Özdeş veya ölçek ve rijit harekete kadar çakışma adayı bulunursa incelemeden çalıştırma.

[Plan] Her geliştirme nesnesi için sabit 1.024 noktadan özgün gözlem ve şiddet 5’te Uniform, Gaussian, Impulse, Upsampling, Background, Rotation, Shear, Cutout, Density. Density Increase için 2.048’den 1.024 noktaya geç. Üretim tohumu 20261219, bütün yöntemlerde tüm girdi baytları aynı. Görev başına 60 temiz ve 600 bozuk karar. 15 sınıf dengesi korunur. Ağ gerektiren Occlusion ve LiDAR ile üç deformasyon dahil edilmez. Bu 10 türdeki pilotu 15 türdeki test skoruyla birleştirme. Test H5 yalnız çakışma ve girdi kimliği doğrulamasında kullanılır. Geliştirme için herhangi bir sınıflandırıcı sonucu okunmadan önce dosyaları ve kimlikleri kaydet.

[Run] [Hazırlık](../scripts/prepare_scan_development.py) ve [kimlikler](evidence/scan_development_20261219/development.json). Etiket, boyut, sonluluk ve maske kontrolü geçti. Eğitim–test çiftlerinde merkezlenmiş ve toplamına oranlanmış kovaryans özdeğerlerinin en küçük Öklid uzaklığı 0,000104159. 10⁻⁸ toleransında sınır ihlali ve eğitim içi aday çift yok. Bu bulgu aynı nesnenin ayrı örneklemelerini dışlamaz. Yazarın ham nesne listesinde eğitimdeki beş kutu ve bir masa, testteki beş kutu ve bir çanta sayısal olarak H5’te eksik. Hangi dosyaların elendiği çıkarsanmadı. Yeni panelde bölüm ve kimliklerin tamamı H5 satır numarasıdır.

[Code/Run] Yazar `107305f` sürümünden alınan fonksiyonların AST’leri yerel üreticidekilerle aynı. 1.024 başlangıç noktası ve sabit satır bazlı seçimle BFTT3D tür başına nokta sayılarına eşlendi. İki üretim aynı SHA-256 verdi. İki test geçti. Python 3.11, NumPy 2.4.6, h5py 3.16.0, SciPy 1.17.1 ile aşağıdaki komut yeni dosyaya yazar.

```bash
d=result/preparation/scan_development_20261219
python scripts/prepare_scan_development.py "$d/sources" "$d/pilot.zip" | cmp - knowledge/evidence/scan_development_20261219/development.json
```

[Plan] Şimdi L4 için pilot arşivini ve GSDTTA’nın CurveNet, DGCNN, PointNeXt ağırlıklarını SHA-256 ile parçalara ayır. Yalnız bu oturumun `/content/` alanına gönder. Hücre 10 başarılı olup giriş ve ağırlıklar yeniden doğrulanmadan model çalıştırma. `20261219T134500Z_scan_dev`. [19 Aralık ağırlık kimlikleri](evidence/gsd_scan_20261219/weights.json).

## Pilot · Önceden belirlenen karşılaştırmalar

[Code/Plan] Çalışma kimliği `20261219T134500Z_scan_dev`. Girdi ve denetim `b7dcc70`, çalışma [pilot.py](evidence/scan_development_20261219/pilot.py). Pilot için tüm kimlikler ve koşullar `development.json` dosyasında kilitlendi. Tohum 0, 1 ve 2. Her kimlik ve bozulmada aynı rastgele girdiyi D ve müdahale paylaşıyor. Gözlem XYZ olarak ölçeklenip CloudFixer’ın referans çerçevesine taşınıyor. Uyarlamada etiket kullanılmıyor. Dondurulmuş yazar CurveNet birincil, DGCNN ve PointNeXt ikincil. N8/K80, SCD τ=0,1 ve %95 tutma, 5–30° t50 yüzey testi ve 20/10/0 olasılık ortalaması önceki gibi.

1. Kaynak ve aynı önselli 30 adımlı yerel CloudFixer. Yazarın adapt.py fonksiyonu, tek oy, sınıflandırıcı sabit. Aynı uzaklık toplamı için kurulumdaki çift yönlü Chamfer CUDA işlemi. Rastgele sayıların kullanım sırası iki yöntemde farklı. Bu bir L4 kontrolü.
2. İlk Gauss çekimi olağan veya sıfır, PCA açık veya kapalı. Aynı D örnekleme çekimi, PCA reddinde aynı sonuç yeniden kullanılır. Tamamen deterministik sıfır çekim yalnız ilk tohumda çalışır. Kaynağa göre tek skor, farklı D tohumlarına karşı eşli karşılaştırma. Bağımsız tekrar sayılmaz.
3. Tek müdahale t80’de SCD’den çıkan her noktayı aynı indisli gözlemle yarı yarıya birleştirmek. Yani ilk hareketi yarıya indir. Sonraki adımlara ve gürültü tahminine dokunma. İlk temiz ve SCD sonrası kestirimleri, yeni ara kestirimi, t0 ve PM’yi kaydet. Yeni kolda t50’de kabul farklılaşabilir.
4. Ana karşılaştırma on türde yeni kol eksi D. Birincil modelde %95 eşli nesne bootstrap alt sınırı sıfırın üstündeyse ve temiz doğruluk ile dört gürültü türü ortalaması gerilemiyorsa sonraki doğrulamaya aday. Sınıf başına dört nesnelik örnekleme nedeniyle aralıklar keşifsel. Kaynak, CF30, her tohum ve grup için ayrı karşılaştırma, düzeltme ve zarar sayıları. Diğer altı tür, tam testteki 11 tür ile bir tutulamaz. Eşik taraması yok. İyileşme iddiası için ayrıca yeni örneklerde tekrar gerekir.

[Plan] 11 koşul × 3 tohum × iki blok (32,28) = 66 blok, 1.980 girdi. Geometri B1, GSDTTA sınıflandırıcı protokolü B32. Isınma en çok noktalı Upsampling, her modelde bellek ve süre. Her bloktan sonra Drive’a SHA özeti ile doğrulama. Biten bloklar kimlik, ağırlık ve paket aynıysa yeniden hesaplanmaz. Çalışma süresi L4’te ilk ölçüme kadar yaklaşık 45–120 dk, 2,1–5,5 CU. Kurulum dahil önceki 17.06.02 UTC ve 12 CU sınırı geçerli. On hücre doğrulaması, ağırlık, cihaz ve Drive zorunlu. Geçişler ve P1 henüz açılmadı.

[Run] 13.52 UTC. 4. hücre, CUDA 12.1 ve GCC 11.4 başarılı. 5. hücre başladı. İlk taşıma denemesinde eski A100 donanım beklentisi yerelde durdu. Atanmış L4 ve uç nokta doğrulaması sonrası 13.50’de girdi parçalarının CLI aktarımı tamamlandı. 2 girdi testi ve 13 ölçüm testi geçti. Bunlar sınıflandırma sonucu değildir.

## 13.59 UTC · Pilot ön kontrolleri

[Run] EMD 13.53.55, Chamfer 13.56.30'da tamamlandı. PointNet++ devam ediyor. Kaynak `57559ca66aec3cfa808f4c641ed8a1ad548074e5`. İki korumalı Drive onay hatasının izleri saklandı. Üçüncü isteğin onayı geçerli. Yerel doğrulamada 660 dizinin tümünde ölçek ve dönüş sonrası kaynak geometri ile giriş eşleşti. Yazarın CloudFixer koduna CPU üzerinde uzaklık işleminin PyTorch karşılığıyla tek nesnede 30 adım uygulandı. Çıkış şekli ve sonluluğu doğru. Dört koşulda gerçek XYZ ağırlığıyla ilk SCD hareketi yarıya indi ve t80 düzeltme öncesi tahminler birebir eşleşti. Bunlar doğruluk veya CUDA eşliği ölçümü değil.

[Code/Plan] `result/preparation/scan_development_20261219/` içinde `pilot_science.zip` SHA-256 `2bbb36e19cdb5488f3d567ab6f398ba814733ac1403d1213a0ff81d1b628ca79`, `scan_dev_launch_2bbb36e19cdb54.py` `fcd1a38e10251087590a4865dffcec4e04495894a9876ff7ce25117508fbe601`, `exec_pilot.py` `b65082ab073aec385f6b5496438a76661af868b3cc3e81e6847a546b0620bd1a`. Kod ve giriş parçaları CLI üzerinden yüklendi. Tüm kurulum makbuzlarından sonra aşağıdaki komutla çalıştır. Önseli ve PointNeXt bağımlılıklarını önceki kayıtlı paketten al, test dizilerini çıkarma. Her çıktıyı `MyDrive/thesis/result/scan_development_20261219/20261219T134500Z_scan_dev/` altında koru. 40 saniye aralıklı izleme, 2.400 saniye CLI sessizlik süresi. VM ve mevcut iş denetimi olmadan ikinci bir iş başlatma.

```bash
colab exec -s tta-scan-development-l4-20261219-r1 -f result/preparation/scan_development_20261219/exec_pilot.py --timeout 2400
```

[User report/Plan] [LION tam testinde](lion_scan_surface_pm_20261202.md) eski ve yeni sürüm arasında 105 doğru farkının 95'i olasılık birleştirme kazancından geldi. Bu nedenle pilotta terminal ve t20/t10/t0 ortalamasını, ilk kestirimde bozulan ve sonradan geri gelen kararları, temiz, dört gürültü ve altı diğer türü ayrıca say. CF30'a kıyasla kaynağın hatalarından düzeltilenler ile kaynağın bozulan doğruları ayrı yorumlanacak. Müdahale ölçütünü değiştirme ve bu sayımlardan yeni ağırlık seçme.

## 14.03 UTC · Önceki LION ve CurveNet sonuçlarının ayrıştırılması

[User report/Run] Kullanıcı daha önce LION ile de kaynağın altında kalıp kalmadığımızı sordu. Bu kayıt yeni L4 sonucundan ayrı bir yeniden sayım. [Eski ve yeni LION](evidence/lion_scan_surface_pm_20261202/per_corruption.csv), [kaynak ve CF30](evidence/cloudfixer_scan_20261128/per_corruption_and_clean.csv) ve [XYZ t50](evidence/scan_t50_five_20261201/per_corruption.csv) tablolarında her bir türün adı, 581 paydası, eşleşen ham kaynak ve CF30 doğru sayıları kontrol edildi. Kaynak ve CF'nin bağımsız sütunları olan tablolar karşılaştırıldı. Point-MAE, şiddet 5, seed 0. Sayılar bozuk veri üzerinde doğru karar yüzdesi.

| Point-MAE | n | Kaynak | XYZ t50 | LION t50 | Eski LION N8 | CF30 |
|---|---:|---:|---:|---:|---:|---:|
| 4 gürültü | 2.324 | 25,13 | 31,88 | 32,31 | 36,49 | 43,76 |
| Diğer 11 | 6.391 | 37,33 | 31,53 | 37,90 | 38,02 | 39,16 |
| 15 tür | 8.715 | 34,08 | 31,62 | 36,41 | 37,61 | 40,39 |
| Background, diğer 11 içinde | 581 | 37,01 | 23,41 | 32,53 | 32,36 | 41,14 |
| Rotation, diğer 11 içinde | 581 | 28,92 | 30,81 | 31,84 | 29,78 | 43,20 |

[Inference] İki LION sürümü de toplamda kaynağı geçiyor, ikisi de CF30 gerisinde. Background kaybı LION ile de var. LION t50 ile XYZ arasındaki 417 doğru farkının 407'si kalan 11 türden. Eski LION ile LION t50 arasındaki 105 doğru farkının ise 97'si gürültüden. Eski ve yeni LION terminal sayıları gürültüde 755 ve 745, kalan 11 türde aynı 2.413. Dört gürültüde terminale eklenen doğru sayısı eski PM ile 93, yeni PM ile 6. Bu, geçmiş iki LION sürümünde dönüş ve yörünge de değiştiğinden saf bir oy zamanı etkisi sayılamaz. [Kaynaklar ve sınırlamalar](lion_scan_surface_pm_20261202.md).

[Run] [Eski CurveNet](cloudfixer_scan_20261128.md) için kaynak %52,07, eski LION %56,29, CF30 %58,85. Yeni LION t50 tam eşli CurveNet satırı yok. [GSDTTA CurveNet yazar ağırlığı](evidence/gsd_scan_20261219/curvenet/per_corruption.csv) ile `author_source` referanslı yalnız n=581 olan bozulma satırları toplandı. `all15` özet satırı ve temiz satır dışarıda. Diğer iki mimariyle birleştirilmiş [üç model ortalaması](gsd_scan_20261219.md) ayrı.

| GSDTTA CurveNet | Kaynak (%) | D (%) | CF30 (%) | D düzeltme / zarar | CF30 düzeltme / zarar |
|---|---:|---:|---:|---:|---:|
| 4 gürültü | 43,50 | 54,91 | 67,81 | 433 / 168 | 646 / 81 |
| Diğer 11 | 56,55 | 49,62 | 54,39 | 306 / 749 | 411 / 549 |
| 15 tür | 53,07 | 51,03 | 57,97 | 739 / 917 | 1.057 / 630 |

[Inference] 605 doğru farkı içinde gürültüde 213 eksik düzeltme ve 87 fazla zarar, diğer 11 türde 105 eksik düzeltme ve 200 fazla zarar var. İlk müdahale son bileşeni hedefliyor. Yalnız korumayı artırmak gürültüdeki eksiği gidermeyebilir. Test nesneleri üzerinde ayar seçimi yok.

[User report/Plan] Kullanıcı aynı L4 açıkken izleyen hipotezleri tek tek faz öncesi onay istemeden sınamamızı istedi. Kapsam ScanObjectNN geliştirme ve veriye dayalı takip. Sadece bu oturum, mevcut 17.06.02 UTC ve 12 CU sınırları içinde. Kapatma yetkisi ayrı. 14.00.28'de 7. hücre geçti. 8. hücre sürüyor.

[Run/Plan] 14.10 UTC · 8. hücre 14.07.35, 9. hücre 14.08.41'de geçti. 10. hücre iki ağırlığı kopyaladıktan sonra gömülü doğrulayıcının 8. satırında doğrudan A100 aradı. `10_968b92fb4f06.failed`, yerelde `pose/guard10_140844836424.log` saklandı. Ana çekirdek boş, önceki sekiz uzak makbuz geçerli. Bu L4 için yalnız 10. hücrenin donanım kontrolünü tek CUDA cihazı ve tam `NVIDIA L4` eşitliğine uyarla. Aynı VM, `pose/resume10.py`, `cell_10_l4.py` özeti `f58f341fa589a37beccb20e454450c425ecc0322b2db13200a74ebf307926517`. Arşivde iki sürümü sakla, yeni hücre kimliğini denetle. Özgün defter ve diğer kontroller değişmedi. İlk çalışma paketi henüz çalıştırılmadı.

## 14.12 UTC · Etkin paket

[Run/Code] Ana çekirdek boş. Onuncu hücre L4 kimlik kontrolüyle 14.12.09'da geçti. `canonical_verified.json` SHA-256 `c4680983f7fbec41c7fe7cea73bb0f003e62e97ef013fc21c0fa337f693a8363`. Uzak depo `a458cd46bba1288a3f41302548bc777700cbc7d4`, PyTorch 2.1.2+cu121, FPS, KNN, EMD, Chamfer, CUDA tensör, veri ve ağırlıklar başarılı. Varlık makbuzundaki tüm girdiler önceki Scan FPS A100 ile birebir aynı. İlk paketteki çalıştırma hücresinin yerini aşağıdaki alıyor. İki paketin araştırma kaynakları eşit. Sadece 10. hücre ve kimlik kayıtları değişti. Önceki başarısızlık günlüğü ve özgün hücre yeni pakette saklandı.

[Plan] Kod `57559ca`, paket `3917b4f012b9cfc636b89bfd7db459e4a9b5e6265c0f92297c9bafda3a10a56e`, başlatıcı `c0ca6fc53bd4c441006b0d561519004c3f0f44307cae2b884349e540367bfba4`, komut dosyası `418841610c3d2810a424d044bae5e95f1e69162f68754605f6154364f875f1c4`. 66 blok, aynı duruş ve maliyet sınırları. İlk iş `colab exec -s tta-scan-development-l4-20261219-r1 -f result/preparation/scan_development_20261219/exec_pilot_l4.py --timeout 2400` ve `run.log`. Yerel ek karar sayımı `a55ed99`.

[Run] 14.12.40 UTC civarı başlatıldı. Yerel istemci PID 54820, uzak izleyici PID 39047. Girdi, önsel ve OpenPoints doğrulandı. Model yükledikten sonra L4 boş/toplam 23.248.109.568 / 23.659.151.360 bayt. En büyük nokta sayısıyla B32 ısınmada CurveNet 2.057,15 MiB / 1,209 sn, DGCNN 4.810,14 MiB / 0,590 sn, PointNeXt 1.855,14 MiB / 0,133 sn. İlk 32 girdilik blok 51,70 sn ve 2.539,56 MiB, 14.16.47'de Drive'dan geri okundu. B1 geometri korunuyor. 66 blok tahmini yaklaşık 55–70 dk ve 2,5–3,2 CU. Önceki duruş sınırları içinde. `a55ed99` ile ek karar sayım testi dahil 13 test geçti.

## 14.18 UTC · İkinci adım, tohumlar arasında tekrarlanan hatalar

[Plan] İlk hipotez için hiçbir doğruluk görülmeden, aynı kayıtlarla ikinci bir tanı belirledik. İlk tahminin veya PM'nin kaybettiği kaynak doğruları rastgele başlangıca mı bağlı? 66 blok doğrulanınca ayrı CPU hesabıyla her nesne ve bozulmada üç tohumu birlikte tut. Üçünde de doğru olan kaynak kararlarını seç. Bunların kaçında D'nin bir, iki veya üç kez hata yaptığını, üçünün de hata yaptığı kararların kaçında CF30'un her seferinde doğru olduğunu yaz. Kaynak değişen kararları ayrıca say. Tohumlardaki yanlışların sınıfları eşit olmak zorunda değil.

[Plan] D'nin tek yörüngede t20/t10/t0 olasılık ortalaması için üç ayrı tohumdaki ortalama doğruluğu, aynı sınıflandırma çağrısı sayısında üç ayrı yörüngenin t0 olasılıklarını bir kez ortalayan sürümle eşleştir. İkinci sürümde difüzyon çağrısı 9 yerine 27. CF30'un üç yörüngeli t0 karşılığı üç onarımın ortalaması ve 90 güncelleme. Bunlar maliyet eşliği veya yeni ana yöntem iddiası taşımaz. Ana tanı CurveNet'te on türde üç terminal oyu eksi tek yörüngeli D'nin nesne düzeyinde eşli %95 aralığı. Sıfırı aşan kazanç ve tüm tohumlarda kalıcı zararlar birlikte yorumlanır. Üç kez yanlışların sıklığı sistematik bir örüntüyü düşündürebilir, nedenini kanıtlamaz. Dört gürültü, kalan altı tür ve temiz panel de ayrıca verilecek. Ayırdığımız 120 kimlik bu analizde açılmaz. Girdi ilk deneyin doğrulanmış arşivi, yalnız CPU, ~1 dk, ek GPU hesabı yok.

[Run] 14.37.07 UTC · Tohum 0 için 22/22 Drive makbuzu, toplam 22/66. 660 eğitim girdisi, blok süreleri toplamı 1.271 sn. Maksimum 4.824 MiB. `result/preparation/scan_development_20261219/run.log` ve Drive'da `original_0_00.npz` ile `density_inc_0_32.npz` arasındaki tüm sıralı kayıtlar. Başarı ölçütleri sabit. Tohum 1 ve 2 devam ediyor. [Ek sayım](evidence/scan_development_20261219/transitions.py) `4064e36`, yerel doğrulama iki test. Test veya yedek geliştirme kimliği eklenmedi.

## 15.12 UTC · 60 nesnelik pilot ve tohum tanısı tamamlandı

[Run] [Makbuz](evidence/scan_development_20261219/receipt.json) · [Özet](evidence/scan_development_20261219/summary.csv) · [Her tür](evidence/scan_development_20261219/per_corruption.csv) · [Kararlar](evidence/scan_development_20261219/transitions.csv) · [Tohumlar](evidence/scan_development_20261219/seed_check.csv). Son blok 15.11.47. Drive ve yerel SHA-256 `8e333271f9c6410fe4699757d5d4061d496b7936929844a2d4d6e5813a59a77d`. Yerelde `result/scanobjectnn_c/scan_development_20261219/20261219T134500Z_scan_dev.zip`, Drive'da `MyDrive/thesis/result/scan_development_20261219/archives/` altında kimlik ve SHA. 12.183.889 bayt, 154 üye, 66 blok, 1.980 nesne/koşul/tohum girdisi, 95.040 sınıf skoru vektörü. Kaynaklar, CRC, komut, ağırlıklar, ham girdiler, kimlikler, etiketler ve iki CSV yeniden doğrulandı. Blok toplamı 3.349,04 sn, 4.824,43 MiB tepe. Başlatma ve yedekleme dahil ~59 dk, 2,7 CU. Kurulum dahil bakiye farkı yaklaşık 5,55 CU.

| On bozulmanın ortalaması (%) | Kaynak | D | Yarım hareket | Sıfır çekim | CF30 | Yarım − D, puan ve %95 aralık |
|---|---:|---:|---:|---:|---:|---:|
| CurveNet | 74,17 | 72,56 | 79,78 | 84,83 | 85,22 | +7,22 [+3,06, +11,72] |
| DGCNN | 77,67 | 69,89 | 79,00 | 83,50 | 79,83 | +9,11 [+5,89, +12,67] |
| PointNeXt | 65,67 | 53,06 | 68,44 | 77,67 | 73,83 | +15,39 [+10,94, +20,06] |

[Run/Inference] CurveNet'te D'ye göre +8,33, +7,17, +6,17 puan. Temiz %95,56 → %100, dört gürültü %70,83 → %76,39, diğer altı %73,70 → %82,04. Kaynağa göre +5,61 [+2,44, +8,61]. 1.800 karar içinde D'nin 189 kaybı 56'ya indi. Kaynak hatalarındaki düzeltmeler 160'tan 157'ye indi. CF30'da 87 kayıp ve 286 düzeltme var. İlk kestirimdeki 426 kaybın 161'i D'de, 41'i yarım hareketle sonuca taşındı. Aday tekrar ölçütünü karşılıyor. CF30 karşısındaki düzeltme açığı 126'dan 129'a çıktı. Koruma katkısını tam çözüm olarak yorumlama.

[Run/Inference] PCA kapalı eksi D +0,50 [−0,33, +1,83]. Sıfır çekim eksi D +12,28 [+7,72, +17,17], PCA kapalı sıfır %85,50. Sıfır başlangıç bir kez çalıştı. Tekrarlanmış üç sonuç olarak sayılmadı. D'nin tek yörünge ortalaması terminale net 3 ek doğru getirdi. Üç ayrı terminalin ortalaması %74,00, tek yörüngeli D farkı +1,44 [−0,22, +3,11]. 445 kararlı kaynak doğrusunun 40'ı bir, 19'u iki ve 37'si üç tohumda da D ile bozuldu. Son 37'nin 30'u ilk t80'de de her seferinde yanlış, 17'si CF30'da her seferinde doğru. Tohum ortalaması tek başına yeterli açıklama sağlamıyor.

[Open] Temiz kaynak üç mimaride de %100. Bu, sınıflandırıcıların eğitim nesnelerine aşinalığıyla uyumlu. Teste taşınan doğruluk veya sahne ayrımı göstermiyor. Yeni 120 nesnede tekrar ile rastlantısal seçim riskini kontrol et.

## 15.13 UTC · İkinci geliştirme paneli

[User report/Plan] İlk aşamayı bitirince aynı L4'te önerilen sonraki hipotezleri yürütme talimatına dayanarak `20261219T151400Z_scan_repeat`. Önceden ayrılan 120 ham eğitim satırı, sınıf başına 8. Aynı üç yazar modeli, aynı XYZ, aynı koşullar, tohumlar 0/1/2, B1 geometri, 32/32/32/24 sınıflandırma, 132 blok ve 3.960 girdi. Birincil yarım hareket − D ve aynı tekrar kapısı. Ek hipotez başlangıç çekimini sıfırlamanın D'ye göre kazancı ve CF30'a kalan fark. Sıfır kolu tekrarlı saymadan nesneyi birlikte çek. Kaynak, temiz, gürültü, diğer altı ve CF30 düzeltme/kayıp karşılaştırmaları zorunlu. İki müdahaleyi birleştirme. Bu panel eğitilmiş kaynak modelinden bağımsız bir test sayılmaz.

[Plan] İlk aşamanın süre sınırı içinde tamamlandığı doğrulandı. Aynı tahsis ve 12 CU toplam, 3,1 CU/saat üst sınırı sürüyor. 2,73 CU/saatte iki kat hacim için beklenen ~112–120 dk, 5,1–5,5 CU. Yeni fazın son saati 17.25 UTC (ilk tahsisten en çok 259 dk, ~11,8 CU). Böylece pilot için belirlenen 17.06 sınırı ikinci faz için 19 dk uzatıldı. En geç sürede veya bütünlük, donanım, Drive hatasında dur. Yeni ZIP `result/scanobjectnn_c/scan_development_20261219/20261219T151400Z_scan_repeat.zip`, aynı Drive kökünde yeni kimlik, her blok için aynı doğrulanmış devam ve arşiv prosedürü. Pilot sonuçlarını tekrar çalıştırma. Dört PointDA yönü ve P1 korumada.

[Code/Plan] 15.15 UTC · Sürüm `ddcd4a70be1363530c39e8fa1ce4efa6ca32eb66`, [tekrar kimlikleri](evidence/scan_development_20261219/repeat/development.json) ilk paneldeki `reserve` satırlarına eşit. İkinci dosyada `reserve` dışarıda tutulan ilk 60 satırdır. Yerel 16 test geçti. `scripts/prepare_scan_development.py` için önceki komuta `--repeat` ekle ve yeni dizine yaz. İki üretimin özeti `fb3fef671168edf655288ebf143b08a463b8ff0474ab1cb67aee29c60bc706b4`. Yeniden sayımda `SCAN_DEV_PANEL=repeat` gerekir. Paket `9dbd51146707b52717787dfbe521d41f056aca90b2c5c5f15a9220ec1afeac0d`, başlatıcı `3557a252f80d89208fccf96754912b341e78634355c0fceee1cfc9011aaff145`, komut dosyası `66253b16a94154948aca51d5ca84d9ea67a5945034a7e75243c46008027f43e5`. Aynı cihaz, boş ana çekirdek, değişmeyen 2,73 CU/saat, bakiye 499,64. Önceki sonuç ve kaynak dizinlerinden ayrı yürüt.

```bash
colab exec -s tta-scan-development-l4-20261219-r1 -f result/preparation/scan_development_20261219/repeat/exec_pilot_l4.py --timeout 2400
```

[Run/Plan] 15.17 UTC · İkinci panelde L4 aynı boot kimliği, yerel PID 59538, uzak izleyici PID 54626, `result/preparation/scan_development_20261219/repeat/run.log`. Isınmalar B32 CurveNet 2.057,15 MiB / 0,777 sn, DGCNN 4.810,14 MiB / 0,591 sn, PointNeXt 1.855,14 MiB / 0,133 sn. Tohum 0, ilk 32 örnek 51,8 sn ve 2.539,56 MiB. İlk Drive kaydı doğrulandı. Sıfır çekim eksi CF30, eksi yarım hareket ve eksi PCA'sız sıfır çekim aynı nesne kümeleri üzerinden %95 eşli aralıkla raporlanacak.

## 15.20 UTC · Olası etkileşim kontrolü, yalnız ilk 60 satır

[Plan] Eldeki ilk 60 satırda iki tekil müdahale de D'yi geçiyor. Bunlar aynı başlangıç hatasını gideriyorsa yarım hareketin sıfır çekim üzerindeki ek etkisi azalabilir. 120 nesnelik sabit tekrarda bu iki etkiyi ayrı sınamayı bitir ve yedeğini doğrula. Ardından kalan süre en az 12 dk ve toplam 12 CU korunuyorsa ilk 60 satırda eksik dördüncü koşulu ölç. Aynı ayarlar ve PCA ile sıfır çekim artı ilk SCD hareketinin yarısı. Önceden kaydedilmiş D, yarım, sıfır, CF30 ve kaynak skorlarını kullan. Ortak kaynağın kararlarını tekrar doğrula. Ek adayın ilk 60 satırla sınırlandırılması nedeniyle bu tanı yöntemi seçmek veya nihai başarı iddiası için kullanılamaz.

[Plan] Yeni ana soru CurveNet'te on türde (birlikte − sıfır) − (yarım − D) etkileşimi. Üç olağan tohumdaki farkı ortala, tek sıfır çekimi bir kez kullan. Her nesnenin koşullarını birlikte çekerek 10.000 kez %95 eşli aralık. Üst sınır sıfırın altındaysa yarım hareketin sıfır başlangıca ek etkisi olağan başlangıca göre daha küçük. Bu bulgu tek başına aynı mekanizmayı kanıtlamaz. Ayrıca birlikte − sıfır, temiz zarar ve gürültü etkisini ver. Belirsiz veya olumsuz tüm sonuçları kaydet. Esas 120 satırlık tekrara bu kolu ekleme, yeni ayar seçme.

[Plan] Kimlik `20261219T152000Z_scan_interaction`, ilk 60 × 11, B1, B32/28, 22 blok, üç sınıflandırıcı, sıfır çekim için yalnız tohum 0, N8/K80, t50 5–30°, geç PM. İlk fazda tohum 0 ile 1 arasındaki süre farkı ~234 sn. Sıfır kolu ve PCA kontrolüne karşılık gelen bu farka ve sınıflandırma yüküne göre tahmin 4–9 dk, 0,18–0,41 CU. Bütün işler için 17.25 UTC ve 12 CU sınırı korundu. Aynı VM, aynı Drive kökünde ayrı kimlik, `result/scanobjectnn_c/scan_development_20261219/20261219T152000Z_scan_interaction.zip`. Aynı makbuz, özet, arşiv ve kesintide geri okuma ilkeleri geçerli. Süre veya cihaz uygun değilse başlatma.

[Code/Plan] [Etkileşim kodu](evidence/scan_development_20261219/interaction.py) `d3d42e02996d0454e57ba26a9617d8443493d195`. Sentetik kontrol için ilk arşivdeki sıfır çekim skorlarını iki tarafta kullanınca 22 blokta fark sıfır. Önceki 66 blok ve bütün özetler yeniden doğrulandı. Paket `32372dff8a3ea557ac74727d6399af1d60d79b8957f49b55dce5d9e8a1158b71`, başlatıcı `9d2195a2c4f2164f379d43f93541d09b62da51a9495a768d4a89d29ebcadebfc`, komut dosyası `9443613797e8e9d5f22831ee1e38917b8939fd2e3d08d495707fc15493eaba05`. Gerekirse `colab exec -s tta-scan-development-l4-20261219-r1 -f result/preparation/scan_development_20261219/interaction/exec_pilot_l4.py --timeout 2400`. 15.23'te yalnız kod aktarıldı. Öncelik aşağıdaki yeni kapsam bulgusuyla değişti.

## 15.25 UTC · Eksik deformasyonların önceliği

[Run/Inference] `origin/thesis-integration@2363643` üzerindeki güncel denetimi okuduktan sonra bir düzeltme yaptık. Yazar modellerinde tarihsel 1.031 net kaybın 581'i FFD, RBF ve ters RBF'de. Bunlar 581 ayrı nesne demek değil. CurveNet'te pilotun 10 türüyle aynı adlı test türlerinde D net +29, kalan beş türde −207. Bu yüzden 60 ve 120 nesnede tekrar etse dahi on türde bir kazanım tüm ScanObjectNN-C'yi açıklamaz. Cutout ve Density girdilerinin başlangıç nokta alt kümesi de pilotta temizle aynı. Yayın denetiminde tarihsel testte bu örtüşme kısmi. Bunlar kapsam sınırlamaları. Devam eden protokolü değiştirme.

[Plan] Ek süreyi kullanırken 120 nesne sonrasında etkileşimden önce üç deformasyonu sınamak daha bilgilendirici. PyGeM [mathLab v2.0.5](https://github.com/mathLab/PyGeM/tree/3863518677e17e70d3cce88d8cdb449b03f0a7c0), `datasets_mate/create_corrupted_dataset.py` özeti değişmedi. 15 sınıfta önceki dört artı sekizden sonra aynı permütasyonun 13–16. satırlarını al. Eğitimden 60 yeni nesne, önceki 180'le kesişim sıfır olmalı. Her satırın aynı tohumlu 1.024 noktasına özgün, FFD 0,5 ve her iki RBF (0,125, 5) uygula. Üretim tohumlarını eğitim satırı ve koşul numarasıyla sabitle. Bu bir mekanizma kontrolü. BFTT3D ile birebir kimlik iddiası yok.

[Plan] Kimlik `20261219T152500Z_scan_deformation`, aynı önsel ve üç sınıflandırıcı, yalnız tohum 0, B1 geometri ve B32/28 okuma, 4 koşul, 8 blok, 240 girdi. Aynı D, yarım hareket, sıfır çekim, dönüş kapalı kontroller ve CF30. Birincil CurveNet üç deformasyon ortalaması için yarım − D, nesneye göre 10.000 eşli bootstrap, %95 alt sınır sıfırdan büyük ve temiz gerileme yoksa destek. Ek karşılaştırmalar sıfır − D, adaylar − kaynak ve CF30. Erken ve son kayıplar, PCA kabul değişimleri ve düzelenler ayrı. Sıfır veya negatif sonuçlar dahil tümü kayda geçecek. Tek tohum ve eğitim alt kümesiyle kesin etki iddiası yok.

[Plan] 32 nesne yaklaşık 52 sn, 240 girdi için yaklaşık 6,6 dk ve paketleme dahil 7–9 dk, ~0,32–0,41 CU. 120 satırlık çalışma tamamlandığında en az 10 dk kalmışsa başlat. Aynı L4, 17.25 UTC, 12 CU; farklı koşu kimliğiyle aynı Drive kökünde ayrı dizin. Yerel `result/scanobjectnn_c/scan_development_20261219/20261219T152500Z_scan_deformation.zip`. Aynı doğrulama, durma koşulları, kesintide tekil makbuzlarla devam ve iki konumda arşiv. Bu fazdan sonra en az 12 dk kalırsa etkileşim denetimi. Diğer durumda bu deney hazır ama çalıştırılmadı olarak kayda geçer.

[Run] [Pilot sıfır çekim eşleşmesi](evidence/scan_development_20261219/zero_pairs.csv). Sıfır − CF30, CurveNet −0,39 [−2,22, +1,56], DGCNN +3,67 [+1,06, +6,39], PointNeXt +3,83 [+1,11, +6,50]. Sıfır − yarım hareket sırasıyla +5,06 [+2,39, +7,83], +4,50 [+2,33, +6,89], +9,22 [+5,61, +12,89]. Üç sabit karşılaştırmada CurveNet eşdeğerliği gösterilmedi. 600 tek tahmin, üç ayrı tohumla eşlenmiş 1.800 karşılaştırma. Bunlar 1.800 bağımsız nesne sayılmadı.

## 15.28 UTC · Deformasyon hazırlığı

[Code/Run] [Yeni 60 satır](evidence/scan_development_20261219/deformation/development.json) önceki 180 satırla ayrık. Veri ve çalışma sürümü `d3bcb5ca6772ce0d73e47d9e6fa90fb9387553f9`, ZIP SHA-256 `dccc8534e7565476e995fab385ca377dc8fc07822653e52773729dacc57b0d7c`. [Kapsam denetimi](scan_publication_audit_20261219.md#2-son-pilot-neyi-ölçebiliyor). 16 uyarlama ve 3 veri testi geçti. [Üreticinin](../scripts/prepare_scan_development.py) `--deformation` seçeneğiyle iki üretim bayt düzeyinde aynı. H5 ham noktaları, önceki panellerdeki gibi satıra özgü tek 1.024 nokta örneklemesiyle başlar. FFD'nin [−1,1] kutusu dışında 19 nesnede toplam 2.524/61.440 nokta var. Yazar kodu gibi dönüşümden önce ek normalizasyon yapılmadı. Her panelde merkez ve en büyük yarıçapı eşitledikten sonra nokta başına karesel ortalama deplasmanın karekökünün nesne ortalaması FFD 0,118, RBF 0,109, ters RBF 0,106. Bunlar sınıflandırma ölçümleri değildir.

[Code/Plan] Sabit [PyGeM](https://mathlab.github.io/PyGeM/) kaynağı `3863518677e17e70d3cce88d8cdb449b03f0a7c0` için `pygem/*.py` dosyalarının birleşik özeti `3547487dda2f9caa2ab624592b6093ac7a8e50b18d05036bb0c2374cb879c504`. Girdi üretimi için Python 3.11, NumPy 2.4.6, h5py 3.16.0, SciPy 1.17.1, Matplotlib 3.10.8. Doğru PyGeM checkout dizinini `PYTHONPATH` içine ekleyip çıktı adını yeni seç. Yeniden sayım `SCAN_DEV_PANEL=deformation`. Kod paketi `932faffa1b158b2a48c35cb8365630f414742ca4eb71c77f59935f5b0333cca2`, başlatıcı `1b03ad2d4c7a4cd1df779cb16257085e3d5b39ca8d2baddea207bb711fc7592b`, komut dosyası `5908f9f977a2a3d51ded324ae30969ce8d2187e702305e3a8d422b0a8bf58557`. CLI ile yalnız aktarım yapıldı. Önceki işlemler bitmeden yeni hücre çalıştırılmayacak. `colab exec -s tta-scan-development-l4-20261219-r1 -f result/preparation/scan_development_20261219/deformation/exec_pilot_l4.py --timeout 2400`.

## 15.41 UTC · Sıfır çekim neyi değiştiriyor?

[User report/Code] Kullanıcı, eklemediğimiz bir gürültüyü temizleyip temizlemediğimizi sordu. [Örnekleyici](../cloudfixer_diffusion.py#L117-L162) t80 için z = αx + σε ile başlar. Sıfır çekimde ε = 0, α = 0,974395335, σ = 0,224841326. Ağa t80 ve αx verilir, üretilen ε̂'nin sıfır olma zorunluluğu yoktur. İlk temiz tahmin x − (σ/α)ε̂ olur. Takvim, sekiz ters güncelleme, SCD, PCA kuralı ve olasılık ortalaması aynı. İleri süreçteki rastgele örnek yerine ortalamayı vermek, ağın eğitim dağılımından farklı bir girdi oluşturabilir. Başlangıçtaki rastgele terim kaldırılıyor. Ölçüm gürültüsü veya yapay bozulma kendiliğinden kalkmıyor.

[Run] `58f447a` · [İlk tahmin verileri](evidence/scan_development_20261219/zero_geometry.csv). Aynı 60 nesne, aynı yayımlanmış ağırlık, özgün ve nokta indeksleri korunan üç bozulma. CPU, PyTorch 2.15.0, tohum çekimi yok. İlk nesnede her koşul için formül ve tam örnekleyicinin t80 kaydı eşleşti. Ağın gördüğü merkezlenmiş ve standart sapması bir olan koordinatlarda, 1.024 eşleşmenin 3B nokta başına RMS uzaklığının 60 nesne ortalaması. Referans bozulma eklenmemiş taramadır, fiziksel hatasız yüzey değildir. Temiz tarama da 60/60 nesnede değişti, ortalama 0,16841. Uniform 0,25385 → 0,27317, Gaussian 0,26901 → 0,28285, Impulse 0,27634 → 0,28487. İlk tahminle 25, 25 ve 26 tarama yaklaştı. İki yönlü en yakın karesel uzaklık ortalaması olan Chamfer'da Uniform ve Gaussian için aralık sıfırı kesiyor, Impulse'ta değişim +0,00396 [+0,00060, +0,00713]. İlk tahmini doğru gürültü ayrıştırması olarak açıklama.

[Plan] Aynı CPU, dosyalar ve sıfır çekimde t80 SCD sonrası ile t0 terminali için hem ağ koordinatları hem sınıflandırıcıdan önce yeniden merkezlenip birim küreye taşınmış ölçüm. Tüm örnekleri ve PCA kabulünü ayrı kaydet. Başlangıç tablosuyla her satırda eşlik doğrula. Geometri tahminleriyle sınıf kararları farklı ölçülerdir. TTA sırasında temiz referans kullanılmaz.

### 15.58 UTC · Son geometri ile sınıf kararı

[Run] [Sıfır çekim kodu](evidence/scan_development_20261219/zero_geometry.py) · [240 girdide 5 ölçüm](evidence/scan_development_20261219/zero_terminal.csv) · [Sınıf skorlarının asıl arşivi](evidence/scan_development_20261219/receipt.json). İlk tahminin ve girdinin RMS ile Chamfer değerleri önceki tabloyla tüm satırlarda eşleşti. Aynı CPU koşusunda t0, PCA kapalı t0 ve SCD'den hemen sonra aynı noktalar karşılaştırıldı. CPU ve L4'te PCA kabulü 240/240 eşleşti. Hareketlerin CPU ve GPU'da bayt düzeyinde eşliğini sınamadık. Hedef temiz taramadır. Merkezleme ve standartlaştırma her girdiye ve temiz eşine ayrı uygulandı.

| Koşul | Giriş RMS | İlk temiz tahmin | İlk SCD sonrası | t0 | PCA kapalı t0 | t0'da yaklaşan nesne | PCA kabulü |
|---|---:|---:|---:|---:|---:|---:|---:|
| Temiz | 0 | 0,1684 | 0,1577 | 0,1286 | 0,0921 | 0/60 | 5 |
| Uniform | 0,2538 | 0,2732 | 0,2689 | 0,2611 | 0,2503 | 38/60 | 2 |
| Gaussian | 0,2690 | 0,2828 | 0,2786 | 0,2712 | 0,2610 | 40/60 | 2 |
| Impulse | 0,2763 | 0,2849 | 0,2791 | 0,2827 | 0,2561 | 40/60 | 6 |

[Run] t0 − giriş, eşli RMS değişimi Uniform +0,0073 [−0,0055, +0,0255], Gaussian +0,0022 [−0,0101, +0,0193], Impulse +0,0063 [−0,0142, +0,0305]. Her koşul için aynı 60 kimlikten 10.000 tekrar, tohum 20261219. Chamfer'da bu üç aralık da sıfırı kesiyor. Son kontrolde her nokta kümesini tekrar merkezleyip en büyük yarıçapına böldük. Bu normalizasyonda Impulse Chamfer 0,00419 → 0,00243, fark −0,00176 [−0,00294, −0,00049]. Gaussian 0,00290 → 0,00296. Uniform 0,00257 → 0,00274. Seçilen normalizasyon sonucu etkiliyor. PCA ile eksen değişikliği, referansla dönme eşlemesi yapılmadığı için geometrik uzaklığı artırabilir. Bu ölçüm tek başına şekil bozulması veya dönüş başarısızlığı değildir.

| CurveNet | Kaynak doğru | Sıfır t0 | Sıfır PM | t0 düzeltme / kayıp | Düzeltildi ve RMS azaldı |
|---|---:|---:|---:|---:|---:|
| Temiz | 60 | 59 | 59 | 0 / 1 | 0 |
| Uniform | 36 | 53 | 53 | 17 / 0 | 15 |
| Gaussian | 35 | 51 | 52 | 17 / 1 | 15 |
| Impulse | 29 | 54 | 53 | 25 / 0 | 21 |

[Inference] Son üç türde t0 ile düzeltilen 59 kararın 51'inde RMS düştü. Az sayıdaki büyük sapmaların etkisiyle ortalama hata azalmadı. Sıfır çekim gerçek sensör gürültüsünün doğru ölçüldüğünü göstermez. PM üç olasılık vektörünü birleştirir. PM'ye ait tek bir nokta bulutu olmadığı için geometri sütunları t0 ile eşleştirildi.

[Code] Ana depoda ilk argüman ilk pilotun değişmeden indirilen ZIP'i, ikincisi önceki `cloudfixer_scan_five_20261128/inputs.zip` (SHA-256 `35509cfa7fa3750830991db5fca85a6eb9dc7b6d20073e5e87218bc9e43d81a4`), üçüncüsü yeni bir CSV yolu. İlk tablo için son bayrağı kaldır.

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python -m knowledge.evidence.scan_development_20261219.zero_geometry "$pilot" "$inputs" "$new_csv" --terminal
```

[Run] 15.59.54 UTC · Tekrarın ilk tohumu 44/132 blok, 1.320 girdi. Blok süreleri toplamı 2.587 sn, en yüksek bellek 4.824 MiB. Dosya yolu `result/preparation/scan_development_20261219/repeat/run.log`. İkinci ve üçüncü tohumlar devam ediyor. Ham veri ve CUDA ölçümleri için tamamlanmış arşivi bekle.

## 17.09 UTC · 120 nesnede tekrar tamamlandı

[Run] [Makbuz ve yollar](evidence/scan_development_20261219/repeat/receipt.json) · [Özet](evidence/scan_development_20261219/repeat/summary.csv) · [Türler](evidence/scan_development_20261219/repeat/per_corruption.csv) · [Karar geçişleri](evidence/scan_development_20261219/repeat/transitions.csv) · [Tohumlar](evidence/scan_development_20261219/repeat/seed_check.csv) · [Sıfır başlangıç farkları](evidence/scan_development_20261219/repeat/zero_pairs.csv). Son blok 17.09.24 UTC. Çalışma `20261219T151400Z_scan_repeat`, Drive ile yerelde SHA-256 `2336861d75eb310f3eb5026da1e0863cfc0a78752ba630ffeedcadb079c7cfbd`, 23.522.264 bayt, 286 üye. 132/132 blok, 3.960 girdi, 190.080 adet 15 boyutlu skor vektörü. Arşivdeki sonuçlar yeniden hesaplandı. 6.754,00 sn blok süresi, 4.824,43 MiB tepe. Yaklaşık 114 dk, 5,2 CU.

| On bozulmanın ortalaması (%) | Kaynak | D | Yarım hareket | Sıfır başlangıç | CF30 | Yarım − D, puan ve %95 aralık |
|---|---:|---:|---:|---:|---:|---:|
| CurveNet | 74,25 | 72,81 | 81,50 | 84,83 | 85,33 | +8,69 [+6,06, +11,47] |
| DGCNN | 76,67 | 70,47 | 79,00 | 82,25 | 81,78 | +8,53 [+5,94, +11,25] |
| PointNeXt | 65,42 | 58,00 | 68,06 | 78,17 | 76,81 | +10,06 [+7,33, +12,92] |

[Run] CurveNet yarım hareket − D üç tohumda +8,83, +8,58 ve +8,67 puan. Temiz %95,83 → %98,89, dört gürültü %72,57 → %80,90, diğer altı tür %72,96 → %81,90. Yarım hareket için önceden tanımlanan ölçüt yine sağlandı. Kaynağa göre +7,25 [+4,81, +9,75]. İlk t80 tahmininde 2.673 kaynak doğrusundan 847'si kayboldu. SCD sonrasında 775, yarım hareketle 309 kayıp kaldı. İlk 847 hatadan PM'ye taşınanlar 377 → 122. D'nin 430 nihai kaybı 160'a indi. Kaynağın yanlış kararlarından düzeltilenler 378 → 421. Net 313 ek doğrunun 270'i daha az kayıp, 43'ü daha çok düzeltmeden geldi. CF30 606 düzeltme ve 207 kayıp verdi. D ile yarım hareket arasında 3.960 girdinin yalnız 26'sında PCA kabulü değişti. D'nin PCA'sını kapatmak −0,42 [−0,97, +0,17] puan.

[Run/Inference] Sıfır başlangıç bir kez çalıştı. 1.200 kararda 186 düzeltme ve 59 kayıp var. Kaynağa göre +10,58 [+7,58, +13,58], D'ye göre +12,03 [+9,06, +15,03], yarıma göre +3,33 [+1,61, +5,03] puan. Yarıma göre ek yarar dört gürültüde +8,89, diğer altı türde −0,37. Temiz %100. Sıfır − CF30, CurveNet −0,50 [−2,11, +1,11], DGCNN +0,47 [−1,58, +2,39], PointNeXt +1,36 [−0,72, +3,42]. Üç aralık da sıfırı içeriyor. Pilotun ikincil modellerdeki üstünlüğü doğrulanmadı. Eşdeğerlik gösterilmedi. Aynı nesnenin tüm bozulma ve tohumları aynı bootstrap kümesinde tutuldu.

[Run] D'nin t0 sonuçları 2.642 doğru, t20/10/0 PM 2.621 doğru. Üç farklı t0'ın olasılık ortalaması %74,83, tek yörüngeli PM ortalamasına göre +2,03 [+1,08, +3,06] puan, üç kat difüzyon çağrısıyla. 891 kararlı kaynak doğrusunun 64'ü bir, 60'ı iki ve 82'si üç tohumda da D ile yanlış. 82 kararın 71'i ilk tahminde her defasında yanlış, 43'ü CF30 ile her defasında doğru. Bu tanı ilk bozulmanın tohum ortalamasıyla tamamen giderilemediğini gösteriyor.

[Run/Inference] Kaynağa göre sıfır başlangıcın 127 net doğrusunun tamamı dört gürültüdeki kazançtan geliyor. Bu dört türde 480 kararın 153'ü düzeldi, 8'i bozuldu, net +145. Diğer altı türde 720 kararın 33'ü düzeldi, 51'i bozuldu, net −18. Bu altı türde kaynak %84,03, sıfır %81,53 ve fark −2,50 [−5,42, +0,14]. Background tek başına %26,67 → %40,83. Gaussian %55,00 → %89,17. Bu veri için genel artış bütün bozulmalara yayılan bir üstünlük göstermiyor.

[Open] Rotation tek başına ayrıca önemli. CurveNet kaynak %90,00, D %73,61, yarım %83,89, sıfır %78,33, PCA'sız sıfır %75,00, CF30 %87,22. Sıfır − CF30 −8,89 [−15,56, −2,50]. PCA sıfır başlangıca +3,33 [+0,83, +6,67] katıyor fakat kaynağın gerisinde kalınıyor. Birçok ikincil karşılaştırmadan birisi. Bu sonuç açı eşiği seçmek için kullanılmadı.

## 17.12 UTC · Üç deformasyonun ayrı kontrolü

[Run] Tekrarın çift yedeği ve yerel denetimi geçtikten sonra aynı L4 boş, bakiye 494,40 CU, 2,73 CU/saat. 17.12 UTC'de `20261219T152500Z_scan_deformation` başladı. Yerel süreç 63711, uzak süreç 83553. `result/preparation/scan_development_20261219/deformation/run.log`. Önceki arşiv, çalışma makinesi ve varlık denetimleri geçti. B32 ısınması CurveNet 671 MiB / 0,442 sn, DGCNN 2.532 MiB / 0,397 sn, PointNeXt 1.054 MiB / 0,072 sn. 17.23'te çalışan alt işlem için son sınır, 17.25 UTC'ye kadar yedekleme payı. Bu iş bittiğinde etkileşim kontrolü için önceden ayrılan 12 dakika kalmayacağı kesinleşti. Birleşik kol ölçülmedi.

## 17.15 UTC · Tahmin edilen hareket gerçek bozulmayı geri alıyor mu?

[Run/Inference] Kullanıcının sorusu üzerine 60 nesnelik [ilk adım verisini](evidence/scan_development_20261219/zero_geometry.csv) kullanarak düzeltmenin yönünü büyüklüğünden ayırdık. Bu sonradan yapılan CPU analizi ek model çağrısı veya parametre seçimi içermiyor. Aynı indisli 1.024 noktanın XYZ koordinatlarını tek vektör olarak ele al. Üç RMS uzaklığı `a = before` (girişten temiz referansa), `b = displacement` (girişten ilk tahmine), `c = after` (ilk tahminden referansa) olsun. Kosinüs teoremi ile ilk hareket ve gerekli düzeltme arasındaki kosinüs `(a² + b² − c²) / (2ab)`. Ortak RMS ölçeği sadeleşir. Hareketin doğru yönde bileşen taşıması için kosinüs pozitif olmalı. Referansa yaklaşmak için ayrıca `cos > b / (2a)` gerekir. 180 satırda da bu eşitsizlikle `c < a` aynı sonucu verdi. Özgün taramada a sıfır olduğundan kosinüs tanımsız.

| Bozulma | Ortalama kosinüs ve nesne bazlı %95 aralık | Doğru yönde bileşen | Referansa yaklaşan |
|---|---:|---:|---:|
| Uniform | 0,333 [0,309, 0,355] | 60/60 | 25/60 |
| Gaussian | 0,328 [0,297, 0,356] | 59/60 | 25/60 |
| Impulse | 0,359 [0,332, 0,384] | 60/60 | 26/60 |

[Inference] Ağın düzeltmesi 180 nesne ve bozulma çiftinin 179'unda referansa doğru bir bileşen taşıyor. Hareketin tamamı uygulanınca yalnız 76 çift yaklaşıyor. Bu sonuç ilk tahminin bozulmayla ilişkili bir işaret taşıdığı ve gereğinden büyük ya da yönü hatalı bir hareket de üretebildiğiyle uyumlu. Eşleşme ölçümü 60 nesneye dayanıyor. Her türde aynı 60 satırdan NumPy PCG64 20261219 ile 10.000 örnekleme, 2,5 ve 97,5 yüzdelikleri. Her taramanın ayrı standartlaştırılması nedeniyle bu vektörler sensör gürültüsünün fiziksel ölçümü değildir. Burada ölçülen adım SCD öncesi. Yarım hareket deneyi SCD sonrasını değiştiriyor.

## 17.19 UTC · Ayrı deformasyon deneyi tamamlandı

[Run] [Makbuz ve yollar](evidence/scan_development_20261219/deformation/receipt.json) · [Özet](evidence/scan_development_20261219/deformation/summary.csv) · [Türler](evidence/scan_development_20261219/deformation/per_corruption.csv) · [Karar geçişleri](evidence/scan_development_20261219/deformation/transitions.csv) · [Sıfır başlangıç farkları](evidence/scan_development_20261219/deformation/zero_pairs.csv). Son blok 17.19.07 UTC. Kaynak `d3bcb5ca6772ce0d73e47d9e6fa90fb9387553f9`. Drive ve yerel SHA-256 `b482179941548bebebcf104eede1a6ce874fafaadb113fb0b7591ebd21bb8ccc`, 4.149.182 bayt, 38 üye, 8/8 blok, 240 girdi ve 14.400 adet 15 boyutlu skor vektörü. Bloklar 399,51 sn, en yüksek 2.539,56 MiB. Çalıştırma ve yedekleme yaklaşık 7,4 dk, 0,34 CU. Yalnız tohum 0, B1 geometri, B32/28 okuma, 60 yeni eğitim satırı, 180 bozulmuş ve 60 özgün tarama.

| Üç deformasyonun ortalaması (%) | Kaynak | D | Yarım hareket | Sıfır başlangıç | CF30 | Yarım − D, puan ve %95 aralık |
|---|---:|---:|---:|---:|---:|---:|
| CurveNet | 98,33 | 86,67 | 97,78 | 93,89 | 93,89 | +11,11 [+5,00, +18,33] |
| DGCNN | 98,33 | 80,56 | 91,67 | 93,89 | 92,78 | +11,11 [+5,56, +17,22] |
| PointNeXt | 96,11 | 71,11 | 86,67 | 90,56 | 87,22 | +15,56 [+8,89, +22,22] |

| CurveNet (%) | Kaynak | D | Yarım hareket | Sıfır başlangıç | CF30 |
|---|---:|---:|---:|---:|---:|
| FFD | 100,00 | 90,00 | 96,67 | 95,00 | 96,67 |
| RBF | 98,33 | 85,00 | 98,33 | 95,00 | 93,33 |
| Ters RBF | 96,67 | 85,00 | 98,33 | 91,67 | 91,67 |
| Özgün, ortalama dışında | 100,00 | 90,00 | 100,00 | 96,67 | 98,33 |

[Run] CurveNet 177/180 kaynak doğrusu. İlk kestirimde 65 kayıp, SCD sonrası 60, yarım hareketle 9. İlk kayıplardan D'nin son kararına taşınan 21, yarım harekette 3. Nihai kayıp 23 → 4, düzeltme 2 → 3. D'ye göre eşlemede 22 düzelme ve 2 kayıp. 20 net ek doğrunun 19'u kaynak kararını korumaktan geliyor. PCA kabulü D ve yarım arasında 240 girdinin ikisinde değişti. İlk adım sınırlanınca t0 tek başına 178/180, geç PM 176/180. Bu veriye bakarak PM değiştirilmedi.

[Inference] CurveNet'te yarım hareket D'ye karşı önceden belirlenen ölçütü sağladı. Kaynağa göre −0,56 [−3,33, +2,22], CF30'a göre +3,89 [+0,56, +7,78] puan. Sıfır başlangıç − D +7,22 [0,00, +15,00], kaynağa göre −4,44 [−8,89, −0,56]. CF30 ile aynı 169 doğruyu veriyor fakat farklı örneklerde yedi kazanç ve yedi kayıp var. Farkın aralığı [−5,00, +5,56]. Kaynak sadece üç kez yanlış. Düzeltme yeteneği için bu panel zayıf, koruma yeteneği için bilgilendirici. DGCNN ve PointNeXt'te iki müdahale de D'yi iyileştirdiği halde kaynağın altında kaldı. Kapsam ve tek tohum nedeniyle sonuçlar genel üstünlüğü kanıtlamıyor.

[Run/Decision] Üç arşivde 240 ayrık H5 satırı, 206 doğrulanmış blok, 6.180 nesne/koşul/tohum girdisi, 299.520 skor vektörü. Oturum 13.06.02–17.19.23 UTC gözlem aralığında yaklaşık 253 dakika, bakiye 505,42 → 493,95 CU. Bu bir hesap farkı, yalnız GPU çekirdek maliyeti ölçümü değil. `tta-scan-development-l4-20261219-r1` için kapatma izni ayrıca istendi. Çalışan iş kalmadı. 17.25 üst sınırına kadar yeniden deney başlatılmayacak.

[Decision/Open] İki müdahalenin birbirini tamamlayıp tamamlamadığını [önceden belirlenmiş dördüncü koşul](#1520-utc--olası-etkileşim-kontrolü-yalnız-ilk-60-satır) gösterecek. Kayıtlı 12 dakikalık süre kalmadığından bu birleşim ölçülmedi. Bir sonraki oturumda önce eski pilotun SHA-256 değerini doğrula. Yeni ayarlar seçmeden aynı 60 satırda yalnız eksik koşulu ekle. Sıfır başlangıca yarım hareket eklemek yarar sağlamazsa veya gürültüdeki kazanımı geri alırsa birlikte kullanım önerisini destekleme. [İzleyen ayrık kontroller](plans/submission_20261218.md#sonraki-çalışma-için-başlangıç-talimatı) tamamlanana kadar test verilerinde yeni kol seçimi yapma.

### Arşivden CPU ile sonuç denetimi

[Code] Depo kökünde, proje bağımlılıkları ve NumPy 2.4.6 ile her paneli ayrı Python sürecinde denetle. Makbuzdaki `local` konumuna özgün ZIP gerekli. `drive` ve `sha256` alanları sırasıyla Drive konumunu ve denetim özetini verir. Ham verideki satır sonları CSV yayımlanırken LF'ye dönüştürüldü. Kod, dosya ve kimlik denetiminden sonra her modelin tahminlerinden sonuçları yeniden sayar. Geometri için yukarıdaki [ayrı komutu](#1558-utc--son-geometri-ile-sınıf-kararı) kullan.

```bash
set -e
for panel in pilot repeat deformation; do
SCAN_DEV_PANEL=$panel python - <<'PY'
from pathlib import Path
from zipfile import ZipFile
import json
from knowledge.evidence.scan_development_20261219 import pilot as v, transitions as t
p = Path(v.__file__).parent
if v.PANEL != "pilot":
    p = p / v.PANEL
receipt = json.loads((p / "receipt.json").read_bytes())
archive = Path(receipt["local"])
assert v.g.report.file_sha(archive) == receipt["sha256"]
with ZipFile(archive) as z:
    assert z.testzip() is None
    for name, data in v.recount(z.read).items():
        assert data.replace(b"\r\n", b"\n") == (p / name).read_bytes(), name
    for calc in (t.transitions, t.zero_pairs, *([t.seed_check] if len(v.SEEDS) > 1 else [])):
        assert calc(z.read) == (p / (calc.__name__ + ".csv")).read_bytes()
print(v.PANEL, "OK")
PY
done
```
