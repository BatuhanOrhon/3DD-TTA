# İki alan, sabit adımlı SCD ve t0

[Deney, kanıt ve karar](../../xyz_joint_classify_20261226.md) · [Eğitim verisini hazırlama](../xyz_joint_20261226/README.md)

Ham makine arşivleri, L4 kurulum kayıtları ve yerel pilot, aynı çalışma ağacının `result/preparation/xyz_joint_classify_20261226` dizininde. Ana ölçümde 1ba65ac, yarım gürültüde aynı ölçüme ait ayrı kaynak anlık görüntüsü. Her iki arşivde kaynaklar ve çalıştırılan tam Colab hücresi var. Ayrılmış doğrulama kimliklerini kullanma.

## Arşivden doğrulama

Aşağıdaki çevrimdışı kontroller çalışan GPU, Drive veya model yüklemesi gerektirmez. Ham ZIP'in varlığı ve sağlama toplamı ile içerik yolları, sembolik bağlantılar ve CRC, ilk indirmede [retrieve.py](retrieve.py) ile denetlendi. Aktarımdan sonra yeni ve boş bir dizine çıkar. Kontrolleri depo kökünde, Python 3.11 ve NumPy 2.4.6 ile çalıştır. Çalıştırılan GPU ortamındaki NumPy 1.21.2.

```sh
set -eo pipefail
export PYTHONPATH="$PWD" VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
E=knowledge/evidence/xyz_joint_classify_20261226
R=result/preparation/xyz_joint_classify_20261226
A="$R/20261226T095535Z_xyz_joint"
H="$R/20261226T104509Z_xyz_half"
replay=(uv run --no-project --python 3.11 --with numpy==2.4.6 python -B)
"${replay[@]}" -m unittest knowledge.evidence.xyz_joint_classify_20261226.test_report
for run in "$R/20261226T090744Z_local" "$A" "$H"; do
  "${replay[@]}" "$E/verify.py" "$run" "$R/unpacked" modelnet scan
done
"${replay[@]}" "$E/compare.py" "$E" "$A" "$H"
```

[verify.py](verify.py) ağırlık dosyalarını açmadan iki eski geometri tablosu ve yerel pilotu tek tek eşler. GPU sayımlarında kimlik, sınıf, hareket, yöntem ve skor karşılaştırmalarını denetler. [compare.py](compare.py) iki CUDA çalışmasının nesne kimliği, anahtar, sıra, etiket ve kaynak sınıf kararlarının eşitliğini sınar. [selection.py](selection.py) bir bozulmada onaylanan sayı kadar öneriyi rastgele kabul etmenin beklenen katkısını doğrudan hesaplar. Hareket oranı ve bütün bozulmalar her nesne bootstrap tekrarında birlikte sayılır. Skor özetleri % cinsindendir. Farklar yüzde puandır. `seconds_shared` toplam ortak hesap süresidir. Yöntemlere ayrı gecikme olarak atfedilemez.

## Çalışma paketleri

[pack_inputs.py](pack_inputs.py) eğitim ZIP'lerini, bildirimleri ve sabitlenmiş DGCNN ağırlıklarını yereldeki önceki çalışma ağaçlarından toplar. `python3 -B "$E/pack_inputs.py" YENI_ARSIV.zip` ilk üretimin ZIP zamanlarını korur. Yeniden oluşturulan 60c5f4bd arşivinin tüm baytları eşleşti. [pack_code.py](pack_code.py) deneyin yerel PyTorch ortamında içe aktardığı kaynakları paketler. Tam yürütme kimliği için her sonuçtaki `source.zip` ve `phase.py` esas alınır. [setup.json](setup.json) on hazırlık hücresini ve yürütme özetlerini içerir. `stage.py` (araştırma dalında) ve [submit.py](submit.py) bu oturumun kimliklerine bağlıdır. Yeni bir VM için eski oturumun adını, kurulum makbuzunu, süre sınırını veya gönderim kayıtlarını kullanma. Dosya aktarımı ve tüm çalıştırmalar Colab CLI üzerinden yapılmıştır. Tekrar deneylerinde [launch.py](launch.py) ile farklı UTC kimliği ve boş hedef kullan.

[Code] Girdi SHA-256, önsel ve sınıflandırıcı durumları [inference.py](inference.py) içinde doğrulanır. Gürültü örnekleri CPU'da özgün H5 kimliği ve koşuldan oluşturulur. t50 kararı verildiğinde iki özdeş dönüşün sonraki zinciri matematiksel olarak aynıdır. [worker.py](worker.py) aynı görüntü için tek t0 sonucu kullanır ve her koşulun ilk nesnesinde yinelenen kabul edilmiş dönüşlerin aynı sonucu verdiğini sınar. Ana makbuzdaki `source` kod arşivinin, tablolardaki `source` ise hizalanmış uyarlamasız sınıflandırıcının adıdır.
