# Yüzey onayı ve hız iddialarının yeniden sınanması

[23 Aralık 2026 değerlendirmesi](../../publication_risk_20261223.md) · [Hesap](audit.py) · [101 satır sonuç](panels.csv)

[Code/Run] İnceleme tabanı `origin/thesis-integration@7c2945b`. Eski [A100 pilotları](../../publication_pilots_20261217.md) ve [L4 panelleri](../../publication_confirm_20261217.md) için yedi ZIP ve bitişik `.sha256` dosyaları kullanıldı. A100 pilotlarının kodu `2efd972`, L4 ilk Point2Vec paneli `20d16aa`, sıra dengelemeli L4 kontrolleri `9680764`. [L4 arşiv ve kaynak paketleri](../publication_confirm_20261217/archive_index.json) r2 içindeki ilk paneli ve sonraki kontrolleri de ayırıyor. [Özgün doğrulayıcı](../../../scripts/report_publication_tests.py#L146-L162) arşiv, blok, koşul, tohum, nesne, etiket, dönüş ve iç raporları sınar. Deney komutları, ortam, giriş ve model kimlikleri kaynak arşivlerdedir. Yeni sınıflandırma veya süre ölçümü yapılmadı.

## Hangi gözlemler sayıldı?

- [Protokol](../../../scripts/publication_protocol.py#L8-L53) B1, ModelNet40 önseli ve deney tohumları 0, 1, 2. Her panelde 64 nesne. A100 ve L4 kimlikleri ayrık. Aynı makinedeki paneller nesneleri tekrar kullanıyor. L4'te iki ağ aynı nesneleri kullanıyor. Tam testler bu kimlikleri de içeriyor.
- `base` her ağda 15 tür × 3 tohum × 64 = 2.880 karar, şiddet 5, temiz hariç. `angles` z, köşegen ve gürültülü köşegen eksenlerinde 3°, 10°, 20°, 30°, 35°, 45°, 60°, 90° olmak üzere 24 kontrollü koşul. ZIP içindeki Rotation 1–4 bu hesaba girmiyor. `signed` iki işaretli z 30°/60°, köşegen 45°/60° ve gürültülü 45° olmak üzere 10 koşul. `timing` Background, Upsampling ve Rotation ile sınırlı. Bu 17.664 tekrarlı kararda toplam 128 benzersiz nesne var. Paneller birleştirilmedi.
- [Kollar](../../../scripts/run_publication_tests.py#L267-L328) A dönüşsüz, B yüzey denetimsiz, D yüzey onaylı, E aynı pozu yalnız çıktıya uyguluyor, F pozu gözlemden önerip aynı t50'de uyguluyor. CloudFixer sayı eki tek oydaki güncelleme sayısı. `short` kendi arşivindeki adım sayısına göre adlandırıldı. Değiştirilmiş kosinüs zamanlaması ana karşılaştırmaya girmiyor.

## Eşleştirme ve belirsizlik

[Code] Her kararda D'nin kabul ettiği öneriyi B de kabul ediyor. D'nin kaydedilmiş poz matrisi ve üç logit dizisi kabulde B'yle, diğer durumlarda A'yla eleman eleman aynı. E'nin pozunu ve D'nin doğru sayımını da kontrol ediyoruz. Böylece bir girişte B'yi uygulamanın A'ya göre doğru sayısı farkı `bᵢ − aᵢ` kayıtlı. Ayrı bir difüzyon yörüngesini kestirmeye ihtiyaç yok.

[Run] Her grupta B'nin kabul ettiği N öneri içinden D'nin kabul sayısı K korunuyor. Rastgele K seçim için beklenen doğru sayısı `Σ aᵢ + (K/N) Σᵢ∈B (bᵢ − aᵢ)`. N sıfırsa yalnız A geçerli. Rastgele çekiliş benzetimi yapılmadı. Beklenti tam hesaplandı. Gruplar her zaman deney tohumunu ayırıyor.

| CSV kontrolü | Eşleme veya müdahale |
|---|---|
| `random` | Yalnız K sabit. |
| `angle5` | B'nin uyguladığı açı [5,10), [10,15), [15,20), [20,25), [25,30] içinde K sabit. |
| `type`, `type_angle5` | Koşul kimliği veya koşul kimliği ile açı aralığı birlikte sabit. Kontrollü dönüşlerde koşul eksen ve hedef açıyı, çift yönlü panelde işareti de içerir. |
| `small_first`, `large_first` | O tohumun tüm adayları açıya göre sıralanır, ilk K seçilir. Eşitlikte arşiv sırası korunur. |
| `B_on_rotation`, `D_on_rotation` | Yalnız `rotation_5` için B veya D, kalan 14 türde A. Bu iki kontrolde K eşitlenmez. |

[Inference] K bilgisi tüm paneldeki D kararlarından gelir. Koşul kimliği çalışmanın test protokolünde verilmez. Bunlar hangi unsurun etkili olabileceğini sorgulayan sonradan kurulmuş kontrollerdir. Çevrimiçi çalışan alternatif yöntem veya ölçülmüş süre olarak sunulamaz. `swappable_D`, hücresinde B'nin kabul ettiği ama D'nin reddettiği en az bir başka aday bulunan D hareketlerinin sayısıdır. Seyrek hücrelerde D ile karşılaştırma mekanik olarak daralır.

[Run] `moves` ilgili kontrolün hareket sayısı, boş değer raporlanmadı anlamında. `pct` yüzde doğruluk, `D_minus_control_pp` D eksi kontrol, yüzde puan. `lo,hi` aynı nesnenin bütün tohum ve koşullarını bir arada tutan 10.000 eşli yeniden örneklemenin %2,5 ve %97,5 yüzdelikleri. NumPy tohumu 20261223. K, N ve sıralama seçimi her tekrarda yeniden hesaplandı. Aralıklar gözlenen üç deney tohumuna koşullu ve çoklu karşılaştırmaya göre düzeltilmedi. Rastgele kollar için beklenen doğruluğun farkını kapsar, tek bir rastgele uygulamanın saçılımını kapsamaz. `mean_ms` aynı paneldeki gerçek ölçümlerin aritmetik ortalaması. `control_ms_over_D_ms` bu ortalamaların oranı. Süre aralığı tahmin edilmedi. [Ölçülen çağrıların kapsamı](../../../scripts/run_publication_tests.py#L194-L268).

## Tekrar üretim

[Run] Proje kökünde Python 3.11.17 ve NumPy 2.4.6 kullanıldı. Yerel arşiv konumları aşağıda. İlk üç temel panel daha önceki [PM sayımıyla](../pm_geometry_cost_20261222/readouts.csv) ortaktır.

```sh
e=knowledge/evidence/publication_risk_20261223
w=/Users/batuhan/Desktop/projects/3DD-TTA-worktrees
pilot="$w/publication-tests-20261215/result/modelnet40_c/publication_tests_20261215"
base="$w/reviewer-confirm-20261217/result/modelnet40_c"
r2="$base/publication_confirm_l4_20261217_r2"
r3="$base/publication_confirm_l4_20261217_r3/controls/dgcnn"
out=$(mktemp -d)
uv run --python 3.11 --with numpy==2.4.6 python "$e/audit.py" \
    "$pilot/modelnet40_base_pilot.zip" \
    "$r2/pose/modelnet40_base_confirm.zip" \
    "$r3/modelnet40_base_confirm.zip" \
    "$pilot/modelnet40_angles_pilot.zip" \
    "$r2/controls/point2vec/modelnet40_signed_confirm.zip" \
    "$r3/modelnet40_signed_confirm.zip" \
    "$r2/controls/point2vec/modelnet40_timing_confirm.zip" > "$out/panels.csv" &&
cmp "$out/panels.csv" "$e/panels.csv"
```

[Run] Komut sırasıyla ZIP SHA-256 özetleri

```text
3e869cedd1ed10fa18934593132e51227c40667a3666145622842aec726612f6
87785404f81a9f2cc7306b75bddd34c3fe6bc6f84a84785e693ab899c22cae70
854b0c33812b4ab75e8b6a87d1324978030e52d19403a9d0a6f2e21022a10163
d8809b97ace5e4488e9f4000bd0c3c14c1d99bb403e918c69e0a8fca8d1a4edd
22e84213b70405c63e39bc165b5a72c815ed36c1b03fd02f9aecc4808f755039
d7bbd43a4112c02574ef9162e9ed92d0aced10a3eece103ea1af2e2746aa3240
a52f1ff00fabee84d640aa0a37a9034df8f5868caa2178c76239f239348df774
```
