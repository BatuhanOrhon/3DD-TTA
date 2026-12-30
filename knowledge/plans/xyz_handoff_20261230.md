# XYZ araştırması için yeni oturuma devir · 30 Aralık 2026

## Yeni sohbete kopyalanacak prompt

```text
3DD-TTA tez araştırmasını Türkçe devral. İlk komutundan itibaren yalnız aşağıdaki worktree ve dalda çalış.

Worktree  /Users/batuhan/Desktop/projects/3DD-TTA-worktrees/xyz-contribution-audit-20261226
Branch    research/xyz-contribution-audit-20261226

Git kökünü ve dalı doğrula, ilk güncellemede ikisini de tam yaz. Fark varsa dur. Yeni worktree, dal veya sohbet oluşturma. AGENTS.md ve knowledge/plans/xyz_handoff_20261230.md dosyalarını tamamen oku. Tez becerisini ve knowledge/README.md içindeki güncel kayıtları incele. 27–28 Aralık devirleri tarihsel, oradaki GPU talimatlarını uygulama.

Önce yerelde CPU ile mevcut sonuçları doğrula. Ardından ilk açık deneyin planını knowledge'a kaydet ve CPU kısmını yürüt. Hibrit PCA + R5 kararının farklı koordinat eksenlerinde ve iki bağımsız alt örneklemede ne kadar güvenilir olduğunu sına. Temiz veri, açısal hata ve sınıf doğruluğunu ayrı raporla. Filtreyi ortak ön işlem olarak tut. Ayrılmış 120+120 nesneyi ve resmî testleri açma. Kullanıcı yeni bir GPU atayana kadar GPU'ya bağlanma, oturum açma veya kapatma. Sonuçları, başarısız kontrolleri ve kararları knowledge'a işle.
```

## Başlangıç denetimi

[User report] Her komuta yukarıdaki çalışma dizinini ver. Ana checkout'ta veya `thesis-integration` dalında geliştirme yapma. Yerel değişiklikleri koru. 30 Aralık deney kodunun son kaydı `6fd9cf5`, [sonuç özetini](../xyz_session_20261230.md) içeren kaynak `6ba7311`. [Ortak dala aktarılan kod ve kanıtlar](https://github.com/BatuhanOrhon/3DD-TTA/commit/fb3b1ed9dd73a20a17a78c71c8dcde9985f49896) ayrı bir commit. Bu iki dalın HEAD değerlerinin farklı olması beklenir.

```sh
test "$(git rev-parse --show-toplevel)" = /Users/batuhan/Desktop/projects/3DD-TTA-worktrees/xyz-contribution-audit-20261226 || exit 1
test "$(git branch --show-current)" = research/xyz-contribution-audit-20261226 || exit 1
git merge-base --is-ancestor 6ba7311bdff27f193dde7cb19790ce3b433a3b17 HEAD || exit 1
git status --short --branch
git log -1 --oneline
```

[Run] [Önceki planın](xyz_next_experiments_20261228.md) Aşama 0, SOR2, maske eşliği, 3A ve sonraki testleri [29 Aralık'ta tamamlandı](../xyz_next_20261228.md). [R5 ve SCD maliyeti](../xyz_r5_20261230.md), [30 Aralık L4 ölçümleri](../xyz_r5_l4_20261230.md), [filtre ve eksen denetimi](../xyz_r5_sensitivity_20261230.md) ile [açık soruları](../open_questions.md) sırayla oku. Eski testleri yeni deney gibi başlatma.

## CPU ile tekrarlama

[Code] Aşağıdaki komutlar bu çalışma ağacındaki imzalı eğitim paketlerini, `result/preparation/xyz_joint_classify_20261226/unpacked/official` altındaki yerel yazar kodunu ve önbellekteki CPU ortamını kullanır. Git'te bulunan makbuzlara karşı yerel dosyaları doğrula. Eksik dosya varsa ilgili karşılaştırmayı durdur ve eksik kimliği kaydet. Başka veriyle doldurma.

```sh
set -eu
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/result/preparation/xyz_l4_20261228/cross_check"
xyz_tez_python() {
  uv run --offline --no-project --python 3.11 --with numpy==2.4.6 --with scipy==1.17.1 --with torch==2.15.0 --with h5py==3.16.0 python -B "$@"
}
M=knowledge.evidence.xyz_r5_20261230
R=result/preparation/xyz_r5_20261230
G="$PWD/knowledge/evidence/xyz_r5_20261230"
xyz_tez_python -m unittest $(git ls-files -- 'knowledge/evidence/xyz_*/test_*.py' | grep -E '202612(27|28|30)/' | sed 's/\.py$//;s@/@.@g')
(cd "$R/20261230T183110Z_sensitivity" && shasum -a 256 -c "$G/sensitivity.sha256")
for rid in 20261230T094611Z_xyz_direction5 20261230T102739Z_xyz_budget5 20261230T110424Z_xyz_factors5; do
  xyz_tez_python -m "$M.live_report" "$rid"
done
xyz_tez_python -m "$M.paired_live"
xyz_tez_python -m "$M.sensitivity_report" "$R/20261230T183110Z_sensitivity"
xyz_tez_python -m "$M.frame_test"
git status --short --branch
```

[Run] Bu komutlar 27–30 Aralık kapsamındaki 59 testi çalıştırır. İlk entegrasyondaki 56 teste önceki gürültü çalışmasının üç testi eklenir. Beklenen diğer kontroller 25 dosya özeti, üç L4 paketinde toplam 96 blok ve kayıtlı tablolarla bayt eşliği. Açılmış paketler `result/preparation/` altında yerelde kalıyor. Arşiv kimlikleri ve Drive konumu [L4 günlüğünde](../xyz_r5_l4_20261230.md). Orijinal çıktıları değiştirme. Yeni ölçüm için yeni tarihli bir sonuç dizini kullan.

## İlk açık deney

[Decision] Kontrol koşullu k=8, T60, a=0, sekiz geçiş ve t0, %95 SCD ve t52 yüzey onaylı PCA. Pilot 40 ModelNet40 ve 15 ScanObjectNN eğitim nesnesi. ×2 hibrite yalnız bir Scan doğrusu ekledi. Temiz veri şartları geçmedi. k=8 ile gelen 31 ek doğrunun tümü Background'da. Eksen denetimindeki %33,82 ve %39,22 karar değişimidir. Sınıflandırma hatası olarak kullanma.

[Plan] Aşağıdaki sıra öneridir. Sonuçları görmeden önce seçim kuralını, tohumları, karşılaştırmaları, hesap bütçesini ve durdurma koşullarını ayrı tarihli bir planda sabitle.

1. [İlk yön](../evidence/xyz_r5_20261230/hybrid.py), [son açı](../evidence/xyz_r5_20261230/pose_live.py) ve [çerçeve denetiminden](../evidence/xyz_r5_20261230/frame_test.py) başla. Aynı fiziksel öneriyi ve hedefi sabit tut. Temiz eğitim bulutlarında iki bağımsız alt örneklemede yön ve büyütme desteğinin ne sıklıkla tersine döndüğünü ölç. Kabul edilmeyen durumda PCA'ya dönüş ile açı büyütmesini iptal etmeyi ayrı değerlendir.
2. Sabit önsel hedefine SCD eşleşmelerinden gelen normal uyumunu eksene bağlı puanla karşılaştır. İki örneklemede de destek arayan tek bir kural dene. Her iki bulutu ve öneriyi aynı baza taşıyınca yeni geometrik ölçütün değişmediğini birim testiyle doğrula. Karara bozulma adını, gerçek açıyı, şiddeti veya etiketi verme. Önceki her iki adımda normal kontrolü hiç öneri kabul etmedi. Yeni ölçütün hangi noktada farklılaştığını belgele.
3. Dönüş kapalı, onaylı PCA, R5, hibrit, hibrit ×2 ve yeni kuralı aynı girdilerde karşılaştır. Farklı eksen, açı ve temiz kontrolleri önceden belirle. Her veri kümesinde Rotation, kalan 14 tür, Background hariç sonuç, temiz hareket, açısal hata, eşli doğruluk ve süreyi ayır. Aynı nesnenin dönüşlerini bağımsız örnek sayma. 10° ve 45° sonuçlarına göre eşik ayarlama.
4. Yeterli destek çıkarsa kuralı dondur. Pilot dışı 80/105 geliştirme nesnesi başka deneylerde görüldü. Burada ham XYZ ile ham CF30'u, ardından her ikisini aynı k=8 ile karşılaştırmayı planla. İki CF30 tekrarını ayrı tut. Bu paneli bağımsız doğrulama sayma. Yedi çağrılı hız deneyi ile hibrit henüz birleştirilmedi. Dinamik başlangıç ve adım seçimi sabitleri geçmedi. Bu iki soruyu dönüş kararından ayrı tut.

[Open] 30 Aralık 17.42 UTC'de son L4 listede yoktu. Önceki Drive onayı bir sonraki VM'yi kapsamaz. Yeni atama gelirse [Colab talimatlarını](../../.codex/skills/colab-research-operator/SKILL.md) ve [kurulum geçmişini](../colab_cli_setup_20261017.md) incele. Güncel kota, saatlik maliyet, toplam iş ve ısınma sonrası verimle bütçeyi kaydet. Kullanıcının atadığı donanıma ve ayrı kapatma iznine uy.
