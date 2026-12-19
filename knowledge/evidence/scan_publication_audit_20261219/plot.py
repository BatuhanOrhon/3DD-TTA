"""Draw the corruption profile from the archived, paired Scan recount."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt

here = Path(__file__).parent
with (here / "scan.csv").open() as f:
    data = {r["group"]: r for r in csv.DictReader(f)}
groups = [
    ("Pilot kapsamındaki dört gürültü türü", ["uniform", "gaussian", "impulse", "upsampling"]),
    ("Pilottaki diğer altı bozulma", ["background", "rotation", "shear", "cutout", "density", "density_inc"]),
    (
        "Pilotun dışında kalan beş bozulma",
        ["distortion", "distortion_rbf", "distortion_rbf_inv", "occlusion", "lidar"],
    ),
]
names = {
    "distortion": "FFD",
    "distortion_rbf": "RBF",
    "distortion_rbf_inv": "Ters RBF",
    "density_inc": "Density Increase",
    "lidar": "LiDAR",
}
ink, muted, good, bad, cf = "#172b41", "#52657a", "#056e69", "#ac3f30", "#315496"
fig = plt.figure(figsize=(11.5, 9.6), facecolor="white")
ax = fig.add_axes([0.045, 0.095, 0.91, 0.737])
fig.text(
    0.045,
    0.936,
    "ScanObjectNN-C’de 15 bozulmanın 12’sinde doğruluk düştü",
    color=ink,
    weight="bold",
    size=19.5,
)
fig.text(
    0.045,
    0.892,
    "Donmuş kaynağa göre doğruluk farkı  ·  yüzde puan  ·  üç sınıflandırıcı ortalaması",
    color=muted,
    size=12,
)
ax.set(xlim=(-37, 50), ylim=(20.9, -1.6))
ax.axis("off")
for x in [-10, 0, 10, 20, 30]:
    ax.plot([x, x], [-0.5, 20.8], lw=1 if x else 1.5, color="#dce5ea" if x else "#8997a7", zorder=0)
    ax.text(x, -0.97, f"{x:+}" if x else "0", ha="center", va="center", color=muted, size=10)
for x, name, c in [(38, "D", ink), (46, "CF30", cf)]:
    ax.text(x, -0.97, name, ha="center", va="center", weight="bold", color=c, size=11)
y = 0
for title, kinds in groups + [("", ["all15"])]:
    if title:
        ax.axhspan(y - 0.46, y + 0.46, color="#edf3f6", lw=0)
        ax.text(-36.4, y, title, weight="bold", color=ink, va="center", size=11)
        y += 1.05
    else:
        ax.axhline(y - 0.65, color=muted, lw=0.8)
    for k in kinds:
        row = data[k]
        d = float(row["delta_pp"])
        b = 100 * (int(row["CF30"]) - int(row["source"])) / int(row["n"])
        color = good if d > 0 else bad
        ax.text(
            -36.4,
            y,
            names.get(k, "15 bozulmanın ortalaması" if k == "all15" else k.capitalize()),
            color=ink,
            size=10.7,
            weight="bold" if k == "all15" else "normal",
            va="center",
        )
        ax.plot([d, b], [y, y], color="#abbcca", lw=1.6)
        ax.plot(b, y, marker="D", mfc="white", mec=cf, mew=1.6, ms=7)
        ax.plot(d, y, "o", mfc=color, mec=color, ms=7.5)
        for x, delta, c in [(38, d, color), (46, b, cf)]:
            ax.text(
                x,
                y,
                f"{delta:+.2f}".replace(".", ",").replace("-", "−"),
                weight="bold",
                ha="center",
                va="center",
                color=c,
                size=10.4,
            )
        y += 1
    y += 0.45
fig.text(
    0.045,
    0.065,
    "●  D   XYZ t50 + geç olasılık ortalaması        ◇  CF30   30 adımlı yerel CloudFixer",
    color=ink,
    size=11,
    weight="bold",
)
fig.text(
    0.045,
    0.031,
    "581 test nesnesi  ·  Şiddet 5  ·  Geometri tohumu 0  ·  Yazar DGCNN, CurveNet ve PointNeXt ağırlıkları",
    color=muted,
    size=10.4,
)
fig.savefig(here / "scan.png", dpi=165)
