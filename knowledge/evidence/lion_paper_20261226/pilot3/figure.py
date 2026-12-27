"""Plot the primary system comparison and directly timed B1 controls."""

import csv
import json
from hashlib import sha256
from pathlib import Path

import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
files = json.loads((root / "report.json").read_bytes())["files"]


def read(name):
    p = root / (name + ".csv")
    assert sha256(p.read_bytes()).hexdigest() == files[name]["sha256"]
    with p.open() as f:
        return list(csv.DictReader(f))


effects = {
    r["dataset"]: r
    for r in read("effects")
    if (r["method"], r["reference"], r["group"]) == ("P8_PM", "N5_end", "all15")
}
ms = {
    (r["dataset"], r["arm"]): float(r["mean"])
    for r in read("timing")
    if r["metric"] == "ms"
}
panels = {
    "modelnet40_c": "ModelNet40-C",
    "scanobjectnn_c": "ScanObjectNN-C",
    "shapenet_c": "ShapeNet-C",
}
navy, teal, gray, amber = "#172e49", "#05766b", "#516476", "#9c4d16"
fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5.6))
fig.subplots_adjust(left=0.165, right=0.982, bottom=0.23, top=0.70, wspace=0.21)
fig.text(
    0.027,
    0.90,
    "LION   /   Üç veri kümesinde pilot",
    size=19,
    weight="bold",
    color=navy,
)
fig.text(
    0.027,
    0.829,
    "Point-MAE    ·    Küme başına 64 nesne    ·    15 bozulma    ·    Şiddet 5    ·    Tek tekrar",
    size=11,
    color=gray,
)
for ax, title in [
    (left, "Doğruluk farkı, yüzde puan"),
    (right, "Uçtan uca süre, ms / girdi"),
]:
    ax.set_title(title, loc="left", weight="bold", color=navy, pad=13)
    ax.set(ylim=(-0.55, 2.55))
    ax.tick_params(length=0, pad=7, colors=gray, labelsize=10)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e3ebef")
left.set(xlim=(-1.6, 8.25), xticks=range(-1, 7))
left.set_yticks([2, 1, 0], labels=panels.values())
left.axvline(0, color=navy, lw=1)
left.axvline(2, color=amber, ls="--", lw=1.2)
right.set(xlim=(0, 2175), xticks=range(0, 2001, 500), yticks=[])
for y, ds in zip((2, 1, 0), panels, strict=True):
    v, lo, hi = (float(effects[ds][k]) for k in ("delta_pp", "lo", "hi"))
    left.errorbar(
        v, y, xerr=[[v - lo], [hi - v]], fmt="o", capsize=4, lw=2.4, color=teal
    )
    left.text(
        6.68,
        y,
        f"{v:+.2f}".replace(".", ","),
        va="center",
        weight="bold",
        color=teal,
        size=11,
    )
    for j, (arm, color, name) in enumerate(
        [
            ("gradient", navy, "N8 gradyan + PM"),
            ("T5", amber, "N5 son"),
            ("cheap", teal, "N8 proksimal + PM"),
        ]
    ):
        t = ms[ds, arm]
        h = y + 0.255 * (1 - j)
        right.barh(h, t, height=0.225, color=color)
        right.text(43, h, name, va="center", color="white", size=9)
        right.text(
            t + 32, h, f"{t:.0f}", va="center", color=color, weight="bold", size=9
        )
fig.text(
    0.027,
    0.092,
    "Solda N8 proksimal + PM eksi N5 son karar ve %95 nesne bootstrap aralığı. Kesikli çizgi +2 puan hedefi.",
    size=10,
    color=gray,
)
fig.text(
    0.027,
    0.043,
    "Sağda iki T4’te ayrı B1 ölçümleri. Aynı sekiz adım ve PM ile yapılan kıyasta süre %48,4–48,8 azaldı.",
    size=10,
    color=gray,
)
fig.savefig(root / "figure.png", dpi=130)
