"""Draw the four prespecified or contextual contrasts from the accepted table."""

import csv
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
source = root / "effects.csv"
meta = json.loads((root / "report.json").read_bytes())["tables"]["effects"]
assert hashlib.sha256(source.read_bytes()).hexdigest() == meta["sha256"]
with source.open() as f:
    rows = {
        (r["panel"], r["effect"]): r for r in csv.DictReader(f) if r["group"] == "all15"
    }
panels = {
    "modelnet40_c/pointmae": "ModelNet40-C   ·   Point-MAE",
    "modelnet40_c/dgcnn": "ModelNet40-C   ·   DGCNN",
    "scanobjectnn_c/pointmae": "ScanObjectNN-C   ·   Point-MAE",
    "scanobjectnn_c/dgcnn": "ScanObjectNN-C   ·   DGCNN",
}
effects = {
    "N5 prox.PM-grad.end": "N5 proksimal PM  −  N5 gradyanlı son karar",
    "N8 prox.PM-prox.FPS4": "N8 proksimal PM  −  N8 proksimal dört son FPS",
    "N8 prox.PM-grad.PM": "N8 proksimal PM  −  N8 gradyanlı PM",
    "N8 prox.PM-N5 grad.end": "N8 proksimal PM  −  N5 gradyanlı son karar",
}
navy, teal, gray = "#172e49", "#087774", "#516476"
fig, axes = plt.subplots(2, 2, figsize=(14, 7.2))
fig.subplots_adjust(
    left=0.19, right=0.948, top=0.78, bottom=0.12, wspace=0.97, hspace=0.72
)
fig.text(
    0.035,
    0.915,
    "LION   /   Eşli doğruluk farkları",
    size=21,
    weight="bold",
    color=navy,
)
fig.text(
    0.035,
    0.858,
    "Yüzde puan   ·   %95 nesne bootstrap aralığı   ·   80 nesne / küme   ·   15 bozulma   ·   3 tohum",
    size=12,
    color=gray,
)
for ax, (key, title) in zip(axes.flat, effects.items(), strict=True):
    color = "#9C4D16" if "N5 grad" in key else teal
    ax.text(
        -0.5, 1.11, title, transform=ax.transAxes, weight="bold", size=12, color=navy
    )
    ax.set(xlim=(-1.5, 4.5), ylim=(-0.55, 3.55), xticks=range(-1, 5))
    ax.set_yticks([3, 2, 1, 0], labels=panels.values())
    ax.tick_params(length=0, pad=7, colors=gray)
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", color="#e3ebef")
    ax.axvline(0, color=navy, lw=1.2)
    for y, panel in zip([3, 2, 1, 0], panels, strict=True):
        r = rows[panel, key]
        v, lo, hi = (float(r[k]) for k in ("delta_pp", "lo", "hi"))
        assert lo <= v <= hi
        ax.errorbar(
            v, y, xerr=[[v - lo], [hi - v]], fmt="o", capsize=4, lw=2.2, color=color
        )
        value = f"{v:+.2f}".replace(".", ",").replace("-", "−")
        ax.text(4.7, y, value, va="center", weight="bold", color=color, size=11)
fig.text(
    0.035,
    0.026,
    "Sıfır, fark olmadığını gösterir. Sağ altta adım sayısı, güncelleme ve karar kuralı birlikte değişir.",
    size=11,
    color=gray,
)
fig.savefig(root / "figure.png", dpi=150)
