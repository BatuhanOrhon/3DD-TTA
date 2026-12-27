"""Plot the prespecified B1 comparison, preserving the paired confidence limits."""

import csv
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
p = root / "live_effects.csv"
assert (
    hashlib.sha256(p.read_bytes()).hexdigest()
    == json.loads((root / "live.json").read_bytes())["files"][p.stem]["sha256"]
)
with p.open() as f:
    effects = {
        r["dataset"]: r
        for r in csv.DictReader(f)
        if r["reference"] == "F6" and r["group"] == "all15"
    }
names = {
    "modelnet40_c": "ModelNet40-C",
    "scanobjectnn_c": "ScanObjectNN-C",
    "shapenet_c": "ShapeNet-C",
}
assert set(effects) == names.keys()
navy, gray, teal, rust = "#122e49", "#4c647b", "#007668", "#a5481a"
fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.4))
fig.subplots_adjust(left=0.17, right=0.97, top=0.67, bottom=0.22, wspace=0.16)
fig.text(
    0.034, 0.87, "Adaptif çıkış ve sabit altı adım", weight="bold", color=navy, size=19
)
fig.text(
    0.034,
    0.80,
    "LION  /  Point-MAE     ·     T4, tek girdi     ·     Küme başına 32 nesne × 15 bozulma     ·     Şiddet 5",
    size=11,
    color=gray,
)
for ax, label, fields, ticks, goal in [
    (
        axes[0],
        "Ortalama süre azalması (%)",
        ("saved_pct", "time_lo", "time_hi"),
        [0, 15, 30, 45, 60],
        15,
    ),
    (
        axes[1],
        "Doğruluk farkı (yüzde puan)",
        ("delta_pp", "lo", "hi"),
        [-2, -1, 0, 1, 2],
        -0.30,
    ),
]:
    ax.set_title(label, color=navy, fontsize=12, weight="bold", loc="left", pad=10)
    ax.set(
        ylim=(2.44, -0.67),
        xlim=(
            ticks[0] - 0.12 * (ticks[1] - ticks[0]),
            ticks[-1] + 0.12 * (ticks[1] - ticks[0]),
        ),
        xticks=ticks,
    )
    ax.set_yticks(range(3), list(names.values()) if ax is axes[0] else [""] * 3)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, labelcolor=gray, pad=7)
    ax.grid(axis="x", color="#e1e7ed")
    ax.axvline(goal, ls="--", color=gray, lw=1.5)
    for y, key in enumerate(names):
        x, lo, hi = (float(effects[key][c]) for c in fields)
        color = teal if lo > goal else rust
        ax.errorbar(
            x, y, xerr=[[x - lo], [hi - x]], fmt="o", color=color, capsize=4, lw=2, ms=7
        )
        value = f"%{x:.1f}" if goal > 0 else (f"{x:+.3f}" if x else "0,000")
        ax.text(
            x,
            y - 0.19,
            value.replace(".", ","),
            ha="center",
            color=color,
            weight="bold",
            size=11,
        )
fig.text(
    0.034,
    0.054,
    "Çubuklar eşli %95 güven aralıklarını, kesikli çizgiler %15 süre azalması ve −0,30 puan doğruluk sınırlarını gösterir.",
    color=gray,
    size=10,
)
fig.savefig(root / "figure.png", dpi=150)
