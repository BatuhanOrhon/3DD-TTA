"""Freeze the surface pilot before inference. Run from the repository root."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = dict(
    steps=8,
    start=80,
    tau=0.1,
    retained=0.95,
    pose_fraction=0.625,
    min_angle=5.0,
    max_angle=30.0,
    min_gap=0.05,
    half_disagreement=10.0,
    normal_centers=256,
    normal_neighbors=16,
    min_margin=0.015,
)
LEVELS = dict(
    steps=(6, 12),
    start=(60, 100),
    tau=(0.05, 0.2),
    retained=(0.90, 0.98),
    pose_fraction=(0.5, 0.75),
    min_angle=(3.0, 8.0),
    max_angle=(22.0, 30.0),
    min_gap=(0.025, 0.08),
    half_disagreement=(6.0, 14.0),
    normal_centers=(128, 384),
    normal_neighbors=(12, 24),
    min_margin=(0.008, 0.025),
)
CONDITIONS = [
    "uniform",
    "gaussian",
    "background",
    "impulse",
    "upsampling",
    "distortion_rbf",
    "distortion_rbf_inv",
    "density",
    "density_inc",
    "shear",
    "rotation",
    "cutout",
    "distortion",
    "occlusion",
    "lidar",
]


def candidate(name, overrides):
    cfg = dict(BASE, **overrides)
    fraction = cfg.pop("pose_fraction")
    n, start = cfg["steps"], cfg["start"]
    indices = [round(start * (n - i) / n) for i in range(n)]
    cfg["pose_index"] = min(indices, key=lambda idx: abs(idx - start * fraction))
    return dict(id=name, config=cfg)


def make_manifest():
    rows = [candidate("baseline", {})]
    for key, levels in LEVELS.items():
        rows.append(candidate("only_" + key, {key: levels[0]}))
    # Every pair of the twelve binary axes has each combination four times.
    for i in range(16):
        levels = {k: pair[bin(i & j).count("1") % 2] for j, (k, pair) in enumerate(LEVELS.items(), 1)}
        rows.append(candidate("factorial_%02d" % i, levels))
    rows.extend(
        [
            candidate("strong_trim", dict(tau=0.2, retained=0.90)),
            candidate("late_surface", dict(pose_fraction=0.5, min_margin=0.008)),
            candidate("early_surface", dict(pose_fraction=0.75, min_margin=0.025)),
        ]
    )
    assert len(rows) == len({json.dumps(r["config"], sort_keys=True) for r in rows}) == 32
    prior = json.loads((ROOT / "cfgs/cloudfixer_surface512.json").read_text())
    excluded = set(prior["ids"]) | set(prior["excluded"]) | {321, 1146}
    ordering = sorted(
        set(range(2468)) - excluded,
        key=lambda k: hashlib.sha256(("surface-grid-pilot-20261129:%d" % k).encode()).digest(),
    )
    assert len(ordering) >= 160
    return dict(
        schema=1,
        dataset="modelnet40_c",
        models=["dgcnn", "curvenet", "pointnext", "pointmae"],
        corruptions=["rotation", "background", "gaussian", "density", "cutout", "lidar"],
        validation_corruptions=CONDITIONS,
        dev_ids=sorted(ordering[:64]),
        validation_ids=sorted(ordering[64:160]),
        candidates=rows,
        development_seed=0,
        validation_seeds=[0, 1],
        block_size=8,
        readouts=["late3", "late2", "late4", "late3_terminal2"],
        selection="highest macro accuracy, then baseline geometry, fewer steps, manifest order, readout order",
        id_sampling="SHA256(surface-grid-pilot-20261129:<ID>); excludes cfgs/cloudfixer_surface512.json ids + excluded, and native B1 smoke IDs 321,1146",
    )


if __name__ == "__main__":
    print(json.dumps(make_manifest(), indent=2, allow_nan=False))
