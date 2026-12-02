"""Post-recount paired differences, with the original test object as bootstrap unit."""

import csv, io, json, sys, zipfile
from pathlib import Path
import numpy as np

p = Path(__file__).resolve().parent
root = p.parents[2]
sys.path.insert(0, str(root))
from scripts.run_lion_surface_pm import pm, units, unit_key
from research_artifacts import CORRUPTIONS


def analyze(archive):
    ref = (
        root / "knowledge/evidence/cloudfixer_surface_four_20261128/per_corruption.csv"
    )
    with ref.open() as f:
        refs = {
            r["group"]: r
            for r in csv.DictReader(f)
            if r["model"] == "pointmae" and r["group"] in CORRUPTIONS
        }
    if len(refs) != 15 or sum(int(r["pm_correct"]) for r in refs.values()) != 26567:
        raise ValueError("Invalid historical XYZ reference")
    with zipfile.ZipFile(archive) as z:
        cfg = json.loads(z.read("config.json"))
        rows = json.loads(z.read("results.json"))
        paired = np.zeros((2468, len(CORRUPTIONS)), dtype=np.int8)
        readout = paired.copy()
        for ci, (c, row) in enumerate(zip(CORRUPTIONS, rows)):
            assert c == row["corruption"]
            rotated_net = 0
            applied = 0
            for unit in units(cfg, c):
                meta = json.loads(z.read(unit_key(unit)))
                with np.load(
                    io.BytesIO(z.read(meta["payload"])), allow_pickle=False
                ) as b:
                    ids = b["ids"]
                    assert np.array_equal(ids, unit["ids"])
                    y = b["labels"]
                    old = b["old_native_pm"] == y
                    new = pm(b["new"]) == y
                    t0 = b["new"][:, -1].argmax(-1) == y
                    paired[ids, ci] = new.astype(np.int8) - old.astype(np.int8)
                    readout[ids, ci] = new.astype(np.int8) - t0.astype(np.int8)
                    accepted = b["angle"] > 0
                    applied += int(accepted.sum())
                    rotated_net += int(paired[ids, ci][accepted].sum())
            assert (
                paired[:, ci].sum()
                == row["repair"] - row["harm"]
                == row["new"] - row["old"]
            )
            assert readout[:, ci].sum() == row["new"] - row["new_t0"]
            assert row["rotations"] == applied
            row["net_on_rotated"] = rotated_net
            row["net_on_unrotated"] = int(paired[:, ci].sum()) - rotated_net
            row["historical_xyz_pm_correct"] = int(refs[c]["pm_correct"])
    rng = np.random.default_rng(20261202)
    score = np.stack([paired.mean(axis=1), readout.mean(axis=1)], axis=-1)
    boot = np.concatenate(
        [
            score[rng.integers(0, 2468, size=(100, 2468))].mean(axis=1)
            for _ in range(100)
        ]
    )
    d = dict(
        zip(
            ("new_minus_old_pm", "new_pm_minus_own_t0"),
            [
                dict(
                    delta_pp=float(100 * score[:, i].mean()),
                    cluster_bootstrap_95_pp=(
                        100 * np.quantile(boot[:, i], [0.025, 0.975])
                    ).tolist(),
                )
                for i in range(2)
            ],
        )
    )
    return dict(
        cluster="original test object over all 15 corruptions",
        resamples=10000,
        bootstrap_seed=20261202,
        paired=d,
        per_corruption=rows,
    )


if __name__ == "__main__":
    result = analyze(Path(sys.argv[1]))
    print(json.dumps(result, indent=2, allow_nan=False))
