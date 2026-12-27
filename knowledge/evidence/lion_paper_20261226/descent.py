"""Check the one-step trimmed SCD decrease after recomputing both sets of neighbors."""

import json
import sys
from pathlib import Path

import torch

from scripts.probe_lion_archive import (
    E,
    checked,
    fixed_probe,
    npz,
    proximal_chamfer,
    write,
)

TAU = 0.1


def scd(u, r):
    d = torch.cdist(u, r, compute_mode="donot_use_mm_for_euclid_dist").square()
    return sum(d.amin(axis).sort().values[:, :1945].sum(1) for axis in (1, 2))


def audit(archive):
    rows = fixed_probe(archive)
    names = sorted(
        n for n in archive.namelist() if n.endswith("calibration_first_step.npz")
    )
    for i, name in enumerate(names):
        with npz(archive, name) as a:
            q, r = [
                torch.from_numpy(a[k]).double()[..., :3] for k in ("clean", "reference")
            ]
            f, b, k, j = [
                torch.from_numpy(a[n]) for n in ("idx1", "idx2", "keep1", "keep2")
            ]
        p = proximal_chamfer(q, r, f, b, k, j, TAU)
        v = proximal_chamfer(q, r, f, b, k, j, TAU, fixed=True)
        counts = k.long().scatter_add(1, b.long(), j.long())
        start, prox, fixed = [scd(x, r) for x in (q, p, v)]
        bound = ((2 / TAU + counts.double()) * (p - q).square().sum(2)).sum(1)
        for h in (0, 1):
            meta = rows[2 * i + h]
            assert (
                name.startswith(meta["condition"] + "_")
                and counts[h].max() == meta["max_m"]
            )
            assert abs(meta["start"] * (2 / TAU) - start[h]) < 1e-8
            assert start[h] - prox[h] >= bound[h] - 1e-8
            yield {
                "condition": meta["condition"],
                "object_id": meta["object_id"],
                "t": meta["t"],
                "start_scd": float(start[h]),
                "fixed_scd": float(fixed[h]),
                "prox_scd": float(prox[h]),
                "drop_lower_bound": float(bound[h]),
            }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(2)
    receipt = json.loads(
        (E / "lion_guidance_pilot_20261107/raw_receipts.json").read_bytes()
    )[0]
    with checked(
        Path(sys.argv[1]) / (receipt["run_id"] + ".zip"), receipt["sha256"]
    ) as archive:
        rows = list(audit(archive))
    assert len(rows) == 16
    write(Path(sys.argv[2]), rows)
