"""Paired, exploratory CPU replay of earlier LION policies on immutable N8 logits."""

import io
import json
import sys
from pathlib import Path

import numpy as np

from cloudfixer_store import MountStore, load_units, unit_key
from scripts.analyze_legacy_trajectory import policies
from scripts.analyze_legacy_trajectory_macro14 import entropy_weighted_probabilities
from scripts.check_lion_kaggle import check
from scripts.kaggle_lion_paper import RUN
from scripts.recount_lion_paper import (
    CORRUPTIONS,
    MANIFEST,
    MN,
    SC,
    SPEED,
    E,
    checked,
    compare,
    december,
    november,
    npz,
    p3,
    pm,
    schedule,
    scores,
    sha,
    units,
    write,
)
from scripts.report_lion_kaggle import EVIDENCE, HEADS, N, draws, labels


def decisions(v):
    assert v.ndim == 3 and v.shape[1] == 4
    old = policies(v, terminal=3)
    p = old["probabilities"]
    weighted, _ = entropy_weighted_probabilities(p, old["entropy"])
    base = pm(v)
    assert np.array_equal(base, old["probability_mean"])
    return {
        "PM": base,
        "minimum_entropy": old["minimum_entropy"],
        "entropy_weighted": weighted.argmax(-1),
        "last_pair": pm(v[:, 2:]),
        "first_two": pm(v[:, :2]),
        "first_three": pm(v[:, :3]),
    }


def contrast(panel, name, a, b):
    assert a.shape == b.shape and a.shape[:2] in ((1, 15), (3, 15))
    pairs = compare(a.reshape(-1, a.shape[-1]), b.reshape(-1, b.shape[-1]))
    assert int(a.sum()) - int(b.sum()) == pairs["repair"] - pairs["harm"]
    seed = 100 * (a.astype(float) - b).mean((1, 2))
    return dict(
        panel=panel,
        contrast=name,
        objects=a.shape[-1],
        n=a.size,
        correct=a.sum(),
        reference_correct=b.sum(),
        **pairs,
        seed_pp="|".join(f"{x:.6f}" for x in seed),
        **dict(zip(CORRUPTIONS, a.sum((0, 2)) - b.sum((0, 2)), strict=True)),
    )


def summarize(panel, v, y):
    # seed x corruption x object x four readouts x classes
    pred = decisions(v.reshape(-1, 4, v.shape[-1]))
    correct = {k: a.reshape(v.shape[:3]) == y for k, a in pred.items()}
    base = correct.pop("PM")
    return [contrast(panel, k + "-PM", a, base) for k, a in correct.items()]


def test_archive(root, extra):
    for name, v, y, _ in archive_traces(root, extra):
        yield from summarize(name, v, y)


def archive_traces(root, extra):
    targets = {}
    models = {}
    verified, n5 = november(root, ([], [], []), targets, models)
    traces = {k: {} for k in verified}
    for item in MANIFEST["raw_archives"]:
        if item["arm"] != "proximal":
            continue
        ds, h, c = (item[k] for k in ("dataset", "backbone", "corruption"))
        batches = []
        with checked(root / item["archive"], item["sha256"]) as z:
            for name in sorted(
                k for k in z.namelist() if k.endswith("/predictions.npz")
            ):
                with npz(z, name) as b:
                    batches.append(b["trajectory_logits"])
        v = np.concatenate(batches)
        np.testing.assert_array_equal(scores(v, targets[ds]), verified[ds, h][c])
        traces[ds, h][c] = v
    for (ds, h), grid in sorted(traces.items()):
        v = np.stack([grid[c] for c in CORRUPTIONS])[None]
        base = np.stack([n5[ds, h, c] for c in CORRUPTIONS])[None]
        yield "Nov14/" + ds + "/" + h, v, targets[ds], base

    for name, v, y in consistency(targets, models, *extra):
        yield name, v, y, None


def consistency(targets, models, speed_root, modelnet, scan, scan_subset):
    """Other batch sizes and repeats of the same objects, not independent datasets."""
    detail = json.loads(
        (SPEED / "uniform_per_corruption_detail_20261108.json").read_bytes()
    )
    paths = {sha(f.read_bytes()): f for f in speed_root.glob("*.zip")}
    grid = {}
    for row in detail["per_corruption"]:
        c = row["corruption"]
        (digest,) = row["source_raw_sha256"]
        logits = []
        with checked(paths[digest], digest) as z:
            for i in range(20):
                with npz(z, f"{c}_s0_b{i}/cheap_r0.npz") as b:
                    ids = np.arange(i * 128, min((i + 1) * 128, len(targets[MN])))
                    np.testing.assert_array_equal(b["index"], ids)
                    np.testing.assert_array_equal(b["label"], targets[MN][ids])
                    np.testing.assert_array_equal(pm(b["logits"]), b["prediction"])
                    logits.append(b["logits"])
        grid[c] = np.concatenate(logits)
        assert (pm(grid[c]) == targets[MN]).sum() == row["arms"]["cheap"]["correct"]
    yield (
        "Nov08B128/" + MN + "/pointmae",
        np.stack([grid[c] for c in CORRUPTIONS])[None],
        targets[MN],
    )
    for ds, path, ref in [
        (MN, modelnet, "lion_surface_pm_20261202/verification.json"),
        (SC, scan, "lion_scan_surface_pm_20261202/verified.json"),
    ]:
        december(ds, path, ([], [], []), targets, models, [])
        rec = json.loads((E / ref).read_bytes())
        digest = rec["archive_sha256"] if ds == MN else rec["archive"]["sha256"]
        data = []
        with checked(path, digest) as z:
            cfg = json.loads(z.read("config.json"))
            for c in CORRUPTIONS:
                parts = []
                for unit in units(cfg, c):
                    with npz(z, json.loads(z.read(unit_key(unit)))["payload"]) as b:
                        parts.append(b["old"])
                        np.testing.assert_array_equal(pm(b["old"]), b["old_native_pm"])
                data.append(np.concatenate(parts))
        yield ("Dec02/" + ds + "/pointmae", np.stack(data)[None], targets[ds])
    p3(scan_subset, ([], [], []), targets)
    rec = json.loads((E / "submit_controls_20261217/scan_receipt.json").read_bytes())
    blocks = {}
    with checked(scan_subset, rec["sha256"]) as z:
        for c, seed, ids, suffix in schedule():
            if c in CORRUPTIONS:
                with npz(z, "score_" + suffix) as b:
                    blocks.setdefault((c, seed), []).append((ids, b["logits"][:, -4:]))
    ids = np.concatenate([i for i, _ in blocks[CORRUPTIONS[0], 0]])
    assert len(set(ids)) == len(ids) == 64
    for parts in blocks.values():
        np.testing.assert_array_equal(np.concatenate([i for i, _ in parts]), ids)
    v = np.array(
        [
            [np.concatenate([x for _, x in blocks[c, s]]) for c in CORRUPTIONS]
            for s in range(3)
        ]
    )
    yield ("Dec17B1/" + SC + "/pointmae", v, targets[SC][ids])


def development(raw):
    accepted = check(raw)
    report = json.loads((EVIDENCE / "t4_20261227/report.json").read_bytes())
    assert all(report[k] == value for k, value in accepted.items())
    for ds, campaign in accepted["campaigns"].items():
        store = MountStore(raw / ds / RUN)
        y = labels(ds, json.loads(store.get("config.json"))["spec"])
        records = load_units(store, campaign)
        v = None
        arms = ("T5_PM", "gradient", "fixed", "unguided", "cheap")
        results = {k: np.empty((3, 15, N, 2), bool) for k in arms}
        seen = np.zeros((3, 15, N), int)
        for u in draws("paired", 16):
            if u["condition"] == "original":
                continue
            key = unit_key(dict(u, campaign=campaign))
            start = u["start"]
            idx = (
                u["seed"],
                CORRUPTIONS.index(u["condition"]),
                slice(start, start + 16),
            )
            seen[idx] += 1
            with np.load(io.BytesIO(records[key]["data"]), allow_pickle=False) as z:
                for a in arms:
                    x = z[a][:, :, :4]
                    prediction = (
                        x[:, :, 3].argmax(-1)
                        if a == "T5_PM"
                        else pm(x.reshape(-1, 4, x.shape[-1])).reshape(16, 2)
                    )
                    results[a][idx] = prediction == y[idx[2], None]
                    if a == "cheap":
                        if v is None:
                            v = np.empty((3, 15, N, *x.shape[1:]), dtype=x.dtype)
                        v[idx] = x
        assert np.all(seen == 1)
        for i, h in enumerate(HEADS):
            panel = "T4/" + ds + "/" + h
            yield from summarize(panel, v[:, :, :, i], y)
            for a in arms[1:]:
                yield contrast(
                    panel,
                    a + ".PM-T5.end",
                    results[a][..., i],
                    results["T5_PM"][..., i],
                )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    root, raw, *extra, dest = map(Path, sys.argv[1:])
    tie = decisions(np.zeros((1, 4, 3)))
    assert all(y.tolist() == [0] for y in tie.values())
    v = np.array([[[0.1, 0.0]] * 3 + [[0.0, 10.0]]])
    assert decisions(v)["first_three"].item() == 0 and decisions(v)["PM"].item() == 1
    rows = [*development(raw), *test_archive(root, extra)]
    assert len({(r["panel"], r["contrast"]) for r in rows}) == len(rows) == 96
    write(dest, rows)
