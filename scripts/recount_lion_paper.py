"""Recount LION readouts on authenticated, read-only archives. No inference."""

import csv
import io
import json
import re
import sys
import zipfile
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cloudfixer_store import sha, unit_key
from knowledge.evidence.cloudfixer_citation_review_20261118.local_recount import (
    LION_MANIFEST,
    config,
    npz,
    open_verified,
)
from scripts.run_lion_surface_pm import CORRUPTIONS, DATASET_SIZES, pm, recount, units
from scripts.report_submit_scan import schedule, verify

MN, SC = "modelnet40_c", "scanobjectnn_c"
E = ROOT / "knowledge/evidence"
MANIFEST = json.loads((ROOT / LION_MANIFEST).read_bytes())
SPEED = E / "lion_guidance_speed_20261107"
PILOT = E / "terminal_logit_pilot_20261110"
ASSETS = {
    MN: json.loads((ROOT / "cfgs/legacy_trajectory_provenance.json").read_bytes())[
        "baseline_assets"
    ],
    SC: json.loads((ROOT / "cfgs/lion_scan_surface_assets.json").read_bytes())["files"],
}
ARMS = ("terminal", "original", "cheap")


def scores(logits, labels):
    if (
        logits.ndim != 3
        or len(labels) != len(logits)
        or logits.shape[1] not in (3, 4)
        or not np.isfinite(logits).all()
        or labels.shape != (len(logits),)
    ):
        raise ValueError("Invalid readout grid")
    return (
        np.column_stack(
            (logits.argmax(-1), pm(logits), logits.mean(1, dtype=np.float64).argmax(-1))
        )
        == labels[:, None]
    )


def compare(candidate, reference):
    """Rows are conditions (including all repeats), columns are original IDs."""
    if candidate.shape != reference.shape or candidate.ndim != 2 or not candidate.size:
        raise ValueError("Unpaired objects")
    d = candidate.astype(float) - reference
    effect = d.mean(0) * 100
    rng = np.random.default_rng(20261226)
    n = effect.size
    boot = np.concatenate(
        [effect[rng.integers(n, size=(100, n))].mean(1) for _ in range(100)]
    )
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return dict(
        delta_pp=effect.mean(), lo=lo, hi=hi, repair=(d > 0).sum(), harm=(d < 0).sum()
    )


def panel(name, data, summary, details, contrasts, levels="2 4 6 8"):
    # Each condition is seeds x objects x (single reads, PM, LM).
    keys = levels.split() + ["PM", "LM"]
    for group, kinds in [("all15", CORRUPTIONS), ("clean", ["original"])]:
        if group == "clean" and "original" not in data:
            continue
        grid = np.stack([data[k] for k in kinds])
        if grid.ndim == 3:
            grid = grid[:, None]
        assert grid.ndim == 4 and grid.shape[-1] == len(keys)
        for c, block in zip(kinds, grid):
            d = block[..., -2].astype(int) - block[..., -3]
            details.append(
                dict(
                    panel=name,
                    condition=c,
                    n=d.size,
                    counts="|".join(map(str, block.sum((0, 1)))),
                    repairs=(d > 0).sum(),
                    harms=(d < 0).sum(),
                )
            )
        x = grid.reshape(-1, grid.shape[2], len(keys))
        summary.append(
            dict(
                panel=name,
                group=group,
                objects=x.shape[1],
                n=x.shape[0] * x.shape[1],
                order="|".join(keys),
                correct="|".join(map(str, x.sum((0, 1)))),
                accuracy_pct="|".join("%.6f" % v for v in (100 * x.mean((0, 1)))),
            )
        )
        for i, j in [(-2, k) for k in range(len(keys) - 2)] + [(-1, -2), (-1, -3)]:
            seeds = (grid[..., i].astype(float) - grid[..., j]).mean((0, 2)) * 100
            contrasts.append(
                dict(
                    panel=name,
                    group=group,
                    effect=keys[i] + "-" + keys[j],
                    **compare(x[..., i], x[..., j]),
                    seed_pp="|".join("%.6f" % v for v in seeds),
                    seed_sd=np.std(seeds, ddof=1) if len(seeds) > 1 else "",
                )
            )


def checked(path, digest):
    z = open_verified(path, digest)
    assert len(set(z.namelist())) == len(z.namelist())
    assert all(
        not Path(n).is_absolute()
        and ".." not in Path(n).parts
        and "\\" not in n
        and (m.external_attr >> 16) & 0o170000 != 0o120000
        for m in z.infolist()
        for n in [m.filename]
    )
    assert sum(m.file_size for m in z.infolist()) < 2**30 and z.testzip() is None
    return z


def check_data(ds, files):
    for key, info in ASSETS[ds].items():
        if key.startswith("data/"):
            assert files[Path(key).name]["sha256"] == info["sha256"]


def november(root, out, labels, models):
    grids, n5 = defaultdict(dict), {}
    snapshots = {}
    assert len(MANIFEST["raw_archives"]) == 240
    for item in MANIFEST["raw_archives"]:
        ds, head, c = (item[k] for k in ("dataset", "backbone", "corruption"))
        n, classes = DATASET_SIZES[ds]
        path = root / item["archive"]
        with checked(path, item["sha256"]) as z:
            cfg = config(z)
            assert (
                cfg["dataset"],
                cfg["backbone"],
                cfg["severity"],
                cfg["seed"],
                cfg["batch_size"],
            ) == (ds, head, 5, 0, 32)
            assert cfg["run_id"] == path.stem and cfg["corruptions"] == [c]
            assert (
                cfg["normal_reverse_steps"]
                == cfg["background_reverse_steps"]
                == (5 if item["arm"] == "terminal" else 8)
            )
            check_data(ds, cfg["dataset_provenance"]["files"])
            state = MANIFEST["classifier_states"][ds][head]
            assert (
                cfg["classifier_state_before_sha256"]
                == cfg["classifier_state_after_sha256"]
                == state
            )
            assert (
                cfg["checkpoint_load"]["checkpoint_sha256"]
                == MANIFEST["checkpoint_identities"][cfg["checkpoint"]]["sha256"]
            )
            assert cfg["lion_state_before"] == cfg["lion_state_after"]
            hashes = [cfg["lion_state_before"][k] for k in ("vae", "priors")] + [state]
            assert models.setdefault((ds, head), hashes) == hashes
            blob = z.read(path.stem + "/source_snapshot.zip")
            source = sha(blob)
            if source not in snapshots:
                with zipfile.ZipFile(io.BytesIO(blob)) as snap:
                    snapshots[source] = {k: sha(snap.read(k)) for k in snap.namelist()}
            if source != MANIFEST["source_snapshot_sha256"]:
                assert (ds, c) == (SC, "uniform")
            (row,) = csv.DictReader(
                io.StringIO(z.read(path.stem + "/summary.csv").decode())
            )
            assert (
                row["run_id"] == path.stem
                and int(row["total_correct"]) == item["n_correct"]
            )
            assert (
                int(row["total_examples"]) == n
                and float(row["total_runtime_seconds"]) > 0
            )
            (key,) = [
                k for k in z.namelist() if k.endswith("/" + c + "_predictions.npz")
            ]
            with npz(z, key) as b:
                assert np.array_equal(b["index"], np.arange(n))
                y, pred = b["label"], b["prediction"]
                assert np.array_equal(labels.setdefault(ds, y), y)
                assert (pred == y).sum() == item["n_correct"]
                terminal = b["logits"].argmax(1)
                if item["arm"] == "terminal":
                    assert np.array_equal(pred, terminal) and (ds, head, c) not in n5
                    n5[ds, head, c] = pred == y
                    continue
                assert np.array_equal(terminal, b["terminal_prediction"])
            batches = []
            for name in sorted(
                k for k in z.namelist() if k.endswith("/predictions.npz")
            ):
                with npz(z, name) as batch:
                    ids, v = batch["index"], batch["trajectory_logits"]
                    assert v.shape == (len(ids), 4, classes) and batch[
                        "candidate_loop_counts"
                    ].tolist() == [2, 4, 6, 8]
                    assert np.array_equal(
                        ids,
                        np.arange(32 * len(batches), min(32 * (len(batches) + 1), n)),
                    )
                    assert np.array_equal(y[ids], batch["label"]) and np.array_equal(
                        pred[ids], pm(v)
                    )
                    assert np.array_equal(terminal[ids], v[:, -1].argmax(1))
                    batches.append(scores(v, y[ids]))
            assert c not in grids[ds, head]
            grids[ds, head][c] = np.concatenate(batches)
    assert len(snapshots) == 2 and all(
        x == snapshots[MANIFEST["source_snapshot_sha256"]] for x in snapshots.values()
    )
    assert len(n5) == 120 and len(grids) == 8
    for (ds, head), data in sorted(grids.items()):
        name = "Nov14/" + ds + "/" + head
        panel(name, data, *out)
        base = np.stack([n5[ds, head, c] for c in CORRUPTIONS])
        for i, k in [(-2, "PM"), (-3, "8")]:
            out[2].append(
                dict(
                    panel=name,
                    group="all15",
                    effect=k + "-N5",
                    **compare(np.stack([data[c][:, i] for c in CORRUPTIONS]), base),
                )
            )

    return grids, n5


def uniform_rows(grids, n5):
    """Pool the four fixed heads by object, keeping all copies of each ID together."""
    rows = []
    kinds = np.array(CORRUPTIONS)
    masks = [("all15", kinds != ""), ("macro14", kinds != "background")]
    masks.extend((c, kinds == c) for c in CORRUPTIONS)
    for ds in (MN, SC):
        heads = sorted(h for dataset, h in grids if ds == dataset)
        assert len(heads) == 4 and len(kinds) == len(set(kinds)) == 15
        for head in [*heads, "mean4"]:
            group = heads if head == "mean4" else [head]
            base = np.array([[n5[ds, h, c] for c in kinds] for h in group])
            views = np.array([[grids[ds, h][c][:, 3:5] for c in kinds] for h in group])
            assert views.shape == (*base.shape, 2)
            for name, mask in masks:
                t, p, m = [
                    v[:, mask].reshape(-1, base.shape[-1])
                    for v in (base, views[..., 0], views[..., 1])
                ]
                stats = compare(m, t)
                assert m.sum() - t.sum() == stats["repair"] - stats["harm"]
                rows.append(
                    dict(
                        dataset=ds,
                        head=head,
                        group=name,
                        n=t.size,
                        n5=t.sum(),
                        prox8=p.sum(),
                        pm8=m.sum(),
                        **stats,
                    )
                )
    return rows


def december(ds, path, out, labels, models, clocks):
    if ds == MN:
        rec = json.loads(
            (E / "lion_surface_pm_20261202/verification.json").read_bytes()
        )
        digest = rec["archive_sha256"]
    else:
        rec = json.loads(
            (E / "lion_scan_surface_pm_20261202/verified.json").read_bytes()
        )
        digest = rec["archive"]["sha256"]
    with checked(path, digest) as z:
        cfg = json.loads(z.read("config.json"))
        assert cfg["source"].split("@")[1] == sha(z.read("source.zip"))
        assert cfg["assets"] == {k: v["sha256"] for k, v in ASSETS[ds].items()}
        assert (
            cfg["model_hashes"] == models[ds, "pointmae"]
            and cfg["seed"] == 0
            and cfg["severity"] == 5
        )
        assert np.array_equal(labels[ds], json.loads(z.read("labels.json")))
        rows = recount(
            SimpleNamespace(
                get=z.read, keys=lambda p: [n for n in z.namelist() if n.startswith(p)]
            )
        )
        assert rows == json.loads(z.read("results.json"))
        for arm, levels in [("old", "2 4 6 8"), ("new", "20 10 0")]:
            data = {}
            for row in rows:
                c = row["corruption"]
                parts = []
                for unit in units(cfg, c):
                    key = json.loads(z.read(unit_key(unit)))["payload"]
                    with npz(z, key) as b:
                        a = scores(b[arm], b["labels"])
                        if arm == "old":
                            a[:, -2] = b["old_native_pm"] == b["labels"]
                        parts.append(a)
                data[c] = np.concatenate(parts)
            name = "Dec02/" + ds + "/" + arm
            panel(name, data, *out, levels=levels)
            clocks.append(
                (
                    name,
                    len(labels[ds]) * 15,
                    sum(r["prepare_s"] + r[arm + "_s"] for r in rows),
                    max(r[arm + "_peak_mb"] for r in rows),
                )
            )


def p3(path, out, labels):
    rec = json.loads((E / "submit_controls_20261217/scan_receipt.json").read_bytes())
    assert sha(path.read_bytes()) == rec["sha256"]
    cfg = verify(path)
    assert (
        cfg["package_sha"] == rec["package_sha256"] and cfg["plan"]["arms"][-1] == "old"
    )
    assert cfg["plan"]["views"][-1] == 4 and cfg["plan"]["seeds"] == [0, 1, 2]
    blocks = defaultdict(list)
    with checked(path, rec["sha256"]) as z:
        for c, seed, ids, suffix in schedule():
            with npz(z, "score_" + suffix) as b:
                assert np.array_equal(b["labels"], labels[SC][ids])
                blocks[c, seed].append(scores(b["logits"][:, -4:], b["labels"]))
    panel(
        "Dec17/Scan-P3/old",
        {
            c: np.stack([np.concatenate(blocks[c, s]) for s in range(3)])
            for c in cfg["plan"]["conditions"]
        },
        *out,
    )


def speed(root, pilot, out, labels, models, clocks):
    detail = json.loads(
        (SPEED / "uniform_per_corruption_detail_20261108.json").read_bytes()
    )
    b1 = json.loads((SPEED / "full14_B1_latency.json").read_bytes())
    p = json.loads((PILOT / "pilot_acceptance.json").read_bytes())
    files = [
        (root / f, None)
        for f in (
            "20261108T073052Z_recovered_r3_progress.zip",
            "20261108T110849Z_recovered_r4_progress.zip",
            "20261108T123641Z_continue14.zip",
            "20261108T165415Z_background_uniform.zip",
        )
    ]
    old = json.loads((SPEED / "background_final_raw_acceptance.json").read_bytes())
    files += [
        (root / Path(old["archive"]).name, old["archive_sha256"]),
        (root / (b1["run_id"] + ".zip"), b1["archive_sha256"]),
        (pilot / Path(p["archive"]["local_path"]).name, p["archive"]["sha256"]),
    ]
    metadata, blocks, predictions = {}, {}, {}
    for path, digest in files:
        group = "B128" if digest is None else ("B1" if path.parent == root else "pilot")
        if digest == old["archive_sha256"]:
            group = "B35"
        digest = digest or sha(path.read_bytes())
        if group == "B128":
            assert [digest] in [
                r["source_raw_sha256"] for r in detail["per_corruption"]
            ]
        with checked(path, digest) as z:
            env = json.loads(
                z.read(
                    "header/environment.json"
                    if "header/environment.json" in z.namelist()
                    else "environment.json"
                )
            )
            check_data(MN, env["dataset"]["files"])
            assert env["model_hashes"] == models[MN, "pointmae"]
            if group == "pilot":
                assert (
                    sha(z.read("source_snapshot.zip")) == p["source_snapshot"]["sha256"]
                )
            for name in z.namelist():
                m = re.fullmatch(
                    r"(\w+?)(?:_s0_b(\d+)/|/)([\w-]+?)(?:_b0)?_r(\d+)\.npz", name
                )
                if not m:
                    continue
                c, block, arm, repeat = m.groups()
                block, repeat = int(block or 0), int(repeat)
                key = (group, c, repeat, block, arm)
                assert key not in metadata
                meta = json.loads(z.read(name[:-3] + "json"))
                metadata[key] = meta
                if group == "B128":
                    (row,) = [
                        r for r in detail["per_corruption"] if r["corruption"] == c
                    ]
                    assert row["source_raw_sha256"] == [digest]
                ids = np.array(meta["ids"])
                if group in ("B128", "B35"):
                    assert group == "B128" or c == "background"
                    assert np.array_equal(
                        ids, np.arange(block * 128, min((block + 1) * 128, 2468))
                    )
                if group == "pilot":
                    assert np.array_equal(ids, p["ids"])
                with npz(z, name) as b:
                    y, v, pred = b["label"], b["logits"], b["prediction"]
                    assert np.array_equal(b["index"], ids) and np.array_equal(
                        labels[MN][ids], y
                    )
                    assert np.all(np.isfinite(v)) and np.array_equal(
                        b["probability_mean"].argmax(1), pred
                    )
                    assert v.shape == (
                        len(ids),
                        4 if arm in ("cheap", "original", "P8-PM") else 1,
                        40,
                    )
                    assert np.array_equal(pm(v), pred)
                    predictions[key] = pred == y
                    if v.shape[1] == 4:
                        blocks[key] = scores(v, y)
    assert len(metadata) == 900 + 60 + 72 + 225
    for a in ARMS:
        times = [
            v for (g, _, _, _, arm), v in metadata.items() if g == "B1" and arm == a
        ]
        assert len(times) == 24 and np.isclose(
            np.mean([v["seconds"] for v in times]), b1["methods"][a]["mean_seconds"]
        )
        clocks.append(
            (
                "Nov07/B1/" + a,
                24,
                sum(v["seconds"] for v in times),
                max(v["peak_mb"] for v in times),
            )
        )
    grids = defaultdict(dict)
    match = defaultdict(int)
    for row in detail["per_corruption"]:
        c = row["corruption"]
        for i in range(20):
            a, b = [metadata["B128", c, 0, i, arm] for arm in ("original", "cheap")]
            assert a["draw_seed"] == b["draw_seed"]
            for k in ("shape_latent", "local_latent", "noise"):
                match[k] += int(a["state_hashes"][k] == b["state_hashes"][k])
        for arm in ARMS:
            keys = [("B128", c, 0, i, arm) for i in range(20)]
            stats = row["arms"][arm]
            assert sum(predictions[k].sum() for k in keys) == stats["correct"]
            assert (
                abs(
                    sum(metadata[k]["seconds"] for k in keys)
                    - stats["pipeline_seconds"]
                )
                < 1e-6
            )
            assert (
                max(metadata[k]["peak_mb"] for k in keys) == stats["peak_allocated_mib"]
            )
            if arm != "terminal":
                grids[arm][c] = np.concatenate([blocks[k] for k in keys])
    assert dict(match) == dict(shape_latent=0, local_latent=0, noise=300)
    for arm in ARMS:
        stats = [r["arms"][arm] for r in detail["per_corruption"]]
        clocks.append(
            (
                "Nov08/B128/" + arm,
                37020,
                sum(r["pipeline_seconds"] for r in stats),
                max(r["peak_allocated_mib"] for r in stats),
            )
        )
    for arm, data in grids.items():
        panel("Nov08/B128/" + arm, data, *out)
    a, b = [
        np.stack([grids[arm][c] for c in CORRUPTIONS]) for arm in ("original", "cheap")
    ]
    for v, w, k in [
        (b[..., -2], a[..., -2], "PM"),
        (b[..., -3], a[..., -3], "terminal"),
    ]:
        out[2].append(
            dict(
                panel="Nov08/B128",
                group="all15",
                effect="prox-grad/" + k,
                **compare(v, w),
            )
        )
    # A difference of paired differences has no single repair/harm count.
    interaction = compare(
        b[..., -2].astype(int) - b[..., -3], a[..., -2].astype(int) - a[..., -3]
    )
    interaction.update(repair="", harm="")
    out[2].append(
        dict(
            panel="Nov08/B128", group="all15", effect="PM gain prox-grad", **interaction
        )
    )
    baselines = []
    for horizon in ("B128", "B35"):
        matrices = {}
        for arm in ARMS:
            keys = {
                c: [
                    (horizon if c == "background" else "B128", c, 0, i, arm)
                    for i in range(20)
                ]
                for c in CORRUPTIONS
            }
            matrices[arm] = np.stack(
                [np.concatenate([predictions[k] for k in ks]) for ks in keys.values()]
            )
            if horizon == "B35":
                records = [metadata[k] for ks in keys.values() for k in ks]
                clocks.append(
                    (
                        "Nov08/B128-special35/" + arm,
                        37020,
                        sum(r["seconds"] for r in records),
                        max(r["peak_mb"] for r in records),
                    )
                )
                if arm != "terminal":
                    alt = {
                        c: np.concatenate([blocks[k] for k in ks])
                        for c, ks in keys.items()
                    }
                    panel(
                        "Nov08/B128-special35/" + arm,
                        alt,
                        *out,
                        levels="2/9 4/18 6/27 8/35",
                    )
        baselines.append(matrices)
    uniform, special = baselines
    assert [special[a].sum() for a in ARMS] == [23639, 24439, 24333]
    others = np.array(CORRUPTIONS) != "background"
    assert all(np.array_equal(special[k][others], uniform[k][others]) for k in ARMS)
    # Replacing the Background branch in both methods changes the paired margin.
    shift = compare(
        uniform["cheap"].astype(int) - uniform["terminal"],
        special["cheap"].astype(int) - special["terminal"],
    )
    shift.update(repair="", harm="")
    out[2].append(
        dict(
            panel="Nov08/B128", group="all15", effect="uniform-special margin", **shift
        )
    )
    for k, v, w in [
        ("3DD5/35-N5", special["terminal"], uniform["terminal"]),
        ("prox8/35PM-prox8PM", special["cheap"], uniform["cheap"]),
        ("prox8PM-grad8terminal", uniform["cheap"], a[..., -3]),
        ("prox8-N5", uniform["cheap"], uniform["terminal"]),
        ("grad8-N5", uniform["original"], uniform["terminal"]),
        ("prox8-3DD5/35", uniform["cheap"], special["terminal"]),
        ("grad8-3DD5/35", uniform["original"], special["terminal"]),
        ("prox8/35-3DD5/35", special["cheap"], special["terminal"]),
        ("grad8/35-3DD5/35", special["original"], special["terminal"]),
        ("prox8/35-grad8/35", special["cheap"], special["original"]),
    ]:
        out[2].append(
            dict(panel="Nov08/B128", group="all15", effect=k, **compare(v, w))
        )
    for r in csv.DictReader((PILOT / "summary.csv").open()):
        arm, rep = r["method"], int(r["repeat"])
        keys = [
            ("pilot", c, rep, 0, arm.replace("P8-LM", "P8-PM")) for c in CORRUPTIONS
        ]
        if arm == "P8-LM":
            assert sum(blocks[k][:, -1].sum() for k in keys) == int(r["total_correct"])
            continue
        assert sum(predictions[k].sum() for k in keys) == int(r["total_correct"])
        secs = sum(metadata[k]["seconds"] for k in keys)
        peak = max(metadata[k]["peak_mib"] for k in keys)
        assert abs(secs - float(r["total_runtime_seconds"])) < 1e-6 and peak == float(
            r["max_allocated_mib"]
        )
        clocks.append((f"Nov10/pilot{rep}/" + arm, 480, secs, peak))
    for k, v in [("P5", "T5"), ("P8", "T8"), ("P8-PM", "T8"), ("P8-PM", "T5")]:
        x, y = [
            np.stack([predictions["pilot", c, 0, 0, a] for c in CORRUPTIONS])
            for a in (k, v)
        ]
        out[2].append(
            dict(
                panel="Nov10/pilot0", group="all15", effect=k + "-" + v, **compare(x, y)
            )
        )
    panel(
        "Nov10/pilot0/P8-PM",
        {c: blocks["pilot", c, 0, 0, "P8-PM"] for c in CORRUPTIONS},
        *out,
    )
    return dict(
        B128_N8_equal_start_blocks=dict(total=300, **match),
        source_zips={path.name: sha(path.read_bytes()) for path, _ in files},
    )


def write(path, records):
    with path.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=records[0].keys(), lineterminator="\n")
        w.writeheader()
        for row in records:
            w.writerow(
                {
                    k: round(float(v), 6) if isinstance(v, (float, np.floating)) else v
                    for k, v in row.items()
                }
            )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Validation requires Python assertions")
    full, speed_dir, pilot, mn_zip, scan_zip, p3_zip, dest = map(Path, sys.argv[1:])
    out, models, labels, clocks = ([], [], []), {}, {}, []
    grids, n5 = november(full, out, labels, models)
    audit = speed(speed_dir, pilot, out, labels, models, clocks)
    december(MN, mn_zip, out, labels, models, clocks)
    december(SC, scan_zip, out, labels, models, clocks)
    p3(p3_zip, out, labels)
    dest.mkdir(parents=True, exist_ok=False)
    write(dest / "uniform.csv", uniform_rows(grids, n5))
    (dest / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    for k, rows in zip(("scores", "conditions", "paired"), out):
        write(dest / (k + ".csv"), rows)
    write(
        dest / "timing.csv",
        [
            dict(panel=k, n=n, seconds=t, ms_input=1000 * t / n, peak_mib=m)
            for k, n, t, m in clocks
        ],
    )
