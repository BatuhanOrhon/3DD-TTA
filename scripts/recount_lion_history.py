"""Historical object-matched comparisons across policies. No common-draw claim."""

import csv
import io
import json
import re
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.recount_lion_paper import (
    MN,
    SC,
    E,
    MANIFEST,
    ASSETS,
    check_data,
    checked,
    sha,
    config,
    npz,
    pm,
    compare,
    november,
    write,
    CORRUPTIONS,
)
from scripts.analyze_legacy_trajectory import Bundle, load_trace
from scripts.recount_lion_gsd import OCT28, PREP, audit

DEPTH = PREP / "chamfer_depth_transfer_20261031"


def pointmae_archives(main, labels, output, cases):
    root = main / "result" / MN
    (outer,) = (root / "legacy_trajectory").glob(
        "full_all15_seed0_20261011T154536Z_handoff_20261011T171147Z.zip"
    )
    with checked(
        outer, "44f5366448263dc02d7932111685948ed0a5ead39d4a8f53c3bda4ec2969d07a"
    ) as z:
        inner = z.read("full_all15_seed0.zip")
    assert (
        sha(inner) == "1711d875d190e79e207f13960e97c131d12410541a1b6e8bbb1bbe176cf31ec7"
    )
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "full.zip"
        path.write_bytes(inner)
        bundle = Bundle(path)
        try:
            entries = load_trace(bundle)
            assert bundle.config["seed"] == 0 and bundle.config["severity"] == 5
            for n, d in bundle.config["assets"].items():
                assert d["sha256"] == ASSETS[MN][n]["sha256"]
        finally:
            bundle.close()
    assert [g["corruption"] for g in entries] == list(CORRUPTIONS)
    for g in entries:
        assert np.array_equal(g["targets"], labels[MN]) and np.array_equal(
            g["indices"], np.arange(2468)
        )
    cases[MN, "pointmae", "GSD_PM"] = np.stack(
        [pm(g["logits"]) == labels[MN] for g in entries]
    )
    cases[MN, "pointmae", "GSD_T"] = np.stack(
        [g["logits"][:, -1].argmax(1) == labels[MN] for g in entries]
    )
    assert cases[MN, "pointmae", "GSD_PM"].sum() == 24121
    # The September original bundles only contain aggregate counts.
    rows = []
    for seed, digest in enumerate(
        [
            "98efe8a23ebeec6061ac025ab43940334f119e497a22f9c970607e1bc14604a4",
            "e727321e28defcf9070b84a0586efa38c184408de5ce4628ba5f0f89af632b07",
            "a29651075a0221427093d40648b2e631a774010065002ed5214d7bd2bea1235e",
        ]
    ):
        (path,) = (root / "3dd_original").glob(
            f"20260913-*_3dd-original-all15-eval-raw-seed{seed}.zip"
        )
        with checked(path, digest) as z:
            cfg = config(z)
            assert (
                cfg["seed"],
                cfg["severity"],
                cfg["normal_reverse_steps"],
                cfg["background_reverse_steps"],
            ) == (seed, 5, 5, 35)
            assert (
                cfg["cli_args"]["lion_eval_mode"]
                and not cfg["cli_args"]["lion_ema_mode"]
            )
            assert (
                cfg["classifier_checkpoint_sha256"]
                == ASSETS[MN]["pointnet_ckpts/modelnet_jt.pth"]["sha256"]
            )
            assert (
                cfg["lion_checkpoint_sha256"]
                == ASSETS[MN]["lion_ckpts/epoch_10999_iters_2100999.pt"]["sha256"]
            )
            table = list(
                csv.DictReader(
                    io.StringIO(z.read(path.stem + "/per_corruption.csv").decode())
                )
            )
            assert tuple(r["corruption"] for r in table) == CORRUPTIONS
            for r in table:
                c = r["corruption"]
                assert (
                    cfg["dataset_hash_manifest"][c]["sha256"]
                    == ASSETS[MN][f"data/{MN}/data_{c}_5.npy"]["sha256"]
                )
                assert int(r["n_examples"]) == 2468 and float(r["runtime_seconds"]) > 0
                rows.append(
                    dict(
                        archive=path.name,
                        sha256=digest,
                        seed=seed,
                        condition=c,
                        n=2468,
                        correct=int(r["n_correct"]),
                        seconds=float(r["runtime_seconds"]),
                    )
                )
            (total,) = csv.DictReader(
                io.StringIO(z.read(path.stem + "/summary.csv").decode())
            )
            assert int(total["total_correct"]) == sum(
                r["correct"] for r in rows if r["seed"] == seed
            )
    write(output, rows)


def historical(main, mntraj, labels, models):
    old = json.loads((DEPTH / "cohort140/historical_baselines.json").read_bytes())
    rows = [
        (
            main / "result" / r["archive"]["path"].split("/result/")[-1],
            r["archive"]["sha256"],
        )
        for r in old["historical_runs"]
        if r["arm"] == "original3dd"
    ]
    traj = "gsd_inspired_latent_spectral_guidance"
    scan = (E.parent / "gsd_scan_trajectory_selection_20261019.md").read_text()
    rows += [
        (main / "result" / SC / traj / (run + ".zip"), d)
        for run, d in re.findall(
            r"\|(20261019-15414\d_\w+-seed0)\|\d+\|`([a-f0-9]{64})`\|", scan
        )
    ]
    doc = json.loads(
        (E / "modelnet_trajectory_20261025/all15_local_acceptance.json").read_bytes()
    )
    rows += [
        (mntraj / "result" / MN / traj / (r["run_id"] + ".zip"), r["archive"]["sha256"])
        for r in doc["models"]
    ]
    assert len(rows) == 13
    cases = {}
    for path, digest in rows:
        with checked(path, digest) as z:
            cfg = config(z)
            ds, head = cfg["dataset"], cfg["backbone"]
            assert (cfg["run_id"], cfg["severity"], cfg["seed"]) == (path.stem, 5, 0)
            check_data(ds, cfg["dataset_provenance"]["files"])
            state = MANIFEST["classifier_states"][ds][head]
            assert (
                cfg["classifier_state_before_sha256"]
                == cfg["classifier_state_after_sha256"]
                == state
            )
            assert cfg["lion_state_before"] == cfg["lion_state_after"]
            assert [cfg["lion_state_before"][k] for k in ("vae", "priors")] + [
                state
            ] == models[ds, head]
            assert (
                cfg["checkpoint_load"]["checkpoint_sha256"]
                == MANIFEST["checkpoint_identities"][cfg["checkpoint"]]["sha256"]
            )
            baseline = cfg["method"] == "3dd_original"
            if baseline:
                assert (
                    cfg["normal_reverse_steps"],
                    cfg["background_reverse_steps"],
                ) == (5, 35)
            else:
                assert (
                    cfg["method"] == traj
                    and cfg["guidance_protocol"]["loss_weights"]["spectral"] == 1.17
                )
            last, mean = [], []
            for c in CORRUPTIONS:
                with npz(z, path.stem + "/" + c + "_predictions.npz") as b:
                    ids, y, pred = b["index"], b["label"], b["prediction"]
                    assert np.array_equal(
                        ids, np.arange(len(labels[ds]))
                    ) and np.array_equal(y, labels[ds])
                    assert np.isfinite(b["logits"]).all() and np.array_equal(
                        pred, b["logits"].argmax(-1)
                    )
                    last.append(pred == y)
                if not baseline:
                    logits = []
                    for i in range(0, len(y), 70):
                        with npz(
                            z,
                            f"{path.stem}/batches/{c}/batch{i // 70:04d}/predictions.npz",
                        ) as b:
                            assert b["candidate_loop_counts"].tolist() == (
                                [8, 15, 23, 30] if c == "background" else [3, 5, 8, 10]
                            )
                            assert np.array_equal(
                                b["index"], ids[i : i + 70]
                            ) and np.array_equal(b["label"], y[i : i + 70])
                            logits.append(b["trajectory_logits"])
                    x = np.concatenate(logits)
                    assert np.isfinite(x).all() and np.array_equal(
                        pred, x[:, -1].argmax(1)
                    )
                    mean.append(pm(x) == y)
            (row,) = csv.DictReader(
                io.StringIO(z.read(path.stem + "/summary.csv").decode())
            )
            assert (
                int(row["total_correct"]) == np.sum(last)
                and float(row["total_runtime_seconds"]) > 0
            )
            cases[ds, head, "3DD" if baseline else "GSD_T"] = np.stack(last)
            if not baseline:
                cases[ds, head, "GSD_PM"] = np.stack(mean)
    assert len(cases) == 20
    return cases


def report(rows, ds, h, scope, candidate, ref, x, y):
    assert x.shape == y.shape and x.shape[0] == 15
    for group, keep in [
        ("all15", np.ones(15, bool)),
        ("macro14", np.array(CORRUPTIONS) != "background"),
        ("background", np.array(CORRUPTIONS) == "background"),
    ]:
        u, v = x[keep], y[keep]
        rows.append(
            dict(
                dataset=ds,
                head=h,
                scope=scope,
                group=group,
                method=candidate,
                reference=ref,
                n=u.size,
                correct=u.sum(),
                ref_correct=v.sum(),
                accuracy=100 * u.mean(),
                ref_accuracy=100 * v.mean(),
                **compare(u, v),
            )
        )


def main(full, root, mntraj, components, output):
    labels, models = {}, {}
    raw, n5 = november(full, ([], [], []), labels, models)
    old = historical(root, mntraj, labels, models)
    pointmae_archives(root, labels, output.with_name("september.csv"), old)
    _, subset, control = audit(
        components, "Oct28", json.loads((OCT28 / "raw_archives.json").read_bytes())
    )
    meta = json.loads((DEPTH / "accepted_metrics.json").read_bytes())
    data = (DEPTH / "accepted_candidate_outcomes.npz").read_bytes()
    assert (
        sha(data)
        == meta["candidate_outcomes"]["sha256"]
        == "a219df20edb31aad6d4a35a393595af29d92107e5ea494d805bed38711517700"
    )
    rows = []
    with np.load(io.BytesIO(data), allow_pickle=False) as archive:
        for (ds, h), cases in sorted(raw.items()):
            prox = np.stack([cases[c][:, -2] for c in CORRUPTIONS])
            t5 = np.stack([n5[ds, h, c] for c in CORRUPTIONS])
            if (ds, h, "3DD") in old:
                base = old[ds, h, "3DD"]
                for k, v in [
                    ("prox_PM", prox),
                    ("T5", t5),
                    ("GSD_PM", old[ds, h, "GSD_PM"]),
                ]:
                    report(rows, ds, h, "full", k, "3DD", v, base)
            if (ds, h, "GSD_PM") in old:
                gsd = old[ds, h, "GSD_PM"]
                report(rows, ds, h, "full", "GSD_PM", "GSD_T", gsd, old[ds, h, "GSD_T"])
                report(rows, ds, h, "full", "prox_PM", "GSD_PM", prox, gsd)
            ids, y = subset[ds]
            assert np.array_equal(labels[ds][ids], y)
            report(
                rows,
                ds,
                h,
                "Oct28-140",
                "prox_PM",
                "3DD",
                prox[:, ids],
                control[ds, h]["3DD_terminal", 0],
            )
            matches = [
                m
                for m in meta["candidate_index"]
                if not m["technical_smoke"]
                and (m["dataset"], m["backbone"], m["seed"]) == (ds, h, 0)
            ]
            (m,) = matches
            assert tuple(m["corruptions"]) == CORRUPTIONS
            assert m["checkpoint_load"]["checkpoint_sha256"] in {
                v["sha256"] for v in MANIFEST["checkpoint_identities"].values()
            }
            prefix = m["outcome_prefix"] + "_"
            ids = archive[prefix + "ids"]
            assert len(set(ids)) == 140 and np.array_equal(
                labels[ds][ids], archive[prefix + "labels"]
            )
            report(
                rows,
                ds,
                h,
                "Oct31-140",
                "prox_PM",
                "grad8-35_PM",
                prox[:, ids],
                archive[prefix + "probability_mean"],
            )
    assert len(rows) == 150
    write(output, rows)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Validation requires Python assertions")
    main(*map(Path, sys.argv[1:]))
