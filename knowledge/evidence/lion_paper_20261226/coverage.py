"""Paired archival diagnostics only. No new policy, fitted threshold or inference."""

import csv
import io
import json
from pathlib import Path
import sys

import numpy as np

from scripts.recount_lion_gsd import OCT28, audit
from scripts.recount_lion_history import DEPTH, historical
from scripts.recount_lion_paper import (
    CORRUPTIONS,
    MANIFEST,
    check_data,
    checked,
    compare,
    config,
    november,
    npz,
    sha,
    write,
)


def source_cases(main, labels):
    index = Path(__file__).resolve().parents[2] / "gsd_multibackbone_provenance_20261018.json"
    for record in json.loads(index.read_bytes())["source_all15_20261018"]["models"]:
        path = main / record["archive"]
        ds, head = record["dataset"], record["backbone"]
        y = labels[ds]
        with checked(path, record["archive_sha256"]) as z:
            cfg = config(z)
            assert (
                cfg["method"],
                cfg["dataset"],
                cfg["backbone"],
                cfg["seed"],
                cfg["severity"],
            ) == ("source_only", ds, head, 0, 5)
            check_data(ds, cfg["dataset_provenance"]["files"])
            assert (
                cfg["classifier_state_before_sha256"]
                == cfg["classifier_state_after_sha256"]
                == MANIFEST["classifier_states"][ds][head]
            )
            assert (
                cfg["checkpoint_load"]["checkpoint_sha256"]
                == MANIFEST["checkpoint_identities"][cfg["checkpoint"]]["sha256"]
            )
            rows = []
            for c in CORRUPTIONS:
                with npz(z, f"{path.stem}/{c}_predictions.npz") as a:
                    assert np.array_equal(a["index"], np.arange(len(y))) and np.array_equal(
                        y, a["label"]
                    )
                    assert np.isfinite(a["logits"]).all() and np.array_equal(
                        a["prediction"], a["logits"].argmax(1)
                    )
                    rows.append(a["prediction"] == y)
            assert abs(np.mean(rows) * 100 - record["accuracy_percent"]) < 1e-8
            yield (ds, head), np.stack(rows)


def main(full, root, mntraj, components, output):
    labels, models = {}, {}
    raw, n5 = november(full, ([], [], []), labels, models)
    old = historical(root, mntraj, labels, models)
    sources = dict(source_cases(root, labels))
    assert len(sources) == 6
    _, sample, ctrl = audit(
        components, "Oct28", json.loads((OCT28 / "raw_archives.json").read_bytes())
    )
    data = (DEPTH / "accepted_candidate_outcomes.npz").read_bytes()
    assert sha(data) == "a219df20edb31aad6d4a35a393595af29d92107e5ea494d805bed38711517700"
    meta = (DEPTH / "accepted_metrics.json").read_bytes()
    assert sha(meta) == "20dbd3d6a47574c5e4ae81534536323d4e205c67c63b3b7be755aebc478cc99a"
    depth = json.loads(meta)["candidate_index"]
    with Path(__file__).with_name("history.csv").open() as f:
        history = {
            (r["dataset"], r["head"], r["scope"], r["group"]): r
            for r in csv.DictReader(f)
            if r["method"] == "prox_PM" and r["reference"] == "3DD"
        }
    groups = np.array(CORRUPTIONS)
    rows = []
    with np.load(io.BytesIO(data), allow_pickle=False) as archive:
        for (ds, h), grid in sorted(raw.items()):
            views = np.stack([grid[c] for c in CORRUPTIONS])
            t5 = np.stack([n5[ds, h, c] for c in CORRUPTIONS])
            a, y = sample[ds]
            assert np.array_equal(labels[ds][a], y)
            (m,) = (
                r
                for r in depth
                if not r["technical_smoke"]
                and (r["dataset"], r["backbone"], r["seed"]) == (ds, h, 0)
            )
            assert tuple(m["corruptions"]) == CORRUPTIONS
            arm = next(
                r for r in MANIFEST["raw_archives"] if (r["dataset"], r["backbone"]) == (ds, h)
            )
            with checked(full / arm["archive"], arm["sha256"]) as z:
                assert (
                    m["checkpoint_load"]["checkpoint_sha256"]
                    == config(z)["checkpoint_load"]["checkpoint_sha256"]
                )
            prefix = m["outcome_prefix"] + "_"
            b = archive[prefix + "ids"]
            assert (
                b.shape == (140,)
                and len(set(b)) == 140
                and np.array_equal(labels[ds][b], archive[prefix + "labels"])
            )
            grad = archive[prefix + "probability_mean"]
            assert grad.dtype == np.bool_ and grad.shape == (15, 140)
            base = old.get((ds, h, "3DD"))
            for panel, ids, ref in [
                ("full", np.arange(len(labels[ds])), base),
                ("Oct28-140", a, ctrl[ds, h]["3DD_terminal", 0]),
                ("Oct31-140", b, None if base is None else base[:, b]),
            ]:
                x = views[:, ids]
                for group, mask in [
                    ("all15", groups != ""),
                    ("macro14", groups != "background"),
                    ("background", groups == "background"),
                ]:
                    q = x[mask]
                    p = q[..., 4]
                    any_single = q[..., :4].any(-1)
                    miss = ~p & ~any_single
                    assert p.dtype == np.bool_ and q.shape == (*p.shape, 6)
                    row = dict(
                        dataset=ds,
                        head=h,
                        panel=panel,
                        group=group,
                        n=p.size,
                        n5=t5[mask][:, ids].sum(),
                        terminal=q[..., 3].sum(),
                        pm=p.sum(),
                        pm_wrong_single_right=(~p & any_single).sum(),
                        pm_right_all_singles_wrong=(p & ~any_single).sum(),
                        missed_by_all=miss.sum(),
                        original="",
                        delta_pp="",
                        lo="",
                        hi="",
                        repair="",
                        harm="",
                        lost_without_correct_single="",
                        source_on_missed_loss="",
                        gsd_on_missed_loss="",
                        c_on_missed_loss="",
                        cs_on_missed_loss="",
                        gradient_on_missed_loss="",
                        gradient_pm="",
                        grad_vs_original_pp="",
                        grad_lo="",
                        grad_hi="",
                    )
                    assert p.sum() + row["pm_wrong_single_right"] + miss.sum() == p.size
                    if ref is not None:
                        orig = ref[mask]
                        assert orig.shape == p.shape and orig.dtype == np.bool_
                        lost = orig & ~p
                        missed_loss = orig & miss
                        row.update(
                            original=orig.sum(),
                            **compare(p, orig),
                            lost_without_correct_single=missed_loss.sum(),
                        )
                        assert row["repair"] - row["harm"] == int(p.sum()) - int(orig.sum())
                        if panel != "Oct31-140":
                            r = history[ds, h, panel, group]
                            assert (
                                int(r["correct"]),
                                int(r["ref_correct"]),
                                int(r["harm"]),
                            ) == (p.sum(), orig.sum(), lost.sum())
                        if (ds, h) in sources:
                            row.update(
                                source_on_missed_loss=(
                                    missed_loss & sources[ds, h][mask][:, ids]
                                ).sum(),
                                gsd_on_missed_loss=(
                                    missed_loss & old[ds, h, "GSD_PM"][mask][:, ids]
                                ).sum(),
                            )
                        if panel == "Oct28-140":
                            for arm in ("C", "CS"):
                                row[arm.lower() + "_on_missed_loss"] = (
                                    missed_loss & ctrl[ds, h][arm + "_PM", 0][mask]
                                ).sum()
                        if panel == "Oct31-140":
                            row["gradient_on_missed_loss"] = (missed_loss & grad[mask]).sum()
                    if panel == "Oct31-140":
                        row["gradient_pm"] = grad[mask].sum()
                        if ref is not None:
                            effect = compare(grad[mask], orig)
                            row.update(
                                grad_vs_original_pp=effect["delta_pp"],
                                grad_lo=effect["lo"],
                                grad_hi=effect["hi"],
                            )
                    rows.append(row)
    assert len(rows) == 72
    for i in range(0, len(rows), 3):
        full, other, bg = rows[i : i + 3]
        for k in (
            "n",
            "pm",
            "n5",
            "terminal",
            "pm_wrong_single_right",
            "missed_by_all",
            "original",
            "harm",
            "repair",
            "lost_without_correct_single",
            "source_on_missed_loss",
            "gsd_on_missed_loss",
            "c_on_missed_loss",
            "cs_on_missed_loss",
            "gradient_on_missed_loss",
            "gradient_pm",
        ):
            assert full[k] == other[k] + bg[k]
            if k.endswith("_on_missed_loss") and full[k] != "":
                assert full[k] <= full["lost_without_correct_single"] <= full["harm"]
    write(output, rows)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use normal Python assertion checks")
    main(*map(Path, sys.argv[1:]))
