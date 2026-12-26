"""Two historical LION spectral controls. Never pool different object panels."""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.recount_lion_paper import (
    ROOT,
    MANIFEST,
    CORRUPTIONS,
    checked,
    config,
    npz,
    pm,
    compare,
    check_data,
    write,
)

PREP = ROOT / "result/preparation"
OCT25 = PREP / "guidance_component_study_20261025/local_frozen_confirmation_analysis"
OCT28 = (
    PREP
    / "guidance_component_sensitivity_20261025/recovery_20261028_r4/local_partial_confirmation_analysis_v1"
)


def audit(root, cohort, rows):
    labels, states, cases = {}, {}, defaultdict(dict)
    expected = 70 if cohort == "Oct25" else 140
    for item in rows:
        path = root / "result" / item["canonical_path"].split("result/")[-1]
        with checked(path, item["sha256"]) as z:
            if not item.get("endpoint_eligible", True):
                continue
            cfg = config(z)
            ds, head, seed = cfg["dataset"], cfg["backbone"], cfg["seed"]
            assert (head, seed, cfg["run_id"]) == (
                item["backbone"],
                item["seed"],
                path.stem,
            )
            assert tuple(cfg["corruptions"]) == CORRUPTIONS and cfg["severity"] == 5
            check_data(ds, cfg["dataset_provenance"]["files"])
            assert (
                cfg["classifier_state_before_sha256"]
                == cfg["classifier_state_after_sha256"]
                == MANIFEST["classifier_states"][ds][head]
            )
            assert cfg["lion_state_before"] == cfg["lion_state_after"]
            assert (
                cfg["checkpoint_load"]["checkpoint_sha256"]
                == MANIFEST["checkpoint_identities"][cfg["checkpoint"]]["sha256"]
            )
            method = {"combined": "CS", "chamfer": "C", None: "3DD"}[
                cfg["component_arm"]
            ]
            values = defaultdict(list)
            for c in CORRUPTIONS:
                with npz(z, path.stem + "/" + c + "_predictions.npz") as b:
                    ids, y, pred = b["index"], b["label"], b["prediction"]
                    assert len(ids) == len(set(ids)) == expected
                    assert labels.setdefault(ds, (ids.tolist(), y.tolist())) == (
                        ids.tolist(),
                        y.tolist(),
                    )
                    assert np.array_equal(pred, b["logits"].argmax(-1))
                    values[method + "_terminal"].append(pred == y)
                if method == "3DD":
                    assert (
                        cfg["normal_reverse_steps"] == 5
                        and cfg["background_reverse_steps"] == 35
                    )
                    continue
                parts = []
                for i in range(expected // 70):
                    prefix = f"{path.stem}/batches/{c}/batch{i:04d}/"
                    d = json.loads(z.read(prefix + "diagnostics.json"))
                    key = ds, seed, c, i
                    state = d["paired_state"]["sha256"]
                    assert states.setdefault(key, state) == state and d["rng_unchanged"]
                    with npz(z, prefix + "predictions.npz") as b:
                        v = b["trajectory_logits"]
                        assert (
                            v.shape == (70, 4, cfg["num_classes"])
                            and np.isfinite(v).all()
                        )
                        assert b["candidate_loop_counts"].tolist() == (
                            [8, 15, 23, 30] if c == "background" else [3, 5, 8, 10]
                        )
                        assert np.array_equal(
                            b["index"], ids[70 * i : 70 * i + 70]
                        ) and np.array_equal(b["label"], y[70 * i : 70 * i + 70])
                        parts.append(v)
                v = np.concatenate(parts)
                assert np.array_equal(pred, v[:, -1].argmax(1))
                values[method + "_PM"].append(pm(v) == y)
                values[method + "_LM"].append(
                    v.mean(1, dtype=np.float64).argmax(1) == y
                )
            for k, x in values.items():
                assert (k, seed) not in cases[ds, head]
                cases[ds, head][k, seed] = np.stack(x)
    assert len(states) == expected // 70 * 90 and len(cases) == 8
    results = []
    for (ds, head), entries in sorted(cases.items()):
        contrasts = [
            ("CS_PM", "C_PM"),
            ("CS_PM", "CS_terminal"),
            ("C_PM", "C_terminal"),
            ("CS_LM", "CS_PM"),
        ]
        if cohort == "Oct28":
            contrasts.extend([("CS_PM", "3DD_terminal"), ("C_PM", "3DD_terminal")])
        for candidate, ref in contrasts:
            a, b = [
                np.stack([entries[k, s] for s in range(3)]) for k in (candidate, ref)
            ]
            for group, keep in [
                ("all15", np.ones(15, bool)),
                ("macro14", np.array(CORRUPTIONS) != "background"),
            ]:
                u, v = a[:, keep], b[:, keep]
                delta = (u.astype(float) - v).mean((1, 2)) * 100
                results.append(
                    dict(
                        cohort=cohort,
                        dataset=ds,
                        head=head,
                        group=group,
                        method=candidate,
                        reference=ref,
                        n=u.size,
                        correct=u.sum(),
                        reference_correct=v.sum(),
                        pct=u.mean() * 100,
                        ref_pct=v.mean() * 100,
                        **compare(u.reshape(-1, expected), v.reshape(-1, expected)),
                        seed_pp="|".join("%.6f" % i for i in delta),
                        seed_sd=delta.std(ddof=1),
                    )
                )
    return results, labels, cases


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Validation requires Python assertions")
    root, output = map(Path, sys.argv[1:])
    primary = json.loads((OCT25 / "validation.json").read_bytes())["raw_archives"]
    sensitivity = json.loads((OCT28 / "raw_archives.json").read_bytes())
    failed = json.loads((OCT28 / "failed_raw_provenance.json").read_bytes())["20"][
        "partial_raw_archives"
    ]
    assert (len(primary), len(sensitivity), len(failed)) == (48, 92, 4)
    for r in failed:
        path = root / "result" / r["local_path"].split("/result/")[-1]
        assert not r["accuracy_used"]
        with checked(path, r["sha256"]):
            pass
    rows = audit(root, "Oct25", primary)[0] + audit(root, "Oct28", sensitivity)[0]
    for cohort, k, total in [
        ("Oct28", "CS_PM", 26693),
        ("Oct28", "C_PM", 26719),
        ("Oct28", "3DD_terminal", 27097),
    ]:
        assert (
            sum(
                x["reference_correct"]
                for x in rows
                if x["cohort"] == cohort
                and x["group"] == "all15"
                and x["reference"] == k
                and x["method"] == ("CS_LM" if k == "CS_PM" else "CS_PM")
            )
            == total
        )
    write(output, rows)
