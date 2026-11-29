"""Rank development candidates and compare the locked policy on disjoint objects."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np

from cloudfixer_store import MountStore


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save_json(path, value):
    raw = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    MountStore(path.parent).put(path.name, raw)
    return raw


def save_table(path, rows):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    MountStore(path.parent).put(path.name, buffer.getvalue().encode())


LEGACY_PM = {
    "late3": {"temperature": 1.0, "weights": [1, 1, 1]},
    "late2": {"temperature": 1.0, "weights": [1, 1]},
    "late4": {"temperature": 1.0, "weights": [1, 1, 1, 1]},
    "late3_terminal2": {"temperature": 1.0, "weights": [1, 1, 2]},
}


def readouts(logits, names, policies=None):
    """Apply temperature per probe, then average the native suffix's class probabilities."""
    logits = np.asarray(logits, dtype=np.float64)
    if logits.ndim != 4 or logits.shape[-1] != 40 or not np.isfinite(logits).all():
        raise ValueError("Invalid per-object/head/probe/class logits")
    centered = logits - logits.max(-1, keepdims=True)
    definitions = LEGACY_PM if policies is None else policies
    by_temperature = {}
    out = {}
    for name in names:
        policy = definitions[name]
        weights = policy["weights"]
        temperature = policy["temperature"]
        if (not np.isfinite(temperature) or temperature <= 0 or not weights
                or any(type(w) is not int or w < 0 for w in weights) or not any(weights)):
            raise ValueError("Invalid probability readout parameters")
        if len(weights) > centered.shape[2]:
            raise ValueError("Insufficient native probes for " + name)
        if temperature not in by_temperature:
            probs = np.exp(centered / temperature)
            probs /= probs.sum(-1, keepdims=True)
            by_temperature[temperature] = probs
        probs = by_temperature[temperature]
        if all(w == 1 for w in weights):
            values = probs[:, :, -len(weights):].sum(axis=2)
        else:
            # A normalized weighted average and its positive multiple have the same argmax.
            values = sum(w * probs[:, :, j - len(weights)] for j, w in enumerate(weights) if w)
        out[name] = values.argmax(axis=-1)
    return out


def archived_dev(grid, archive):
    # Historical raw logits are opened only for predeclared development IDs.
    expected = "bf77bc366e00e3aa0b6ec03cfaa9f3f49b0d577653507368e5bf57276e822968"
    if digest(archive.read_bytes()) != expected:
        raise ValueError("Unexpected baseline source archive")
    counts = {}
    id_labels = {}
    policies = grid.get("pm_policies", LEGACY_PM)
    names = [k for k in grid["readouts"] if len(policies[k]["weights"]) <= 3]
    accepted = {}
    with zipfile.ZipFile(archive) as z:
        for cond in grid["corruptions"]:
            included = []
            accepted[cond] = 0
            for start in sorted({i // 32 * 32 for i in grid["dev_ids"]}):
                member = "blocks/%s/%04d-%04d.npz" % (cond, start, min(start + 32, 2468))
                raw = z.read(member)
                if digest(raw) != z.read(member + ".sha256").decode().strip():
                    raise ValueError(member)
                with np.load(io.BytesIO(raw), allow_pickle=False) as a:
                    ids = a["ids"]
                    use = np.isin(ids, grid["dev_ids"])
                    labels = a["labels"][use]
                    for i, y in zip(ids[use], labels):
                        if int(y) != id_labels.setdefault(int(i), int(y)):
                            raise ValueError("Cross-corruption label mismatch")
                    included.extend(ids[use].tolist())
                    logits = np.stack([a[h + "_logits"][use] for h in grid["models"]], axis=1)
                    known = np.stack([a[h + "_pm"][use] for h in grid["models"]], axis=1)
                    predictions = readouts(logits, names, policies)
                    if not np.array_equal(predictions["late3"], known):
                        raise ValueError("Archived PM mismatch")
                    accepted[cond] += int(a["accepted"][use].sum())
                    for key, pred in predictions.items():
                        counts.setdefault(key, {}).setdefault(cond, np.zeros(len(grid["models"]), dtype=int))
                        counts[key][cond] += (pred == labels[:, None]).sum(axis=0)
            if sorted(included) != grid["dev_ids"]:
                raise ValueError("Historical development ID coverage mismatch")
    totals = {k: sum(int(x.sum()) for x in vals.values()) for k, vals in counts.items()}
    n = len(grid["dev_ids"]) * len(grid["corruptions"]) * len(grid["models"])
    return dict(
        source_sha256=expected,
        n_decisions=n,
        correct=totals,
        accuracy_pct={k: 100 * v / n for k, v in totals.items()},
        models=grid["models"],
        correct_by_corruption_model={
            k: {c: v.tolist() for c, v in cols.items()} for k, cols in counts.items()
        },
        pose_accepted_by_corruption=accepted,
        scope="development only; frozen baseline geometry; historical seed 0 logits",
    )


def score(grid, grid_sha, store, phase, selection=None, selection_sha=None):
    from scripts.run_surface_grid import iter_units, read_block
    from scripts.run_cloudfixer_surface_four import checked, disk_reader

    campaign = json.loads(checked(disk_reader(store), "campaign.json"))
    conds = grid["corruptions"] if phase == "development" else grid["validation_corruptions"]
    ids = grid["dev_ids"] if phase == "development" else grid["validation_ids"]
    seeds = [grid["development_seed"]] if phase == "development" else grid["validation_seeds"]
    locked_pairs = None
    if phase == "validation" and "pm_policies" in grid:
        winner = selection["winner"]
        locked_pairs = {("baseline", "late3"), (winner["id"], winner["readout"])}
    scores = {}
    labels = {}
    for unit in iter_units(grid, phase, selection=selection):
        a = read_block(
            store, unit, manifest_sha256=grid_sha, selection_sha256=selection_sha, campaign=campaign
        )
        if not np.array_equal(a["ids"], unit["ids"]) or a["models"].tolist() != grid["models"]:
            raise ValueError("Block original IDs/model order differ from registered grid")
        for i, y in zip(a["ids"], a["labels"]):
            if int(y) != labels.setdefault(int(i), int(y)):
                raise ValueError("Inconsistent label for original ID")
        names = grid["readouts"] if locked_pairs is None else [
            name for name in grid["readouts"] if (unit["candidate"], name) in locked_pairs
        ]
        pred = readouts(a["logits"], names, grid.get("pm_policies"))
        si = seeds.index(unit["seed"])
        ci = conds.index(unit["corruption"])
        for name, values in pred.items():
            key = (unit["candidate"], name)
            dest = scores.setdefault(key, None)
            if dest is None:
                dest = scores[key] = np.full(
                    (len(seeds), len(conds), len(ids), len(grid["models"])), -1, dtype=np.int8
                )
            sl = slice(unit["offset"], unit["offset"] + len(unit["ids"]))
            if ids[sl] != unit["ids"] or np.any(dest[si, ci, sl] != -1):
                raise ValueError("Invalid block coverage")
            dest[si, ci, sl] = values == a["labels"][:, None]
    required = [c["id"] for c in grid["candidates"]] if selection is None else selection["candidate_ids"]
    expected = locked_pairs or {(k, n) for k in required for n in grid["readouts"]}
    if set(scores) != expected or any(
        np.any(v < 0) for v in scores.values()
    ):
        raise ValueError("Incomplete candidate/seed/condition/ID/model coverage")
    return scores


def choose(grid, scores):
    index = {v["id"]: i for i, v in enumerate(grid["candidates"])}

    def key(pair):
        cid, name = pair
        return (
            -int(scores[pair].sum()),
            cid != "baseline",
            grid["candidates"][index[cid]]["config"]["steps"],
            index[cid],
            grid["readouts"].index(name),
        )

    return sorted(scores, key=key)


def evaluate(grid, selection, scores):
    base = scores["baseline", "late3"]
    winner = selection["winner"]
    chosen = scores[winner["id"], winner["readout"]]
    delta = chosen - base
    by_id = 100 * delta.mean(axis=(0, 1, 3))
    rng = np.random.default_rng(20261129)
    ci = np.percentile(by_id[rng.integers(0, len(by_id), (10000, len(by_id)))].mean(1), [2.5, 97.5])
    rows = []
    for j, seed in enumerate(grid["validation_seeds"]):
        for k, c in enumerate(grid["validation_corruptions"]):
            for h, head in enumerate(grid["models"]):
                a = base[j, k, :, h]
                b = chosen[j, k, :, h]
                rows.append(
                    dict(
                        seed=seed,
                        corruption=c,
                        model=head,
                        n=len(a),
                        baseline_correct=int(a.sum()),
                        winner_correct=int(b.sum()),
                        repairs=int(((a == 0) & (b == 1)).sum()),
                        harms=int(((a == 1) & (b == 0)).sum()),
                        delta_pp=float(100 * (b - a).mean()),
                    )
                )
    return dict(
        winner=winner,
        n_decisions=base.size,
        baseline_correct=int(base.sum()),
        winner_correct=int(chosen.sum()),
        baseline_pct=float(100 * base.mean()),
        winner_pct=float(100 * chosen.mean()),
        delta_pp=float(100 * delta.mean()),
        paired_object_bootstrap_ci95_pp=ci.tolist(),
        by_model_pp=dict(zip(grid["models"], (100 * delta.mean((0, 1, 2))).tolist())),
        by_seed_pp=dict(zip(map(str, grid["validation_seeds"]), (100 * delta.mean((1, 2, 3))).tolist())),
        per_corruption=rows,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["archived-development", "development", "validation"])
    parser.add_argument("--grid", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--store", type=Path)
    parser.add_argument("--selection", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    raw = args.grid.read_bytes()
    grid = json.loads(raw)
    grid_sha = digest(raw)
    if args.phase == "archived-development":
        result = archived_dev(grid, args.archive)
        result["manifest_sha256"] = grid_sha
        save_json(args.out / "archived_development.json", result)
        print(result["correct"], result["accuracy_pct"])
        return
    selection = None
    selection_sha = None
    if args.phase == "validation":
        lock = args.selection.read_bytes()
        selection_sha = digest(lock)
        selection = json.loads(lock)
        if selection["manifest_sha256"] != grid_sha:
            raise ValueError("Winner locked for different grid")
    scores = score(grid, grid_sha, args.store, args.phase, selection, selection_sha)
    if args.phase == "development":
        ranking = choose(grid, scores)
        cid, readout = ranking[0]
        rank = [
            dict(
                id=i,
                readout=n,
                correct=int(scores[i, n].sum()),
                total=scores[i, n].size,
                accuracy_pct=float(100 * scores[i, n].mean()),
            )
            for i, n in ranking
        ]
        table = save_json(args.out / "development_ranking.json", rank)
        dev_rows = []
        for entry in rank:
            values = scores[entry["id"], entry["readout"]]
            dev_rows.append(
                dict(entry, **dict(zip(grid["models"], (100 * values.mean(axis=(0, 1, 2))).tolist())))
            )
        save_table(args.out / "development.csv", dev_rows)
        lock = dict(
            schema=1,
            manifest_sha256=grid_sha,
            candidate_ids=list(dict.fromkeys(["baseline", cid])),
            winner=dict(id=cid, readout=readout),
            development_ranking_sha256=digest(table),
        )
        save_json(args.out / "selection.json", lock)
        print(json.dumps(lock))
    else:
        result = evaluate(grid, selection, scores)
        result.update(manifest_sha256=grid_sha, selection_sha256=selection_sha)
        save_json(args.out / "validation_results.json", result)
        save_table(args.out / "per_corruption.csv", result["per_corruption"])
        winner = selection["winner"]
        summary = []
        for role, cid, readout in [
            ("baseline", "baseline", "late3"),
            ("winner", winner["id"], winner["readout"]),
        ]:
            values = scores[cid, readout]
            for h, model in enumerate(grid["models"]):
                rows = values[:, :, :, h]
                summary.append(
                    dict(
                        role=role,
                        candidate=cid,
                        readout=readout,
                        model=model,
                        correct=int(rows.sum()),
                        total=rows.size,
                        accuracy_pct=100 * float(rows.mean()),
                    )
                )
        save_table(args.out / "summary.csv", summary)
        print(json.dumps({k: v for k, v in result.items() if k != "per_corruption"}))


if __name__ == "__main__":
    main()
