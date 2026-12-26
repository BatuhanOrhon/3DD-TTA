"""Local, label-aware analysis of the locked LION development panels."""

import io
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cloudfixer_store import MountStore, load_units, sha, unit_key
from scripts.check_lion_kaggle import check
from scripts.kaggle_lion_paper import DATASETS, RUN
from scripts.run_lion_paper import ARMS, TIMED, N5, KINDS, HEADS, N, draws
from scripts.recount_lion_paper import compare, panel, pm, scores, write

EVIDENCE = ROOT / "knowledge/evidence/lion_paper_20261226"
LABELS = {
    "modelnet40_c": "aefec660ad3899545af082b8c80259e8497ed7e0f404af44936868f0de79dd4d",
    "scanobjectnn_c": "65fc55e3cf32a48f81a32e5b7d980930f42bec47de725d8e65b7677e0951a609",
}
GROUPS = {"all15": slice(1, None), "clean": slice(0, 1)}


def labels(ds, spec):
    data = (EVIDENCE / (ds + ".json")).read_bytes()
    assert sha(data) == LABELS[ds]
    record = json.loads(data)
    y = np.asarray(record.pop("labels"))
    panel_info = {
        k: v for k, v in spec.items() if k not in ("heads", "states", "assets")
    }
    assert record == panel_info and record["split"] == "train"
    assert y.shape == (N,) and np.array_equal(
        np.unique(y), np.arange(spec["heads"][0]["num_classes"])
    )
    return y


def decisions(logits, y):
    # The terminal view at index 3 is used by both four-vote rules.
    assert logits.shape[:2] == (len(y), 7)
    return np.column_stack([pm(logits[:, 3:]) == y, scores(logits[:, :4], y)])


def contrasts(grid):
    """Input per arm: condition, seed, object, readout. Last three are end, PM, LM."""
    for depth, grad, prox in [(5, "T5_PM", "P5_PM"), (8, "gradient", "cheap")]:
        g, p = (grid[a].astype(float) for a in (grad, prox))
        ge, gm, pe, pm4 = g[..., -3], g[..., -2], p[..., -3], p[..., -2]
        yield f"N{depth} prox.PM-grad.end", pm4, ge
        yield f"N{depth} prox.end-grad.end", pe, ge
        yield f"N{depth} prox.PM-grad.PM", pm4, gm
        yield f"N{depth} guidance main", (pm4 + pe) / 2, (gm + ge) / 2
        yield f"N{depth} PM main", (pm4 + gm) / 2, (pe + ge) / 2
        yield f"N{depth} interaction", pm4 - pe, gm - ge
    yield "N8 prox.PM-prox.FPS4", grid["cheap"][..., -2], grid["cheap"][..., 0]
    for a, b in [
        ("cheap", "fixed"),
        ("cheap", "unguided"),
        ("cheap", "local_only"),
        ("local_only", "style_frozen"),
        ("style_frozen", "full"),
        ("full", "gradient"),
    ]:
        for key, i in [("end", -3), ("PM", -2)]:
            yield f"N8 {a}-{b} {key}", grid[a][..., i], grid[b][..., i]
    yield "N8 prox.PM-N5 grad.end", grid["cheap"][..., -2], grid["T5_PM"][..., -3]


def summarize(ds, grid, tables):
    for h, head in enumerate(HEADS):
        name = ds + "/" + head
        for arm, correct in grid.items():
            levels = "FPS4 2 3 4 end" if arm in N5 else "FPS4 2 4 6 end"
            panel(
                name + "/" + arm,
                {c: correct[i, :, :, h] for i, c in enumerate(KINDS)},
                tables["scores"],
                tables["conditions"],
                tables["readouts"],
                levels,
            )
        by_head = {arm: v[:, :, :, h] for arm, v in grid.items()}
        for effect, a, b in contrasts(by_head):
            if effect.endswith((" main", " interaction")):
                continue
            for c, delta in zip(KINDS, a.astype(float) - b, strict=True):
                tables["condition_effects"].append(
                    dict(
                        panel=name,
                        condition=c,
                        effect=effect,
                        n=delta.size,
                        delta_pp=100 * delta.mean(),
                        repair=(delta > 0).sum(),
                        harm=(delta < 0).sum(),
                    )
                )
        for group, sl in GROUPS.items():
            selected = {arm: v[sl] for arm, v in by_head.items()}
            for effect, a, b in contrasts(selected):
                paired = compare(a.reshape(-1, N), b.reshape(-1, N))
                seeds = 100 * (a.astype(float) - b).mean((0, 2))
                if effect.endswith((" main", " interaction")):
                    paired.update(repair="", harm="")
                tables["effects"].append(
                    dict(
                        panel=name,
                        group=group,
                        effect=effect,
                        **paired,
                        seed_pp="|".join("%.6f" % v for v in seeds),
                        seed_sd=seeds.std(ddof=1),
                    )
                )


def audit_pair(ds, key, a, b, output, **block):
    assert a.shape == b.shape
    for h, head in enumerate(HEADS):
        x, y = a[:, h], b[:, h]
        output.append(
            dict(
                dataset=ds,
                head=head,
                pair=key,
                **block,
                n=len(x),
                views=x.shape[1],
                max_abs_logit=np.abs(x - y).max(),
                changed_views=(x.argmax(-1) != y.argmax(-1)).sum(),
                changed_votes=(pm(x) != pm(y)).sum(),
            )
        )


def timing(ds, n, records, out):
    # Average the same 15 conditions for each repeat. Do not treat repeats as seeds.
    for group, sl in GROUPS.items():
        for arm, values in records.items():
            ms = values[sl, :, 0] / n
            repeat = ms.mean(0)
            out.append(
                dict(
                    dataset=ds,
                    head="pointmae",
                    batch=n,
                    group=group,
                    arm=arm,
                    blocks=ms.size,
                    ms_per_input=repeat.mean(),
                    repeat_sd=repeat.std(ddof=1),
                    repeat_ms="|".join("%.6f" % x for x in repeat),
                    peak_mib=values[sl, :, 1].max(),
                )
            )


def dataset(raw, ds, campaign, tables):
    store = MountStore(raw / ds / RUN)
    y = labels(ds, json.loads(store.get("config.json"))["spec"])
    blocks = load_units(store, campaign)

    def load(unit):
        payload = blocks.pop(unit_key(dict(unit, campaign=campaign)))["data"]
        return np.load(io.BytesIO(payload), allow_pickle=False)

    grid = {a: np.empty((len(KINDS), 3, N, len(HEADS), 7), dtype=bool) for a in ARMS}
    for i, u in enumerate(draws("paired", 16)):
        start = u["start"]
        s = slice(start, start + 16)
        with load(u) as r:
            cached = {a: r[a] for a in ARMS}
            for a, x in cached.items():
                for h in range(len(HEADS)):
                    grid[a][KINDS.index(u["condition"]), u["seed"], s, h] = decisions(
                        x[:, h], y[s]
                    )
            if i == 0:
                for key in r.files:
                    if key.startswith("repeat_"):
                        arm = key.removeprefix("repeat_")
                        base = (
                            cached[arm + "_PM"][:, :, 3:4]
                            if arm in ("T5", "P5")
                            else cached[arm][:, :, :4]
                        )
                        audit_pair(ds, key, r[key], base, tables["audit"])
            for a, b in [("full", "gradient"), ("local_only", "style_frozen")]:
                audit_pair(
                    ds,
                    a + "-" + b,
                    cached[a][:, :, :4],
                    cached[b][:, :, :4],
                    tables["parity"],
                    condition=u["condition"],
                    seed=u["seed"],
                    start=start,
                )
            for step, (mx, frac, gap, move) in enumerate(r["shadow"], 1):
                tables["shadow"].append(
                    dict(
                        dataset=ds,
                        condition=u["condition"],
                        seed=u["seed"],
                        start=start,
                        step=step,
                        max_count=mx,
                        fraction_not_two=frac,
                        fixed_prox_rms=gap,
                        prox_move_rms=move,
                    )
                )
    summarize(ds, grid, tables)
    for n in (1, 16):
        records = {a: np.empty((len(KINDS), 3, 2)) for a in TIMED}
        for u in draws("timing" + str(n), n):
            with load(u) as r:
                for a in TIMED:
                    perf = r[a + "_perf"]
                    records[a][KINDS.index(u["condition"]), u["repeat"]] = perf
                    diff = (pm(r[a][:, 0]) != r[a + "_pred"][:, 0]).sum()
                    tables["timing_blocks"].append(
                        dict(
                            dataset=ds,
                            batch=n,
                            condition=u["condition"],
                            repeat=u["repeat"],
                            arm=a,
                            ms_per_input=perf[0] / n,
                            peak_mib=perf[1],
                            cpu_vote_changes=diff,
                        )
                    )
        timing(ds, n, records, tables["timing"])
    assert not blocks


def report(raw, out):
    if not __debug__:
        raise RuntimeError("Assertions required")
    accepted = check(raw)
    tables = {
        name: []
        for name in (
            "scores",
            "conditions",
            "condition_effects",
            "readouts",
            "effects",
            "timing",
            "timing_blocks",
            "audit",
            "parity",
            "shadow",
        )
    }
    for ds in DATASETS:
        dataset(raw, ds, accepted["campaigns"][ds], tables)
    out.mkdir(parents=True, exist_ok=False)
    for name, rows in tables.items():
        write(out / (name + ".csv"), rows)
    accepted["tables"] = {
        name: dict(rows=len(rows), sha256=sha((out / (name + ".csv")).read_bytes()))
        for name, rows in tables.items()
    }
    accepted["labels"] = LABELS
    (out / "report.json").write_text(json.dumps(accepted, indent=2) + "\n")


if __name__ == "__main__":
    report(Path(sys.argv[1]), Path(sys.argv[2]))
