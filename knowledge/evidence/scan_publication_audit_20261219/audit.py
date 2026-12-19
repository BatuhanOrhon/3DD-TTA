"""Offline, post-hoc counts. Pass the Scan and ModelNet archive roots (parents of result/)."""

import csv
import io
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np

EV = Path(__file__).resolve().parents[1]
ROOT = EV.parents[1]
sys.path[:0] = [str(ROOT), str(EV / "scan_steps_20261219")]
import probe
from prior_probe import CLASSES as SHARED

from knowledge.evidence.scan_origin_audit_20261202.audit import SCAN_NAMES as CLASSES
from scripts import scan_gsd_readouts as g
from scripts import submit_full as mn
from scripts.publication_protocol import ids_for

KINDS = g.CONDITIONS[1:]
NOISE = np.isin(KINDS, ("uniform", "gaussian", "impulse", "upsampling"))
PILOT = NOISE | np.isin(KINDS, ("background", "rotation", "shear", "cutout", "density", "density_inc"))


def archive(root, receipt):
    meta = json.loads((EV / receipt).read_bytes())
    path = root / meta["local"]
    if g.report.file_sha(path) != meta["sha256"]:
        raise ValueError(f"Wrong archive: {path}")
    return ZipFile(path)


def historical():
    data = json.loads((EV / "scan_gap_20261202/archive_counts.json").read_bytes())["counts"]
    yield ["dataset", "scope", "n", "raw", "frame", "D", "CF30", "D_t0"]
    for dom in ("modelnet", "scan"):
        counts = [r for r in data if r["dataset"] == dom and r["head"] in g.HEADS]
        for name, mask in [("all", NOISE | ~NOISE), ("noise", NOISE), ("other", ~NOISE)]:
            kinds = np.array(KINDS)[mask]
            group = [r for r in counts if r["condition"] in kinds]
            assert len(group) == len({(r["head"], r["condition"]) for r in group}) == len(kinds) * 3
            yield [dom, name, *[sum(r[k] for r in group) for k in ("n", "raw", "frame", "pm", "cf", "t0")]]


def scan(root):
    heads = []
    truth, inputs = {}, {}
    for head in g.HEADS:
        blocks = []
        with archive(root, f"gsd_scan_20261219/{head}/receipt.json") as z:
            for cond, ids, name in g.schedule():
                with np.load(io.BytesIO(g.checked(z.read, name)), allow_pickle=False) as b:
                    g.validate(b)
                    assert b["head"] == head and b["condition"] == cond and np.array_equal(ids, b["ids"])
                    assert inputs.setdefault(name, str(b["raw_sha"])) == b["raw_sha"]
                    for i, y in zip(ids, b["labels"]):
                        assert truth.setdefault(i, y) == y
                    x = b["logits"][0]
                    src = x[0].argmax(-1)
                    if cond == "original":
                        pred = np.tile(src, (6, 1))
                    else:
                        pm = g.probabilities(x[-3:]).mean(0).argmax(-1)
                        pred = np.vstack((src, x[-4:].argmax(-1), pm))
                    blocks.append(pred == b["labels"])
        heads.append(np.concatenate(blocks, axis=1).reshape(6, 16, g.N))
    y = np.array([truth[i] for i in range(g.N)])
    fg = np.genfromtxt(EV / "scan_cause_20261202/foreground.csv", names=True, delimiter=",", dtype=int)
    assert np.array_equal(fg["id"], np.arange(g.N)) and np.array_equal(y, fg["label"])
    results = np.stack(heads, axis=1)
    clean = results[0, :, :1]
    s, c, a, b, t, d = results[:, :, 1:]
    assert [v.sum() for v in (s, c, d)] == [13946, 14991, 12915]
    deformation = np.array([k.startswith("distortion") for k in KINDS])
    masks = {
        "all15": True,
        "deformation": deformation[:, None],
        "noise": NOISE[:, None],
        "other": ~NOISE[:, None],
        "clean_ok": clean,
        "clean_error": ~clean,
        "all_heads_clean": clean.all(0),
        "pilot10": PILOT[:, None],
        "omitted5": ~PILOT[:, None],
        "other14": (np.array(KINDS) != "rotation")[:, None],
        "shared": np.isin(np.array(CLASSES)[y], SHARED),
        "remaining": ~np.isin(np.array(CLASSES)[y], SHARED),
    }
    masks.update({k: (np.array(KINDS) == k)[:, None] for k in KINDS})
    masks.update({k: y == i for i, k in enumerate(CLASSES)})
    for i, h in enumerate(g.HEADS):
        masks[h] = (np.arange(3) == i)[:, None, None]
        masks[h + "_pilot10"] = masks[h] & masks["pilot10"]
        masks[h + "_omitted5"] = masks[h] & masks["omitted5"]
    loss = s & ~d
    yield [
        "group",
        "n",
        "source",
        "D",
        "CF30",
        "t0",
        "D_fix",
        "D_loss",
        "CF_fix",
        "CF_loss",
        "loss_all_late_wrong",
        "loss_CF_right",
        "loss_clean_right",
        "delta_pp",
        "lo",
        "hi",
    ]
    for name, m in masks.items():

        def count(x, subset=m):
            return int((x & subset).sum())

        delta = (d.astype(int) - s) * m
        counts = np.broadcast_to(m, s.shape).sum((0, 1))
        n = counts.sum()
        ci = interval(bootstrap(100 * delta.sum((0, 1)), counts))
        yield [
            name,
            n,
            count(s),
            count(d),
            count(c),
            count(t),
            count(d & ~s),
            count(loss),
            count(c & ~s),
            count(~c & s),
            count(loss & ~(a | b | t)),
            count(loss & c),
            count(loss & clean),
            round(100 * delta.sum() / n, 4),
            *ci,
        ]


def bootstrap(values, weights=None, seed=20261219):
    """Bootstrap ratios of sums, clustering all decisions for each selected object."""
    if weights is None:
        weights = np.ones(len(values))
    keep = weights > 0
    v, w = values[keep], weights[keep]
    draws = np.random.default_rng(seed).integers(len(v), size=(10000, len(v)), dtype=np.int32)
    return v[draws].sum(1) / w[draws].sum(1)


def interval(draws):
    return np.quantile(draws, [0.025, 0.975]).round(4)


def steps(root):
    panel = {}
    labels = None
    for part in ("", "extra/"):
        with archive(root, f"scan_steps_20261219/{part}receipt.json") as z:
            cfg, data, y = probe.read_panel(z.read)
            assert cfg["seed"] == probe.SEED
            assert labels is None or np.array_equal(y, labels)
            labels = y
            assert not panel.keys() & data.keys()
            panel.update(data)
    with archive(root, "scan_steps_20261219/zero/receipt.json") as z:
        control, zero, y = probe.read_panel(z.read)
    assert np.array_equal(y, labels) and control["ids"] == cfg["ids"] and control["seed"] == probe.SEED
    yield [
        "head",
        "scope",
        "chain",
        "src",
        "pre80",
        "D",
        "lost_pre",
        "recovered",
        "lost_D",
        "lost_both",
        "new_after_pre",
    ]
    for h in probe.HEADS:
        for name, mask in [("all15", NOISE | ~NOISE), ("noise", NOISE), ("other", ~NOISE)]:
            for rows, p in [(panel, ""), (zero, "zero_")]:
                s, a, d = (
                    np.stack([rows[k, h, "author"][key] for k in KINDS])[mask]
                    for key in ["source", p + "pre80", p + "d"]
                )
                assert np.array_equal(s, np.stack([panel[k, h, "author"]["source"] for k in KINDS])[mask])
                yield [
                    h,
                    name,
                    p + "d",
                    s.sum(),
                    a.sum(),
                    d.sum(),
                    (s & ~a).sum(),
                    (s & ~a & d).sum(),
                    (s & ~d).sum(),
                    (s & ~a & ~d).sum(),
                    (s & a & ~d).sum(),
                ]


def modelnet(root):
    def cfg(name):
        return json.loads((ROOT / "cfgs" / f"{name}.json").read_bytes())

    grid = cfg("surface_grid_joint_20261129")
    rot = cfg("cloudfixer_output_rotation")
    cohorts = [
        rot["ids"],
        rot["other_ids"],
        cfg("cloudfixer_surface512")["ids"],
        grid["dev_ids"],
        grid["validation_ids"],
        json.loads((EV / "surface_grid_20261129/weight_selection.json").read_bytes())["holdout_ids"],
        ids_for("pose"),
        ids_for("pose", True),
        cfg("submit_axis")["ids"],
    ]
    assert [len(set(ids)) for ids in cohorts] == [128, 128, 512, 64, 96, 128, 64, 64, 64]
    n = mn.PLAN["n"]
    listed = np.isin(np.arange(n), np.unique(np.concatenate(cohorts)))
    assert listed.sum() == 1168
    blocks = []
    with archive(root, "submit_controls_20261217/full_s0_receipt.json") as z:
        assert mn.ARMS[:2] == ["CF30", "D"] and mn.PLAN["views"][:2] == [1, 3]
        assert json.loads(g.checked(z.read, "config.json"))["plan"] == mn.PLAN
        for kind, ids, order, name in mn.schedule(0, 96):
            with np.load(io.BytesIO(g.checked(z.read, name)), allow_pickle=False) as b:
                assert b["condition"] == kind and b["seed"] == 0 and np.array_equal(ids, b["ids"])
                mn.validate(b)
                x = b["logits"]
                pm = g.probabilities(x[:, :, 1:4]).mean(2).argmax(-1)
                blocks.append(np.stack([pm, x[:, :, 0].argmax(-1)], axis=-1) == b["labels"][:, None, None])
    d, c = np.concatenate(blocks).reshape(15, n, 3, 2).T
    assert [d.sum(), c.sum()] == [81405, 80198]
    yield ["head", "group", "objects", "n", "D", "CF30", "delta_pp", "lo", "hi"]
    for h, ix in [(h, [i]) for i, h in enumerate(mn.HEADS)] + [("mean3", range(3))]:
        effect = 100 * (d[ix].astype(int) - c[ix]).mean((0, 2))
        groups = [("all", listed | ~listed), ("listed", listed), ("outside", ~listed)]
        samples = {}
        for j, (name, mask) in enumerate(groups):
            a, b = d[ix][:, mask], c[ix][:, mask]
            samples[name] = bootstrap(effect[mask], seed=20261219 + j)
            yield [
                h,
                name,
                mask.sum(),
                a.size,
                a.sum(),
                b.sum(),
                round(effect[mask].mean(), 4),
                *interval(samples[name]),
            ]
        contrast = effect[listed].mean() - effect[~listed].mean()
        yield [
            h,
            "listed_minus_outside",
            n,
            "",
            "",
            "",
            round(contrast, 4),
            *interval(samples["listed"] - samples["outside"]),
        ]


if __name__ == "__main__":
    scan_root, mn_root = map(Path, sys.argv[1:])
    for method, rows in [
        ("historical", historical()),
        ("scan", scan(scan_root)),
        ("steps", steps(scan_root)),
        ("modelnet", modelnet(mn_root)),
    ]:
        rows = list(rows)
        with Path(__file__).with_name(method + ".csv").open("w") as file:
            csv.writer(file, lineterminator="\n").writerows(rows)
