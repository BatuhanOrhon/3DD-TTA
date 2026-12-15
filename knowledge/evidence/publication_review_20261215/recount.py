"""Post-hoc, paired object contrasts. Inputs and scope in publication_readiness_20261215.md."""
import io
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[2]))
from scripts import analyze_cloudfixer_surface_four as m, report_scan_t50 as s

if not __debug__:
    raise RuntimeError("Run with assertions enabled")
four, full, old, scan, panel = map(Path, sys.argv[1:])
kinds = m.CORRUPTIONS
rot = kinds.index("rotation")
arm = "pose_pca_surface_t50"


def evidence(path):
    return json.loads((here.parent / path).read_text())


def blocks(path, sha):
    assert m.file_sha(path) == sha
    with ZipFile(path) as z:
        for key in z.namelist():
            if key.endswith(".npz") and "smoke" not in key:
                with m.npz(z.read(key)) as data:
                    yield data


def contrast(a, b):
    # Shape is (corruption, original object, head or seed). Keep clusters intact.
    assert a.shape == b.shape and a.dtype == b.dtype == bool
    d = (a.astype(float) - b).mean((0, 2)) * 100
    rng = np.random.default_rng(20261215)
    draws = np.concatenate([d[rng.integers(len(d), size=(200, len(d)))].mean(1) for _ in range(50)])
    lo, hi = np.quantile(draws, [.025, .975])
    return dict(n=a.size, correct=int(a.sum()), reference=int(b.sum()),
                fixes=int((a & ~b).sum()), breaks=int((~a & b).sum()),
                pp=round(float(d.mean()), 4), lo=round(float(lo), 4), hi=round(float(hi), 4))


info = evidence("cloudfixer_surface_four_20261128/recount.json")
refs = four / "20261128-123912_pose_pca_surface_t50_seed0/references"
assert m.file_sha(refs / "references.json") == info["reference_json_sha256"]
assert m.file_sha(refs / "references.npz") == info["reference_npz_sha256"]
with np.load(refs / "references.npz", allow_pickle=False) as ref:
    lineage = json.loads((refs / "references.json").read_text())["lineage"]
    pm, end, *_ = m.read_candidate(four / info["archive_name"], info["archive_sha256"], ref, lineage)
    labels = ref["labels"]
    cf, base = ref["cf"][:, :, :3], ref["baseline_pm"][:, :, :3]
    assert (cf >= 0).all() and (base >= 0).all()

# Point2Vec has its own seed and archived schedule.
prior = np.full((15, m.N, 2), -1, int)
for b in blocks(old, "b2f0685cb1f0c3e0a053dff6e19f71503e9b793ba2ed340ff1eb0c6f6081e42d"):
    u, ids = json.loads(str(b["unit"])), b["ids"]
    assert u["seed"] == 2 and np.array_equal(b["labels"], labels[ids])
    i = kinds.index(u["corruption"])
    m.record_predictions(prior[i, :, 0], ids, b["cloudfixer_logits"][:, 0].argmax(-1))
    m.record_predictions(prior[i, :, 1], ids, m.pm_and_terminal(b["proximal_pm_logits"])[0])
p2 = np.full_like(prior, -1)
for b in blocks(full, evidence("surfacefull_20261124/full_comparison.json")["archive_sha256"]):
    rows = json.loads(b["records"].tobytes())
    ids = np.array([r["id"] for r in rows])
    i = kinds.index(rows[0]["condition"])
    assert all(r["seed"] == 2 and r["condition"] == kinds[i] and labels[r["id"]] == r["label"] for r in rows)
    for j, values in enumerate(m.pm_and_terminal(np.array([r["arms"][arm]["logits"] for r in rows]))):
        m.record_predictions(p2[i, :, j], ids, values)
assert (p2 >= 0).all() and (prior >= 0).all()
truth = labels[:, None]
all_pm = np.dstack((pm, p2[:, :, 0])) == truth
all_end = np.dstack((end, p2[:, :, 1])) == truth
shared = all_pm[:, :, [0, 1, 2, 4]]
plain = np.dstack((cf, prior[:, :, 0])) == truth
scd = np.dstack((base, prior[:, :, 1])) == truth
assert all_pm.sum((0, 1)).tolist() == [26625, 27648, 27974, 26567, 28261]
assert plain.sum((0, 1)).tolist() == [26387, 28110, 27772, 28596]
assert scd.sum((0, 1)).tolist() == [26336, 27485, 27498, 27748]

out = {"modelnet_pm_vs_t0_five": contrast(all_pm, all_end)}
for name, h in [("three_seed0", slice(3)), ("point2vec_seed2", slice(3, 4)), ("four_mixed", slice(4))]:
    for method, arr in [("cf", plain), ("scd_pm", scd)]:
        for group, idx in [("all15", list(range(15))), ("rotation", [rot]),
                           ("other14", [i for i in range(15) if i != rot])]:
            out[f"{name}_{method}_{group}"] = contrast(shared[idx, :, h], arr[idx, :, h])
for i, kind in enumerate(kinds):
    if i != rot:
        out["four_mixed_cf_" + kind] = contrast(shared[[i]], plain[[i]])
for j, model in enumerate((*m.THREE_HEADS, "point2vec")):
    out[model + "_vs_cf"] = contrast(shared[:, :, j:j+1], plain[:, :, j:j+1])

# Check the same PM versus t0 contrast on ScanObjectNN-C.
scan_info = evidence("scan_t50_five_20261201/verified.json")
pairs = np.full((15, s.N, 5, 2), -1, int)
assert m.file_sha(scan) == scan_info["archive_sha256"]
with ZipFile(scan) as z:
    sl = s.labels_from(z.read("label.npy"))
    data = z.read(s.CF_PRED)
    assert s.sha(data) == s.CF_PRED_SHA
    scan_cf = np.frombuffer(data, np.uint8).reshape(5, 15, s.N).transpose(1, 2, 0) == sl[:, None]
for b in blocks(scan, scan_info["archive_sha256"]):
    h, i, ids = s.HEADS.index(str(b["head"])), kinds.index(str(b["condition"])), b["ids"]
    assert np.array_equal(b["labels"], sl[ids]) and b["probe_indices"].tolist() == [20, 10, 0]
    for j, values in enumerate(s.probabilities_and_terminal(b["logits"])):
        m.record_predictions(pairs[i, :, h, j], ids, values)
assert (pairs >= 0).all()
ok = pairs == sl[:, None, None]
assert ok.sum((0, 1, 2)).tolist() == [18677, 18674]
out["scan_pm_vs_t0_five"] = contrast(ok[..., 0], ok[..., 1])

assert scan_cf.sum() == 21830
out["scan_five_vs_cf"] = contrast(ok[..., 0], scan_cf)
for i, kind in enumerate(kinds):
    out["scan_five_cf_" + kind] = contrast(ok[[i], ..., 0], scan_cf[[i]])

# Recount the matched three-seed validation panel. No CloudFixer arm here.
checks = {}
for b in blocks(panel, evidence("surface512_20261123/result.json")["sha256"]):
    rows = json.loads(b["records"].tobytes())
    values = [m.pm_and_terminal(np.array([r["arms"][a]["logits"] for r in rows]))[0]
              for a in (arm, "identity")]
    for r, preds in zip(rows, np.array(values).T):
        key = r["condition"], r["id"], r["seed"]
        assert key not in checks and labels[r["id"]] == r["label"]
        checks[key] = preds == r["label"]
ids = sorted({k[1] for k in checks})
assert len(ids) == 512 and len(checks) == 512 * 16 * 3
matched = np.array([[[checks[c, i, seed] for seed in range(3)] for i in ids] for c in (*kinds, "clean")])
for name, idx in [("all15", list(range(15))), ("rotation", [rot]), ("clean", [15]),
                  ("other14", [i for i in range(15) if i != rot]),
                  ("except_rotation_shear", [i for i, k in enumerate(kinds) if k not in ("rotation", "shear")])]:
    out["paired512_" + name] = contrast(matched[idx, ..., 0], matched[idx, ..., 1])
assert out["paired512_rotation"]["fixes"] == 284 and out["paired512_all15"]["breaks"] == 35
classes = json.loads((here.parents[2] / "cfgs/cloudfixer_point2vec_assets.json").read_text())["class_order"]
rotation = matched[rot].astype(int)
counts = {}
for k in np.unique(labels[ids]):
    subset = rotation[labels[ids] == k]
    counts[classes[k]] = [len(subset), int(subset[..., 0].sum() - subset[..., 1].sum())]
assert sum(v[1] for v in counts.values()) == 284
out["paired512_rotation_by_class_objects_and_net_correct"] = counts
print(json.dumps(out, indent=2))
