"""Repack the accepted private runtime. Only this copy gains CUDA marks and a six-call prefix."""

import base64
import json
import sys
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

HERE = Path(__file__).resolve().parent
ROOT = "56707da7904bdee6b6880c076035f79916d8275b647b2a668e2d20cda8ceeb98"
SHAPE = "0e2a3ec91f747f70ca2fa9cbb8d6aef9f1902b193b303fbe7819880d0416b345"
HEAD = "80e1ae42100657d7ff0bcade42b6c146294a7eef99e9048155ed3322fb9fde5a"


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def swap(s, old, new):
    assert s.count(old) == 1, old
    return s.replace(old, new)


def mark(s, line, name):
    before = line[: len(line) - len(line.lstrip())]
    return swap(s, line, before + "pilot_mark('" + name + "')\n" + line)


def instrument(s, original):
    s = "from lion_marks import mark as pilot_mark\n" + s
    if original:
        for line, name in (
            ("        noise_pred = local_prior(", "prior"),
            (
                "        if trace_loop:\n            native_trace(i + 1, t, 'scheduler'",
                "end",
            ),
            ("        # Compute Selective Chamfer Distance", "scd"),
            ("            ch_loss.backward()", "backward"),
            (
                "            if trace_loop:\n                native_trace(i + 1, t, 'gradients'",
                "update",
            ),
            (
                "        if shape_guidance is not None:\n            style_cond = shape_guidance.project",
                "end",
            ),
        ):
            s = mark(s, line, name)
    else:
        for line, name in (
            ("        with torch.set_grad_enabled(full):", "prior"),
            ("        if i+1 in checkpoints:", "end"),
            ("        points = clean.reshape", "scd"),
            ("            loss.backward()", "backward"),
            ("            delta=-.03*noisy.grad", "update"),
            ("            delta=torch.zeros_like(noisy)", "update"),
            (
                "        if diagnostic is not None:\n            diagnostic(dict(loop=",
                "end",
            ),
        ):
            s = mark(s, line, name)
        s = swap(s, "terminal_only=False):", "terminal_only=False, early=False):")
        s = swap(
            s,
            "        if not full and arm in ('sparse','unguided'):",
            """        if early and i == 5:
            assert arm == 'cheap' and steps == 8 and not terminal_only
            return snapshots, records
        if not full and arm in ('sparse','unguided'):""",
        )
    return s


def inputs(p, files):
    old = json.loads(files["panel.json"])
    manifest = json.loads(files["inputs.json"])
    manifest = {k: v for k, v in manifest.items() if k.endswith((".torch", ".pth"))}
    panel = {}
    for ds in ("modelnet40_c", "scanobjectnn_c", "shapenet_c"):
        d = json.loads((p / (ds + ".json")).read_bytes())
        assert len(set(d["ids"])) == 64 and d["dataset"] == ds and d["severity"] == 5
        d.pop("labels")
        path = p / "assets" / (ds + "_pilot.bin")
        assert digest(path) == d["sha256"]
        manifest[path.name] = {
            "target": ds + ".zip",
            "sha256": d["sha256"],
            "size": path.stat().st_size,
        }
        base = old.get(ds, old["modelnet40_c"])
        head = base["heads"][0].copy()
        states = base["states"][:3]
        assets = {
            k: v for k, v in base["assets"].items() if k.startswith("lion_ckpts/")
        }
        if ds == "shapenet_c":
            ckpt = p / "assets/shapenet_jt.pth"
            assert digest(ckpt) == SHAPE
            manifest[ckpt.name] = {
                "target": "pointnet_ckpts/" + ckpt.name,
                "sha256": SHAPE,
                "size": ckpt.stat().st_size,
            }
            head.update(
                num_classes=55,
                pointmae_checkpoint="pointnet_ckpts/" + ckpt.name,
                pointmae_config="cfgs/tta_shapenet.yaml",
            )
            states[2] = HEAD
            assets[head["pointmae_checkpoint"]] = SHAPE
            assets[head["pointmae_config"]] = digest(Path(head["pointmae_config"]))
        else:
            for k in ("pointmae_checkpoint", "pointmae_config"):
                assets[head[k]] = base["assets"][head[k]]
        panel[ds] = dict(d, states=states, assets=assets, heads=[head])
    return panel, manifest


def pack(old, p):
    assert digest(old) == ROOT
    with ZipFile(old) as z:
        files = {f: z.read(f) for f in z.namelist()}
    panel, assets = inputs(p, files)
    for name, data in (("panel.json", panel), ("inputs.json", assets)):
        files[name] = json.dumps(data, sort_keys=True).encode()
    for name in ("cfgs/tta_shapenet.yaml", "cfgs/dataset_configs/ShapeNetCore.yaml"):
        files[name] = Path(name).read_bytes()
    for name in ("tta.py", "lion_guidance_pilot.py"):
        files[name] = instrument(files[name].decode(), name == "tta.py").encode()
    name = "scripts/run_lion_paper.py"
    s = files[name].decode()
    for a, b in [
        ("N = 80", "N = 64"),
        ("if arm not in TIMED:", "if arm not in TIMED and arm != 'early':"),
        ("single = arm not in ARMS", "single = arm not in ARMS and arm != 'early'"),
        ('if single or arm == "P5_PM"', 'if single or arm in ("P5_PM","early")'),
        ("terminal_only=single,", "terminal_only=single, early=arm=='early',"),
        ("len(records) == depth", "len(records) == (5 if arm=='early' else depth)"),
        ("(1 if single else 4)", "(1 if single else 3 if arm=='early' else 4)"),
    ]:
        s = swap(s, a, b)
    files[name] = s.encode()
    files["worker.py"] = (HERE / "worker.py").read_bytes()
    files["lion_marks.py"] = (HERE / "marks.py").read_bytes()
    target = p / "runtime.zip"
    with ZipFile(target, "w") as z:
        for name, data in sorted(files.items()):
            if name.endswith(".py"):
                compile(data, name, "exec")
            z.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED)
    s = Path("scripts/kaggle_lion_paper.py").read_text()
    s = (
        s[: s.index('    with zipfile.ZipFile(ROOT / "dgcnn.zip")')]
        + s[s.index("    return src") :]
    )
    for a, b in [
        ('SOURCE = b""', "SOURCE = " + repr(base64.b64encode(target.read_bytes()))),
        ('DATASETS = ("modelnet40_c", "scanobjectnn_c")', 'DATASETS = ("0","1")'),
        ('RUN = "lion-dev-20261226-t4"', 'RUN = "pilot3"'),
        (
            "assert set(panel) == set(DATASETS)",
            "assert set(panel)=={'shapenet_c','scanobjectnn_c','modelnet40_c'}",
        ),
        ("39_600", "10_200"),
        ('"scripts/run_lion_paper.py"', '"worker.py"'),
    ]:
        s = swap(s, a, b)
    compile(s, "lion.py", "exec")
    folder = p / "science"
    folder.mkdir(exist_ok=True)
    (folder / "lion.py").write_text(s)
    info = {
        "id": "batuhanorhon1/lion-scd-pilot3-20261227",
        "title": "Lion SCD Pilot3 20261227",
        "code_file": "lion.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "dataset_sources": [
            "batuhanorhon1/lion-dev-inputs-20261226",
            "batuhanorhon1/lion-scd-input3-20261227",
        ],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
        "docker_image_pinning_type": "latest",
    }
    (folder / "kernel-metadata.json").write_text(json.dumps(info, indent=2))
    print(digest(target), digest(folder / "lion.py"))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable asserts")
    pack(*map(Path, sys.argv[1:]))
