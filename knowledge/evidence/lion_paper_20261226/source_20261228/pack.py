"""Use the accepted pilot runtime and checkpoint pins. Do not load diffusion weights."""

import base64
import json
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from prepare import AUDIT, SCAN, SHAPE, data_file, read, reserve

from cloudfixer_store import MountStore, canonical, load_units, sha
from knowledge.evidence.lion_paper_20261226.pilot3 import score
from knowledge.evidence.lion_paper_20261226.pilot3.pack import digest, swap

HERE = Path(__file__).resolve().parent


def pilot(raw):
    records = []
    hashes = read(HERE.parent / "pilot3/report.json")["campaigns"]
    for i, campaign in enumerate(hashes):
        store = MountStore(raw / str(i) / "pilot3")
        assert sha(canonical(json.loads(store.get("config.json")))) == campaign
        records.append((campaign, load_units(store, campaign)))
    spec = score.REG["panel"][SHAPE]
    checks = {}
    for c in score.KINDS:
        preds = bytearray()
        for start in range(0, 64, 16):
            with score.read_block(
                records, SHAPE, c, "paired", start // 16 % 2, start, spec
            ) as z:
                preds.extend(
                    score.tensor(z, "src", (16, 55)).argmax(1).astype("u1").tobytes()
                )
        checks["shape_" + c] = sha(preds)
    return checks


def pack(folder, previous, kaggle):
    assert digest(previous / "runtime.zip") == score.REG["source_zip"]
    assert read(HERE / "reserved.json") == reserve()
    inputs = read(HERE / "data.json")["inputs"]
    panel = {}
    with ZipFile(previous / "runtime.zip") as z:
        files = {f: z.read(f) for f in z.namelist() if f != "worker.py"}
    for ds, groups in [(SHAPE, 64), (SCAN, 128)]:
        ref = score.REG["panel"][ds]
        (head,) = ref["heads"]
        assets = {
            head[k]: ref["assets"][head[k]]
            for k in ("pointmae_config", "pointmae_checkpoint")
        }
        name = Path(head["pointmae_checkpoint"]).name
        path = (previous if ds == SHAPE else kaggle) / "assets" / name
        inputs[name] = score.REG["assets"][name]
        assert (
            digest(path)
            == inputs[name]["sha256"]
            == assets[head["pointmae_checkpoint"]]
        )
        assert sha(files[head["pointmae_config"]]) == assets[head["pointmae_config"]]
        panel[ds] = {
            "head": head,
            "groups": groups,
            "assets": assets,
            "state": ref["states"][-1],
        }
    shape = {
        "shape_" + c: ["shape_" + c + ".bin", AUDIT["files"][data_file(c)]["shape"][1]]
        for c in score.KINDS
    }
    panel[SHAPE].update(
        n=10261,
        split=5136,
        arrays=shape,
        pilot=pilot(previous / "raw1"),
        pilot_ids=score.REG["panel"][SHAPE]["ids"],
    )
    scan = {
        f"archive_{c}": [f"archive_{c}.bin", 1024] for c in ("original", "gaussian")
    }
    for seed in range(3):
        for c in ("original", "gaussian5", "gaussian8"):
            for n in (1024, 2048):
                scan[f"s{seed}_{c}_{n}"] = [f"s{seed}_{c}.bin", n]
    panel[SCAN].update(n=581, split=288, arrays=scan)
    assert {v[0] for v in [*scan.values(), *shape.values()]} == {
        k for k in inputs if k.endswith(".bin")
    }
    files["inputs.json"] = canonical(inputs)
    files["panel.json"] = canonical(panel)
    files["worker.py"] = (HERE / "worker.py").read_bytes()
    target = folder / "runtime.zip"
    with ZipFile(target, "w") as z:
        for name, data in sorted(files.items()):
            if name.endswith(".py"):
                compile(data, name, "exec")
            z.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED)
    driver = Path("scripts/kaggle_lion_paper.py").read_text()
    driver = (
        driver[: driver.index('    with zipfile.ZipFile(ROOT / "dgcnn.zip")')]
        + driver[driver.index("    return src") :]
    )
    driver = (
        driver[: driver.index('print("BUILD", "EMD')]
        + """from trajectory_sampling import native_fps
for i in range(2):
    with torch.cuda.device(i):
        x = 1+torch.rand(1,64,3,device="cuda")
        y, index = native_fps(x,16)
        assert torch.equal(y, x[0,index.long()])
        d,j = KNN(k=4, transpose_mode=True)(x,y)
        assert j.shape == (1,16,4) and torch.isfinite(d).all()
        print("NATIVE_OK",i,torch.cuda.mem_get_info(),flush=True)
"""
        + driver[driver.index('"""', driver.index('print("BUILD", "EMD')) :]
    )
    for old, new in [
        ('SOURCE = b""', "SOURCE = " + repr(base64.b64encode(target.read_bytes()))),
        ('DATASETS = ("modelnet40_c", "scanobjectnn_c")', 'DATASETS = ("0","1")'),
        ('RUN = "lion-dev-20261226-t4"', 'RUN = "source"'),
        (
            "assert set(panel) == set(DATASETS)",
            'assert set(panel)=={"shapenet_c","scanobjectnn_c"}',
        ),
        ('"scripts/run_lion_paper.py"', '"worker.py"'),
        ("39_600", "5100"),
        ("time.sleep(10)", "time.sleep(5)"),
        (
            "    workers = {}",
            """    with (OUT / "environment.txt").open("x") as f:
        subprocess.run([sys.executable, "-m", "pip", "list", "--format=freeze"], stdout=f, check=True)
    workers = {}""",
        ),
    ]:
        driver = swap(driver, old, new)
    compile(driver, "lion.py", "exec")
    science = folder / "science"
    science.mkdir(exist_ok=True)
    (science / "lion.py").write_text(driver)
    meta = read(previous / "science/kernel-metadata.json")
    meta.update(id="batuhanorhon1/lion-source-20261228", title="Lion Source 20261228")
    meta["dataset_sources"].append("batuhanorhon1/lion-source-inputs-20261228")
    (science / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    registration = {
        "panel": panel,
        "source_zip": digest(target),
        "driver": digest(science / "lion.py"),
        "metadata": meta,
        "reserved": digest(HERE / "reserved.json"),
        "data": digest(HERE / "data.json"),
    }
    (folder / "registration.json").write_text(json.dumps(registration, indent=2))
    print(registration["source_zip"], registration["driver"])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    pack(*map(Path, sys.argv[1:]))
