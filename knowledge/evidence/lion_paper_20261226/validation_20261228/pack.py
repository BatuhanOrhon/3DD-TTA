"""Use the two inspected pilot bundles to freeze inference and profiling code."""

import base64
import json
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from cloudfixer_store import canonical
from knowledge.evidence.lion_paper_20261226.pilot3.pack import digest, swap
from knowledge.evidence.lion_paper_20261226.pilot3.score import REG
from knowledge.evidence.lion_paper_20261226.source_20261228.prepare import (
    PREV,
    read,
    reserve,
)

HERE = Path(__file__).resolve().parent
DATASET = "batuhanorhon1/lion-validation-inputs-20261228"
JOB = "batuhanorhon1/lion-validation-20261228"


def pack(target, old):
    assert digest(old / "runtime.zip") == REG["source_zip"]
    assert digest(old / "science/lion.py") == REG["driver"]
    with ZipFile(old / "runtime.zip") as z:
        files = {f: z.read(f) for f in z.namelist()}
    manifest = {
        k: v for k, v in REG["assets"].items() if k.endswith((".torch", ".pth"))
    }
    locked = reserve()
    assert locked == read(PREV / "source_20261228/reserved.json")
    panel = read(PREV / "validation_20261228/prepared.json")
    for ds, spec in panel.items():
        meta = target / (ds + ".json")
        assert digest(meta) == spec.pop("local_sha256")
        spec.pop("represented_classes")
        assert spec == {k: v for k, v in read(meta).items() if k != "labels"}
        assert spec["dataset"] == ds and all(
            spec[k] == v for k, v in locked[ds].items()
        )
        assert len(spec["ids"]) == 128 and spec["severity"] == 5
        p = target / "assets" / (ds + "_validation.bin")
        assert digest(p) == spec["sha256"]
        manifest[p.name] = {
            "target": ds + ".zip",
            "sha256": spec["sha256"],
            "size": p.stat().st_size,
        }
        for key in ("heads", "states", "assets"):
            spec[key] = REG["panel"][ds][key]
    assert len(manifest) == 7
    files["panel.json"] = canonical(panel)
    files["inputs.json"] = canonical(manifest)
    files["pilot.py"] = files["worker.py"]
    files["worker.py"] = (HERE / "worker.py").read_bytes()
    key = "scripts/run_lion_paper.py"
    files[key] = swap(files[key].decode(), "N = 64", "N = 128").encode()
    packed = target / "runtime.zip"
    with ZipFile(packed, "w") as z:
        for f, b in sorted(files.items()):
            if f.endswith(".py"):
                compile(b, f, "exec")
            z.writestr(ZipInfo(f), b, compress_type=ZIP_DEFLATED)
    driver = (old / "science/lion.py").read_text()
    for a, b in [
        (
            repr(base64.b64encode((old / "runtime.zip").read_bytes())),
            repr(base64.b64encode(packed.read_bytes())),
        ),
        ('RUN = "pilot3"', 'RUN = "validation"'),
        ("10_200", "39_600"),
        (
            "    workers = {}",
            """    with (OUT / "environment.txt").open("x") as f:
        subprocess.run([sys.executable, "-m", "pip", "list", "--format=freeze"], stdout=f, check=True)
    workers = {}""",
        ),
    ]:
        driver = swap(driver, a, b)
    compile(driver, "lion.py", "exec")
    dest = target / "science"
    dest.mkdir(exist_ok=True)
    (dest / "lion.py").write_text(driver)
    meta = read(old / "science/kernel-metadata.json")
    assert meta["enable_gpu"] and meta["is_private"] and not meta["enable_internet"]
    assert meta["dataset_sources"] == REG["input_datasets"]
    meta.update(id=JOB, title="Lion Validation 20261228")
    meta["dataset_sources"].append(DATASET)
    (dest / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    d = {
        "id": DATASET,
        "title": "Lion Validation Inputs 20261228",
        "licenses": [{"name": "other"}],
    }
    (target / "assets/dataset-metadata.json").write_text(json.dumps(d, indent=2))
    assert {p.name for p in (target / "assets").iterdir()} == {
        "dataset-metadata.json",
        *[k for k in manifest if k.endswith(".bin")],
    }
    reg = {
        "panel": panel,
        "inputs": manifest,
        "source_zip": digest(packed),
        "driver": digest(dest / "lion.py"),
        "metadata": meta,
    }
    (target / "registration.json").write_text(json.dumps(reg, indent=2))
    print(reg["source_zip"], reg["driver"])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    pack(*map(Path, sys.argv[1:]))
