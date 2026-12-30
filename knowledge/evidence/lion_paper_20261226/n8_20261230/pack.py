"""Re-use the validated Kaggle bundle. Only T8 coefficients and the job partition change."""
import base64
import json
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from cloudfixer_store import canonical
from knowledge.evidence.lion_paper_20261226.pilot3.pack import digest, swap
from knowledge.evidence.lion_paper_20261226.source_20261228.prepare import read
from research_artifacts import CORRUPTIONS

HERE = Path(__file__).resolve().parent
V = HERE.parent / "validation_20261228"
D = HERE.parent / "source_20261228"
REG = read(V / "registration.json")
SH = "shapenet_c"
SIZES = {SH: 10261, "scanobjectnn_c": 581, "modelnet40_c": 2468}
PARTS = {f"shape{i+1}": {SH: CORRUPTIONS[j:j+4]} for i, j in enumerate(range(0, 15, 4))}
PARTS["ms"] = {ds: CORRUPTIONS for ds in SIZES if ds != SH}
DATASET = "batuhanorhon1/lion-n8-ms-inputs-20261230"


def pack(root, old, part):
    assert digest(old / "runtime.zip") == REG["source_zip"]
    assert digest(old / "science/lion.py") == REG["driver"]
    target = root / part
    work = target / "science"
    work.mkdir(parents=True)
    meta = read(old / "science/kernel-metadata.json")
    assert meta == REG["metadata"] and meta["is_private"] and not meta["enable_internet"]
    meta.update(id="batuhanorhon1/lion-n8-" + part + "-20261230",
                title="Lion N8 " + part + " 20261230")
    meta["dataset_sources"] = meta["dataset_sources"][:2]
    if part == "ms":
        assets = read(root / "ms_inputs.json")
        meta["dataset_sources"].append(DATASET)
    else:
        assets = read(D / "data.json")["inputs"]
        meta["dataset_sources"].append(read(D / "registration.json")["metadata"]["dataset_sources"][-1])
    manifest, panel = {}, {}
    for ds, kinds in PARTS[part].items():
        prior = REG["panel"][ds]
        spec = {k: prior[k] for k in ("heads", "assets", "states")}
        spec.update(n=SIZES[ds], kinds=list(kinds), severity=5,
                    arms=["T8", "cheap"] if ds == SH else ["T8"], files={})
        for name, obj in REG["inputs"].items():
            if obj["target"] in spec["assets"]:
                assert obj["sha256"] == spec["assets"][obj["target"]]
                manifest[name] = obj
        for c in kinds:
            name = ("shape" if ds == SH else ds) + "_" + c + ".bin"
            assert assets[name]["target"] == name
            spec["files"][c] = name
            manifest[name] = assets[name]
        panel[ds] = spec
    assert len(manifest) == 1 + len(panel) + sum(len(k) for k in PARTS[part].values())
    with ZipFile(old / "runtime.zip") as z:
        files = {f: z.read(f) for f in z.namelist()}
    files["worker.py"] = (HERE / "worker.py").read_bytes()
    files["panel.json"], files["inputs.json"] = canonical(panel), canonical(manifest)
    key = "scripts/run_lion_paper.py"
    files[key] = swap(files[key].decode(),
        "gamma, eta = (0.01, 0.01) if depth == 5 else (0.03, 0.003)",
        "gamma, eta = (0.01, 0.01)").encode()
    archive = target / "runtime.zip"
    with ZipFile(archive, "x") as z:
        for f, b in sorted(files.items()):
            if f.endswith(".py"):
                compile(b, f, "exec")
            z.writestr(ZipInfo(f), b, compress_type=ZIP_DEFLATED)
    driver = (old / "science/lion.py").read_text()
    driver = swap(driver, repr(base64.b64encode((old / "runtime.zip").read_bytes())),
                  repr(base64.b64encode(archive.read_bytes())))
    driver = swap(driver, "assert set(panel)=={'shapenet_c','scanobjectnn_c','modelnet40_c'}",
                  "assert sorted(panel)==" + repr(sorted(panel)))
    driver = swap(driver, 'RUN = "validation"', 'RUN = "n8"')
    compile(driver, "lion.py", "exec")
    (work / "lion.py").write_text(driver)
    (work / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    lock = dict(part=part, panel=panel, inputs=manifest, metadata=meta,
                source_zip=digest(archive), driver=digest(work / "lion.py"),
                batch=16, seed=0, gamma=.01, eta=.01, p=.95, tau=.1, steps=8)
    (target / "registration.json").write_text(json.dumps(lock, indent=2))
    print(part, lock["source_zip"], lock["driver"])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    for part in sys.argv[3:]:
        pack(Path(sys.argv[1]), Path(sys.argv[2]), part)
