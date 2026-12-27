"""Reuse the verified pilot inputs and launcher with a fresh, sealed B1 runner."""

import base64
import json
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from knowledge.evidence.lion_paper_20261226.pilot3.pack import digest, swap
from knowledge.evidence.lion_paper_20261226.pilot3.score import REG

HERE = Path(__file__).resolve().parent


def pack(old, dest):
    prev = old / "runtime.zip"
    assert (
        digest(prev) == REG["source_zip"]
        and digest(old / "science/lion.py") == REG["driver"]
    )
    assert (
        digest(HERE / "policy.py")
        == json.loads((HERE / "lock.json").read_bytes())["policy_sha256"]
    )
    with ZipFile(prev) as z:
        files = {k: z.read(k) for k in z.namelist() if k != "lion_marks.py"}
    assert json.loads(files["panel.json"]) == REG["panel"]
    assert json.loads(files["inputs.json"]) == REG["assets"]
    for src in ("tta.py", "lion_guidance_pilot.py", "scripts/run_lion_paper.py"):
        files[src] = Path(src).read_bytes()
    files["scripts/run_lion_paper.py"] = swap(
        files["scripts/run_lion_paper.py"].decode(), "N = 80", "N = 64"
    ).encode()
    for src in ("policy.py", "live.py"):
        files[str((HERE / src).relative_to(Path.cwd()))] = (HERE / src).read_bytes()
    for src in ("worker.py", "lock.json"):
        files[src] = (HERE / src).read_bytes()
    target = dest / "runtime.zip"
    with ZipFile(target, "x") as z:
        for name, data in sorted(files.items()):
            if name.endswith(".py"):
                compile(data, name, "exec")
            z.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED)
    code = (old / "science/lion.py").read_text()
    code = swap(
        code,
        repr(base64.b64encode(prev.read_bytes())),
        repr(base64.b64encode(target.read_bytes())),
    )
    code = swap(swap(code, 'RUN = "pilot3"', 'RUN = "adaptive"'), "10_200", "6_600")
    compile(code, "lion.py", "exec")
    meta = json.loads((old / "science/kernel-metadata.json").read_bytes())
    assert (
        meta["dataset_sources"] == REG["input_datasets"]
        and meta["is_private"]
        and not meta["enable_internet"]
    )
    meta.update(
        id="batuhanorhon1/lion-adaptive-20261227", title="Lion Adaptive 20261227"
    )
    folder = dest / "science"
    folder.mkdir()
    (folder / "lion.py").write_text(code)
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    receipt = {
        "id": meta["id"],
        "source": digest(target),
        "driver": digest(folder / "lion.py"),
        "base": REG["source_zip"],
        "inputs": meta["dataset_sources"],
        "machine": "NvidiaTeslaT4",
        "timeout": 7200,
    }
    (dest / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(receipt)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable asserts")
    pack(*map(Path, sys.argv[1:]))
