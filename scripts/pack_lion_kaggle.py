"""Seal the private offline T4 script from the locked r2 archive and local dependencies."""

import base64
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import zipfile


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pack(directory, knn):
    evidence = Path("knowledge/evidence/lion_paper_20261226")
    src = directory.parent / "r2/source.zip"
    lock = json.loads((evidence / "uniform_snapshot.json").read_bytes())["uploads"]
    assert digest(src) == lock["source.zip"]
    with zipfile.ZipFile(src) as z:
        files = {name: z.read(name) for name in z.namelist()}
    panel = json.loads(files["panel.json"])
    assert panel == json.loads((evidence / "panel.json").read_bytes())
    assets = {
        name: value for ds in panel.values() for name, value in ds["assets"].items()
    }
    inputs = json.loads((evidence / "kaggle_inputs.json").read_bytes())["files"]
    assert len(inputs) == 6
    for name, info in inputs.items():
        target = info["target"]
        assert Path(name).name == name and info["sha256"] == {**lock, **assets}[target]
        path = directory / "assets" / name
        assert path.stat().st_size == info["size"] and digest(path) == info["sha256"]
    files["inputs.json"] = json.dumps(inputs, sort_keys=True).encode()
    for name in ("scripts/run_lion_paper.py", "cfgs/dataset_configs/ModelNet40.yaml"):
        files[name] = Path(name).read_bytes()
    for name, expected in assets.items():
        if name.endswith((".yaml", ".yml")):
            assert digest(Path(name)) == expected
            files[name] = Path(name).read_bytes()
    base = "Pointnet2_PyTorch/pointnet2_ops_lib/"
    folders = (
        "models_mate",
        "utils_mate",
        "utils",
        "third_party/pvcnn/functional",
        "third_party/ChamferDistancePytorch/chamfer3D",
        "third_party/PyTorchEMD",
        base + "pointnet2_ops",
    )
    names = subprocess.check_output(["git", "ls-files", "--", *folders], text=True)
    for name in names.splitlines():
        path = Path(name)
        if (
            path.suffix in (".py", ".h", ".cpp", ".cu", ".cuh", ".hpp")
            and "build" not in path.parts
        ):
            assert not path.is_symlink()
            files[name.removeprefix(base)] = path.read_bytes()
    files["third_party/yacs_config.py"] = Path(
        "third_party/yacs_config.py"
    ).read_bytes()
    loguru = directory / "loguru-0.7.3-py3-none-any.whl"
    calm = directory / "calmsize-0.1.3.tar.gz"
    assert (
        digest(knn)
        == "809a43da2eed950c65ba15e355e8cdbf975b6a948dced1f02414f26aba586cd0"
    )
    assert (
        digest(loguru)
        == "31a33c10c8e1e10422bfd431aeb5d351c7cf7fa671e3c4df004162264b28220c"
    )
    assert (
        digest(calm)
        == "e1f1233228ae6b7fafc8c23e52129c7ca58fee6bcf7875ae152eee5123ba122d"
    )
    for wheel in (knn, loguru):
        with zipfile.ZipFile(wheel) as z:
            files.update(
                {
                    n: z.read(n)
                    for n in z.namelist()
                    if n.startswith(("loguru/", "knn_cuda/"))
                }
            )
    with tarfile.open(calm) as t:
        for name in ("calmsize/__init__.py", "calmsize/calmsize.py"):
            files[name] = t.extractfile("calmsize-0.1.3/" + name).read()

    # Inference needs neither the training losses nor the experiment loggers.
    files["tools/__init__.py"] = b""
    files["tools/builder.py"] = (
        b"from models_mate.Point_MAE import Point_MAE\ndef model_builder(config):\n    assert config.NAME == 'Point_MAE'\n    return Point_MAE(config, build_loss=False)\n"
    )

    def replace(name, old, new):
        assert old in files[name], name
        files[name] = files[name].replace(old, new)

    replace(
        "utils/utils.py",
        b"from comet_ml import Experiment, ExistingExperiment\nimport wandb as WB",
        b"",
    )
    replace(
        "pointnet2_ops/pointnet2_utils.py", b"3.7+PTX;5.0;6.0;6.1;6.2;7.0;7.5", b"7.5"
    )
    replace(
        "third_party/PyTorchEMD/cuda/emd_kernel.cu", b"xyz1.type()", b"xyz1.options()"
    )
    replace(
        "models/lion.py",
        b"ckpt = torch.load(model_path)",
        (
            "from scripts.verify_multibackbone_pointmae_parity import load_pinned_legacy_checkpoint\n"
            "        ckpt = load_pinned_legacy_checkpoint(model_path, %r)"
            % assets["lion_ckpts/epoch_10999_iters_2100999.pt"]
        ).encode(),
    )
    target = directory / "runtime.zip"
    with zipfile.ZipFile(target, "w") as z:
        for name, data in sorted(files.items()):
            assert not Path(name).is_absolute() and ".." not in Path(name).parts
            if name.endswith(".py"):
                compile(data, name, "exec")
            z.writestr(zipfile.ZipInfo(name), data, compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(target) as z:
        assert z.testzip() is None
    print(len(files), digest(target), target.stat().st_size)
    driver = Path("scripts/kaggle_lion_paper.py").read_text()
    code = driver.replace(
        'SOURCE = b""', "SOURCE = " + repr(base64.b64encode(target.read_bytes()))
    )
    assert code != driver
    compile(code, "lion.py", "exec")
    out = directory / "science"
    out.mkdir(exist_ok=True)
    (out / "lion.py").write_text(code)
    print(digest(out / "lion.py"))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    pack(*map(Path, sys.argv[1:]))
