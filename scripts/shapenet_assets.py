"""File identities for the 10,261-row ShapeNet-C release and its frozen models."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from research_artifacts import SUPPORTED_INPUTS
from scripts.eval_multibackbone_source import file_identity, verify_identity

ROOT = Path(__file__).resolve().parents[1]
AUDIT = json.loads((ROOT / "knowledge/evidence/shapenet_20261226/audit.json").read_bytes())
ARCHIVE = json.loads((ROOT / "knowledge/evidence/shapenet_flow_20261226/smoke.json").read_bytes())["archive"]
DRIVE_ZIP = Path("/content/drive/MyDrive/thesis/dataset") / Path(ARCHIVE["path"]).name
MAE = "checkpoints/shapenet_jt.pth"
XYZ = "checkpoints/diffusion_model_transformer_shapenetcore.npy"
LABEL = "data/shapenet_c/label.npy"
OFFICIAL = {
    "LICENSE": (1069, "e044b19f3396154f3f08e0e6f40c3b71b216f80a322fe7ce8831d8ac72fa949b"),
    "adapt.py": (26106, "a56ef16f14603d49abecd8121b5df7913a6c47b2e0effad8d3d99ad37ff333b7"),
    "utils/pc_utils.py": (48344, "a13d74e5579abe93e4809771c35d2f8f6b20c4cefa7568ccafc1bade07c51399"),
    "diffusion/__init__.py": (0, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),
    "diffusion/build_model.py": (1202, "b7c74ebb5b03aceda4f6fcbdef07c97117fce5aa38d9842f352b94cd39054988"),
    "diffusion/diffusion.py": (27065, "19229e1ab4e51585ad1118d70170b8407384a33f8c75043a315a21645d4630be"),
    "diffusion/transformer.py": (12097, "b2f10ad41f98b47b7f95c7cd55f82c18fe8f865e7d9f64bd66a899a0a6ecd0ea"),
}


def data_file(kind: str) -> str:
    if kind not in SUPPORTED_INPUTS:
        raise ValueError("Unknown ShapeNet-C condition")
    suffix = "original" if kind == "original" else kind + "_5"
    return f"data/shapenet_c/data_{suffix}.npy"


def inventory(assets: Path, official: Path, kinds: tuple) -> dict:
    """Verify the selected data and the author files before importing or deserializing them."""
    result = {}
    for name in (MAE, XYZ, LABEL, *(data_file(k) for k in kinds)):
        result[name] = verify_identity(assets / name, AUDIT["files"][name])
    for name, (size, digest) in OFFICIAL.items():
        result["official/" + name] = verify_identity(official / name, dict(bytes=size, sha256=digest))
    return result


def pack(assets: Path, official: Path, archive: Path) -> None:
    files = inventory(assets, official, SUPPORTED_INPUTS)
    with ZipFile(archive, "x", ZIP_DEFLATED, compresslevel=1) as z:
        for name in sorted(files):
            source = official / name.split("/", 1)[1] if name.startswith("official/") else assets / name
            z.write(source, name)
    print(archive, file_identity(archive))


def unpack(archive: Path, assets: Path) -> None:
    """Stage a private ZIP on local storage. Use only known member names and verify before publishing."""
    if assets.exists():
        raise FileExistsError(assets)
    sizes = {k: AUDIT["files"][k]["bytes"] for k in (LABEL, MAE, XYZ, *map(data_file, SUPPORTED_INPUTS))}
    sizes.update({"official/" + k: size for k, (size, _) in OFFICIAL.items()})
    with TemporaryDirectory(dir=assets.parent) as tmp, ZipFile(archive) as z:
        if len(z.namelist()) != len(sizes) or set(z.namelist()) != set(sizes):
            raise ValueError("Unexpected, duplicate or missing ShapeNet-C archive members")
        stage = Path(tmp) / "verified"
        for name in z.namelist():
            if z.getinfo(name).file_size != sizes[name]:
                raise ValueError("Unexpected size for " + name)
            path = stage / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with z.open(name) as src, path.open("xb") as dest:
                shutil.copyfileobj(src, dest, length=1024 * 1024)
        inventory(stage, stage / "official", SUPPORTED_INPUTS)
        stage.rename(assets)
    print("Verified", len(sizes), "files in", assets)


def stage_drive_zip(archive: Path, assets: Path) -> dict:
    """Read the mounted ZIP once. Never replace or silently trust a previous extraction."""
    if not archive.is_file():
        raise FileNotFoundError(f"Missing ShapeNet-C ZIP. Check the Drive mount and path: {archive}")
    if archive.stat().st_size != ARCHIVE["bytes"]:
        raise ValueError(f"Unexpected ShapeNet-C ZIP size: {archive}")
    reused = assets.exists()
    if reused:
        verified = verify_identity(archive, ARCHIVE)
        inventory(assets, assets / "official", SUPPORTED_INPUTS)
    else:
        if shutil.disk_usage(assets.parent).free < ARCHIVE["bytes"] + ARCHIVE["expanded_bytes"]:
            raise OSError(f"Not enough free space to stage ShapeNet-C under {assets.parent}")
        with TemporaryDirectory(dir=assets.parent) as tmp:
            local = Path(tmp) / archive.name
            shutil.copyfile(archive, local)
            verified = verify_identity(local, ARCHIVE)
            unpack(local, assets)
    return dict(path=str(archive), local_root=str(assets), reused=reused, **verified)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    create = modes.add_parser("pack")
    create.add_argument("assets", type=Path)
    create.add_argument("cloudfixer_root", type=Path)
    create.add_argument("archive", type=Path)
    restore = modes.add_parser("unpack")
    restore.add_argument("archive", type=Path)
    restore.add_argument("assets", type=Path)
    args = parser.parse_args()
    if args.mode == "pack":
        pack(args.assets, args.cloudfixer_root, args.archive)
    else:
        unpack(args.archive, args.assets)
