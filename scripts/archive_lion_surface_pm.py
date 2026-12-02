"""Archive the paired LION campaign and verify its counts from exported logits."""

import argparse
import csv
import io
import json
from pathlib import Path
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cloudfixer_store import MountStore, canonical
from research_artifacts import PER_COLUMNS, SUMMARY_COLUMNS, corruption_row, summarize
from scripts.run_lion_surface_pm import recount


def csv_bytes(rows, columns):
    target = io.StringIO()
    writer = csv.DictWriter(target, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)
    return target.getvalue().encode()


def reports(store, run_id):
    rows = recount(store)
    if canonical(rows) != store.get("results.json"):
        raise ValueError("Mismatch between saved and recounted predictions")
    dataset = json.loads(store.get("config.json")).get("dataset", "modelnet40_c")
    details, summary = [], []
    for arm in ("old", "new"):
        for key in (arm, arm + "_t0"):
            per = [
                corruption_row(
                    run_id,
                    0,
                    r["corruption"],
                    r["n"],
                    r[key],
                    r["prepare_s"] + r[arm + "_s"],
                    r[arm + "_peak_mb"],
                    "complete",
                    method=key,
                    dataset=dataset,
                )
                for r in rows
            ]
            details.extend(per)
            summary.append(summarize(per))
    return {
        "summary.csv": csv_bytes(summary, SUMMARY_COLUMNS),
        "per_corruption.csv": csv_bytes(details, PER_COLUMNS),
    }


def finalize(folder, archive):
    store = MountStore(folder)
    for key, data in reports(store, folder.name).items():
        store.put(key, data)
    for name in (
        "command.txt",
        "environment.txt",
        "notes.md",
        "stdout.log",
        "calibration.json",
        "config.json",
    ):
        if not (folder / name).stat().st_size:
            raise ValueError("Empty archive member " + name)
    with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED, compresslevel=1) as out:
        for member in sorted(folder.iterdir()):
            if member.is_file() and not member.name.startswith("."):
                out.write(member, member.name)


def verify(archive, expected, run_id):
    import hashlib

    digest = hashlib.sha256()
    with archive.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError("Archive SHA-256 mismatch")
    with zipfile.ZipFile(archive) as source, tempfile.TemporaryDirectory() as temp:
        if source.testzip() is not None:
            raise ValueError("Archive CRC mismatch")
        names = source.namelist()
        if len(set(names)) != len(names) or any(
            Path(x).name != x or x in (".", "..") for x in names
        ):
            raise ValueError("Invalid archive members")
        source.extractall(temp)
        store = MountStore(temp)
        for key, data in reports(store, run_id).items():
            if data != store.get(key):
                raise ValueError("Raw recount disagrees with " + key)
        print(store.get("summary.csv").decode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="command", required=True)
    build = cmd.add_parser("finalize")
    build.add_argument("folder", type=Path)
    build.add_argument("archive", type=Path)
    check = cmd.add_parser("verify")
    check.add_argument("archive", type=Path)
    check.add_argument("sha256")
    check.add_argument("run_id")
    args = parser.parse_args()
    if args.command == "finalize":
        finalize(args.folder, args.archive)
    else:
        verify(args.archive, args.sha256, args.run_id)
