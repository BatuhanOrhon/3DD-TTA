"""Seal one raw Kaggle job and keep a conventional run directory for each dataset."""
import csv
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from knowledge.evidence.lion_paper_20261226.n8_20261230.pack import read


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(p, obj):
    with p.open("x") as f:
        json.dump(obj, f, indent=2)
        f.write("\n")


def bundle(src):
    path = src.with_suffix(".zip")
    manifest = {}
    with ZipFile(path, "x", compression=ZIP_DEFLATED) as z:
        for f in sorted(src.rglob("*")):
            assert not f.is_symlink()
            if f.is_file():
                k = f.relative_to(src.parent).as_posix()
                manifest[k] = digest(f)
                z.write(f, k)
    with ZipFile(path) as z:
        assert z.testzip() is None and sorted(z.namelist()) == sorted(manifest)
        for name, h in manifest.items():
            assert hashlib.sha256(z.read(name)).hexdigest() == h
    return dict(sha256=digest(path), size=path.stat().st_size, files=len(manifest)), manifest


def export(dest, rows):
    with dest.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    with dest.open() as f:
        assert list(csv.DictReader(f)) == [{k:str(v) for k,v in r.items()} for r in rows]


def archive(q):
    reg, out, raw = read(q / "registration.json"), q / "analysis1", q / "raw1"
    report = read(out / "report.json")
    assert all(digest(f) == digest(q / "recount1" / f.name) for f in out.iterdir())
    slug = reg["metadata"]["id"].split("/")[1]
    log = raw / (slug + ".log")
    assert digest(log) == report["log_sha256"]
    assert read(log) == read(q / "service1.log")
    assert len(list(raw.glob("*/n8/unit_*.json"))) == report["receipts"] == len(list(raw.glob("*/n8/data_*.npz")))
    assert (raw / "environment.txt").stat().st_size > 1500
    started = next(x.split()[0] for x in (q/"monitor1.log").read_text().splitlines() if x.endswith(" RUNNING"))
    rid = datetime.fromisoformat(started).astimezone(timezone.utc).strftime("%Y%m%d-%H%M%S_") + slug
    run = dict(run_id=rid, job=report["job"], bundles={})
    run["raw"], manifest = bundle(raw)
    save(q / "files1.json", manifest)
    run["raw"]["manifest_sha256"] = digest(q / "files1.json")
    with (out/"conditions.csv").open() as f:
        counts = list(csv.DictReader(f))
    with (out/"timings.csv").open() as f:
        timings = list(csv.DictReader(f))
    for ds, spec in reg["panel"].items():
        dest = Path("result") / ds / "lion_paper" / rid
        dest.mkdir(parents=True)
        (dest/"command.txt").write_text(f"kaggle kernels push -p {q}/science --accelerator NvidiaTeslaT4 --timeout 41400\n")
        save(dest / "config.json", dict(run_id=rid, dataset=ds, job=report["job"], registration=reg))
        shutil.copyfile(raw / "environment.txt", dest / "environment.txt")
        shutil.copyfile(log, dest / "stdout.log")
        (dest/"notes.md").write_text(f"Full object coverage for the listed types. Raw files in {q}/raw1.zip. "
            "The same ShapeNet trajectory supplies P8 end and PM. Block times in timing.csv share encoding "
            "and include instrumentation. They cannot be added across readouts. See knowledge/lion_n8_20261230.md.\n")
        rows = [r for r in counts if r["dataset"] == ds]
        assert {r["condition"] for r in rows} == set(spec["kinds"])
        for r in rows:
            stage = q / "provisional" / (ds+"_"+r["condition"]+".json")
            if stage.exists():
                assert read(stage)["correct"] == [int(v) for v in list(r.values())[3:]]
        status = "complete" if len(rows)==15 else "partial"
        summary, details = [], []
        for method in list(rows[0].keys())[3:]:
            base = dict(run_id=rid,dataset=ds,severity=5,method=method,seed=0)
            for r in rows:
                details.append(dict(**base, corruption=r["condition"],n_examples=r["n"],
                                    n_correct=r[method],accuracy=int(r[method])/int(r["n"]),
                                    runtime_seconds="",peak_gpu_memory_mb="",status="complete"))
            total = sum(int(r["n"]) for r in rows)
            count = sum(int(r[method]) for r in rows)
            summary.append(dict(**base,n_corruptions=len(rows),macro_accuracy=count/total,
                                total_examples=total,total_correct=count,micro_accuracy=count/total,
                                total_runtime_seconds="",status=status))
        export(dest/"summary.csv",summary)
        export(dest/"per_corruption.csv",details)
        export(dest/"timing.csv",[r for r in timings if r["dataset"]==ds])
        info, _ = bundle(dest)
        assert info["files"] == 8
        run["bundles"][str(dest.with_suffix(".zip"))] = info
    save(q/"accepted.json",run)
    print(rid, report["receipts"], run["raw"]["sha256"])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    archive(Path(sys.argv[1]))
