"""Recount the plain-CF and corrected t50 PointDA-10 ScanNet GPU archives by original ID."""
from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path, PurePosixPath
import re
import sys
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from cloudfixer_store import canonical, sha, unit_key
from scripts.run_pointda10_scannet_t50 import DIRECTIONS, LABELS, SIZE, digest, input_hash, make_units, softmax_mean

T50_SHA = "198825fc657773ad78caf5aa2d972ff6162514ce641c2a20d4f6f294f0f90006"
HISTORY_SHA = "d3a85e90710c93e2a9d9a6f754da3feab2cbeb00205d8edd476a68321b147c85"
MANIFEST_SHA = "19d899e600d52edd99350530044b90051dbaa3712649c6564d1a01078e32fd80"
TABLE5 = {"modelnet": {"source": 52.23, "plain_cf": 53.12, "vote3": 53.47},
          "shapenet": {"source": 44.83, "plain_cf": 43.30, "vote3": 43.64}}
PROVENANCE = ("config.json", "command.txt", "environment.txt", "stdout.log", "notes.md", "worker.py")
BLOCK = re.compile(r"(modelnet|shapenet)_([0-9]{4})\.npz$")
METHODS = {"source":"Ham DGCNN (CF koşusu)", "cf_native":"Plain CF, özgün girdi",
           "cf_std":"Plain CF, merkezli/birim std", "t50_std_pm":"t50 + PM, merkezli/birim std",
           "t50_std_t0":"t50 terminali, merkezli/birim std"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def members(z):
    names = z.namelist()
    require(len(set(names)) == len(names) and all(not PurePosixPath(n).is_absolute()
            and ".." not in PurePosixPath(n).parts and "\\" not in n for n in names)
            and z.testzip() is None, "Invalid archive paths, duplicates or CRC")
    return set(names)


def valid_logits(a, shape):
    require(a.shape == shape and a.dtype == np.float32 and np.isfinite(a).all(), f"Invalid logits, expected {shape}")
    return a


def check_ids(b, ids, labels, hashes):
    require(np.issubdtype(b["ids"].dtype, np.integer) and np.issubdtype(b["labels"].dtype, np.integer)
            and np.array_equal(b["ids"], ids) and np.array_equal(b["labels"], labels[ids])
            and np.array_equal(b["input_sha256"].astype("U"), hashes[ids]), "ID, label or input hash mismatch")


def reference(path):
    require(digest(path) == T50_SHA, "Incorrect t50 ZIP")
    with ZipFile(path) as z:
        names = members(z)
        data = z.read("reference.zip")
        require(sha(data) == HISTORY_SHA, "Incorrect 1 December archive")
        with ZipFile(io.BytesIO(data)) as old:
            raw = old.read("raw/test_manifest.json")
            require(sha(raw) == MANIFEST_SHA, "Incorrect prepared input manifest")
            manifest = json.loads(raw)
            inputs = old.read("raw/inputs.npz")
        require(sha(inputs) == manifest["inputs_sha256"], "Incorrect prepared inputs")
        rows = manifest["rows"]
        labels = np.array([r["label"] for r in rows])
        hashes = np.array([r["input_sha256"] for r in rows])
        require(np.array_equal([r["id"] for r in rows], np.arange(SIZE)) and
                tuple(manifest["source"]["class_order"]) == LABELS and
                np.array_equal(np.bincount(labels), manifest["source"]["supports"]), "Original-ID or class manifest")
        with np.load(io.BytesIO(inputs), allow_pickle=False) as b:
            xyz, mask, ids = (b[k] for k in ("xyz", "mask", "indices"))
            require(all(input_hash(xyz[i], mask[i], ids[i]) == hashes[i] for i in range(SIZE)), "Object fingerprint")
        cfg = z.read("config.json")
        require(json.loads(cfg)["seed"] == 2 and json.loads(cfg)["batch_size"] == 1, "Unexpected t50 configuration")
        summary = json.loads(z.read("summary.json"))
        expected = set()
        result = {}
        times = {}
        for d in DIRECTIONS:
            pred = {k: np.full(SIZE, -1, dtype=int) for k in ("source_b1", "t50_std_pm", "t50_std_t0", "t50_native_pm")}
            elapsed = 0.0
            for u in make_units(sha(cfg), d, "paired"):
                key = unit_key(u)
                receipt = json.loads(z.read(key))
                raw = z.read(receipt["payload"])
                expected.update((key, receipt["payload"]))
                require(receipt["unit"] == u and receipt["bytes"] == len(raw)
                        and receipt["payload"] == "data_" + sha(raw) + ".npz" and receipt["sha256"] == sha(raw), "t50 receipt")
                ix = np.array(u["ids"])
                with np.load(io.BytesIO(raw), allow_pickle=False) as b:
                    check_ids(b, ix, labels, hashes)
                    logits = valid_logits(b["probes"], (len(ix), 2, 3, 10))
                    pred["source_b1"][ix] = valid_logits(b["source"], (len(ix),10)).argmax(-1)
                    pred["t50_std_pm"][ix] = softmax_mean(logits[:,1]).argmax(-1)
                    pred["t50_std_t0"][ix] = logits[:,1,-1].argmax(-1)
                    pred["t50_native_pm"][ix] = softmax_mean(logits[:,0]).argmax(-1)
                    elapsed += float(b["seconds"][:,1].sum())
            for k, old in (("source_b1","source"), ("t50_std_pm","center_unit_std_pm"),
                           ("t50_std_t0","center_unit_std_t0"), ("t50_native_pm","native_pm")):
                require(int((pred[k] == labels).sum()) == summary[d]["correct"][old], "t50 recount mismatch")
            require(np.isclose(elapsed, summary[d]["trajectory_seconds"][1]), "t50 timings")
            result[d], times[d] = pred, elapsed
        require(expected == {n for n in names if n.startswith(("unit_", "data_"))}, "Unexpected t50 blocks")
    return labels, hashes, result, times, manifest, json.loads(cfg)["checkpoint_states"]


def plain(path, labels, hashes, checkpoint_states):
    with ZipFile(path) as z:
        names = members(z)
        records = {name: z.read(name) for name in PROVENANCE}
        require(all(records.values()), "Empty run or source metadata")
        cfg = json.loads(records["config.json"])
        require(cfg["run_id"] == "pointda-plain-cf-20261202-seed2" and cfg["seed"] == 2, "Unexpected run ID or seed")
        require(cfg["checkpoint_states"] == checkpoint_states and cfg["worker_sha256"] == sha(records["worker.py"]),
                "Different frozen models or worker identity")
        for field, expected in (("t50_sha256", T50_SHA), ("worker_sha256", sha(records["worker.py"]))):
            if field in cfg:
                require(cfg[field] == expected, "Source or reference mismatch: " + field)
        preds = {d: {k:np.full(SIZE, -1, dtype=int) for k in ("cf_native","cf_std","source")} for d in DIRECTIONS}
        seen = {d:np.zeros(SIZE, dtype=bool) for d in DIRECTIONS}
        counts = dict.fromkeys(DIRECTIONS, 0)
        expected = set()
        for name in sorted(n for n in names if n.endswith(".npz")):
            key = PurePosixPath(name)
            match = BLOCK.fullmatch(key.name)
            require(match is not None, "Unexpected score block: " + name)
            d, first = match.groups()
            hashes_found = ({str(key.with_suffix(".sha256")), name+".sha256"} & names)
            require(len(hashes_found) == 1, "Missing or ambiguous SHA-256 sidecar: " + name)
            checksum_name, = hashes_found
            raw = z.read(name)
            require(z.read(checksum_name).decode("ascii").strip() == sha(raw), "Plain-CF block checksum: " + name)
            with np.load(io.BytesIO(raw), allow_pickle=False) as b:
                ids = b["ids"]
                require(ids.ndim == 1 and 0 < len(ids) <= SIZE and int(first)%32==0 and int(first) + len(ids) <= SIZE
                        and np.array_equal(ids, np.arange(int(first), min(int(first)+32, SIZE))), "Filename / ID range")
                check_ids(b, ids, labels, hashes)
                require(not seen[d][ids].any(), "Repeated IDs: " + name)
                seen[d][ids] = True
                for k in preds[d]:
                    preds[d][k][ids] = valid_logits(b[k], (len(ids),10)).argmax(-1)
            expected.add(checksum_name)
            counts[d] += 1
        require(all(v.all() for v in seen.values()) and counts["modelnet"] == counts["shapenet"], "Incomplete coverage")
        block_receipts = {n for n in names if re.fullmatch(r"(modelnet|shapenet)_[0-9]{4}(?:\.npz)?\.sha256", PurePosixPath(n).name)}
        require(expected == block_receipts, "Unexpected block receipt")
    return records, cfg, preds, counts


def contrast(a, b, labels):
    fixes = (a == labels) & (b != labels)
    breaks = (a != labels) & (b == labels)
    # Conditional paired bootstrap: counts of +1, −1 and 0 within each original class.
    rng = np.random.default_rng(20261202)
    top1 = np.zeros(10000)
    macro = np.zeros(10000)
    class_delta = []
    for c in range(len(LABELS)):
        select = labels == c
        n = int(select.sum())
        wins, losses = int(fixes[select].sum()), int(breaks[select].sum())
        draws = rng.multinomial(n, [wins/n, losses/n, (n-wins-losses)/n], size=len(top1))
        net = draws[:,0] - draws[:,1]
        top1 += 100*net/SIZE
        macro += 100*net/(n*len(LABELS))
        class_delta.append((wins-losses)/n)
    return dict(fixes=int(fixes.sum()), breaks=int(breaks.sum()), delta_correct=int(fixes.sum()-breaks.sum()),
                delta_pp=float(100*(fixes.mean()-breaks.mean())), ci95_low_pp=float(np.quantile(top1,.025)),
                ci95_high_pp=float(np.quantile(top1,.975)), macro_delta_pp=float(100*np.mean(class_delta)),
                macro_ci95_low_pp=float(np.quantile(macro,.025)), macro_ci95_high_pp=float(np.quantile(macro,.975)))


def csv_data(rows):
    s = io.StringIO()
    w = csv.DictWriter(s, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return s.getvalue().encode()


def pct(x):
    return f"{x:.2f}".replace(".", ",")


def signed(x):
    return f"{x:+.2f}".replace(".", ",").replace("-", "−")


def human(summary, pairs, audit):
    text = ["# PointDA-10 ScanNet’te plain CloudFixer ve merkezlenmiş t50", "",
            "[Run, 2 Aralık 2026] Her kaynak yönünde aynı 1.769 nesne, 10 sınıf ve seed 2 kullanıldı. Özgün CF kolu hazırlanmış ScanNet noktalarını kendi merkez ve ölçeğinde alır. İkinci CF ve düzeltilmiş t50 kolları difüzyon girdisini nesne başına merkezleyip birim standart sapmaya ölçekler. PM, t50 yörüngesinin t20, t10 ve gerçek terminal olasılıklarının eşit ortalamasıdır.", "",
            "| Kaynak → ScanNet | Ölçüm | Doğru / 1.769 | Top-1 (%) | Makro recall (%) |",
            "|---|---|---:|---:|---:|"]
    for r in summary:
        text.append(f"| {r['direction'].title()} | {METHODS[r['method']]} | {r['total_correct']} | {pct(100*r['micro_accuracy'])} | {pct(100*r['macro_recall'])} |")
    text += ["", "| Kaynak | Plain CF − düzeltilmiş t50 PM | Düzelen / bozulan | Fark (puan) | %95 aralık (puan) |",
             "|---|---|---:|---:|---:|"]
    for r in pairs:
        if r["comparator"] == "t50_std_pm":
            text.append(f"| {r['direction'].title()} | {METHODS[r['method']]} | {r['fixes']} / {r['breaks']} | {signed(r['delta_pp'])} | {signed(r['ci95_low_pp'])} ile {signed(r['ci95_high_pp'])} |")
    text += ["", "[Run] Aşağıdaki farklar aynı CF koşusundaki uyarlamasız DGCNN kararlarına göre hesaplandı.", "",
             "| Kaynak | Yöntem | Düzelen / bozulan | Fark (puan) | %95 aralık (puan) |","|---|---|---:|---:|---:|"]
    for r in pairs:
        if r["comparator"]=="source":
            text.append(f"| {r['direction'].title()} | {METHODS[r['method']]} | {r['fixes']} / {r['breaks']} | {signed(r['delta_pp'])} | {signed(r['ci95_low_pp'])} ile {signed(r['ci95_high_pp'])} |")
    text += ["", "[Run] Aralıklar, sınıf desteklerini sabit tutarak her nesnenin iki kararını birlikte örnekleyen 10.000 yüzdelik bootstrap çekimine dayanır (NumPy seed 20261202). Aralıklar bu tek deney seed’inde nesne seçimine duyarlılığı gösterir. Plain CF’nin iki kolu her nesnede aynı başlangıç RNG durumunu kullanır. t50 ayrı bir B1 koşusundan gelir ve farklı bir sırayla gürültü çeker. [Sınıf bazında sayımlar](per_class.csv) · [Eşli sayımlar ve makro recall farkları](paired.csv)", ""]
    for d, info in audit["directions"].items():
        ref=TABLE5[d]
        text.append(f"[Run/Paper] {d.title()} → ScanNet’te bu deneyin uyarlamasız DGCNN top-1 kararı, önceki B1 koşusunda {info['source_agree_b1']}/1.769 nesnede eşleşti. CloudFixer Tablo 5 aynı yönde kaynağı %{pct(ref['source'])}, plain CF’yi %{pct(ref['plain_cf'])}, K=3 oylamayı %{pct(ref['vote3'])} olarak raporladı. Bu çalışmanın özgün ve ölçekli plain CF doğruluklarının yayımlanmış plain CF’den farkı {signed(info['native_minus_paper_plain_pp'])} ve {signed(info['std_minus_paper_plain_pp'])} puan. Yayında nesne kararları verilmediğinden farklar toplu doğruluklara dayanır. [CloudFixer, Tablo 5](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/04603.pdf#page=11)")
        text.append("")
    text.append("[Artifact] İki arşivin SHA-256 değerleri, blok sayıları ve kaynak kararlarının eşleşmesi yerel yeniden sayımda kaydedildi. [Doğrulama kaydı](audit.json)")
    return ("\n".join(text)+"\n").encode()


def generate(cf_path, t50_path, output, expected_cf_sha=None):
    cf_sha = digest(cf_path)
    if expected_cf_sha is not None:
        require(cf_sha == expected_cf_sha, "CF archive differs from GPU delivery receipt")
    labels, hashes, t50, times, manifest, states = reference(t50_path)
    files, cfg, cf, counts = plain(cf_path, labels, hashes, states)
    run_id = cfg.get("run_id", cf_path.stem)
    audit = dict(run_id=run_id, cf_sha256=cf_sha, t50_sha256=T50_SHA, history_sha256=HISTORY_SHA,
                 prepared_manifest_sha256=MANIFEST_SHA, prepared_inputs_sha256=manifest["inputs_sha256"],
                 plain_worker_sha256=sha(files["worker.py"]), n=SIZE, directions={}, table5=TABLE5,
                 bootstrap=dict(sampling="paired original IDs within each target class",replicates=10000,seed=20261202))
    summary, per, by_class, pairs = [], [], [], []
    supports = np.bincount(labels)
    for d in DIRECTIONS:
        pred = {**cf[d], **t50[d]}
        agree = int((pred["source"] == pred["source_b1"]).sum())
        audit["directions"][d] = dict(blocks=counts[d], source_agree_b1=agree, source_disagree_b1=SIZE-agree,
            source_disagree_b1_ids=np.flatnonzero(pred["source"] != pred["source_b1"]).tolist(),
            source_b1_correct=int((pred["source_b1"]==labels).sum()), source_cf_correct=int((pred["source"]==labels).sum()),
            native_minus_paper_plain_pp=float(100*(pred["cf_native"]==labels).mean()-TABLE5[d]["plain_cf"]),
            std_minus_paper_plain_pp=float(100*(pred["cf_std"]==labels).mean()-TABLE5[d]["plain_cf"]))
        for method in METHODS:
            y = pred[method]
            good = y==labels
            hits, hist = np.bincount(labels[good], minlength=10), np.bincount(y, minlength=10)
            macro = float(np.mean(hits/supports))
            identity = dict(run_id=run_id,dataset="pointda10_scannet",direction=d,method=method,seed=2,severity="")
            # Only t50 PM has a known synchronized full-trajectory time in the paired reference archive.
            seconds = times[d] if method=="t50_std_pm" else ""
            summary.append(dict(**identity,n_corruptions=1,macro_accuracy=float(good.mean()),total_examples=SIZE,
                total_correct=int(good.sum()),micro_accuracy=float(good.mean()),macro_recall=macro,total_runtime_seconds=seconds,status="complete"))
            per.append(dict(**identity,corruption="none_natural_domain_shift",n_examples=SIZE,n_correct=int(good.sum()),
                            accuracy=float(good.mean()),macro_recall=macro,runtime_seconds=seconds,peak_gpu_memory_mb="",status="complete"))
            for c,name in enumerate(LABELS):
                by_class.append(dict(direction=d,method=method,label=name,support=int(supports[c]),correct=int(hits[c]),
                                     predicted=int(hist[c]),recall=float(hits[c]/supports[c])))
        for method,base in (("cf_native","t50_std_pm"),("cf_std","t50_std_pm"),("cf_native","source"),
                ("cf_std","source"),("cf_std","cf_native"),("t50_std_pm","source"),("cf_native","t50_native_pm")):
            pairs.append(dict(direction=d,method=method,comparator=base,**contrast(pred[method],pred[base],labels)))
    report = {k:files[k] for k in PROVENANCE if k!="worker.py"}
    report.update({"summary.csv":csv_data(summary), "per_corruption.csv":csv_data(per),"per_class.csv":csv_data(by_class),
                   "paired.csv":csv_data(pairs),"audit.json":(json.dumps(audit,indent=2)+"\n").encode(),
                   "full_results.md":human(summary,pairs,audit)})
    output.mkdir(parents=True, exist_ok=True)
    for name, data in report.items():
        dest=output/name
        if dest.exists():
            require(dest.read_bytes()==data, "Refusing to replace differing output "+str(dest))
    for name,data in report.items():
        dest=output/name
        if not dest.exists():
            dest.write_bytes(data)
    print(json.dumps({"cf_sha256":audit["cf_sha256"],"directions":audit["directions"],"counts":[
          (r["direction"],r["method"],r["total_correct"]) for r in summary]},indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cf_zip",type=Path)
    parser.add_argument("t50_zip",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--cf-sha256",help="Optional expected SHA-256 from the GPU/Drive receipt")
    args=parser.parse_args()
    generate(args.cf_zip,args.t50_zip,args.output,args.cf_sha256)
