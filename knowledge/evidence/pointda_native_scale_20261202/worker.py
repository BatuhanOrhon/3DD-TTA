"""Paired, seed-2, B1 PointDA-10 ScanNet input-frame diagnostic and archive recount."""
from __future__ import annotations

import argparse
import fcntl
import io
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np

HERE = Path(__file__).resolve().parent
SCIENCE = HERE / "science" if (HERE / "science").is_dir() else HERE.parents[2]
sys.path.insert(0, str(SCIENCE))
from scripts import run_pointda10_scannet_t50 as old
from cloudfixer_store import MountStore, canonical, commit_unit, hard_deadline, load_units, sha, unit_key

HISTORY = "d3a85e90710c93e2a9d9a6f754da3feab2cbeb00205d8edd476a68321b147c85"
MANIFEST = "19d899e600d52edd99350530044b90051dbaa3712649c6564d1a01078e32fd80"
HELPER = "knowledge/evidence/cloudfixer_rotation_refocus_20261122/frame_check.py"
RUN = "pointda-scale-20261202-seed2"
ARMS = ("native", "center_unit_std")


def require(test, message):
    if not test:
        raise ValueError(message)


def read_reference(data):
    require(sha(data) == HISTORY, "Historical result ZIP hash")
    with ZipFile(io.BytesIO(data)) as z:
        cfg = json.loads(z.read("config.json"))
        raw = z.read("raw/test_manifest.json")
        require(sha(raw) == MANIFEST == cfg["test_sha256"], "ScanNet manifest hash")
        manifest = json.loads(raw)
        rows = manifest["rows"]
        arrays = z.read("raw/inputs.npz")
        require(sha(arrays) == manifest["inputs_sha256"], "Prepared inputs hash")
        with np.load(io.BytesIO(arrays), allow_pickle=False) as a:
            arrays = [a[k] for k in ("xyz", "mask", "indices")]
        labels = np.asarray([row["label"] for row in rows])
        require(len(rows) == old.SIZE and np.bincount(labels).tolist() == manifest["source"]["supports"],
                "Historical coverage or labels")
        for i,row in enumerate(rows):
            require(row["id"] == i and row["input_sha256"] == old.input_hash(*(a[i] for a in arrays)),
                    "Prepared input identity at ID "+str(i))
        refs = {}
        states = {}
        for direction in old.DIRECTIONS:
            states[direction] = [json.loads(z.read(f"raw/{direction}_{key}.json"))["sha256"]
                                 for key in ("head", "prior")]
            refs[direction] = {}
            for stage in ("source","baseline"):
                values = []
                for unit in old.make_units(sha(canonical(cfg)), direction, stage):
                    receipt = json.loads(z.read("raw/"+unit_key(unit)))
                    payload = z.read("raw/"+receipt["payload"])
                    require(receipt["unit"] == unit and sha(payload) == receipt["sha256"], "Historical block receipt")
                    with np.load(io.BytesIO(payload), allow_pickle=False) as b:
                        old.validate_batches(b, unit, rows)
                        values.append(b["logits"])
                refs[direction][stage] = np.concatenate(values)
        return manifest, arrays, refs, states, cfg


def units(campaign, direction):
    return old.make_units(campaign, direction, "paired")


def unpack(data, unit, rows):
    with np.load(io.BytesIO(data), allow_pickle=False) as b:
        d = {k:b[k] for k in b.files}
    ids = unit["ids"]
    n = len(ids)
    require(np.array_equal(d["ids"],ids) and np.array_equal(d["labels"],[rows[i]["label"] for i in ids])
            and d["input_sha256"].tolist() == [rows[i]["input_sha256"] for i in ids], "Wrong paired IDs/labels/inputs")
    for name, shape in [("probes",(n,2,3,10)),("source",(n,10)),("seconds",(n,2)),("pose",(n,2)),
                        ("center",(n,3)),("scale",(n,)),("noise_sha256",(n,))]:
        require(d[name].shape == shape, "Invalid shape for "+name)
    require(d["probes"].dtype == np.float32 and d["source"].dtype == np.float32 and d["pose"].dtype == np.bool_,
            "Invalid logits/pose dtype")
    require(all(np.isfinite(d[k]).all() for k in ("probes","source","seconds","center","scale"))
            and (d["scale"]>0).all() and (d["seconds"]>0).all(), "Invalid scores or measurements")
    require(all(len(s)==64 and all(c in '0123456789abcdef' for c in s) for s in d["noise_sha256"].tolist()),
            "Invalid Gaussian fingerprints")
    return d


def pairs(pred, baseline, y):
    new, prior = pred==y, baseline==y
    return dict(fixes=int((new&~prior).sum()), breaks=int((~new&prior).sum()),
                delta_correct=int(new.sum()-prior.sum()), delta_pp=float(100*(new.mean()-prior.mean())))


def summarize(data, refs, y):
    pm = [old.softmax_mean(data["probes"][:,j]).argmax(-1) for j in range(2)]
    t0 = [data["probes"][:,j,-1].argmax(-1) for j in range(2)]
    source = data["source"].argmax(-1)
    historical = refs["baseline"]
    all_preds = dict(source=source, native_pm=pm[0], native_t0=t0[0],
                     center_unit_std_pm=pm[1], center_unit_std_t0=t0[1])
    return dict(n=len(y), correct={k:int((pred==y).sum()) for k,pred in all_preds.items()},
                prediction_histograms={k:np.bincount(pred,minlength=10).tolist() for k,pred in all_preds.items()},
                correct_by_class={k:np.bincount(y[pred==y],minlength=10).tolist() for k,pred in all_preds.items()},
                paired_pm=pairs(pm[1],pm[0],y), paired_t0=pairs(t0[1],t0[0],y),
                pm_vs_source={arm:pairs(pred,source,y) for arm,pred in zip(ARMS,pm)},
                replay_agreements=dict(source=int((source==refs["source"].argmax(-1)).sum()),
                    native_pm=int((pm[0]==old.softmax_mean(historical).argmax(-1)).sum()),
                    native_probes=(data["probes"][:,0].argmax(-1)==historical.argmax(-1)).sum(0).tolist(),
                    native_exact_logits=int(np.all(data["probes"][:,0]==historical,axis=(1,2)).sum()),
                    source_exact_logits=int(np.all(data["source"]==refs["source"],axis=1).sum())),
                pose_accepted=data["pose"].sum(0).tolist(), trajectory_seconds=data["seconds"].sum(0).tolist())


def recount(get, names, cfg, reference):
    manifest, _, refs, _, _ = reference
    campaign = sha(canonical(cfg))
    expected = set()
    summary = {}
    fingerprints = []
    for direction in old.DIRECTIONS:
        blocks = []
        for unit in units(campaign,direction):
            key = unit_key(unit)
            r = json.loads(get(key))
            p = get(r["payload"])
            require(r["schema"]==1 and r["unit"]==unit and r["payload"]=="data_"+sha(p)+".npz"
                    and r["sha256"]==sha(p) and r["bytes"]==len(p), "Invalid paired block "+key)
            expected.update([key,r["payload"]])
            blocks.append(unpack(p,unit,manifest["rows"]))
        merged = {k:np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
        require(np.array_equal(merged["ids"],np.arange(old.SIZE)), "Incomplete coverage")
        summary[direction] = summarize(merged,refs[direction],merged["labels"])
        fingerprints.append(merged["noise_sha256"])
    require(np.array_equal(*fingerprints), "Noise differs between directions")
    require({k for k in names if k.startswith("unit_")} == {k for k in expected if k.startswith("unit_")},
            "Unexpected block receipts")
    return summary, expected


def verify_archive(path, expected_sha):
    require(old.digest(path)==expected_sha, "Final archive SHA")
    with ZipFile(path) as z:
        names = set(z.namelist())
        require(len(names)==len(z.namelist()) and z.testzip() is None, "Duplicate or corrupt archive member")
        config = json.loads(z.read("config.json"))
        require(config["run_id"] == RUN and config["history"]==HISTORY and config["seed"]==2 and
                config["batch_size"]==1 and config["arms"]==list(ARMS), "Wrong archive protocol")
        require(sha(z.read("worker.py"))==config["worker_sha256"] and
                sha(z.read("release.zip"))==config["release_sha256"], "Source snapshot identity")
        summary, expected = recount(z.read,names,config,read_reference(z.read("reference.zip")))
        require(names == expected | {"config.json","worker.py","release.zip","reference.zip","summary.json","runtime.json"},
                "Missing or unexpected final members")
        actual = json.loads(z.read("summary.json"))
        for direction in old.DIRECTIONS:
            require(np.allclose(actual[direction].pop("trajectory_seconds"),summary[direction]["trajectory_seconds"]),
                    "Timing differs")
            require(actual[direction] == {k:v for k,v in summary[direction].items() if k!="trajectory_seconds"},
                    "Archive counts differ")
        return summary


def prepare_frames(x):
    center = x.mean(1,keepdim=True)
    scale = (x-center).square().mean().sqrt()
    require(float(scale)>0, "Degenerate unit_std")
    frame = ((x-center)/scale).contiguous()
    return frame,center,scale


def score(i, arrays, head, prior):
    import torch
    from cloudfixer_rotation import SURFACE_ARM, rotation_policy
    x,mask,ind = [torch.as_tensor(v[i:i+1],device="cuda") for v in arrays]
    frame,center,scale = prepare_frames(x)
    torch.testing.assert_close(frame*scale+center,x,atol=2e-6,rtol=2e-6)
    source = head(x)[0].cpu().numpy()
    seed = old.SEED*100003+i
    with torch.random.fork_rng(devices=[x.device.index]):
        torch.manual_seed(seed)
        noise_sha = sha(torch.randn_like(x).cpu().numpy().tobytes())
    probes,pose,seconds = [],[],[]
    for normalized in (False,True):
        with torch.random.fork_rng(devices=[x.device.index]):
            torch.manual_seed(seed)
            classifier = (lambda cloud:head((cloud*scale+center).contiguous())) if normalized else head
            torch.cuda.synchronize()
            start = time.perf_counter()
            out = rotation_policy(prior,classifier,frame if normalized else x,mask,ind,SURFACE_ARM)
            torch.cuda.synchronize()
            seconds.append(time.perf_counter()-start)
            require(out.diagnostics["denoiser_calls"]==9 and out.diagnostics["classifier_calls"]==3,
                    "Locked policy call counts")
            probes.append(out.logits[0].cpu().numpy())
            pose.append(out.diagnostics["updates"][0]["reason"]=="accepted")
    return dict(source=source,probes=probes,pose=pose,seconds=seconds,center=center.view(3).cpu().numpy(),
                scale=float(scale),noise_sha256=noise_sha)


def models(direction, manifest, weights, states):
    import torch
    from classifier.models import DGCNNWrapper
    from diffusion.build_model import get_model
    from cloudfixer_diffusion import verify_gamma
    from scripts.run_cloudfixer_point2vec import model_hash
    head = DGCNNWrapper("scannet",output_channels=10)
    options = SimpleNamespace(model="transformer",probabilistic_model="diffusion",diffusion_steps=500,
                              diffusion_noise_schedule="polynomial_2",diffusion_noise_precision=1e-5,diffusion_loss_type="l2")
    prior = get_model(options,torch.device("cpu"))
    expected_gamma = prior.gamma.gamma.detach().clone()
    for model,filename,identity in zip((head,prior),(f"dgcnn_{direction}_best_test.pth",
            f"diffusion_model_transformer_{direction}.npy"),states):
        path = weights/filename
        old.verify_asset(path,manifest["source"]["files"][filename])
        loaded = torch.load(path,map_location="cpu",weights_only=True)
        model.load_state_dict(loaded.get("model_state",loaded),strict=True)
        model.cuda().eval().requires_grad_(False)
        require(model_hash(model)==identity,"State differs from the December 1 run")
    verify_gamma(prior.gamma.gamma.cpu(),expected_gamma)
    return head,prior


def run(args):
    import torch
    from scripts.run_cloudfixer_point2vec import POLICIES, model_hash
    require(Path("/content/drive").is_mount() and Path("/content/drive") in args.store.parents
            and args.store.name==RUN, "Use the assigned mounted Drive run folder")
    require(torch.cuda.is_available() and torch.cuda.device_count()==1 and "A100" in torch.cuda.get_device_name()
            and os.environ.get("CUBLAS_WORKSPACE_CONFIG")==":4096:8", "A100 / CUDA prerequisites")
    require(POLICIES["proximal_pm"]==old.POLICY and torch.cuda.mem_get_info()[0]>=8*2**30,"Policy or 8 GiB free memory guard")
    torch.manual_seed(old.SEED)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    history = args.history.read_bytes()
    reference = read_reference(history)
    manifest, arrays, archived, states, previous = reference
    for k,h in previous["source_files"].items():
        require(old.digest(SCIENCE/k)==h,"Mismatched science source: "+k)
    require(old.digest(SCIENCE/HELPER)=="7b660cc5989040af9ad3010ea8198a63999fb5e5e0a62552b89cc763a0c5d4e9",
            "Surface helper identity")
    official = HERE/"official"
    for k,h in manifest["official_files"].items():
        require(old.digest(official/k)==h,"Mismatched official source: "+k)
    sys.path.insert(0,str(official))
    release = args.release.read_bytes()
    with ZipFile(io.BytesIO(release)) as z:
        for k in z.namelist():
            require((HERE/k).read_bytes()==z.read(k), "Installed source differs from package: "+k)
    cfg = dict(run_id=RUN,history=HISTORY,seed=2,batch_size=1,arms=list(ARMS),protocol=old.POLICY,
               gaussian_seed="2*100003+original_id, reset before each B1 policy",unit_std="center over 1024 prepared points; population RMS over centered XYZ; undo for each DGCNN readout",
               worker_sha256=old.digest(Path(__file__)),release_sha256=sha(release),
               torch=str(torch.__version__),cuda=torch.version.cuda,source_commit="3edee079c88b876ac531561d5a329446473b1473",
               official_commit=manifest["source"]["official_commit"],checkpoint_states=states)
    campaign = sha(canonical(cfg))
    store = MountStore(args.store)
    store.put("config.json",canonical(cfg))
    found=load_units(store,campaign)
    log=store.folder/"runtime.json"
    if not log.is_file():
        store.put("runtime.json",canonical(dict(gpu=torch.cuda.get_device_name(),free_total_bytes=torch.cuda.mem_get_info(),
                torch=str(torch.__version__),cuda=torch.version.cuda,boot=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                deadline_epoch=args.deadline,command=sys.argv)))
    for direction in old.DIRECTIONS:
        with torch.no_grad():
            head,prior = models(direction,manifest,args.weights,states[direction])
            torch.cuda.reset_peak_memory_stats()
            for unit in units(campaign,direction):
                key=unit_key(unit)
                if key in found:
                    unpack(found[key]["data"],unit,manifest["rows"])
                    continue
                with hard_deadline(min(180,args.deadline-time.time())):
                    ids=unit["ids"]
                    results=[score(i,arrays,head,prior) for i in ids]
                    block={k:np.array([r[k] for r in results]) for k in results[0]}
                    block.update(ids=np.array(ids),labels=np.array([manifest["rows"][i]["label"] for i in ids]),
                                 input_sha256=np.array([manifest["rows"][i]["input_sha256"] for i in ids]))
                    require(torch.cuda.max_memory_allocated()<8*2**30,"Peak allocated above 8 GiB B1 limit")
                    payload=io.BytesIO()
                    np.savez_compressed(payload,**block)
                    data=payload.getvalue()
                    unpack(data,unit,manifest["rows"])
                    commit_unit(store,unit,data)
                    old_pm = old.softmax_mean(archived[direction]["baseline"][ids]).argmax(-1)
                    fresh_pm = old.softmax_mean(block["probes"][:,0]).argmax(-1)
                    print("POINTDA_SCALE_BLOCK",direction,ids[-1]+1,"native_pm_replay",
                          int((old_pm==fresh_pm).sum()),"/",len(ids),"peak_mib",
                          round(torch.cuda.max_memory_allocated()/2**20,2),flush=True)
            require([model_hash(head),model_hash(prior)]==states[direction],"Model changed")
            del head,prior
            torch.cuda.empty_cache()
    summary, expected=recount(store.get,store.keys("unit_"),cfg,reference)
    store.put("summary.json",canonical(summary))
    stream=io.BytesIO()
    with ZipFile(stream,"w") as z:
        for name in sorted(expected|{"config.json","summary.json","runtime.json","worker.py","reference.zip","release.zip"}):
            if name=="reference.zip": data=history
            elif name=="release.zip": data=release
            elif name=="worker.py": data=Path(__file__).read_bytes()
            else: data=store.get(name)
            z.writestr(ZipInfo(name),data,compress_type=ZIP_DEFLATED,compresslevel=1)
    output=stream.getvalue()
    delivery=args.store.with_suffix(".zip")
    MountStore(delivery.parent).put(delivery.name,output)
    verify_archive(delivery,sha(output))
    print("POINTDA_SCALE_ARCHIVE",delivery,len(output),sha(output),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    cmd=parser.add_subparsers(dest="action",required=True)
    sub=cmd.add_parser("run")
    for name in ("history","weights","store","release"):
        sub.add_argument("--"+name,type=Path,required=True)
    sub.add_argument("--deadline",type=float,required=True)
    sub=cmd.add_parser("verify")
    sub.add_argument("archive",type=Path)
    sub.add_argument("sha256")
    args=parser.parse_args()
    if args.action=="verify":
        print(json.dumps(verify_archive(args.archive,args.sha256),indent=2))
    else:
        # Operator transfers ownership on recovery. Block concurrent launches on this VM.
        with (HERE/".worker.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run(args)
