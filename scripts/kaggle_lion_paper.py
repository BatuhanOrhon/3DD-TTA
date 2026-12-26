"""Private Kaggle entry point. Generate the upload with pack_lion_kaggle.py."""

import base64
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

SOURCE = b""
ROOT = Path("/kaggle/temp/lion")
OUT = Path("/kaggle/working")
DATASETS = ("modelnet40_c", "scanobjectnn_c")
RUN = "lion-dev-20261226-t4"

SMOKE = """
import torch
print("CUDA", torch.__version__, torch.version.cuda, torch.cuda.get_arch_list(), flush=True)
assert torch.cuda.device_count() == 2
for i in range(2):
    assert torch.cuda.get_device_name(i) == "Tesla T4"
    with torch.cuda.device(i):
        x = torch.arange(512,device="cuda",dtype=torch.float32,requires_grad=True)
        x.square().sum().backward()
        assert torch.equal(x.grad,2*x)
print("BUILD", "pointnet2", flush=True)
from pointnet2_ops import pointnet2_utils
print("BUILD", "knn", flush=True)
from knn_cuda import KNN
print("BUILD", "EMD, Chamfer, PVCNN", flush=True)
from models.lion import LION
from trajectory_sampling import native_fps
from third_party.pvcnn.functional import gather
from third_party.PyTorchEMD.emd import earth_mover_distance
from third_party.ChamferDistancePytorch.chamfer3D.dist_chamfer_3D import chamfer_3DDist
for i in range(2):
    with torch.cuda.device(i):
        x = (1+torch.rand(1,64,3,device="cuda")).requires_grad_()
        y, index = native_fps(x,16)
        assert torch.equal(y, gather(x.transpose(1,2),index).transpose(1,2))
        d,j = KNN(k=4, transpose_mode=True)(x.detach(),y.detach())
        assert j.shape == (1,16,4) and torch.isfinite(d).all()
        a,b,_,_ = chamfer_3DDist()(x,y.contiguous())
        (a.mean()+b.mean()).backward()
        assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0
        assert torch.isfinite(earth_mover_distance(x.detach(),x.detach(),transpose=False)).all()
        torch.cuda.synchronize()
        print("NATIVE_OK",i,torch.cuda.mem_get_info(),flush=True)
"""


def stage(inputs):
    ROOT.mkdir(parents=True)
    src = ROOT / "source.zip"
    src.write_bytes(base64.b64decode(SOURCE, validate=True))
    with zipfile.ZipFile(src) as z:
        z.extractall(ROOT)
    panel = json.loads((ROOT / "panel.json").read_bytes())
    assert set(panel) == set(DATASETS)
    for name, spec in json.loads((ROOT / "inputs.json").read_bytes()).items():
        (path,) = inputs.rglob(name)
        dest = ROOT / spec["target"]
        assert path.stat().st_size == spec["size"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)
        with dest.open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == spec["sha256"], name
        print("INPUT_OK", name, flush=True)
    with zipfile.ZipFile(ROOT / "dgcnn.zip") as z:
        assets = {name: h for ds in panel.values() for name, h in ds["assets"].items()}
        for name in z.namelist():
            assert hashlib.sha256(z.read(name)).hexdigest() == assets[name]
        z.extractall(ROOT)
    return src


def usage():
    return (
        subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,power.draw",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
        .strip()
        .splitlines()
    )


def main():
    if not __debug__ or not SOURCE:
        raise RuntimeError("Need the packed script with Python assertions")
    deadline = time.time() + 39_600
    devices = usage()
    print("GPU", devices, flush=True)
    assert len(devices) == 2 and all("Tesla T4" in d for d in devices)
    assert shutil.disk_usage(OUT).free > 5 * 2**30
    subprocess.run(["nvcc", "--version"], check=True)
    src = stage(Path("/kaggle/input"))
    os.chdir(ROOT)
    os.environ.update(
        TORCH_CUDA_ARCH_LIST="7.5",
        MAX_JOBS="2",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        USE_COMET="0",
        USE_WB="0",
        PYTHONPATH=str(ROOT),
        TORCH_EXTENSIONS_DIR=str(ROOT / "native"),
        PYTHONHASHSEED="0",
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
        HF_HUB_OFFLINE="1",
    )
    subprocess.run([sys.executable, "-u", "-c", SMOKE], check=True, timeout=3000)
    workers = {}
    for i, ds in enumerate(DATASETS):
        folder = OUT / ds / RUN
        folder.mkdir(parents=True)
        shutil.copyfile(src, folder / "source.zip")
        workers[ds] = subprocess.Popen(
            [
                sys.executable,
                "-u",
                "scripts/run_lion_paper.py",
                ds,
                str(folder),
                str(deadline),
            ],
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(i)),
        )
        print("WORKER", ds, i, workers[ds].pid, flush=True)
    with (OUT / "gpu.csv").open("x") as f:
        print("utc,index,name,util_percent,used_mib,total_mib,power_w", file=f)
        tick = 0
        while any(p.poll() is None for p in workers.values()):
            stamp = time.strftime("%FT%TZ", time.gmtime())
            data = usage()
            for line in data:
                print(stamp + "," + line, file=f, flush=True)
            if tick % 6 == 0:
                print(
                    "STATS",
                    stamp,
                    data,
                    {ds: p.poll() for ds, p in workers.items()},
                    flush=True,
                )
            tick += 1
            time.sleep(10)
    # Let Kaggle publish any complete, receipt-backed blocks on soft timeout or worker error.
    status = {ds: p.wait() for ds, p in workers.items()}
    (OUT / "exit.json").write_text(json.dumps(status))
    print("PARTIAL" if any(status.values()) else "BOTH_COMPLETE", status, flush=True)


if __name__ == "__main__":
    main()
