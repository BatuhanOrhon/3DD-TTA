"""Replay the two published Scan geometries with both observation coordinate frames."""
from __future__ import annotations

import argparse
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import report_scan_t50 as report
from scripts import run_cloudfixer_scan as scan
from scripts import run_scan_t50 as t50
from scripts.cloudfixer_surface_four_runtime import score_clouds

T50_SHA = '1450012b5c76bf9d9739670fe89d519c9cbbc0deb00b7155af34452abfd0e25b'
READOUTS = ('cf_unit', 'cf_restored', 't50_unit', 't50_restored')


def observation_frame(raw):
    center = raw.mean(axis=1, keepdims=True)
    radius = np.linalg.norm(raw - center, axis=-1).max(axis=1)[:, None, None]
    if not np.isfinite(center).all() or not np.isfinite(radius).all() or (radius <= 0).any():
        raise ValueError('Invalid observed center/radius')
    return center, radius


def published_cloud(z, condition, start):
    key = f'geo_{condition}_{start:04}'
    receipt = json.loads(z.read(key + '.json'))
    data = z.read('data_' + receipt['sha256'] + '.npz')
    assert receipt['key'] == key and len(data) == receipt['bytes'] and sha256(data).hexdigest() == receipt['sha256']
    with np.load(io.BytesIO(data), allow_pickle=False) as b:
        assert b['checkpoint_key'].item() == key
        return {k:b[k] for k in ('ids', 'labels', 'repaired')}


def references(archive, head, condition, ids, labels):
    name = f'store/{head}_{condition}_{ids[0]:04}.npz'
    payload, _ = report.checked_object(archive.read, name)
    with np.load(io.BytesIO(payload), allow_pickle=False) as block:
        report.check_ids(block, ids, labels, name)
        assert block['condition'].item() == condition and block['head'].item() == head
        return report.probabilities_and_terminal(report.checked_logits(block,'logits',len(ids),name))[0]


def gpu_head(group, root, assets, spec, directory, out):
    if group == 'point2vec':
        t50.gpu_setup('geometry')
        from scripts.setup_cloudfixer_point2vec_colab import load_scan_head, runtime_identity, SCAN_CHECKPOINT
        sys.path.insert(0, str(root/'official'))
        os.chdir(root/'official')
        from utils.pc_utils import rotate_shape_tensor
        runtime_identity(SCAN_CHECKPOINT)
        head = load_scan_head(assets/'checkpoints'/spec['point2vec_filename'])
        # Stored clouds have already returned to classifier axes. The official
        # forward performs its own centering, radius scaling and +90 degree turn.
        def forward(_, points):
            return head(rotate_shape_tensor(points, 'x', -np.pi / 2).contiguous())
        return forward
    heads = t50.FourHeads(SimpleNamespace(assets=assets,output=out),spec,directory)
    def forward(name, points):
        return scan.source_readout(heads.models[name], points, heads.configs[name], heads.fps)
    return forward


def load_candidates(z, root, condition, ids, labels, n_points):
    key = report.geometry_key(condition, ids)
    data = (root/'geometry'/key).read_bytes()
    assert sha256(data).hexdigest() == z.read('store/'+key+'.sha256').decode().split()[0]
    with np.load(io.BytesIO(data), allow_pickle=False) as b:
        report.check_ids(b,ids,labels,key)
        assert str(b['condition']) == condition and b['probe_indices'].tolist()==[20,10,0]
        t50.validate_geometry(b,n_points)
        return b['clouds'], [dict(zip(t50.PROBES,map(int,s))) for s in b['probe_seeds']]


def classify_condition(head, forward, old, new, root, condition, labels, directory, previous, deadline):
    raw = scan.load_points(directory, condition)
    center, radius = observation_frame(raw)
    values = {k:[] for k in (*READOUTS, 'native_t50')}
    h = scan.HEADS.index(head)
    for ids in report.blocks(report.BLOCK):
        if time.time() >= deadline: raise TimeoutError('Four-hour replay limit')
        tcloud, seeds = load_candidates(new,root,condition,ids,labels,raw.shape[1])
        paired = (tcloud, tcloud * radius[ids, None] + center[ids, None])
        for key, view in zip(READOUTS[2:],paired):
            out = score_clouds(lambda x: forward(head,x),torch.from_numpy(view).cuda(),seeds,num_classes=15)
            values[key].append(out.detach().cpu().numpy())
        values['native_t50'].append(references(new,head,condition,ids,labels))
        for i in range(0,len(ids),4):
            group=ids[i:i+4]
            block=published_cloud(old,condition,int(group[0]))
            report.check_ids(block,group,labels,head)
            points=block['repaired']
            assert points.shape==(len(group),raw.shape[1],3) and np.isfinite(points).all()
            offset = scan.KINDS.index(condition)*scan.N if head=='point2vec' else (h-1)*scan.N
            seed = 100000 + offset + int(group[0])
            for key,view in zip(READOUTS[:2],(points,points*radius[group]+center[group])):
                logits = scan.seeded_read(lambda:forward(head,torch.from_numpy(view).cuda()),seed)
                values[key].append(scan.checked_logits(logits,len(group)))
        print('FRAME_PROGRESS',head,condition,int(ids[-1])+1,flush=True)
    data={k:np.concatenate(v) for k,v in values.items()}
    ci = report.CORRUPTIONS.index(condition)
    return dict(data,native_cf=previous[h,ci],labels=labels,ids=np.arange(scan.N),head=head,condition=condition)


def counts(row):
    labels=row['labels']
    assert np.array_equal(row['ids'],np.arange(scan.N)) and labels.shape==(scan.N,)
    predictions={}
    for key in READOUTS:
        scores=row[key]
        assert scores.dtype==np.float32 and np.isfinite(scores).all()
        if key.startswith('cf_'):
            assert scores.shape==(scan.N,15)
            predictions[key]=scores.argmax(1)
        else:
            predictions[key]=report.probabilities_and_terminal(scores)[0]
    return dict(correct={k:int((v==labels).sum()) for k,v in predictions.items()},
        native_agreement={m:int((row['native_'+m]==predictions[m+'_unit']).sum()) for m in ('cf','t50')})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('group',choices=('four','point2vec'))
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--deadline',type=float,required=True)
    a=p.parse_args()
    root,out=a.root.resolve(),a.output.resolve()
    assert os.path.ismount('/content/drive') and out.parent == Path('/content/drive/MyDrive/thesis/result/scanobjectnn_c/native_frame_replay')
    assets=root/'assets'
    assert report.file_sha(assets/'manifest.json')==t50.MANIFEST_SHA
    spec=json.loads((assets/'manifest.json').read_bytes())
    directory=assets/'datasets/scanobjectnn_c'
    labels=report.labels_from((directory/'label.npy').read_bytes())
    assert report.file_sha(root/'cf.zip')==report.CF_ARCHIVE_SHA and report.file_sha(root/'t50.zip')==T50_SHA
    heads=scan.HEADS[1:] if a.group=='four' else scan.HEADS[:1]
    out.mkdir(exist_ok=True,parents=True)
    forward=gpu_head(a.group,root,assets,spec,directory,out)
    identity=sha256(Path(__file__).read_bytes()).hexdigest()
    with torch.inference_mode(),ZipFile(root/'cf.zip') as old,ZipFile(root/'t50.zip') as new:
        pred_data=new.read(report.CF_PRED)
        assert sha256(pred_data).hexdigest()==report.CF_PRED_SHA
        prev=np.frombuffer(pred_data,np.uint8).reshape(5,15,scan.N)
        for condition in report.CORRUPTIONS:
            for head in heads:
                path=out/f'{head}_{condition}.npz'
                if path.exists():
                    payload,_=report.checked_object(lambda n:(out/n).read_bytes(),path.name)
                else:
                    row=classify_condition(head,forward,old,new,root,condition,labels,directory,prev,a.deadline)
                    row['source_sha256']=identity
                    payload=scan.npz(**row)
                    t50.sealed(path,payload)
                    assert report.checked_object(lambda n:(out/n).read_bytes(),path.name)[0]==payload
                with np.load(io.BytesIO(payload),allow_pickle=False) as row:
                    assert str(row['source_sha256'])==identity and str(row['head'])==head and str(row['condition'])==condition
                    assert np.array_equal(row['labels'],labels)
                    stat=counts(row)
                print('FRAME_RESULT',head,condition,json.dumps(stat),flush=True)
    print('FRAME_COMPLETE',a.group,flush=True)


if __name__=='__main__':
    main()
