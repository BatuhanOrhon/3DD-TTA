"""Fixed ScanObjectNN-C transfer. Share one native CloudFixer repair across five heads."""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cloudfixer_store import MountStore, canonical, sha
from research_artifacts import CORRUPTIONS
from scripts import eval_multibackbone_source as source
from scripts.run_cloudfixer_point2vec import CF_OPTIONS

N = 581
HEADS = ('point2vec', 'pointmae', 'dgcnn', 'curvenet', 'pointnext')
MODES = ('source_raw', 'source_cf_frame', 'cloudfixer_plain')
KINDS = ('original', *CORRUPTIONS)
MANIFEST = 'fae1cd8010694045c23ebc902703a1f020282ab7da1a181b8928a6b4874df1fd'


def npz(**values):
    stream = io.BytesIO()
    np.savez_compressed(stream, **values)
    return stream.getvalue()


def read_block(store, key):
    receipt = json.loads(store.get(key + '.json'))
    data = store.get('data_' + receipt['sha256'] + '.npz')
    if receipt['bytes'] != len(data) or receipt['sha256'] != sha(data):
        raise ValueError('Damaged block ' + key)
    with np.load(io.BytesIO(data), allow_pickle=False) as handle:
        row = {name: handle[name] for name in handle.files}
    if 'key' in receipt or 'checkpoint_key' in row:
        if receipt.get('key') != key or str(row.pop('checkpoint_key', '')) != key:
            raise ValueError('Checkpoint identity mismatch: ' + key)
        if receipt.get('producer_boot', '') != str(row.pop('producer_boot', '')):
            raise ValueError('Checkpoint producer mismatch: ' + key)
    return row


def publish(store, key, **values):
    boot = os.environ.get('SCAN_PRODUCER_BOOT', '')
    data = npz(checkpoint_key=key, producer_boot=boot, **values)
    digest = sha(data)
    store.put('data_' + digest + '.npz', data)
    store.put(key + '.json', canonical(dict(key=key, producer_boot=boot, bytes=len(data), sha256=digest)))


def validated_batch(store):
    profile = json.loads(store.get('profile.json'))
    batch = profile['batch']
    sizes = (2, 4, 8, 16, 32, 64)
    if type(batch) is not int or batch not in sizes or not any(
            row['batch'] == batch and row['headroom'] is True for row in profile['rows']):
        raise ValueError('Invalid saved batch profile')
    return batch


def checkpoint(store, key, ids, labels, heads, compute, point_count=None):
    saved = (store.folder / (key + '.json')).is_file()
    row = read_block(store, key) if saved else compute()
    validate_result(key, row, ids, labels, heads, point_count)
    if not saved:
        publish(store, key, **row)
    ack_root = os.environ.get('SCAN_HOST_ACK_DIR')
    if ack_root:
        digest = json.loads(store.get(key + '.json'))['sha256']
        ack = Path(ack_root) / (key + '_' + digest + '.ok')
        restored = Path(ack_root) / 'restored.json'
        print('CHECKPOINT_READY', key, digest, flush=True)
        while not ack.is_file():
            previous = json.loads(restored.read_bytes()).get(key)
            if previous is not None:
                if previous != digest:
                    raise ValueError('Drive block differs from the verified host copy: '+key)
                break
            if time.time() >= float(os.environ['SCAN_DEADLINE']):
                raise TimeoutError('Host readback pending: ' + key)
            time.sleep(.25)
    if not saved:
        print('CHECKPOINT', key, len(ids), flush=True)
    return row


def validate_result(key, row, ids, labels, heads, point_count=None):
    check_ids(row, ids, labels)
    for h in heads:
        logits = np.asarray(row[h])
        if logits.shape != (len(ids), len(MODES), 15) or not np.isfinite(logits).all():
            raise ValueError('Invalid saved logits: ' + key)
    if point_count is not None:
        for name in ('frame', 'repaired'):
            points = np.asarray(row[name])
            if points.shape != (len(ids), point_count, 3) or not np.isfinite(points).all():
                raise ValueError('Invalid saved geometry: ' + key)


def blocks(batch):
    for kind in KINDS:
        for start in range(0, N, batch):
            yield kind, np.arange(start, min(start + batch, N))


def checked_logits(value, size):
    value = np.asarray(value)
    if value.shape != (size, 15) or not np.isfinite(value).all():
        raise ValueError('Expected one finite score per ScanObjectNN class')
    return value


def seeded_read(fn, seed):
    import torch
    with torch.inference_mode(), torch.random.fork_rng(devices=[0]):
        torch.manual_seed(seed)
        return fn().detach().cpu().numpy()


def xyz_dataset(adapt, raw, labels, kind):
    # Use the verbatim author item transform, including its duplicate mask and indices.
    class ScanItems(adapt.ModelNet40C):
        def __init__(self):
            self.pc_list, self.label_list, self.corruption = raw, labels, kind
            self.rotate, self.jitter, self.random_rotation, self.subsample = True, False, False, 2048
    return ScanItems()


def repair(args, spec, labels, directory, store):
    import torch
    from torch.utils.data._utils.collate import default_collate
    from scripts.setup_cloudfixer_point2vec_colab import load_scan_head, runtime_identity, SCAN_CHECKPOINT
    from cloudfixer_diffusion import verify_gamma

    os.chdir(args.official)
    sys.path.insert(0, str(args.official))
    import adapt
    from utils.pc_utils import rotate_shape_tensor, scale_to_unit_cube_torch

    runtime = runtime_identity(SCAN_CHECKPOINT)
    head = load_scan_head(args.assets / 'checkpoints' / spec['point2vec_filename'])
    options = SimpleNamespace(**CF_OPTIONS)
    prior = adapt.get_model(SimpleNamespace(model='transformer', probabilistic_model='diffusion',
        diffusion_steps=500, diffusion_noise_schedule='polynomial_2', diffusion_noise_precision=1e-5,
        diffusion_loss_type='l2'), torch.device('cuda'))
    expected_gamma = prior.gamma.gamma.detach().clone()
    state = torch.load(args.assets/'checkpoints/diffusion_model_transformer_modelnet40.npy',
                       map_location='cpu', weights_only=True)
    prior.load_state_dict(state, strict=True)
    verify_gamma(prior.gamma.gamma, expected_gamma)
    model = torch.nn.DataParallel(prior.cuda().eval().requires_grad_(False))
    before = [source.state_hash(m) for m in (head, model)]
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    def evaluate(kind, ids):
        k = KINDS.index(kind)
        seed = k*N + int(ids[0])
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        raw = load_points(directory, kind)
        items = xyz_dataset(adapt, raw, labels, kind)
        x, y, mask, ind = default_collate([items[int(i)] for i in ids])
        if not np.array_equal(y.numpy().reshape(-1), labels[ids]):
            raise ValueError('Input ID/label mismatch')
        x, mask, ind = x.cuda().float(), mask.cuda(), ind.cuda()
        raw_xyz = torch.as_tensor(raw[ids].copy(), device='cuda').float()
        def output_frame(points):
            return rotate_shape_tensor(scale_to_unit_cube_torch(points), 'x', np.pi/2).contiguous()
        frame = output_frame(x)
        if not torch.allclose(frame, scale_to_unit_cube_torch(raw_xyz), atol=3e-5, rtol=3e-5):
            raise ValueError('Input frame failed round-trip')
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        repaired = adapt.cloudfixer(options, model, x, mask, ind).detach()
        torch.cuda.synchronize()
        elapsed = time.monotonic()-started
        raw_prior_frame = rotate_shape_tensor(raw_xyz, 'x', -np.pi/2)
        clouds = (raw_prior_frame, x, repaired)
        logits = np.stack([checked_logits(seeded_read(lambda: head(v.contiguous()), seed+100000), len(ids))
                           for v in clouds], axis=1)
        return dict(ids=ids, labels=labels[ids], frame=frame.cpu().numpy(),
                    repaired=output_frame(repaired).cpu().numpy(), point2vec=logits,
                    seconds=elapsed, peak_bytes=torch.cuda.max_memory_allocated())
    profile_key = 'profile.json'
    if args.phase == 'profile' and (store.folder/profile_key).is_file():
        batch = validated_batch(store)
        # Preserve the partition and random draws across VMs. Check that it fits this GPU.
        for kind in ('background','upsampling'):
            evaluate(kind, np.arange(batch))
        print('RESTORED_PROFILE', batch, flush=True)
    elif args.phase == 'profile':
        free, total = torch.cuda.mem_get_info()
        profile = []
        evaluate('background', np.arange(2))
        for b in (2, 4, 8, 16, 32, 64):
            try:
                trials = [evaluate(kind, np.arange(b)) for kind in ('background','upsampling')]
                peak = max(int(row['peak_bytes']) for row in trials)
                profile.append(dict(batch=b, points_per_second=2*b/sum(r['seconds'] for r in trials),
                                    peak_bytes=peak, headroom=peak < .85*free))
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                break
        passed = [r for r in profile if r['headroom']]
        if not passed:
            raise RuntimeError('No calibration batch passed')
        chosen = max(passed, key=lambda r:r['points_per_second'])['batch']
        store.put(profile_key, canonical(dict(rows=profile, batch=chosen, free=free, total=total,
                        gpu=torch.cuda.get_device_name(), runtime=runtime)))
    else:
        batch = validated_batch(store)
        for kind, ids in blocks(batch):
            k = f'geo_{kind}_{ids[0]:04d}'
            checkpoint(store, k, ids, labels, ('point2vec',), lambda: evaluate(kind, ids),
                       point_count=load_points(directory, kind).shape[1])
    if [source.state_hash(m) for m in (head,model)] != before:
        raise RuntimeError('Frozen Point2Vec or prior state changed')


def load_points(directory, kind):
    filename = 'data_original.npy' if kind=='original' else f'data_{kind}_5.npy'
    return np.load(directory/filename, mmap_mode='r', allow_pickle=False)


def check_ids(row, ids, labels):
    if not np.array_equal(row['ids'], ids) or not np.array_equal(row['labels'], labels[ids]):
        raise ValueError('Block IDs or labels mismatch')


def source_readout(head, points, config, fps):
    import torch
    # The published Scan CurveNet squeezes away a singleton batch inside its walk.
    single_curve = config['backbone'] == 'curvenet' and len(points) == 1
    if single_curve:
        points = torch.cat((points, points))
    pos, features = source.preprocess(points, config, fps)
    scores = head(pos, features=features)
    if single_curve:
        torch.testing.assert_close(scores[0], scores[1], rtol=1e-5, atol=1e-6)
        return scores[:1]
    return scores


def four_heads(args, spec, labels, directory, store):
    import torch
    from pointnet2_ops import pointnet2_utils
    from scripts.setup_cloudfixer_multibackbone_colab import preload_head_native
    if 'L4' in torch.cuda.get_device_name(0):
        preload_head_native(args.assets.parent, 'L4')
    os.chdir(ROOT)
    configs = {}
    heads = {}
    for h in HEADS[1:]:
        config = source.resolve_config(source.parse_args(['--preview','--dataset','scanobjectnn_c',
            '--backbone',h,'--asset-root',str(args.assets),'--dataset-root',str(directory),
            '--label-path',str(directory/'label.npy'),'--result-root',str(store.folder),
            '--pointmae-checkpoint','checkpoints/scanobject_jt.pth','--pointmae-config','source_snapshot/cfgs/tta_scanobj.yaml']))
        heads[h] = source.load_classifier(config,spec)
        if source.state_hash(heads[h]) != spec['states'][h]:
            raise ValueError('Mismatch with accepted Scan head: '+h)
        configs[h] = config
    def fps(points,n):
        points=points.contiguous()
        idx=pointnet2_utils.furthest_point_sample(points,n)
        return pointnet2_utils.gather_operation(points.transpose(1,2).contiguous(),idx).transpose(1,2).contiguous()
    if args.phase == 'head_smoke':
        logits_shapes = {}
        raw = load_points(directory, 'original')[:2]
        points = torch.as_tensor(raw.copy(), device='cuda').float()
        for h in HEADS[1:]:
            with torch.inference_mode():
                value = source_readout(heads[h], points, configs[h], fps)
                checked_logits(value.cpu().numpy(), len(raw))
                if h == 'curvenet':
                    single = source_readout(heads[h], points[:1], configs[h], fps)
                    torch.testing.assert_close(single, value[:1], rtol=1e-4, atol=1e-5)
                logits_shapes[h] = list(value.shape)
        store.put('head_smoke.json', canonical(dict(shapes=logits_shapes, states=spec['states'])))
        return
    batch=validated_batch(store)
    for kind,ids in blocks(batch):
        suffix=f'{kind}_{ids[0]:04d}'
        geo=read_block(store,'geo_'+suffix)
        check_ids(geo,ids,labels)
        arrays=(load_points(directory,kind)[ids],geo['frame'],geo['repaired'])
        for i,h in enumerate(HEADS[1:]):
            def evaluate_head():
                parts=[]
                for start in range(0,len(ids),8):
                    modes=[]
                    for a in arrays:
                        v=torch.as_tensor(a[start:start+8].copy(),device='cuda').float()
                        def classify():
                            return source_readout(heads[h], v, configs[h], fps)
                        modes.append(checked_logits(seeded_read(classify,100000+int(ids[start])+i*N),len(v)))
                    parts.append(np.stack(modes,axis=1))
                return {'ids': ids, 'labels': labels[ids], h: np.concatenate(parts)}
            checkpoint(store, h+'_'+suffix, ids, labels, (h,), evaluate_head)
    if any(source.state_hash(heads[h])!=spec['states'][h] for h in heads):
        raise ValueError('Frozen head changed')


def report(store,labels):
    batch=json.loads(store.get('profile.json'))['batch']
    rows=[]
    counts={}
    for kind,ids in blocks(batch):
        suffix=f'{kind}_{ids[0]:04d}'
        individual = [(h+'_', (h,)) for h in HEADS[1:]]
        if (store.folder/('heads_'+suffix+'.json')).is_file():
            individual = [('heads_', HEADS[1:])]
        for key,heads in [('geo_', HEADS[:1]), *individual]:
            record=read_block(store,key+suffix)
            check_ids(record,ids,labels)
            for h in heads:
                if record[h].shape!=(len(ids),3,15):
                    raise ValueError('Expected three readouts of 15 classes')
                for j,mode in enumerate(MODES):
                    logits=checked_logits(record[h][:,j],len(ids))
                    a=counts.setdefault((kind,h,mode),[0,0])
                    a[0]+=int((logits.argmax(1)==labels[ids]).sum())
                    a[1]+=len(ids)
    for (k,h,mode),(correct,total) in counts.items():
        if total!=N: raise ValueError('Incomplete corruption coverage')
        rows.append(dict(corruption=k,backbone=h,method=mode,correct=correct,total=total,accuracy=correct/total))
    sums=[]
    for h in HEADS:
        for mode in MODES:
            a=[r['correct'] for r in rows if r['backbone']==h and r['method']==mode and r['corruption']!='original']
            if len(a)!=15: raise ValueError('Incomplete all-15 result')
            sums.append(dict(backbone=h,method=mode,correct=sum(a),total=15*N,accuracy=sum(a)/(15*N)))
    for fname,table in [('per_corruption.csv',rows),('summary.csv',sums)]:
        buf=io.StringIO()
        writer=csv.DictWriter(buf,fieldnames=table[0])
        writer.writeheader()
        writer.writerows(table)
        store.put(fname,buf.getvalue().encode())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('profile','geometry','head_smoke','heads','report'))
    for arg in ('assets','official','output'):
        parser.add_argument('--'+arg,type=Path,required=True)
    args=parser.parse_args()
    args.assets,args.official,args.output=(p.resolve() for p in (args.assets,args.official,args.output))
    if not os.path.ismount('/content/drive') or args.output.parent!=Path('/content/drive/MyDrive/thesis/result/scanobjectnn_c/cloudfixer_plain'):
        raise ValueError('Expected the owned Drive result directory')
    spec=json.loads((args.assets/'manifest.json').read_text())
    if spec['fulltest_manifest_sha256']!=MANIFEST or spec['datasets']['scanobjectnn_c']['n_examples']!=N:
        raise ValueError('ScanObjectNN-C provenance mismatch')
    for name,expected in spec['files'].items():
        source.verify_identity(args.assets/name,expected)
    directory=args.assets/'datasets/scanobjectnn_c'
    labels=np.load(directory/'label.npy',allow_pickle=False)
    if labels.shape!=(N,) or set(labels.tolist())!=set(range(15)): raise ValueError('Expected 581 Scan labels')
    store=MountStore(args.output)
    store.put('config.json',canonical(dict(manifest_sha256=source.file_identity(args.assets/'manifest.json')['sha256'],
              runner_sha256=source.file_identity(Path(__file__))['sha256'],options=CF_OPTIONS,
              dataset='scanobjectnn_c',split='main_split',severity=5,heads=HEADS,methods=MODES,checkpoint_schema=2,
              seed=0,block_seed='condition index times 581 plus first ID; classifier RNG forked')))
    if args.phase != 'report':
        import torch
        boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        os.environ['SCAN_PRODUCER_BOOT'] = boot
        store.put('runtime_'+boot+'_'+args.phase+'.json', canonical(dict(
                  boot=boot, gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                  cuda=torch.version.cuda, phase=args.phase)))
    if args.phase in ('head_smoke','heads'): four_heads(args,spec,labels,directory,store)
    elif args.phase=='report': report(store,labels)
    else: repair(args,spec,labels,directory,store)


if __name__=='__main__':
    main()
