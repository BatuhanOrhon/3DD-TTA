"""Matched per-object timings and decision checks. No optimization on labels."""
import csv
import io
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np

METHODS = ('CF30_native', 'XYZ_PM', 'XYZ_t0', 'LION_G', 'conditional')


def validate(row, nclasses=15):
    trials = row['trials']
    if len(trials) != len(METHODS) or set(trials) != set(METHODS):
        raise ValueError('Missing method')
    if any(not 0 <= t['pred'] < nclasses or not 0 < t['ms'] < np.inf or
           not t['peak'] > 0 for t in trials.values()) or not 0 <= row['label'] < nclasses:
        raise ValueError('Bad timing or class')
    lazy = trials['conditional']
    src, last, g = lazy['source'], trials['XYZ_t0']['pred'], trials['LION_G']['pred']
    if (not 0 <= src < nclasses or lazy['called'] != (src != last) or
            lazy['pred'] != (src if src == g else last) or last != lazy['terminal'] or
            (lazy['called'] and lazy['lion'] != g)):
        raise ValueError('Conditional replay mismatch')


def tables(rows, kinds, ids, nclasses=15):
    if len(set(ids)) != len(ids) or kinds[0] != 'original' or len(set(kinds)) != 16:
        raise ValueError('Invalid panel')
    if [(v['kind'], v['id']) for v in rows] != [(k,i) for k in kinds for i in ids]:
        raise ValueError('Rows not paired')
    for r in rows:
        validate(r, nclasses)
    def table(groups):
        f = io.StringIO()
        w = csv.writer(f, lineterminator='\n')
        w.writerow('group,method,n,correct,accuracy_pct,mean_ms,median_ms,p95_ms,speedup,lion_calls'.split(','))
        for group, names in groups.items():
            part = [r for r in rows if r['kind'] in names]
            base = np.mean([r['trials']['CF30_native']['ms'] for r in part])
            for m in METHODS:
                x = [r['trials'][m] for r in part]
                t = np.array([r['ms'] for r in x])
                correct = sum(r['label'] == r['trials'][m]['pred'] for r in part)
                values = [100*correct/len(x), t.mean(), np.median(t), np.quantile(t,.95), base/t.mean()]
                w.writerow([group,m,len(x),correct,*[f'{v:.6f}' for v in values],sum(r.get('called',False) for r in x)])
        return f.getvalue()
    return table(dict(clean=kinds[:1],all15=kinds[1:])), table({k:[k] for k in kinds})


def run(dest, boot, cutoff, meta):
    import torch
    from knowledge.evidence.scan_preserve_20261220 import control, latency
    from knowledge.evidence.scan_mean_20261220 import paths, study as s
    core = s.e.run
    guard = lambda: core.guard(boot, cutoff)
    guard()
    mn = meta.get('modelnet')
    if mn:
        assert s.g.report.file_sha(dest/'sample.zip') == meta['data'] == mn['archive']
        with np.load(dest/'sample.zip',allow_pickle=False) as bundle:
            data = dict(bundle)
        assert list(s.KINDS) == mn['conditions'] and data['ids'].tolist() == mn['ids']
        assert data['labels'].tolist() == mn['labels'] and len(set(mn['labels'])) == 16
    else:
        panel, data = s.inputs(core.ROOT/'sample.zip')
        assert panel['archive'] == meta['data']
    core.initialize(boot,cutoff,None)
    xyz, heads = core.DATA[:2]
    assets = paths.p.prepare(xyz)
    assert s.HEADS[1] == 'dgcnn' and paths.p.states(assets,heads) == meta['states']
    if mn:
        from scripts import eval_multibackbone_source as classifier
        from pointnet2_ops import pointnet2_utils
        folder = Path(__file__).parent/'modelnet'
        manifest = json.loads((folder/'confirm_dgcnn.json').read_bytes())
        cfg = dict(manifest['config'],asset_root=str(folder))
        model = classifier.load_classifier(cfg,manifest)
        assert classifier.state_hash(model) == manifest['state'] == meta['model_state']

        def fps(points, count):
            idx = pointnet2_utils.furthest_point_sample(points.contiguous(), count)
            return pointnet2_utils.gather_operation(points.transpose(1,2).contiguous(), idx).transpose(1,2).contiguous()

        nclasses, stride, dataset = 40, 9840, mn['dataset']
    else:
        model = heads[1]
        nclasses, stride, dataset = 15, 2309, 'ScanObjectNN_OBJ_BG_train'
    cf = control.pilot.cloudfixer(), torch.nn.DataParallel(xyz[0]), SimpleNamespace(**control.pilot.CF_OPTIONS)
    free,total = torch.cuda.mem_get_info()
    assert free > .2*total
    print('LOADED', free,total,flush=True)
    unit = xyz[2]['scale_to_unit_cube_torch']
    kinds = list(s.KINDS)
    indices = list(range(16)) if mn else np.random.default_rng(20261222).choice(s.N,16,replace=False).tolist()
    ids = data['ids'][indices].tolist()
    rng = np.random.default_rng(20261223)
    config = dict(meta, conditions=kinds, ids=ids, index=indices, labels=data['labels'][indices].tolist(),
                  dataset=dataset, seed=0, batch=1, severity=5, keys=f'{stride}*kind + row',
                  order_seed=20261223, model='dgcnn', cf=control.pilot.CF_OPTIONS, headroom=free/total,
                  policy=control.pilot.POLICY, methods=METHODS, pm=[20,10,0], pose=50,
                  extra_noise=0, posterior='mu_z then conditional mu_h', use_ema=False,
                  backend=core.ENVIRONMENT)
    def save(name, obj):
        p = dest/name
        with p.open('x') as f:
            f.write(obj if isinstance(obj,str) else json.dumps(obj,allow_nan=False))
    save('config.json',config)

    @torch.no_grad()
    def trial(kind, j, method):
        n = data[kind].shape[1]
        raw, y = data[kind][j:j+1], data['labels'][j:j+1]
        key = kinds.index(kind)*stride+int(data['ids'][j])
        def read(q, native=False):
            if not native:
                q = latency.align(q,n,unit)
            if mn:
                points, features = classifier.preprocess(q.contiguous(),cfg,fps)
                logits = model(points,features=features).cpu().numpy()
            else:
                logits = model(q.transpose(1,2).contiguous()).cpu().numpy()
            if logits.shape != (len(q),nclasses) or not np.isfinite(logits).all():
                raise ValueError('Invalid DGCNN output')
            return int(s.g.probabilities(logits).mean(0).argmax())
        def lion():
            return read(latency.lion_g(assets,raw,key))
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        record = {}
        if method == 'CF30_native':
            pred = read(latency.cloudfixer(xyz,cf,raw,y,kind,0,key),native=True)
        elif method == 'LION_G':
            pred = lion()
            record.update(called=True)
        else:
            views, pose = paths.p.xyz_path(xyz,raw,y,kind,0,key)
            pred = read(views if method == 'XYZ_PM' else views[-1:])
            record.update(pose=bool(pose))
            if method == 'conditional':
                src = read(torch.from_numpy(raw).cuda())
                g = lion() if src != pred else None
                record.update(source=src, terminal=pred, called=src != pred, lion=g)
                if src == g:
                    pred = src
        torch.cuda.synchronize()
        return dict(record,pred=pred,ms=(time.perf_counter()-start)*1000,peak=torch.cuda.max_memory_allocated())

    rows = []
    with paths.stable_ops():
        for k in ['upsampling', *kinds]:
            guard()
            warm = {m:trial(k,indices[0],m) for m in METHODS}
            assert torch.cuda.mem_get_info()[0] > total*.2
            if not rows and k=='upsampling':
                save('warmup.json',warm)
                print('WARM_READY', list(warm),flush=True)
                continue
            block = []
            for ix,j in enumerate(indices):
                guard()
                results = {METHODS[i]:trial(k,j,METHODS[i]) for i in rng.permutation(len(METHODS))}
                row = dict(kind=k,id=ids[ix],label=int(data['labels'][j]),trials=results)
                if ix==0:
                    row['cf_repeat']=warm['CF30_native']
                validate(row,nclasses)
                block.append(row)
                if ix % 4 == 3:
                    print('TIMED',k,ix+1,flush=True)
            assert paths.p.states(assets,heads)==meta['states'] and torch.cuda.mem_get_info()[0] > total*.2
            if mn:
                assert classifier.state_hash(model) == manifest['state']
            save(k+'.json',block)
            rows.extend(block)
            print('SEALED',k,len(rows),flush=True)
    for name,body in zip(('summary.csv','per_corruption.csv'),tables(rows,kinds,ids,nclasses)):
        save(name,body)
    print('B1_VERIFIED',len(rows),flush=True)


if __name__=='__main__':
    from knowledge.evidence.scan_preserve_20261220.run import protocol
    d = Path(sys.argv[1])
    info = json.loads((d/'plan.json').read_bytes())
    with protocol():
        run(d,info['boot'],info['cutoff'],info)
