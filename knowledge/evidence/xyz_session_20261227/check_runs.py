"""Recheck completed T4 archives and physically executed inference counts."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def run(files):
    rows = []
    owner = set()
    for f in files:
        r = json.loads(f.read_bytes())
        owner.add((r['boot'],r['endpoint'],r['session']))
        assert r['execution_status']=='complete' and r['study']==f.relative_to(ROOT).parts[0]
        work = Path('result/preparation')/r['study']
        archive = work/r['archive']
        root = work/r['rid']
        assert archive.stat().st_size==r['bytes'] and sha256(archive.read_bytes()).hexdigest()==r['sha256']
        assert r['drive'].endswith('/'+r['study']+'/'+r['rid']+'/'+archive.name)
        count = xyz = lion = extra = 0
        with ZipFile(archive) as z:
            assert len(set(z.namelist()))==len(z.namelist()) and z.testzip() is None
            assert sha256(z.read('source.zip')).hexdigest()==r['source']
            assert sha256(z.read('phase.py')).hexdigest()==r['phase']
            if 'manifest' in r:
                extra = r['calls']
            else:
                for ds,d in r.get('domains',r['datasets']).items():
                    blocks = sorted((root/ds).glob('*.npz'))
                    assert len(blocks)==16 and set(json.loads(z.read(ds+'/config.json'))['kinds'])=={p.stem for p in blocks}
                    decisions = queries = 0
                    for file in blocks:
                        assert z.read(ds+'/'+file.name)==file.read_bytes()
                        with np.load(file,allow_pickle=False) as b:
                            assert np.isfinite(b['logits']).all() and b['calls'].shape==b['logits'].shape[:2]
                            decisions += b['calls'].size
                            if 'executed' in b.files:
                                p,decoder,head = b['executed'].sum(0)
                                assert decoder==head==b['calls'].size
                                queries += int(p)
                            else:
                                queries += int(b['calls'].sum())
                    assert decisions==d['decisions']
                    count += decisions
                    if 'actual_prior_decoder_head' in d:
                        assert d['actual_prior_decoder_head']==[queries,decisions,decisions]
                        lion += queries
                    else:
                        assert d['calls']==queries
                        xyz += queries
                    extra += d.get('extra_denoiser_calls_known_angles',0)
                extra += r.get('parity_calls',0)
        rows.append(dict(run_id=r['rid'],study=r['study'],git=r['local_head'],elapsed_seconds=r['elapsed_seconds'],
                         decisions=count,xyz_calls=xyz,lion_local_prior_calls=lion,
                         extra_xyz_calls=extra,archive=r['archive'],bytes=r['bytes'],sha256=r['sha256']))
    assert len(owner)==1 and len(rows)==len({r['run_id'] for r in rows})
    writer=csv.DictWriter(sys.stdout,fieldnames=rows[0],lineterminator='\n')
    writer.writeheader()
    writer.writerows(sorted(rows,key=lambda r:r['run_id']))


if __name__=='__main__':
    run([Path(p).resolve() for p in sys.argv[1:]])
