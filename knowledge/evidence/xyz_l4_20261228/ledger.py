"""Roll up only fully verified L4 archives. A shared prediction costs no second forward pass."""
import csv
import json
from io import StringIO

from .audit import ROOT
from .verify import PREP, sha


def ledger():
    rows=[]
    for path in sorted(ROOT.glob('202*_xyz_*.json')):
        m=json.loads(path.read_bytes())
        if m['status']!='complete':
            continue
        f=PREP/m['archive']
        assert m['rid']==path.stem and m['drive'].endswith('/'+path.stem+'/'+f.name)
        assert f.stat().st_size==m['bytes'] and sha(f)==m['sha256']
        blocks=inputs=decisions=physical=calls=0
        for ds,d in m['domains'].items():
            for k,h in d['hashes'].items():
                assert sha(PREP/path.stem/ds/(k+'.npz'))==h
            blocks+=len(d['hashes'])
            inputs+=d['n']
            decisions+=d['n']*len(d['methods'])
            physical+=sum(c['physical'] for c in d['costs'].values())
            calls+=sum(c['calls'] for c in d['costs'].values())
        assert 0<physical<=decisions and blocks>0 and calls>0
        seconds=m['finished']-m['started']
        assert 0<seconds and m['finished']<=m['cutoff']
        rows.append(dict(run_id=m['rid'],mode=m['mode'],severity=m['severity'],git=m['local_head'],
                         elapsed_seconds=round(seconds,2),estimated_cu=round(seconds*2.73/3600,4),
                         blocks=blocks,inputs=inputs,decisions=decisions,physical=physical,
                         xyz_calls=0 if m['mode']=='lion' else calls,lion_calls=calls if m['mode']=='lion' else 0,
                         source=m['source'],phase=m['phase'],archive=m['archive'],bytes=m['bytes'],sha256=m['sha256']))
    return rows


if __name__=='__main__':
    assert __debug__
    rows=ledger()
    print(len(rows),{k:round(sum(r[k] for r in rows),2) for k in list(rows[0])[4:12]})
    f=StringIO()
    writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    dest=ROOT/'runs.csv'
    if not dest.exists():
        with dest.open('x') as out:
            out.write(f.getvalue())
    assert dest.read_text()==f.getvalue()
