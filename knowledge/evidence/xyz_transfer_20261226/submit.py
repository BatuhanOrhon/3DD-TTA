"""Prepare an immutable CLI cell using the joint study's transfer and receipt checks."""
from datetime import datetime,timezone
from pathlib import Path
from hashlib import sha256
import argparse,json
from .pack import REV,BASE
from knowledge.evidence.xyz_joint_classify_20261226.submit import build


def prepare(folder,archive,datasets,pca_check=False,pm=False):
    assert datasets in (['modelnet','scan'],['scan'],['modelnet'],['shapenet'])
    config=json.loads((BASE/'transfer.json').read_bytes())
    if datasets==['shapenet']:
        config.update(parts=[],inputs='6b7dbd83f57ec1b170df8542e054b1bde213c4a490256c66446e6c56b795a933')
    code=sha256((folder/archive).read_bytes()).hexdigest()
    assert Path(archive).name==archive and archive.startswith('xyz_'+code[:16])
    config.update(upload=archive,source=code,study='xyz_transfer_20261226',integration=REV)
    rid=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_xyz_'+datasets[0]
    if pca_check or pm:
        assert datasets==['shapenet']
        config['pca_check']=True
        if pm:config['pm']=True
        rid+='_pm' if pm else '_pca'
    build(folder,rid,config,datasets)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('archive')
    p.add_argument('datasets',nargs='+')
    p.add_argument('--pca-check',action='store_true')
    p.add_argument('--pm',action='store_true')
    a=p.parse_args()
    prepare(a.folder,a.archive,a.datasets,a.pca_check,a.pm)
