"""Re-create the exact 120 clean training IDs per domain for latent calibration."""
import json
from pathlib import Path
import sys
import numpy as np

from knowledge.evidence.xyz_pairs_20261227.calibrate import cohort
from knowledge.evidence.xyz_pairs_20261227.worker import REF, REFERENCE
from knowledge.evidence.xyz_joint_classify_20261226.worker import digest


def prepare(folder,dest,paths):
    assert digest(REF)==REFERENCE
    ref = json.loads(REF.read_bytes())
    arrays = {}
    for ds,file in zip(('modelnet','scan'),paths):
        meta = json.loads((folder/(ds+'_split.json')).read_bytes())
        ids,clouds,good = cohort(file,meta)
        assert ids.tolist()==ref[ds]['ids'] and good==ref[ds]['usable']
        assert not set(ids).intersection(meta['development']+meta['reserved'])
        arrays[ds+'_ids'] = ids
        arrays[ds] = clouds[:,:1024]
    with dest.open('xb') as f:
        np.savez_compressed(f,**arrays)
    with np.load(dest,allow_pickle=False) as f:
        for k,a in arrays.items():
            np.testing.assert_array_equal(f[k],a)
    print('CALIBRATION_ROWS',dest,digest(dest))


if __name__=='__main__':
    prepare(Path(sys.argv[1]),Path(sys.argv[2]),map(Path,sys.argv[3:]))
