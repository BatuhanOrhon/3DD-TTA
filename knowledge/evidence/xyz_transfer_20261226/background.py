"""Check paired rows and prediction concentration on the fixed ShapeNet subset."""
from pathlib import Path
import sys
import numpy as np
from scipy.spatial import cKDTree
from .report import SHAPE_IDS, validate, csv_text


def center(x):
    span=np.ptp(x,axis=1).max(axis=1)
    assert np.all(span>0)
    return (x-(x.max(1,keepdims=True)+x.min(1,keepdims=True))*.5)/span[:,None,None]


def audit(folder,data):
    with np.load(folder/'background.npz') as b:
        y=np.load(data/'label.npy',allow_pickle=False).ravel()[SHAPE_IDS]
        validate('shapenet','background',b,SHAPE_IDS,y)
        def get(name):
            return np.load(data/('data_'+name+'.npy'),mmap_mode='r',allow_pickle=False)[SHAPE_IDS]
        clean,bg=get('original'),get('background_5')
        assert clean.shape==(64,2048,3) and bg.shape==(64,2150,3)
        # Ignore point order. Compare the first 2,048 points after removing a global shift and scale.
        d=[]
        for a,c in zip(center(clean),center(bg[:,:2048])):
            d.append(max(cKDTree(a).query(c)[0].max(),cKDTree(c).query(a)[0].max()))
        assert max(d)<1e-5
        out=[]
        for method,z in zip(b['methods'],b['logits'].transpose(1,0,2)):
            pred=z.argmax(1)
            freq=np.bincount(pred,minlength=55)
            top=freq.argmax()
            out.append(dict(method=method,n=len(y),correct=int((y==pred).sum()),classes=int((freq>0).sum()),
                           mode=int(top),mode_count=int(freq[top]),actual_mode_count=int((y==top).sum()),
                           predicts_42=int(freq[42]),max_bidirectional_nn=max(d)))
        return csv_text(out)


if __name__=='__main__':print(audit(*map(Path,sys.argv[1:])),end='')
