"""Training geometry sensitivity under the fixed thresholds. No model and no test IDs."""
import csv
from io import StringIO
from pathlib import Path
import sys
from unittest.mock import patch
from . import geometry_check as g
from .rules import RULE


def sweep(dg,shape):
    rows=[]
    for k in (1,2,4,6,8,12,16,24,32):
        with patch.dict(RULE,k=k):
            result=g.check(dg,shape)
        if k==8:
            assert result==Path(__file__).with_name('geometry.csv').read_text()
        for row in csv.DictReader(StringIO(result)):
            rows.append(dict(k=k,**row))
    assert RULE['k']==8
    return g.csv_text(rows)


if __name__=='__main__':print(sweep(*map(Path,sys.argv[1:])),end='')
