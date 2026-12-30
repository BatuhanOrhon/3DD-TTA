"""Verify all native timesteps, probes and actual calls on one synthetic CPU input."""
import torch
from unittest.mock import patch

from .audit import BASE, csv_text, save, sha
from .sampling import path, probe, x


def check() -> None:
    torch.set_num_threads(2)
    source = BASE/'inputs.zip'
    assert sha(source) == x.INPUT
    archive, spec = x.scan_archive(source)
    with archive:
        model = x.author_prior(BASE/'unpacked/official',archive,spec,'cpu')
    assert x.source.model_hash(model) == x.source.AUTHOR_STATES['prior']
    y = torch.randn(1,64,3,generator=torch.Generator().manual_seed(20261228))
    mask = (torch.arange(64)<51)[None]
    noise = torch.zeros_like(y)
    rows = []
    for start in (40,60):
        for steps in (4,7,8,9):
            with patch.object(model,'phi',wraps=model.phi) as forward:
                out, normal = path(model,y,mask,noise,start,steps)
                assert forward.call_count==normal['actual_calls']==steps+1
                forward.reset_mock()
                v, first = probe(model,y,mask)
                other, shared = path(model,y,mask,noise,start,steps,first=first)
                assert forward.call_count==shared['actual_calls']==steps+1+(start!=60)
                assert torch.equal(out,other)
                rows.append(dict(start=start, steps=steps, grid=normal['indices'], probes=normal['candidate_indices'],
                                 calls=normal['actual_calls'], with_probe=forward.call_count,
                                 shared=shared['probe_shared'], max_abs=float((out-other).abs().max())))
                if steps==4:
                    merged, _ = path(model,y,mask,noise,start,steps,merge_guidance=True)
                    assert torch.isfinite(merged).all()
    save('schedules.csv',csv_text(rows))
    print('Verified all native grids on the frozen CPU prior')


if __name__=='__main__':
    assert __debug__
    check()
