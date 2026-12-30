"""Observe the unmodified CloudFixer function loaded from the pinned author source."""
from __future__ import annotations

from hashlib import sha256
import inspect
import sys
from types import SimpleNamespace

import torch


def check_rotation(rot: torch.Tensor) -> None:
    if rot.shape[-2:] != (3,3) or not torch.isfinite(rot).all():
        raise ValueError('Invalid rotation matrix')
    eye = torch.eye(3, device=rot.device, dtype=rot.dtype).expand_as(rot)
    torch.testing.assert_close(rot.transpose(-1,-2) @ rot, eye, rtol=0., atol=1.e-5)
    torch.testing.assert_close(torch.linalg.det(rot), torch.ones_like(rot[...,0,0]), rtol=0., atol=1.e-5)


def capture(function, model, options: dict, y: torch.Tensor, mask: torch.Tensor,
            idx: torch.Tensor) -> tuple:
    """Record the step after Adamax, and the recomputed rotation at function return."""
    if sys.gettrace() is not None:
        raise RuntimeError('An active debugger would conflict with the diagnostic trace')
    if y.shape[0] != 1 or options['n_update'] != 30 or options['vote'] != 1:
        raise ValueError('Expected the registered B1 CF30 protocol')
    target = inspect.unwrap(function)
    lines, start = inspect.getsourcelines(target)
    before, = (i for i,line in enumerate(lines,start) if line.strip() == 'loss.backward()')
    after, = (i for i,line in enumerate(lines,start) if line.strip() == 'scheduler.step()')
    data = {}

    def save(key, tensor):
        if key in data or not torch.isfinite(tensor).all():
            raise ValueError(f'Duplicate or nonfinite {key}')
        data[key] = tensor.detach().cpu().clone()

    def record(frame, event, arg):
        if event == 'return' and arg is not None:
            save('R',frame.f_locals['rot'])
            save('delta',frame.f_locals['delta'])
            save('final',arg)
        if event != 'line' or frame.f_lineno not in (before, after):
            return record
        local = frame.f_locals
        key = f"{local['iter']:02d}/"
        if frame.f_lineno == before:
            if local['iter'] == 0:
                save('weight', local['weight'])
            for field in ('t','eps','rot','x_trans','x_trans_t','x_trans_est'):
                save(key+field,local[field])
            if y.is_cuda:
                # The native Chamfer op saves its actual nearest indices for backward.
                _, _, forward, reverse = local['dist1'].grad_fn.saved_tensors
            else:
                distances = torch.cdist(local['x_trans'].detach(),local['x_trans_est'],
                                        compute_mode='donot_use_mm_for_euclid_dist').square()
                forward, reverse = distances.argmin(2), distances.argmin(1)
            save(key+'forward',forward)
            save(key+'reverse',reverse)
            for field in ('dist1','dist2','matching','norm','loss'):
                save(key+field,local[field])
            if y.is_cuda:
                local['x_trans'].register_hook(lambda grad: save(key+'chamfer_grad',grad))
        else:
            for field in ('rotation','delta'):
                var = local[field]
                save(key+field+'_grad',var.grad)
                for moment in ('exp_avg','exp_inf','step'):
                    save(key+field+'_'+moment,local['optim'].state[var][moment])
                save(key+field,var)
        return record

    def dispatch(frame, event, arg):
        if frame.f_code is target.__code__:
            return record

    for name, value in [('y', y),('mask', mask),('idx', idx),('cpu_rng', torch.get_rng_state())]:
        save(name, value)
    if y.is_cuda:
        save('cuda_rng',torch.cuda.get_rng_state(y.device))
    try:
        sys.settrace(dispatch)
        result = function(SimpleNamespace(**options), model, y, mask[...,None].float(), idx).detach()
    finally:
        sys.settrace(None)
    if sum(k.endswith('/loss') for k in data) != 30 or int(data['29/rotation_step']) != 30:
        raise ValueError('Incomplete CF30 trace')
    check_rotation(data['R'])
    rebuilt = (y+data['delta'].to(y)) @ data['R'].to(y)
    torch.testing.assert_close(result, rebuilt, atol=0, rtol=0)
    return result, data


def compare(left: dict, right: dict) -> list:
    if list(left) != list(right):
        raise ValueError('Different trace fields or ordering')
    rows = []
    for field, a in left.items():
        b = right[field]
        if a.shape != b.shape or a.dtype != b.dtype:
            raise ValueError(f'Misaligned {field}')
        rows.append(dict(field=field, first_sha256=sha256(a.numpy().tobytes()).hexdigest(),
                         second_sha256=sha256(b.numpy().tobytes()).hexdigest(),
                         max_abs=float((a.double()-b.double()).abs().max())))
    return rows
