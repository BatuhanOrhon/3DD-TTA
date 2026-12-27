"""CUDA stream markers for the separate diagnostic pass only."""

import itertools
from contextlib import contextmanager

import numpy as np

STAGES = ("prior", "scd", "backward", "update")
events = None


def mark(name):
    if events is not None:
        import torch

        event = torch.cuda.Event(enable_timing=True)
        event.record()
        events.append((name, event))


@contextmanager
def record():
    global events
    assert events is None
    events = []
    try:
        yield events
    finally:
        events = None


def elapsed(log, steps, backward):
    durations = []
    for i in range(steps):
        names = ["prior", "end", "scd"]
        if backward:
            names.append("backward")
        names.extend(["update", "end"])
        line = log[i * len(names) : (i + 1) * len(names)]
        assert [k for k, _ in line] == names
        ms = {
            a: u.elapsed_time(v)
            for (a, u), (_, v) in itertools.pairwise(line)
            if a != "end"
        }
        durations.append([ms.get(s, 0.0) for s in STAGES])
    d = np.asarray(durations)
    assert len(log) == steps * len(names) and np.isfinite(d).all() and (d >= 0).all()
    assert (d[:, 0] > 0).all() and ((d[:, 2] > 0) == backward).all()
    return d
