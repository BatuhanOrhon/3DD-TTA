"""Validate the private job's running decision stream. Never replace a saved block."""
import base64
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

from cloudfixer_store import canonical, sha, unit_key
from knowledge.evidence.lion_paper_20261226.n8_20261230.pack import SH, read


def unpack(record, spec):
    unit = record["unit"]
    card, offset = unit["card"], unit["offset"]
    assert card in (0, 1) and offset >= 0 and offset % 8 == 0
    assert unit["condition"] in spec["kinds"]
    starts = np.arange(card*16 + offset*32, min(card*16 + (offset+8)*32, spec["n"]), 32)
    assert starts[0] == record["start"]
    ids = np.concatenate([np.arange(s, min(s+16, spec["n"])) for s in starts])
    assert len(ids) == record["n"]
    data = base64.b64decode(record["pred"], validate=True)
    pred = np.frombuffer(data, dtype="u1").reshape(len(ids), 3 if unit["dataset"] == SH else 1)
    assert pred.max() < spec["heads"][0]["num_classes"]
    return ids, pred


def collect(folder, text):
    reg = read(folder / "registration.json")
    dest = folder / "checkpoints"
    dest.mkdir(exist_ok=True)
    for digest, line in re.findall(r'SAVED ([a-f0-9]{64}) (\{[^\n]*?\}\})', text):
        if sha(line.encode()) != digest:
            continue  # A split stream line can be repaired by the final log or receipt.
        item = json.loads(line)
        assert canonical(item) == line.encode()
        u = item["unit"]
        ids, _ = unpack(item, reg["panel"][u["dataset"]])
        p = dest / unit_key(u)
        if p.exists():
            assert p.read_bytes() == line.encode()
        else:
            tmp = p.with_suffix(".tmp")
            tmp.write_bytes(line.encode())
            tmp.rename(p)
            print(u["dataset"], u["condition"], u["card"], u["offset"], len(ids), flush=True)


def follow(folder):
    log = folder / "live1.log"
    monitor = folder / "monitor1.log"
    size = 0
    while True:
        if log.exists() and log.stat().st_size != size:
            size = log.stat().st_size
            collect(folder, log.read_text(errors="ignore"))
        if monitor.exists() and "stopped" in monitor.read_text():
            break
        time.sleep(30)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    follow(Path(sys.argv[1]))
