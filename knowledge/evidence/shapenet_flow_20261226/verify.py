"""Recount the Gaussian row-0 CPU smoke. Optional third path tests --drive-zip."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def check(root):
    config = json.loads((root / "config.json").read_text())
    assert config["run_id"] == root.name and config["execution_status"] == "complete"
    assert config["status"] == "partial" and config["device"] == "cpu"
    assert (config["corruption"], config["severity"], config["seed"]) == ("gaussian", 5, 0)
    assert "Frozen states unchanged" in (root / "stdout.log").read_text()
    row = json.loads((root / "rows.jsonl").read_text())
    assert (row["id"], row["key"], row["xyz"]["denoiser_calls"]) == (0, 20522, 9)
    assert row["xyz"]["candidate_indices"] == [20, 10, 0] and row["pose"]["index"] == 50
    with np.load(root / "predictions.npz", allow_pickle=False) as data:
        assert data["ids"].tolist() == [0] and data["labels"].tolist() == [14]
        assert data["methods"].tolist() == ["source", "aligned", "CF9", "CF30", "XYZ_t0", "XYZ_PM"]
        assert data["views"].tolist() == [*data["methods"][:4], "XYZ20", "XYZ10", "XYZ0"]
        logits = data["logits"][0]
        assert logits.shape == (7, 55) and logits.dtype == np.float32 and np.isfinite(logits).all()
        assert len(np.unique(logits[2:], axis=0)) == 5
        late = logits[4:].astype(np.float64)
        prob = np.exp(late - np.logaddexp.reduce(late, axis=1, keepdims=True))
        pred = [*logits[:4].argmax(1), logits[-1].argmax(), prob.mean(0).argmax()]
        assert data["predictions"].tolist() == [pred] and row["predictions"] == pred
        for file, n, hits in (("summary.csv", "total_examples", "total_correct"),
                              ("per_corruption.csv", "n_examples", "n_correct")):
            with (root / file).open() as handle:
                rows = list(csv.DictReader(handle))
            assert [r["method"] for r in rows] == data["methods"].tolist()
            for r, label in zip(rows, pred):
                assert r["run_id"] == root.name and r["status"] == "partial"
                assert int(r[n]) == 1 and int(r[hits]) == int(label == 14)
    del config["run_id"]
    return config, row, logits


if __name__ == "__main__":
    direct, restored, *staged = map(Path, sys.argv[1:])
    assert direct.resolve() != restored.resolve()
    cfg, sample, a = check(direct)
    other, replay, b = check(restored)
    assert cfg == other and sample == replay and a.tobytes() == b.tobytes()
    if staged:
        run, = staged
        current, row, scores = check(run)
        expected = json.loads(Path(__file__).with_name("smoke.json").read_text())["archive"]
        for key in ("bytes", "sha256"):
            assert current["archive"][key] == expected[key]
        assert current["files"] == cfg["files"] and current["frozen_states"] == cfg["frozen_states"]
        assert row == sample and scores.tobytes() == a.tobytes()
    print("CPU replay passed", hashlib.sha256(a.tobytes()).hexdigest())
