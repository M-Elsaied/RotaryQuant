import copy
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
summary = pytest.importorskip("rotation_ablation_summary")

RUN = {
    "schema": "rotation_ablation/1", "engine": "a", "model": "m", "dataset": "d", "context": 8, "stride": 1,
    "prefix_tokens": 3, "scored_tokens": 4, "head_dim": 64, "kv_heads": 2, "first_window": 0,
    "configs": {"wht:3": {}}, "fp": [1.0, 2.0], "nll": {"fp16/wht:3": [1.5, 2.5]},
}


def load(tmp_path, *runs):
    paths = []
    for i, r in enumerate(runs):
        paths.append(tmp_path / f"{i}.json")
        paths[-1].write_text(json.dumps(r))
    return list(summary.load(paths))


def test_shards_of_one_experiment_are_pooled(tmp_path):
    [(_, _, _, fp, d)] = load(tmp_path, RUN, {**RUN, "first_window": 2})
    assert len(fp) == 4 and d["fp16/wht:3"].shape == (1, 4)


@pytest.mark.parametrize("change", [
    {"engine": "b"}, {"dataset": "e"}, {"scored_tokens": 2}, {"stride": 9}, {"skip_layers": 0},
    {"configs": {"wht:4": {}}}, {"nll": {"quantized/wht:3": [1.5, 2.5]}},
])
def test_different_experiments_are_refused(tmp_path, change):
    with pytest.raises(SystemExit, match="files differ"):
        load(tmp_path, RUN, {**copy.deepcopy(RUN), "first_window": 2, **change})


def test_overlapping_windows_are_refused(tmp_path):
    with pytest.raises(SystemExit, match="overlapping"):
        load(tmp_path, RUN, {**RUN, "first_window": 1})
