"""Which weight file a run directory resolves to."""

import json

import pytest

from starVLA.model.framework.checkpoint_io import resolve_weight_files


def make(run_dir, *names):
    (run_dir / "checkpoints").mkdir()
    for n in names:
        (run_dir / "checkpoints" / n).touch()
    return str(run_dir)


def test_newest_step_wins_numerically(tmp_path):
    run = make(tmp_path, "steps_5000_model.safetensors", "steps_30000_model.safetensors", "steps_10000_model.safetensors")
    assert [f.name for f in resolve_weight_files(run)] == ["steps_30000_model.safetensors"]


def test_explicit_file_is_respected(tmp_path):
    make(tmp_path, "steps_5000_model.safetensors", "steps_30000_model.safetensors")
    f = tmp_path / "checkpoints" / "steps_5000_model.safetensors"
    assert resolve_weight_files(str(f)) == [f]


def test_one_shard_means_all_shards(tmp_path):
    shards = ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]
    run = make(tmp_path, *shards)
    ckpt = tmp_path / "checkpoints"
    (ckpt / "model.safetensors.index.json").write_text(json.dumps({"weight_map": dict(zip("ab", shards))}))
    expected = [ckpt / s for s in shards]
    assert resolve_weight_files(run) == expected
    assert resolve_weight_files(str(ckpt / shards[1])) == expected


def test_unrelated_files_stay_ambiguous(tmp_path):
    with pytest.raises(AssertionError):
        resolve_weight_files(make(tmp_path, "a.safetensors", "b.safetensors"))
