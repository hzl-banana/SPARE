"""The released manifests load, and the samplers are deterministic with the documented replay quotas."""
import json
from pathlib import Path

import pytest

from spare import data
from spare.data import sampling

ROOT = Path(__file__).resolve().parents[1]
SPECS = sorted((ROOT / "configs/data").glob("*.json"))


@pytest.mark.parametrize("path", SPECS, ids=lambda p: p.stem)
def test_spec_pins(path, monkeypatch):
    monkeypatch.setenv("SPARE_ROOT", str(ROOT))
    monkeypatch.setenv("ROBOTWIN_DATA", "/unused")
    monkeypatch.setenv("ROBOCASA_STORE", "/unused")
    spec = data.DataSpec.read(path)
    import hashlib
    assert hashlib.sha256(data.manifest_bytes(spec.manifest)).hexdigest() == spec.manifest_sha256
    assert data.digest(spec.norm_dir / "norm_stats.json") == spec.norm_sha256
    assert data.digest(spec.norm_dir / "norm_stats_meta.json") == spec.norm_metadata_sha256


@pytest.mark.parametrize("path", SPECS, ids=lambda p: p.stem)
def test_sampler(path, monkeypatch):
    monkeypatch.setenv("SPARE_ROOT", str(ROOT))
    monkeypatch.setenv("ROBOTWIN_DATA", "/unused")
    monkeypatch.setenv("ROBOCASA_STORE", "/unused")
    spec = data.DataSpec.read(path)
    rows = data.read_rows(spec.manifest)
    make = (lambda: sampling.StageOneSampler(rows, seed=42, manifest_sha256="x", batch_size=128,
                                             protocol=f"{spec.bench}_old_task_balanced_h50_v1")) if spec.stage == "old" else \
           (lambda: sampling.ReplaySampler(rows, seed=42, manifest_sha256="x", batch_size=128, replay_per_batch=spec.replay_per_batch))
    first, second = make(), make()
    expected_replay = 0 if spec.stage == "old" else (spec.replay_per_batch or 16)
    for cursor in (0, 1, 17, 39999):
        batch = first.batch(cursor)
        assert batch == second.batch(cursor)
        assert len(batch["indices"]) == 128 and sum(batch["is_replay"]) == expected_replay
        assert all(0 <= i < first.total_windows for i in batch["indices"])
    state = first.sampling_state_dict(5)
    assert second.validate_resume_state(json.loads(json.dumps(state))) == 5
