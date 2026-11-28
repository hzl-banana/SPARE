"""Data layer: one loader for every SPARE stage on RoboTwin and RoboCasa365.

A data spec (JSON, referenced by a run config's "data" field) pins the manifest, the frozen normalization statistics
and the sampler:

    {"bench": "robotwin" | "robocasa", "stage": "old" | "new",
     "manifest": ".../robotwin_s2_replay.jsonl.gz", "manifest_sha256": "<sha256 of the decompressed jsonl>",
     "norm_assets_dir": ".../assets", "norm_asset_id": "robotwin_skill_s1_h50",
     "norm_sha256": "...", "norm_metadata_sha256": "...",
     "data_root": "<RoboTwin 2.0 root>" | "store_root": "<transcoded RoboCasa365 store>",
     "seed": 42, "action_horizon": 50, "replay_per_batch": 6}

String values may reference environment variables ($SPARE_ROOT, $ROBOTWIN_DATA, ...). `stage` "old" is stage 1
(task-balanced, no replay); "new" mixes `replay_per_batch` earlier-stage samples into every 128 (default 16).
"""
from concurrent.futures import ThreadPoolExecutor
import dataclasses
import gzip
import hashlib
import json
import os
from pathlib import Path
import queue
import threading

import jax
import numpy as np

from openpi import transforms as _transforms
from openpi.models import model as native_model
from openpi.models import pi0_config
from openpi.shared import normalize
from openpi.training import config as openpi_config

from spare.data import sampling

PHYSICAL_DIM = {"robotwin": 14, "robocasa": 12}
STATE_DIM = {"robotwin": 14, "robocasa": 16}
MODEL_ACTION_DIM = 32


def expand(value):
    """Expand environment variables in every string of a JSON value."""
    if isinstance(value, str):
        expanded = os.path.expandvars(value)
        if "$" in expanded:
            raise KeyError(f"Unset environment variable in {value!r}")
        return expanded
    if isinstance(value, dict):
        return {k: expand(v) for k, v in value.items()}
    if isinstance(value, list):
        return [expand(v) for v in value]
    return value


def read_json(path):
    return expand(json.loads(Path(path).read_text()))


def manifest_bytes(path):
    raw = Path(path).read_bytes()
    return gzip.decompress(raw) if str(path).endswith(".gz") else raw


def read_rows(path):
    return [json.loads(line) for line in manifest_bytes(path).decode().splitlines() if line.strip()]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def model_config(action_horizon=50):
    """The pi0.5 configuration of every SPARE model (G and the experts' action branches)."""
    return pi0_config.Pi0Config(pi05=True, action_dim=MODEL_ACTION_DIM, action_horizon=action_horizon)


@dataclasses.dataclass(frozen=True)
class DataSpec:
    bench: str
    stage: str
    manifest: str
    manifest_sha256: str
    norm_assets_dir: str
    norm_asset_id: str
    norm_sha256: str
    norm_metadata_sha256: str
    data_root: str = ""
    store_root: str = ""
    seed: int = 42
    action_horizon: int = 50
    replay_per_batch: int | None = None
    batch_size: int = 128
    name: str = ""
    note: str = ""

    def __post_init__(self):
        if self.bench not in PHYSICAL_DIM or self.stage not in ("old", "new"):
            raise ValueError(f"Unknown bench/stage {self.bench}/{self.stage}")
        if (self.bench == "robotwin") != bool(self.data_root) or (self.bench == "robocasa") != bool(self.store_root):
            raise ValueError("RoboTwin specs need data_root, RoboCasa specs need store_root")

    @property
    def action_dim(self):
        return MODEL_ACTION_DIM

    @property
    def model(self):
        return model_config(self.action_horizon)

    @property
    def norm_dir(self):
        return Path(self.norm_assets_dir) / self.norm_asset_id

    @classmethod
    def read(cls, path, **overrides):
        payload = read_json(path)
        payload.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**payload)


def bench_module(bench):
    from spare.data import robocasa, robotwin
    return {"robotwin": robotwin, "robocasa": robocasa}[bench]


def codec(bench, model, norm_dir):
    """openpi DataConfig of a bench: robot transforms, quantile normalization and pi0.5 model transforms."""
    norm_dir = Path(norm_dir)
    return openpi_config.DataConfig(
        repo_id=f"spare_{bench}", asset_id=norm_dir.name, norm_stats=normalize.load(norm_dir), use_quantile_norm=True,
        data_transforms=bench_module(bench).physical_transforms(),
        model_transforms=openpi_config.ModelTransformFactory()(model))


class TransformedDataset:
    def __init__(self, dataset, data_config):
        self._dataset = dataset
        self._transform = _transforms.compose([
            *data_config.repack_transforms.inputs, *data_config.data_transforms.inputs,
            _transforms.Normalize(data_config.norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.model_transforms.inputs])

    def __getitem__(self, index):
        return self._transform(self._dataset[index])

    def __len__(self):
        return len(self._dataset)


class Loader:
    """Process-local batches: dict(observation, actions, mask, is_replay, task)."""

    def __init__(self, spec, *, sharding=None, start_batch=0, threads=32, batch_size=None):
        self.spec = spec
        self.bench = spec.bench
        norm = spec.norm_dir
        if digest(norm / "norm_stats.json") != spec.norm_sha256 or digest(norm / "norm_stats_meta.json") != spec.norm_metadata_sha256:
            raise ValueError(f"Normalization statistics in {norm} differ from the pinned ones")
        manifest_sha = hashlib.sha256(manifest_bytes(spec.manifest)).hexdigest()
        if manifest_sha != spec.manifest_sha256:
            raise ValueError(f"Manifest {spec.manifest} differs from the pinned one")
        self._data_config = codec(spec.bench, spec.model, norm)
        module = bench_module(spec.bench)
        rows = read_rows(spec.manifest)
        self.raw = module.RawWindows(rows, spec.action_horizon, spec.data_root or spec.store_root)
        self.transformed = TransformedDataset(self.raw, self._data_config)
        self.batch_size = int(batch_size or spec.batch_size)
        sampler_batch = max(sampling.PRODUCTION_BATCH, self.batch_size)
        if sampler_batch % sampling.PRODUCTION_BATCH:
            raise ValueError("Production batches must be multiples of 128")
        if spec.stage == "old":
            self.sampler = sampling.StageOneSampler(rows, seed=spec.seed, manifest_sha256=manifest_sha, batch_size=sampler_batch,
                                                    protocol=f"{spec.bench}_old_task_balanced_h50_v1")
        else:
            self.sampler = sampling.ReplaySampler(rows, seed=spec.seed, manifest_sha256=manifest_sha, batch_size=sampler_batch,
                                                  replay_per_batch=spec.replay_per_batch)
        if len(self.raw) != self.sampler.total_windows or self.batch_size % jax.process_count():
            raise ValueError("Sampler/window/process mismatch")
        self.task_keys = sorted({r["task_label"] for r in rows})
        self.old_task_keys = sorted({r["task_label"] for r in rows if r["source_cohort"] == 1})
        self.new_task_keys = sorted({r["task_label"] for r in rows if r["source_cohort"] == 0})
        index = {task: i for i, task in enumerate(self.task_keys)}
        self._span_task = np.asarray([index[r["task_label"]] for r in rows], np.int32)
        self._prefix = np.asarray(self.raw.prefix)
        self.sharding, self.cursor, self.threads = sharding, int(start_batch), threads
        self.physical_dim = PHYSICAL_DIM[spec.bench]
        # einops registers its numpy backend lazily; the first lookup from several worker threads at once races.
        import einops
        einops.rearrange(np.zeros((1, 2)), "a b -> b a")

    def data_config(self):
        return self._data_config

    def sampling_state_dict(self):
        return self.sampler.sampling_state_dict(self.cursor)

    def load_sampling_state_dict(self, state):
        self.cursor = self.sampler.validate_resume_state(state)

    def task_of(self, indices):
        return self._span_task[np.searchsorted(self._prefix, np.asarray(indices), side="right")]

    def _selection(self, cursor):
        selection = self.sampler.batch(cursor)
        indices, replay = list(selection["indices"]), np.asarray(selection["is_replay"], bool)
        # A batch smaller than 128 (tests) is a prefix of the production selection.
        return indices[:self.batch_size], replay[:self.batch_size]

    def host_batches(self):
        local = self.batch_size // jax.process_count()
        first = jax.process_index() * local
        with ThreadPoolExecutor(self.threads) as pool:
            while True:
                indices, replay = self._selection(self.cursor)
                mine = indices[first:first + local]
                items = list(pool.map(self.transformed.__getitem__, mine))
                batch = jax.tree.map(lambda *xs: np.stack([np.asarray(x) for x in xs]), *items)
                actions = batch.pop("actions")
                if actions.shape != (local, self.spec.action_horizon, MODEL_ACTION_DIM):
                    raise ValueError(f"Invalid model action shape {actions.shape}")
                mask = np.zeros_like(actions, np.float32)
                mask[..., :self.physical_dim] = 1
                self.cursor += 1
                yield dict(observation=native_model.Observation.from_dict(batch), actions=actions, mask=mask,
                           is_replay=replay[first:first + local], task=self.task_of(mine))

    def to_device(self, batch):
        """Main thread only (device transfers from a worker thread can deadlock against donation)."""
        return {k: jax.tree.map(lambda x: jax.make_array_from_process_local_data(self.sharding, x), v) for k, v in batch.items()}


def prefetch(iterator, depth=2):
    """Run a host iterator in a daemon thread; re-raise its errors in the consumer."""
    buffer = queue.Queue(depth)

    def worker():
        try:
            for item in iterator:
                buffer.put(item)
        except BaseException as error:  # surface loader failures in the training thread
            buffer.put(error)

    threading.Thread(target=worker, daemon=True).start()
    while True:
        item = buffer.get()
        if isinstance(item, BaseException):
            raise item
        yield item
