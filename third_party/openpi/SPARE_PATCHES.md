# Vendored openpi

This directory is a copy of [openpi](https://github.com/Physical-Intelligence/openpi)
at commit `215abfb217dbac7d5f1273282331b9b1866c0479` (`src/openpi` and `packages/openpi-client`),
distributed under its original Apache-2.0 license (`LICENSE`, `LICENSE_GEMMA.txt`).

SPARE changes five files. All released checkpoints were trained with exactly these changes.

| File | Change |
|---|---|
| `models/gemma.py` | `Block` / `Module` take `shard_activations` (default `True`, upstream behaviour). SPARE's residual action experts build their Gemma stack with `shard_activations=False`. The adaRMS conditioning vector is also kept batch-sharded. |
| `models/lora.py` | `FeedForward` takes `shard_activations` (default `False`) and constrains its activations when enabled. |
| `training/sharding.py` | `activation_sharding_constraint` falls back to sharding over the data-parallel axis only when a batch does not divide the full mesh (the frozen parent reads a small replay sub-batch). |
| `transforms.py` | `Normalize` / `Unnormalize` return `float32`. |
| `shared/normalize.py` | `RunningStats` accumulates in `float64`. |

`pyproject.toml` is reduced to the dependencies SPARE imports (no LeRobot, Gym or W&B).
The diff against upstream is in `spare_openpi.patch`.
