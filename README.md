# SPARE: Stage-Anchored Primitive Absorption and Residual Expansion for Lifelong VLAs

SPARE is a lifelong-learning method for vision-language-action policies built on
[π0.5](https://github.com/Physical-Intelligence/openpi). It learns a stream of task stages without forgetting earlier ones.
It does this by organizing reusable motion primitives into a library of residual action experts.

![SPARE motivation: learn new skills without forgetting old tasks](docs/motivation_spare.png)

- **Generalist + residual experts.** A full π0.5 model is the shared generalist *G*. *K* residual experts are attached to it.
  Each expert is a π0.5-sized action branch that reads the VLM prefix (its tokens and per-layer KV cache) and the
  stop-gradient generalist velocity sg(v_G). The policy velocity is `v = v_G + Δ_k`.
- **Chunk-level routing.** A router attention-pools the stop-gradient prefix tokens and picks **one** expert per 50-step
  action chunk, before flow integration. Inference costs π0.5 plus one expert, independent of *K*.
- **Absorb or expand.** A new stage reuses the experts it can, through *reuse columns* that route new tasks to old
  experts. It adds experts only for new primitives. New experts start as copies of G's action branch with zero output
  heads, and new router columns start closed, so growing the library leaves the policy's output unchanged.
- **Anchoring to the parent.** On replay samples (6 of every 128 on RoboTwin, 16 of every 128 on RoboCasa), the
  frozen previous-stage model anchors the student's outputs, its prefix features (tokens and every layer's K/V) and its
  routes.

## Repository layout

```
spare/                     model, losses, trainer, inference, data loading
  model.py                 ResidualMoE, Router, ResidualExpert, stage-1 / expansion / growth objectives
  train.py                 multi-node JAX trainer (FSDP within a node, data parallel across nodes)
  inference.py             checkpoint loading and the openpi Policy wrapper
  data/                    RoboTwin / RoboCasa readers, deterministic replay samplers
configs/{robotwin,robocasa}/s{1,2,3}.json   stage recipes used in the paper
configs/data/*.json        data specs (manifest, frozen normalization statistics, replay quota)
data/manifests/            training episodes of every stage (gzipped JSON lines)
assets/                    frozen normalization statistics (fit on stage-1 data only)
benchmarks/robotwin_continual/tasks.json   the RoboTwin continual benchmark: 23 / 7 / 16 / 4 held-out tasks
scripts/                   training launcher, policy server, RoboCasa transcoder
third_party/openpi/        vendored openpi with five small patches (see SPARE_PATCHES.md)
```

## Installation

SPARE uses Python 3.11 and [uv](https://docs.astral.sh/uv/). Training and GPU inference need CUDA 12.

```bash
git clone <this repository> spare && cd spare
uv sync --extra cuda
```

Set these paths for training:

```bash
export SPARE_ROOT=$PWD                 # this repository
export SPARE_RUNS=/path/to/runs        # stage outputs (checkpoints, logs)
export PI05_BASE=/path/to/pi05_base/params   # gs://openpi-assets/checkpoints/pi05_base/params
export ROBOTWIN_DATA=/path/to/robotwin      # RoboTwin demonstrations, see below
export ROBOCASA_STORE=/path/to/robocasa_store   # transcoded RoboCasa365, see below
```

## Data

**RoboTwin 2.0.** Every task uses 50 aloha-agilex demonstrations, `<task>/<config>/data/episode{0..49}.hdf5` under
`$ROBOTWIN_DATA`. 32 tasks use the official `aloha-agilex_clean_50` release. The other 14 tasks use demonstrations
generated with the official RoboTwin 2.0 data generator (task config `demo_clean`, aloha-agilex; the first 50 of 100
generated episodes). `benchmarks/robotwin_continual/tasks.json` lists the source of every task. The manifests in
`data/manifests/` record each file's size, and the loader checks it.

**RoboCasa365.** Download the `robocasa365-pretrain-atomic` and `robocasa365-pretrain-composite` (pretrain-human)
LeRobot datasets, then transcode them into the random-access store the loader reads:

```bash
uv sync --extra cuda --extra robocasa
python scripts/transcode_robocasa.py --data /path/to/lerobot --repo robocasa365-pretrain-atomic --out $ROBOCASA_STORE
python scripts/transcode_robocasa.py --data /path/to/lerobot --repo robocasa365-pretrain-composite --out $ROBOCASA_STORE
```

Stages follow the official lifelong split: phase 1 has 65 atomic tasks, and phases 2 and 3 have 20 composite tasks each.

## Training

Each stage is one run. A later stage reads its parent from `$SPARE_RUNS/<bench>_s<k-1>/completed.json`.

```bash
scripts/train.sh configs/robotwin/s1.json    # K = 4,  40k steps
scripts/train.sh configs/robotwin/s2.json    # K 4 -> 6 (+2 experts, 4 reuse columns), 20k steps
scripts/train.sh configs/robotwin/s3.json    # K 6 -> 7 (+1 expert, 6 reuse columns), 30k steps

scripts/train.sh configs/robocasa/s1.json    # K = 4, 40k steps
scripts/train.sh configs/robocasa/s2.json    # K 4 -> 5, 40k steps
scripts/train.sh configs/robocasa/s3.json    # K 5 -> 6, 40k steps
```

- Run one process per node, with 8 GPUs per node. For multi-node runs, start the same command on every node with
  `WORLD_SIZE`, `RANK`, `MASTER_ADDR` and `MASTER_PORT` set. The global batch is 128 for every stage. We trained on
  2 to 4 nodes of 8 A100 GPUs.
- A restarted job resumes from its newest committed checkpoint. Batches are a pure function of (seed, step), so a
  resumed run sees the same data as an uninterrupted one.
- Each run writes `metrics.jsonl`, `probe.jsonl`, `events.jsonl` and `checkpoints/<step>/`.
- CPU smoke test: `python -m spare.train --config <config> --dummy` (dummy Gemma sizes, random G).

## Inference

`spare.inference.load_policy` loads any checkpoint the trainer writes (`$SPARE_RUNS/<run>/checkpoints/<step>`, which
holds the EMA weights, the normalization statistics and the topology):

```python
from spare.inference import load_policy

policy = load_policy("/path/to/runs/robotwin_s3/checkpoints/30000")   # temperature: 0.5 on RoboTwin, 1.0 on RoboCasa
out = policy.infer({
    "images": {"cam_high": head, "cam_left_wrist": left, "cam_right_wrist": right},   # uint8 (3, H, W)
    "state": joints,                                                                   # (14,) RoboTwin, (16,) RoboCasa
    "prompt": "Pick the bottle and place it on the pad",
})
actions = out["actions"]   # (50, 14) RoboTwin joint targets, (50, 12) RoboCasa actions
```

To serve a checkpoint over the openpi websocket protocol (`openpi_client.websocket_client_policy`):

```bash
python scripts/serve_policy.py --checkpoint $SPARE_RUNS/robotwin_s3/checkpoints/30000 --port 8000
```

## Evaluation protocol

RoboTwin: every checkpoint is evaluated on all 50 tasks with 50 scenes per task in each of 3 disjoint scene groups
. The task config is `demo_clean`, instructions are unseen, and the policy executes all 50 actions of a
chunk before replanning. Sampling uses 10 Euler steps from initial noise 0.5·N(0, I). Results are reported per cohort
(S1 / S2 / S3 / held-out).
RoboCasa365: official environments (`split=pretrain`), replanning every 5 steps, initial noise N(0, I).

## Acknowledgements and license

SPARE builds on [openpi](https://github.com/Physical-Intelligence/openpi) (Apache-2.0), which is vendored in
`third_party/openpi`. It also uses [RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin) and
[RoboCasa](https://github.com/robocasa/robocasa). Code is released under the Apache-2.0 license (`LICENSE`).
The π0.5 base weights and the Gemma components are subject to their own licenses (`third_party/openpi/LICENSE_GEMMA.txt`).
