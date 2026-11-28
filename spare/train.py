#!/usr/bin/env python3
"""SPARE trainer: stage 1 (G + K experts from pi05_base) and every later stage (grow the parent's expert library).

    python -m spare.train --config configs/robotwin/s1.json [--dummy] [--any-devices]

  --dummy        dummy Gemma variants and a random G (CPU smoke test); implies --any-devices
  --any-devices  allow a mesh other than 8 local GPUs per process

Run one process per node (multi-node: WORLD_SIZE, RANK, MASTER_ADDR, MASTER_PORT); each node shards the model over its
8 GPUs (FSDP) and the global batch over the nodes.

stage "old" (stage 1): G from pi05_base trains with K experts (G's action branch + RMS perturbation + zero heads).
  Phase A: every sample's task-group label decides its expert; B: hand-off, the label probability lam decays to 0 once
  the router separates the groups (agreement / margin probes); C: router self-assignment (stage1_loss).
stage "new": the parent checkpoint grows.
  without "growth": one appended expert and router column; everything else frozen (expansion_loss).
  with "growth" and "shared_prefix": new experts + their columns + one reuse column per old expert; the VLM prefix
  (and, for absorption, G's action branch and the old experts) train, anchored to the frozen parent (growth_loss).

Checkpoints (every save_interval steps, the checkpoint_steps and the final step): <output_dir>/checkpoints/<step>/
  ema/                 complete EMA inference tree {base, experts, router} (spare.inference.load_for_inference)
  train/               raw trainable params, optimizer leaves and step (resume only)
  assets/<norm id>/    the frozen normalization statistics
  trainer_state.json   consumed-batch sampler state, controller state
  suite_metadata.json  topology and provenance; written last = commit marker
A restarted job resumes from the newest committed checkpoint; a completed run (completed.json) exits immediately.
"""
import argparse
import dataclasses
import functools
import json
import logging
import os
from pathlib import Path
import shutil
import time
from typing import Any

from etils import epath
import flax.struct as struct
from flax import nnx
from flax import traverse_util
import jax
import jax.numpy as jnp
import numpy as np
import optax
import orbax.checkpoint as ocp

from openpi.models import model as native_model
from openpi.shared import array_typing as at
from openpi.training import optimizer as openpi_optimizer
from openpi.training import sharding

from spare import data
from spare import dist
from spare import inference
from spare import model as rm


@struct.dataclass
class State:
    step: jax.Array
    params: nnx.State
    opt_state: Any
    ema: nnx.State
    graphdef: Any = struct.field(pytree_node=False)
    tx: Any = struct.field(pytree_node=False)


def read_config(path):
    return data.read_json(path)


def make_tx(cfg, parent_experts=None):
    """AdamW per parameter group (G / experts / router, and old experts with old_expert_peak_lr), each with its own
    global-norm clipping and cosine decay to the run's num_steps."""
    def branch(peak):
        lr = openpi_optimizer.CosineDecaySchedule(warmup_steps=cfg["warmup_steps"], peak_lr=peak, decay_steps=cfg["num_steps"],
                                                  decay_lr=peak * cfg["decay_lr_fraction"]).create()
        return optax.adamw(lr, b1=.9, b2=.95, eps=1e-8, weight_decay=1e-10)

    old_lr = cfg.get("old_expert_peak_lr")

    def group(path):
        if old_lr is not None and str(path[0]) == "experts" and int(str(path[1])) < parent_experts:
            return "old_expert"
        return {"router": "router", "base": "g"}.get(str(path[0]), "expert")

    def labels(params):
        return params.map(lambda path, value: value.replace(group(path)))

    g_lr = cfg.get("g_peak_lr", cfg["expert_peak_lr"])
    branches = {"expert": branch(cfg["expert_peak_lr"]), "router": branch(cfg["router_peak_lr"]), "g": branch(g_lr)}
    if old_lr is not None:
        branches["old_expert"] = branch(old_lr)
    clipping = optax.multi_transform({key: optax.clip_by_global_norm(cfg["grad_clip"]) for key in branches}, labels)
    return optax.chain(clipping, optax.multi_transform(branches, labels))


def replay_compute_capacity(replay_count, batch_size, mesh):
    """Rows of the parent's replay sub-batch: the replay count rounded up to a multiple of the data-parallel workers."""
    workers = mesh.shape[sharding.BATCH_AXIS]
    capacity = min(replay_count, batch_size)
    return ((capacity + workers - 1) // workers) * workers


def make_mesh(any_devices):
    """(process, local device) mesh with ('batch', 'fsdp') axes; FSDP stays within each host."""
    local = jax.local_device_count()
    if not any_devices and local != 8:
        raise ValueError("Expected exactly 8 local GPUs per process (use --any-devices for single-device checks)")
    devices = sorted(jax.devices(), key=lambda d: (d.process_index, d.id))
    return jax.sharding.Mesh(np.asarray(devices, dtype=object).reshape(jax.process_count(), local), ("batch", "fsdp"))


# ----------------------------------------------------------------------------------------------- topologies


def stage1_topology(cfg, spec, dummy):
    mcfg = spec.model
    if dummy:
        mcfg = dataclasses.replace(mcfg, paligemma_variant="dummy", action_expert_variant="dummy")
    k = cfg["num_experts"]

    def load_g():
        if dummy:
            return nnx.state(mcfg.create(jax.random.key(123))).to_pure_dict()
        return native_model.restore_params(epath.Path(cfg["g_params"]), restore_type=np.ndarray, dtype=None)

    def fresh_tree(reference):
        base = rm.align_checkpoint_keys(load_g(), reference["base"])
        at.check_pytree_equality(expected=reference["base"], got=base, check_shapes=True, check_dtypes=True)
        return dict(base=base, experts=rm.expert_init(base, reference["experts"], cfg["init_perturbation"], cfg["seed"]))

    return dict(mcfg=mcfg, num_experts=k, base_experts=k, which=nnx.Param, fresh_tree=fresh_tree, parent=None,
                router_width=cfg["router_width"], column_experts=list(range(k)), growth=False, shared_prefix=False,
                parent_experts=None, extra={})


def parent_checkpoint(cfg):
    """Explicit parent_checkpoint, else the final checkpoint recorded in <parent_run>/completed.json."""
    if cfg.get("parent_checkpoint"):
        return Path(cfg["parent_checkpoint"])
    completed = Path(cfg["parent_run"]) / "completed.json"
    if not completed.is_file():
        raise FileNotFoundError(f"Parent run {cfg['parent_run']} has not completed (no {completed}); run the previous stage first")
    return Path(json.loads(completed.read_text())["checkpoint"])


def growth_plan(pmeta, cfg):
    """{count, reuse}: how many experts the stage appends and which old experts get reuse columns."""
    growth = cfg.get("growth")
    if not growth:
        return dict(count=1, reuse=None)
    parent_experts = pmeta["extra"]["num_experts"]
    reuse = list(range(parent_experts)) if growth.get("reuse", "all") == "all" else [int(e) for e in growth["reuse"]]
    return dict(count=int(growth["new_experts"]), reuse=reuse)


def growth_topology(cfg, spec):
    shared_prefix = bool(cfg.get("shared_prefix"))
    growth = bool(cfg.get("growth"))
    if shared_prefix and not growth:
        raise ValueError("shared_prefix is a growth-stage option: it needs a growth config")
    if (cfg.get("train_old_experts") or cfg.get("train_g_action")) and not shared_prefix:
        raise ValueError("train_old_experts / train_g_action are shared_prefix options")
    if growth and not shared_prefix:
        raise NotImplementedError("Growth stages train the shared prefix (set shared_prefix: true)")
    parent = parent_checkpoint(cfg)
    if not (parent / "suite_metadata.json").is_file():
        raise FileNotFoundError(f"Parent checkpoint {parent} is missing or not committed (no suite_metadata.json); "
                                "run the previous stage to completion first")
    pmeta = inference.read_metadata(parent)
    plan = growth_plan(pmeta, cfg)
    mcfg = inference.model_config(pmeta)
    if (mcfg.action_dim, mcfg.action_horizon) != (spec.action_dim, spec.action_horizon):
        raise ValueError("Parent model and new-stage data disagree on the action codec")
    if pmeta["norm_asset_id"] != spec.norm_asset_id:
        raise ValueError(f"Normalization must stay the parent's ({pmeta['norm_asset_id']}), got {spec.norm_asset_id}")
    parent_experts = pmeta["extra"]["num_experts"]
    base_experts = pmeta["extra"]["base_experts"]
    parent_columns = list(pmeta["extra"].get("column_experts", range(parent_experts)))
    if growth:
        # New experts get their own columns, then one reuse column per listed old expert; all start closed.
        k = parent_experts + plan["count"]
        columns = parent_columns + list(range(parent_experts, k)) + list(plan["reuse"])
        grown = (range(parent_experts, k), range(len(parent_columns) - base_experts, len(columns) - base_experts))
        which = rm.prefix_growth_trainable(*grown, old=bool(cfg.get("train_old_experts")), g_action=bool(cfg.get("train_g_action")))
    else:
        if parent_columns != list(range(parent_experts)):
            raise NotImplementedError("Single expansion needs a parent with one router column per expert")
        k = parent_experts + 1
        columns = list(range(k))
        which = rm.expansion_trainable(k, base_experts)

    @functools.lru_cache(maxsize=1)
    def parent_tree():
        return inference.load_tree(parent, inference.abstract_model(pmeta, mcfg)[1].to_pure_dict())

    def fresh_tree(reference):
        tree = rm.expand_tree(parent_tree(), reference, perturbation=cfg["init_perturbation"], seed=cfg["seed"])
        at.check_pytree_equality(expected=reference, got=tree, check_shapes=True, check_dtypes=True)
        return tree

    def fixed_parent():
        """(graphdef, abstract state, numpy tree) of the frozen parent. It lives outside the train state and is read back
        from the parent checkpoint on resume, so it can never alias a trained leaf."""
        graphdef, shape, _ = inference.abstract_model(pmeta, mcfg)
        return graphdef, shape, parent_tree()

    return dict(mcfg=mcfg, num_experts=k, base_experts=base_experts, which=which, fresh_tree=fresh_tree,
                parent=str(parent.resolve()), router_width=pmeta["extra"]["router_width"], column_experts=columns,
                growth=growth, shared_prefix=shared_prefix, parent_columns=len(parent_columns), parent_experts=parent_experts,
                fixed_parent=fixed_parent if shared_prefix else None, release_parent=parent_tree.cache_clear,
                extra=dict(growth=plan, parent_num_experts=parent_experts, parent_stage=pmeta["stage"], parent_phase=pmeta["phase"],
                           shared_prefix=shared_prefix, adaptation_mode="newskill_shared_prefix" if shared_prefix else None,
                           loss_version=cfg.get("loss_version", "legacy"), train_g_action=bool(cfg.get("train_g_action")),
                           train_old_experts=bool(cfg.get("train_old_experts"))))


# ----------------------------------------------------------------------------------------------- state / checkpoints


def build_model(topo, rng):
    return rm.ResidualMoE(topo["mcfg"], topo["num_experts"], topo["router_width"], nnx.Rngs(rng),
                          base_experts=topo["base_experts"], column_experts=topo["column_experts"])


def make_init(cfg, topo):
    tx = make_tx(cfg, topo.get("parent_experts"))
    which = topo["which"]

    def init(rng, tree):
        graphdef, params = nnx.split(build_model(topo, rng))
        params.replace_by_pure_dict(tree)
        trainable = params.filter(which)
        return State(step=jnp.zeros((), jnp.int32), params=params, opt_state=tx.init(trainable), ema=trainable,
                     graphdef=graphdef, tx=tx)

    return init


def _restore(path, abstract, shardings):
    """Restore a pure-dict PyTree directly onto the target shardings."""
    item = rm.str_keys(abstract)
    args = jax.tree.map(lambda a, s: ocp.ArrayRestoreArgs(sharding=s, global_shape=a.shape, dtype=a.dtype),
                        item, rm.str_keys(shardings))
    with ocp.PyTreeCheckpointer() as checkpointer:
        return rm.int_keys(checkpointer.restore(epath.Path(path), ocp.args.PyTreeRestore(item=item, restore_args=args)))


def _leaves(tree):
    return {f"{i:05d}": leaf for i, leaf in enumerate(jax.tree.leaves(tree))}


def restore_state(directory, shape, state_sharding, which):
    """Rebuild the train state: frozen leaves from the EMA inference tree, trainable leaves from train/."""
    full = _restore(directory / "ema", shape.params.to_pure_dict(), state_sharding.params.to_pure_dict())
    trainable_shape = shape.params.filter(which)
    train = _restore(directory / "train",
                     dict(params=trainable_shape.to_pure_dict(), opt=_leaves(shape.opt_state), step=shape.step),
                     dict(params=state_sharding.params.filter(which).to_pure_dict(), opt=_leaves(state_sharding.opt_state),
                          step=state_sharding.step))
    params = jax.tree.map(lambda x: x, shape.params)
    params.replace_by_pure_dict(rm.merge_trees(full, train["params"]))
    ema_keys = set(traverse_util.flatten_dict(rm.int_keys(trainable_shape.to_pure_dict())))
    ema = jax.tree.map(lambda x: x, trainable_shape)
    ema.replace_by_pure_dict(traverse_util.unflatten_dict({k: v for k, v in traverse_util.flatten_dict(full).items() if k in ema_keys}))
    opt_state = jax.tree.unflatten(jax.tree.structure(shape.opt_state), [train["opt"][key] for key in sorted(train["opt"])])
    state = dataclasses.replace(shape, step=train["step"], params=params, opt_state=opt_state, ema=ema)
    # Restored arrays can alias host buffers (heap corruption once the train step donates them): own fresh copies.
    return jax.jit(lambda s: jax.tree.map(jnp.copy, s), out_shardings=state_sharding)(state)


def committed_steps(root):
    if not root.is_dir():
        return []
    return sorted(int(p.name) for p in root.iterdir() if p.name.isdigit() and (p / "suite_metadata.json").is_file())


def prune_checkpoints(root, keep):
    """Keep every numeric checkpoint when keep is None, else the newest `keep`."""
    steps = committed_steps(root)
    if keep is None:
        return steps
    if keep < 1:
        raise ValueError("keep_checkpoints must be positive or null (keep all)")
    for step in steps[:-keep]:
        shutil.rmtree(root / str(step), ignore_errors=True)
    return steps[-keep:]


def save_checkpoint(run, step, state, which, meta, trainer_state, norm_dir, keep_checkpoints=None):
    """Save and commit <run>/checkpoints/<step> (suite_metadata.json last)."""
    directory = run / "checkpoints" / str(step)
    if jax.process_index() == 0:
        if directory.exists():  # leftover of a save that was killed before its commit marker
            shutil.rmtree(directory)
        directory.mkdir(parents=True)
    dist.barrier(f"checkpoint_dir_{step}")
    if os.environ.get("SPARE_SAVE_SINGLE_REPLICA", "1") == "1":
        # Orbax's replica-parallel slicing aborted on our multi-host meshes; write one replica per shard.
        ocp.type_handlers.register_type_handler(jax.Array, ocp.type_handlers.ArrayHandler(use_replica_parallel=False), override=True)
    ema_tree = rm.merge_trees(state.params.filter(nnx.Not(which)).to_pure_dict(), state.ema.to_pure_dict())
    with ocp.PyTreeCheckpointer() as checkpointer:
        checkpointer.save(epath.Path(directory / "ema"), rm.str_keys(ema_tree))
        checkpointer.save(epath.Path(directory / "train"), dict(params=rm.str_keys(state.params.filter(which).to_pure_dict()),
                                                               opt=_leaves(state.opt_state), step=state.step))
    dist.barrier(f"checkpoint_written_{step}")
    if jax.process_index() == 0:
        assets = directory / "assets" / norm_dir.name
        assets.mkdir(parents=True)
        for name in ("norm_stats.json", "norm_stats_meta.json"):
            shutil.copy2(norm_dir / name, assets / name)
        (directory / "trainer_state.json").write_text(json.dumps(dict(trainer_state, step=step), indent=2) + "\n")
        (directory / "suite_metadata.json").write_text(json.dumps(dict(meta, step=step), indent=2) + "\n")
        kept = prune_checkpoints(run / "checkpoints", keep_checkpoints)
        logging.info("checkpoint %d committed; kept %s", step, kept)
    dist.barrier(f"checkpoint_{step}")


# ----------------------------------------------------------------------------------------------- stage-1 controller


class Controller:
    """Host-side phase machine of stage 1; every process computes identical decisions from replicated values."""

    def __init__(self, cfg, task_to_group):
        self.cfg = cfg
        self.k = cfg["num_experts"]
        self.task_to_group = task_to_group
        self.phase, self.lam, self.eps = "A", 1.0, 0.0
        self.bias = np.zeros(self.k, np.float32)
        # Balance toward the warm-up partition (task-balanced sampling: share = tasks per group), not 1/K.
        counts = np.bincount(task_to_group, minlength=self.k)
        self.balance_target = (counts / counts.sum()).astype(np.float32)
        self.passes, self.handoff_step, self.held = 0, None, False
        self.prev_self = None

    def arrays(self):
        return dict(lam=np.float32(self.lam), eps=np.float32(self.eps), bias=self.bias.astype(np.float32),
                    stick=np.float32(self.cfg.get("sticky_margin", 0.)), task_to_group=self.task_to_group)

    def after_step(self, metrics):
        if self.phase != "A":
            share = np.asarray(metrics["self_expert_share"], np.float32)
            self.bias = np.clip(self.bias + self.cfg["balance_gamma"] * (self.balance_target - share),
                                -self.cfg["balance_limit"], self.cfg["balance_limit"]).astype(np.float32)

    def after_probe(self, step, summary):
        events = []
        if self.phase == "A":
            ok = summary["agreement"] >= self.cfg["agreement_threshold"] and summary["margin"] >= self.cfg["margin_threshold"]
            self.passes = self.passes + 1 if ok else 0
            if self.passes >= self.cfg["threshold_patience"]:
                self.phase, self.handoff_step, self.eps = "B", step, self.cfg["exploration"]
                events.append(f"handoff to self-assignment at step {step}")
            elif step >= self.cfg["warmup_max_steps"] and not self.held:
                self.held = True
                events.append(f"separation threshold not reached by step {step}; keeping pseudo-label targets")
        elif self.phase == "B":
            churn = summary["churn"] if summary["churn"] is not None else 0.
            stable = min(summary["self_expert_share"]) >= self.cfg["min_usage_fraction"] / self.k and churn <= self.cfg["max_churn"]
            if stable:
                self.lam = max(0., self.lam - self.cfg["probe_interval"] / self.cfg["handoff_steps"])
            else:
                events.append(f"handoff paused at lam={self.lam:.2f} (share={summary['self_expert_share']}, churn={churn})")
            if self.lam == 0.:
                self.phase = "C"
                events.append(f"phase C (self-assignment only) from step {step}")
        return events

    def state(self):
        return dict(phase=self.phase, lam=self.lam, eps=self.eps, bias=self.bias.tolist(), passes=self.passes,
                    handoff_step=self.handoff_step, held=self.held)

    def full_state(self):
        return dict(self.state(), prev_self=None if self.prev_self is None else self.prev_self.tolist())

    def load_state(self, state):
        self.phase, self.lam, self.eps = state["phase"], state["lam"], state["eps"]
        if self.phase != "A":  # after hand-off the config is authoritative
            self.eps = float(self.cfg["exploration"])
        self.bias = np.asarray(state["bias"], np.float32)
        self.passes, self.handoff_step, self.held = state["passes"], state["handoff_step"], state["held"]
        self.prev_self = None if state.get("prev_self") is None else np.asarray(state["prev_self"])


def probe_reduce(key, values):
    """Probe batches -> one value: the maximum for *_max_replay, else the mean."""
    return (np.max if key.endswith("_max_replay") else np.mean)(values, 0)


def summarize(out, tasks, controller):
    """Stage-1 probe summary: agreement of the lowest-error expert with the task-group labels, the relative error
    margin between the two best experts, and the router's self-assignment shares and churn."""
    errors = out["errors"]
    k = errors.shape[1] - 1
    pseudo = 1 + controller.task_to_group[tasks]
    best = 1 + np.argmin(errors[:, 1:], 1)
    ordered = np.sort(errors[:, 1:], 1)
    margin = float(np.median((ordered[:, 1] - ordered[:, 0]) / np.maximum(ordered[:, 0], 1e-12))) if k > 1 else 0.
    # What the router-driven rule would pick now (without exploration).
    self_choice = 1 + np.argmax(np.log(np.maximum(out["probs"][:, 1:], 1e-12)) + controller.bias, 1)
    churn = None if controller.prev_self is None else float(np.mean(self_choice != controller.prev_self))
    controller.prev_self = self_choice
    to_expert = self_choice > 0
    share = np.bincount(self_choice[to_expert] - 1, minlength=k) / max(to_expert.sum(), 1)
    probs = out["probs"]
    entropy = -np.sum(probs * np.log(np.maximum(probs, 1e-12)), 1)
    pair = out["pair_distance"].mean(0) / max(float(out["residual_norm"].mean()), 1e-12)
    route = np.argmax(probs, 1)
    return dict(
        agreement=float(np.mean(best == pseudo)), margin=margin, churn=churn, self_expert_share=share.tolist(),
        self_usage=(np.bincount(self_choice, minlength=k + 1) / len(self_choice)).tolist(),
        err_g=float(errors[:, 0].mean()), err_best_expert=float(ordered[:, 0].mean()),
        err_router_mix=float(out["mixed_error"].mean()), err_by_candidate=errors.mean(0).tolist(),
        router_acc_vs_self=float(np.mean(route == self_choice)), router_p_max=float(probs.max(1).mean()),
        router_p_mean=probs.mean(0).tolist(), router_effective_experts=float(np.exp(entropy).mean()),
        residual_pair_distance=pair.tolist(), residual_norm_by_expert=out["residual_norm"].mean(0).tolist(),
        agree_self_pseudo=float(np.mean(self_choice == pseudo)))


# ----------------------------------------------------------------------------------------------- main


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--dummy", action="store_true", help="CPU smoke test: dummy gemma variants and a random G")
    parser.add_argument("--any-devices", action="store_true", help="allow a mesh other than 8 local GPUs")
    args = parser.parse_args()
    wall_start = time.time()
    cfg = read_config(args.config)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True)
    dist.init_distributed()
    run = Path(cfg["output_dir"])
    if (run / "completed.json").exists():
        logging.info("%s already completed; nothing to do", run)
        return
    stop_step = int(cfg.get("stop_step", cfg["num_steps"]))
    if not 0 < stop_step <= cfg["num_steps"]:
        raise ValueError("stop_step must be positive and no larger than num_steps")
    stage = cfg["stage"]
    spec = data.DataSpec.read(cfg["data"], batch_size=cfg["batch_size"])
    if spec.stage != stage:
        raise ValueError(f"Run stage {stage} and data stage {spec.stage} differ")
    topo = stage1_topology(cfg, spec, args.dummy) if stage == "old" else growth_topology(cfg, spec)
    which, k = topo["which"], topo["num_experts"]
    shared_prefix = topo["shared_prefix"]
    mesh = make_mesh(args.dummy or args.any_devices)
    data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    rep = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    resume_step = None
    resume_external = False
    if jax.process_index() == 0:
        run.mkdir(parents=True, exist_ok=True)
        steps = committed_steps(run / "checkpoints")
        for p in (run / "checkpoints").glob("*") if (run / "checkpoints").is_dir() else ():
            if p.name.isdigit() and int(p.name) not in steps:
                shutil.rmtree(p)  # uncommitted save of a killed job
        if not steps:
            (run / "config.json").write_text(json.dumps(dict(cfg, dummy=args.dummy, any_devices=args.any_devices), indent=2) + "\n")
        resume_step = steps[-1] if steps else -1
        if not steps and cfg.get("resume_from_checkpoint"):
            resume_external = True
            checkpoint = Path(cfg["resume_from_checkpoint"])
            committed = json.loads((checkpoint / "suite_metadata.json").read_text())
            trainer = json.loads((checkpoint / "trainer_state.json").read_text())
            resume_step = int(committed["step"])
            if resume_step != trainer["step"] or resume_step != trainer["sampler"]["next_batch"]:
                raise ValueError("External checkpoint and sampler steps disagree")
            if not 0 <= resume_step < stop_step:
                raise ValueError("External checkpoint must precede stop_step")
    resume_step = int(dist.broadcast(np.int32(-1 if resume_step is None else resume_step)))
    resume_external = bool(dist.broadcast(np.bool_(resume_external)))
    resume_step = None if resume_step < 0 else resume_step
    dist.barrier("run_dir_ready")

    def log(name, payload):
        if jax.process_index() == 0:
            with (run / name).open("a") as handle:
                handle.write(json.dumps(payload) + "\n")

    def event(message, **extra):
        logging.info("SPARE_EVENT %s", message)
        log("events.jsonl", dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), message=message, **extra))

    meta = dict(model_kind="residual", bench=spec.bench, stage=stage, phase=cfg["phase"], step=None,
                params_format="orbax PyTree 'ema': complete EMA inference tree {base, experts, router} (int list keys "
                              "stored as strings); load with spare.inference.load_for_inference(<this dir>). "
                              "'train': raw trainable params + optimizer leaves (resume only)",
                parent=topo["parent"], norm_assets_dir=str(spec.norm_assets_dir), norm_asset_id=spec.norm_asset_id,
                model_config=dataclasses.asdict(topo["mcfg"]),
                extra=dict(num_experts=k, base_experts=topo["base_experts"], router_width=topo["router_width"],
                           router_input="prefix", column_experts=topo["column_experts"], expert_conditioning="g_velocity",
                           route_mode="chunk", deploy="top1", model_module=type(topo["mcfg"]).__module__,
                           model_class=type(topo["mcfg"]).__name__, run=str(run.resolve()), config=cfg.get("name"),
                           data=cfg["data"], train_g=stage == "old" or shared_prefix,
                           inference="v = v_G + Delta_k on one 10-step Euler trajectory; k = router top-1 expert column",
                           **topo["extra"]))

    started = time.time()
    init = make_init(cfg, topo)
    rng = jax.random.key(cfg["seed"])
    reference = nnx.state(nnx.eval_shape(lambda: build_model(topo, 0))).to_pure_dict()
    shape_tree = reference if stage == "new" else dict(base=reference["base"], experts=reference["experts"])
    shape = jax.eval_shape(init, rng, shape_tree)
    state_sharding = sharding.fsdp_sharding(shape, mesh)
    trainer_state = {}
    if resume_step is None:
        tree = topo["fresh_tree"](reference)
        state = jax.jit(init, in_shardings=(rep, rep), out_shardings=state_sharding)(rng, tree)
        del tree
        event("state initialized", seconds=round(time.time() - started, 1), devices=jax.device_count(),
              processes=jax.process_count(), dummy=args.dummy, num_experts=k, parent=topo["parent"], **topo["extra"])
    else:
        directory = Path(cfg["resume_from_checkpoint"]) if resume_external else run / "checkpoints" / str(resume_step)
        state = restore_state(directory, shape, state_sharding, which)
        trainer_state = json.loads((directory / "trainer_state.json").read_text())
        if dist.scalar(state.step) != resume_step:
            raise ValueError(f"Checkpoint {directory} holds step {dist.scalar(state.step)}")
        optimizer_counts = [dist.scalar(x) for x in jax.tree.leaves(state.opt_state)
                            if x.shape == () and jnp.issubdtype(x.dtype, jnp.integer)]
        if any(count != resume_step for count in optimizer_counts):
            raise ValueError(f"Optimizer counts {optimizer_counts} disagree with resumed step {resume_step}")
        if jax.process_index() == 0:
            (run / "resubmit.json").unlink(missing_ok=True)
            for name in ("metrics.jsonl", "probe.jsonl"):  # drop entries logged after the resumed checkpoint
                if (run / name).exists():
                    lines = (run / name).read_text().splitlines()
                    (run / name).write_text("".join(l + "\n" for l in lines if json.loads(l).get("step", 0) <= resume_step))
        event("resumed", step=resume_step, checkpoint=str(directory), external=resume_external,
              optimizer_counts=optimizer_counts, seconds=round(time.time() - started, 1), devices=jax.device_count(),
              processes=jax.process_count())
    fixed = fixed_sharding = make_parent = None
    if shared_prefix:
        parent_graphdef, fixed_shape, fixed_tree = topo["fixed_parent"]()
        fixed_sharding = sharding.fsdp_sharding(fixed_shape, mesh)

        def fix(tree):
            value = jax.tree.map(lambda x: x, fixed_shape)
            value.replace_by_pure_dict(tree)
            return value

        fixed = jax.jit(fix, in_shardings=(rep,), out_shardings=fixed_sharding)(fixed_tree)
        make_parent = lambda value: nnx.merge(parent_graphdef, value)
        del fixed_tree
    if stage == "new":
        topo["release_parent"]()
    trainable_count = sum(int(np.prod(x.shape)) for x in jax.tree.leaves(state.params.filter(which)))
    total_count = sum(int(np.prod(x.shape)) for x in jax.tree.leaves(state.params))
    meta["extra"].update(trainable_params=trainable_count, total_params=total_count)

    def merged(params):
        return nnx.merge(state.graphdef, params)

    def device_batch(batch):
        return {key: batch[key] for key in ("observation", "actions", "mask", "is_replay", "task")}

    def make_loader(start):
        return data.Loader(spec, sharding=data_sharding, start_batch=start, batch_size=cfg["batch_size"])

    # Fixed probe batches, drawn from far beyond the training stream.
    aux = make_loader(cfg["probe_start_batch"])
    stream = aux.host_batches()
    probe = [device_batch(aux.to_device(next(stream))) for _ in range(cfg["probe_batches"])]
    del stream

    if stage == "old":
        probe_fn = jax.jit(lambda params, b, r: rm.probe_outputs(merged(params), b["observation"], b["actions"], b["mask"],
                                                                 r, cfg["probe_draws"]),
                           in_shardings=(state_sharding.params, data_sharding, rep), out_shardings=data_sharding)
        ctl_sharding = dict(lam=rep, eps=rep, bias=rep, stick=rep, task_to_group=rep)

        def loss_fn(m, b, r, ctl):
            return rm.stage1_loss(m, b["observation"], b["actions"], b["mask"], b["task"], r, ctl, cfg["router_loss_weight"])

        groups = cfg["task_groups"]
        if sorted(groups) != sorted(aux.task_keys) or sorted(set(groups.values())) != list(range(k)):
            raise ValueError(f"task_groups must map every stage-1 task to a group 0..K-1; loader tasks: {aux.task_keys}")
        task_to_group = np.asarray([groups[t] for t in aux.task_keys], np.int32)
        if jax.process_index() == 0:
            (run / "task_groups.json").write_text(json.dumps(dict(task_keys=aux.task_keys, task_to_group=task_to_group.tolist()),
                                                             indent=2) + "\n")
        controller = Controller(cfg, task_to_group)
        if trainer_state:
            controller.load_state(trainer_state["controller"])
        event("stage-1 controller", phase=controller.phase, group_sizes=np.bincount(task_to_group, minlength=k).tolist())
        ctl_arrays = controller.arrays

        def run_probe(step):
            outs, tasks = [], []
            with sharding.set_mesh(mesh):
                for index, b in enumerate(probe):
                    outs.append(dist.gather(probe_fn(state.params, b, jax.random.key(cfg["seed"] + 77 + index))))
                    tasks.append(dist.gather(b["task"]))
            out = {key: np.concatenate([o[key] for o in outs]) for key in outs[0]}
            summary = summarize(out, np.concatenate(tasks), controller)
            events = controller.after_probe(step, summary)
            log("probe.jsonl", dict(step=step, controller=controller.state(), **summary))
            for message in events:
                event(message, step=step)

        after_step = controller.after_step
        controller_state = lambda: dict(controller=controller.full_state())
        status = controller.state
    else:
        router_weight, retention_weight = cfg["router_loss_weight"], cfg.get("retention_gate_weight", 0.)
        ctl_sharding, ctl_arrays, after_step = {}, dict, lambda values: None
        controller_state, status = dict, dict

        if not topo["growth"]:
            stick = float(cfg.get("sticky_margin", 0.))

            def loss_fn(m, b, r, ctl):
                return rm.expansion_loss(m, b["observation"], b["actions"], b["mask"], b["is_replay"], r, router_weight=router_weight,
                                         retention_weight=retention_weight, num_draws=cfg.get("draws", 2), stick=stick)

            probe_fn = jax.jit(lambda params, b, r: rm.expansion_loss(
                merged(params), b["observation"], b["actions"], b["mask"], b["is_replay"], r, router_weight=router_weight,
                retention_weight=retention_weight, train=False, num_draws=cfg["probe_draws"], stick=stick)[1],
                in_shardings=(state_sharding.params, data_sharding, rep), out_shardings=rep)
            step0_keys = ("new_selected_replay", "new_selected_new", "p_new_replay", "deploy_vs_parent_replay", "deploy_vs_parent_new")
        else:
            # The task's warm-up expert with probability lam, held at 1 for pseudo_warmup_steps and then decayed linearly
            # to 0 over pseudo_handoff_steps; after that, the lowest-error expert, old (through its reuse column) or new.
            growth_cfg = cfg["growth"]
            groups = growth_cfg.get("pseudo_groups", {})
            new_count = topo["num_experts"] - topo["parent_experts"]
            if not set(groups) <= set(aux.new_task_keys) or not set(groups.values()) <= set(range(new_count)):
                raise ValueError(f"growth.pseudo_groups must map new tasks to new experts 0..{new_count - 1}")
            task_to_new = np.asarray([topo["parent_experts"] + groups[t] if t in groups else -1 for t in aux.task_keys], np.int32)
            warm, handoff = growth_cfg.get("pseudo_warmup_steps", 2000), growth_cfg.get("pseudo_handoff_steps", 2000)
            lam_at = lambda step: float(np.clip(1 - (step - warm) / max(handoff, 1), 0., 1.)) if groups else 0.
            stick = np.float32(growth_cfg.get("sticky_margin", 0.))
            ctl_arrays = lambda: dict(lam=np.float32(lam_at(dist.scalar(state.step))), stick=stick, task_to_new=task_to_new,
                                      fixed=fixed)
            ctl_sharding = dict(lam=rep, stick=rep, task_to_new=rep, fixed=fixed_sharding)
            status = lambda: dict(lam=lam_at(dist.scalar(state.step)))
            probe_ctl = dict(lam=np.float32(0.), stick=stick, task_to_new=task_to_new)
            # The replay samples of a batch form the frozen parent's sub-batch, rounded up to the data-parallel workers;
            # growth_loss masks the extra non-replay rows out of every parent-based term.
            capacity = replay_compute_capacity(aux.sampler.old_count, cfg["batch_size"], mesh)
            terms = functools.partial(rm.growth_loss, capacity=capacity, parent_columns=topo["parent_columns"],
                                      parent_experts=topo["parent_experts"], router_weight=router_weight,
                                      retention_weight=retention_weight, keep_weight=cfg.get("keep_loss_weight", 1.),
                                      feature_weight=cfg.get("feature_anchor_weight", 1.),
                                      train_old=bool(cfg.get("train_old_experts")), train_g_action=bool(cfg.get("train_g_action")),
                                      loss_version=cfg.get("loss_version", "legacy"))

            def loss_fn(m, b, r, ctl):
                return terms(m, b["observation"], b["actions"], b["mask"], b["is_replay"], b["task"], r, ctl,
                             parent=make_parent(ctl["fixed"]), num_draws=cfg.get("draws", 2))

            probe_fn = jax.jit(lambda params, b, r, value: terms(
                merged(params), b["observation"], b["actions"], b["mask"], b["is_replay"], b["task"], r, probe_ctl, train=False,
                num_draws=cfg["probe_draws"], parent=make_parent(value))[1],
                in_shardings=(state_sharding.params, data_sharding, rep, fixed_sharding), out_shardings=rep)
            step0_keys = ("loss_keep", "loss_feature", "deploy_vs_parent_replay", "router_agree_replay", "p_new_replay")
            event("growth stage", new_experts=new_count, columns=topo["column_experts"], pseudo_groups=groups,
                  pseudo_warmup_steps=warm, pseudo_handoff_steps=handoff, sticky_margin=float(stick), replay_capacity=capacity,
                  keep_loss_weight=terms.keywords["keep_weight"], feature_anchor_weight=terms.keywords["feature_weight"],
                  train_old_experts=terms.keywords["train_old"], train_g_action=terms.keywords["train_g_action"],
                  loss_version=terms.keywords["loss_version"])

        def run_probe(step):
            with sharding.set_mesh(mesh):
                outs = [dist.host(probe_fn(state.params, b, jax.random.key(cfg["seed"] + 77 + i), *((fixed,) if shared_prefix else ())))
                        for i, b in enumerate(probe)]
            summary = {key: probe_reduce(key, [np.asarray(o[key]) for o in outs]).tolist() for key in outs[0]}
            log("probe.jsonl", dict(step=step, **summary))
            if step == 0:
                event("step-0 probe (closed gates must reproduce the parent)", **{key: summary[key] for key in step0_keys})

    def train_step(state, batch, ctl):
        model = nnx.merge(state.graphdef, state.params)
        rng = jax.random.fold_in(jax.random.key(cfg["seed"] + 1), state.step)
        (loss, metrics), grads = nnx.value_and_grad(lambda m: loss_fn(m, batch, rng, ctl), argnums=nnx.DiffState(0, which),
                                                    has_aux=True)(model)
        trainable = old = state.params.filter(which)
        updates, opt_state = state.tx.update(grads, state.opt_state, trainable)
        trainable = optax.apply_updates(trainable, updates)
        # A step whose loss or gradients are not finite leaves the parameters, the optimizer and the EMA unchanged;
        # the batch still counts as consumed.
        finite = jnp.isfinite(loss) & jnp.isfinite(optax.global_norm(grads))
        keep = lambda new, previous: jax.tree.map(lambda a, b: jnp.where(finite, a, b), new, previous)
        trainable, opt_state = keep(trainable, old), keep(opt_state, state.opt_state)
        nnx.update(model, trainable)
        groups = dict(**rm.group_norms(grads, topo["parent_experts"], "grad_norm"),
                      **rm.group_norms(updates, topo["parent_experts"], "update_norm")) if shared_prefix else {}
        ema = keep(optax.incremental_update(trainable, state.ema, 1 - cfg["ema_decay"]), state.ema)
        new_state = dataclasses.replace(state, step=state.step + 1, params=nnx.state(model), opt_state=opt_state, ema=ema)
        return new_state, dict(metrics, loss=loss, grad_norm=optax.global_norm(grads), update_skipped=(~finite).astype(jnp.float32),
                               **groups)

    step_fn = jax.jit(train_step, in_shardings=(state_sharding, data_sharding, ctl_sharding), out_shardings=(state_sharding, rep),
                      donate_argnums=(0,))
    if resume_step is None or resume_external:
        run_probe(dist.scalar(state.step))
    loader = make_loader(0)
    if trainer_state:
        loader.load_sampling_state_dict(trainer_state["sampler"])
    event("training", start_step=dist.scalar(state.step), num_steps=cfg["num_steps"], stop_step=stop_step,
          trainable_params=trainable_count, total_params=total_count, batch_size=cfg["batch_size"], tasks=len(loader.task_keys),
          new_tasks=len(loader.new_task_keys), old_tasks=len(loader.old_task_keys))
    stream = data.prefetch(loader.host_batches())
    skipped = consecutive = 0
    keep_checkpoints = cfg.get("keep_checkpoints")
    max_wall_hours = cfg.get("max_wall_hours")
    while dist.scalar(state.step) < stop_step:
        tic = time.monotonic()
        host_batch = next(stream)
        batch = device_batch(loader.to_device(host_batch))
        data_done = time.monotonic()
        with sharding.set_mesh(mesh):
            state, metrics = step_fn(state, batch, ctl_arrays())
        values = dist.host(metrics)
        step = dist.scalar(state.step)
        bad = sorted(key for key, v in values.items() if not np.isfinite(np.asarray(v)).all())
        if bad:
            update_skipped = bool(values["update_skipped"])
            skipped, consecutive = skipped + update_skipped, consecutive + 1 if update_skipped else 0
            tasks = np.unique([loader.task_keys[t] for t in host_batch["task"]], return_counts=True)
            event("non-finite step", step=step, update_skipped=update_skipped, metrics=bad, skipped_total=skipped,
                  skipped_in_a_row=consecutive, local_tasks=dict(zip(tasks[0].tolist(), tasks[1].tolist())))
            if consecutive >= cfg.get("max_skips_in_a_row", 5) or skipped >= cfg.get("max_skipped_steps", 20):
                raise FloatingPointError(f"non-finite metrics at step {step}: {skipped} steps skipped, {consecutive} in a row")
        else:
            consecutive = 0
            after_step(values)
        if not bad and (step == 1 or step % cfg["log_interval"] == 0):
            payload = {key: np.asarray(v).tolist() for key, v in values.items()}
            payload.update(step=step, step_seconds=time.monotonic() - tic, data_seconds=data_done - tic, **status())
            log("metrics.jsonl", payload)
        if step % cfg["probe_interval"] == 0:
            run_probe(step)
        regular = step % cfg["save_interval"] == 0 or step == stop_step or step in cfg.get("checkpoint_steps", ())
        sampler = lambda: dict(loader.sampling_state_dict(), next_batch=step)  # consumed batches (the prefetcher runs ahead)
        if regular:
            save_checkpoint(run, step, state, which, meta, dict(sampler=sampler(), **controller_state()), spec.norm_dir,
                            keep_checkpoints)
            event("checkpoint saved", step=step)
        # Optional wall-clock guard for clusters with a job time limit: process 0's clock decides for every process.
        if max_wall_hours and step % cfg.get("wall_check_interval", 10) == 0 and step < stop_step and int(dist.broadcast(
                np.int32(time.time() > wall_start + 3600 * max_wall_hours))):
            if not regular:
                save_checkpoint(run, step, state, which, meta, dict(sampler=sampler(), wall_clock_stop=True, **controller_state()),
                                spec.norm_dir, keep_checkpoints)
            hours = round((time.time() - wall_start) / 3600, 2)
            log("resubmit.json", dict(step=step, hours=hours, message="wall-clock guard: rerun the identical command to continue"))
            event(f"wall-clock guard after {hours} h: checkpoint {step} committed; rerun to continue", step=step)
            dist.barrier("wall_clock_stop")
            return
    if jax.process_index() == 0:
        final = run / "checkpoints" / str(stop_step)
        (run / "completed.json").write_text(json.dumps(dict(step=stop_step, checkpoint=str(final.resolve()),
                                                            **controller_state()), indent=2) + "\n")
    event("completed", seconds=round(time.time() - started, 1))
    dist.barrier("completed")


if __name__ == "__main__":
    main()
