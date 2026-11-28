"""Load SPARE checkpoints for inference.

A checkpoint directory holds
    ema/                  orbax PyTree: the complete EMA inference tree {base, experts, router}
    suite_metadata.json   topology (experts, router columns), model config, normalization asset id
    assets/<norm id>/     norm_stats.json (+ norm_stats_meta.json), the frozen stage-1 statistics

    policy = load_policy("runs/robotwin_s3/checkpoints/30000")             # openpi Policy: raw observation dict -> actions
    actions = policy.infer(dict(images=..., state=..., prompt="..."))["actions"]   # (50, 14) RoboTwin

Deployment rule: one expert per 50-step chunk, the router's top-1 column; v = v_G + Delta_k integrated over 10 Euler
steps from initial noise temperature * N(0, I) (paper protocol: 0.5 on RoboTwin, 1.0 on RoboCasa).
"""
import dataclasses
import json
from pathlib import Path

from etils import epath
from flax import nnx
import jax
import numpy as np

from openpi import transforms
from openpi.models import model as native_model
from openpi.models import pi0_config
from openpi.shared import array_typing as at

from spare import model as rm

DEFAULT_TEMPERATURE = {"robotwin": 0.5, "robocasa": 1.0}
SAMPLER_STEPS = 10


def read_metadata(checkpoint_dir):
    return json.loads((Path(checkpoint_dir) / "suite_metadata.json").read_text())


def model_config(meta):
    """pi0.5 config of a checkpoint (pi0_config.Pi0Config fields of the stored model_config)."""
    names = {f.name for f in dataclasses.fields(pi0_config.Pi0Config) if f.init}
    return pi0_config.Pi0Config(**{k: v for k, v in meta["model_config"].items() if k in names})


def check_topology(meta):
    extra = meta["extra"]
    if meta.get("model_kind") != "residual":
        raise ValueError("Not a SPARE checkpoint (model_kind must be 'residual')")
    if extra.get("expert_conditioning", "none") != "g_velocity" or extra.get("router_input", "prefix") != "prefix":
        raise ValueError("SPARE checkpoints condition experts on v_G and route from the prefix")
    if extra.get("route_mode", "chunk") != "chunk" or extra.get("deploy", "top1") != "top1":
        raise ValueError("SPARE deploys one expert per chunk (router top-1)")


def abstract_model(meta, mcfg=None):
    """(graphdef, abstract state, model config) of the checkpoint's topology."""
    check_topology(meta)
    extra = meta["extra"]
    mcfg = mcfg or model_config(meta)
    abstract = nnx.eval_shape(lambda: rm.ResidualMoE(mcfg, extra["num_experts"], extra["router_width"], nnx.Rngs(0),
                                                     base_experts=extra["base_experts"],
                                                     column_experts=extra.get("column_experts")))
    graphdef, state = nnx.split(abstract)
    return graphdef, state, mcfg


def load_tree(checkpoint_dir, reference=None):
    """Complete numpy inference tree {base, experts, router} (int list keys), checked against `reference` (pure dict
    of shapes) when given."""
    tree = rm.int_keys(rm.restore_numpy(epath.Path(Path(checkpoint_dir).resolve() / "ema")))
    if reference is not None:
        at.check_pytree_equality(expected=reference, got=tree, check_shapes=True, check_dtypes=True)
    return tree


def load_model(checkpoint_dir):
    """(ResidualMoE with the checkpoint's EMA weights on the default device, metadata)."""
    meta = read_metadata(checkpoint_dir)
    graphdef, state, _ = abstract_model(meta)
    tree = load_tree(checkpoint_dir, state.to_pure_dict())
    state.replace_by_pure_dict(jax.device_put(tree))
    return nnx.merge(graphdef, state), meta


class ResidualPolicy(nnx.Module):
    """sample_actions(rng, observation) on an un-preprocessed openpi Observation -> normalized actions (B, 50, 32).

    The initial noise is temperature * N(0, I), drawn like pi0.sample_actions."""

    def __init__(self, inner, action_dim, temperature=1.0, num_steps=SAMPLER_STEPS):
        self.inner, self.action_dim = inner, action_dim
        self.temperature, self.num_steps = float(temperature), int(num_steps)

    def sample_actions(self, rng, observation, *, num_steps=None, noise=None):
        del num_steps  # fixed to the training protocol's 10 Euler steps
        observation = native_model.preprocess_observation(None, observation, train=False)
        if noise is None:
            shape = (observation.state.shape[0], self.inner.action_horizon, self.action_dim)
            noise = self.temperature * jax.random.normal(rng, shape)
        return self.inner.sample_actions(observation, noise, num_steps=self.num_steps)


def load_for_inference(checkpoint_dir, *, temperature=None):
    """ResidualPolicy over a checkpoint (default temperature: the paper protocol of its benchmark)."""
    model, meta = load_model(checkpoint_dir)
    model.eval()
    temperature = DEFAULT_TEMPERATURE[meta["bench"]] if temperature is None else temperature
    policy = ResidualPolicy(model, model_config(meta).action_dim, temperature)
    graphdef, state = nnx.split(policy)
    return nnx.merge(graphdef, jax.device_put(state)), meta


def norm_dir(checkpoint_dir, meta, override=None):
    """Normalization statistics: an explicit directory, the checkpoint's assets/<id>, or the training-time path."""
    candidates = [Path(override)] if override else []
    candidates += [Path(checkpoint_dir) / "assets" / meta["norm_asset_id"],
                   Path(meta.get("norm_assets_dir", "")) / meta["norm_asset_id"]]
    for candidate in candidates:
        if (candidate / "norm_stats.json").is_file():
            return candidate
    raise FileNotFoundError(f"No norm_stats.json for {checkpoint_dir} (looked in {[str(c) for c in candidates]})")


def load_policy(checkpoint_dir, *, temperature=None, norm_stats_dir=None, seed=0):
    """openpi Policy: raw observation {images: {cam_high, cam_left_wrist, cam_right_wrist: (3,H,W) uint8},
    state, prompt} -> {"actions": (50, physical dim)} in the robot's own action space."""
    from openpi.policies.policy import Policy

    from spare import data

    policy, meta = load_for_inference(checkpoint_dir, temperature=temperature)
    dc = data.codec(meta["bench"], model_config(meta), norm_dir(checkpoint_dir, meta, norm_stats_dir))
    served = Policy(policy,
                    transforms=[*dc.data_transforms.inputs, transforms.Normalize(dc.norm_stats, use_quantiles=True),
                                *dc.model_transforms.inputs],
                    output_transforms=[*dc.model_transforms.outputs, transforms.Unnormalize(dc.norm_stats, use_quantiles=True),
                                       *dc.data_transforms.outputs],
                    metadata=dict(bench=meta["bench"], stage=meta["phase"], num_experts=meta["extra"]["num_experts"],
                                  temperature=policy.temperature, action_horizon=model_config(meta).action_horizon))
    served._rng = jax.random.key(seed)  # Policy(rng=...) cannot take a typed key
    return served

