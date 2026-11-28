"""CPU checks of the model invariants with dummy Gemma sizes and a small SigLIP."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from flax import traverse_util

from openpi.models import model as native_model
from openpi.models import pi0_config


@pytest.fixture(scope="module", autouse=True)
def small_vision():
    import openpi.models.siglip as siglip
    original = siglip.Module

    def small(**kwargs):
        kwargs["variant"] = "S/16"
        return original(**kwargs)

    siglip.Module = small
    yield
    siglip.Module = original


def config():
    return pi0_config.Pi0Config(pi05=True, action_dim=32, action_horizon=50, paligemma_variant="dummy", action_expert_variant="dummy")


def observation(batch=2):
    rng = np.random.default_rng(0)
    images = {k: rng.uniform(-1, 1, (batch, 224, 224, 3)).astype(np.float32) for k in ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")}
    tokens = rng.integers(1, 1000, (batch, 200)).astype(np.int32)
    mask = np.zeros((batch, 200), bool)
    mask[:, :24] = True
    raw = dict(image=images, image_mask={k: np.ones(batch, bool) for k in images}, state=np.zeros((batch, 32), np.float32),
               tokenized_prompt=tokens, tokenized_prompt_mask=mask)
    obs = native_model.Observation.from_dict(jax.tree.map(jnp.asarray, raw))
    return native_model.preprocess_observation(None, obs, train=False)


def build(k, base=None, columns=None):
    from spare import model as rm
    return rm.ResidualMoE(config(), k, 64, nnx.Rngs(0), base_experts=base, column_experts=columns)


def tree_of(model):
    return jax.tree.map(np.asarray, nnx.state(model).to_pure_dict())


def with_tree(k, tree, base=None, columns=None):
    graphdef, state = nnx.split(build(k, base, columns))
    state.replace_by_pure_dict(tree)
    return nnx.merge(graphdef, state)


def perturb_heads(tree, seed):
    rng = np.random.default_rng(seed)
    flat = traverse_util.flatten_dict(tree)
    for key, value in flat.items():
        if value is not None and any(str(k) in ("action_out_proj", "g_in_proj", "out") for k in key):
            flat[key] = (rng.normal(size=value.shape) * 0.05).astype(value.dtype)
    return traverse_util.unflatten_dict(flat)


@pytest.fixture(scope="module")
def parent():
    from spare import model as rm
    raw = tree_of(build(4))
    reference = nnx.state(nnx.eval_shape(lambda: build(4))).to_pure_dict()
    experts = rm.expert_init(raw["base"], reference["experts"], 0.05, 7)
    return dict(raw, experts=experts)


def sample(model, obs):
    noise = jax.random.normal(jax.random.key(3), (obs.state.shape[0], 50, 32))
    return np.asarray(model.sample_actions(obs, noise, num_steps=2))


def test_fresh_experts_equal_g(parent):
    """Zero output heads and v_G projections: the stage-1 policy starts exactly at G."""
    obs = observation()
    model = with_tree(4, parent)
    context = model.prepare_context(obs)
    x, t = jnp.zeros((2, 50, 32)), jnp.full((2,), 0.5)
    _, residuals = model.velocities(context, obs, x, t)
    assert np.all(np.asarray(residuals) == 0)


@pytest.mark.parametrize("columns", [None, [0, 1, 2, 3, 4, 5, 0, 1, 2, 3]], ids=["expansion", "growth"])
def test_closed_columns_keep_parent(parent, columns):
    """Appending experts and closed router columns leaves the deployed policy unchanged."""
    from spare import model as rm
    obs = observation()
    trained = perturb_heads(parent, 1)  # a parent whose experts and router are not trivial
    k = 5 if columns is None else 6
    reference = nnx.state(nnx.eval_shape(lambda: build(k, 4, columns))).to_pure_dict()
    child = rm.expand_tree(trained, reference, perturbation=0.05, seed=7)
    np.testing.assert_array_equal(sample(with_tree(4, trained), obs), sample(with_tree(k, child, 4, columns), obs))


def test_growth_loss_finite(parent):
    from spare import model as rm
    obs = observation(4)
    columns = [0, 1, 2, 3, 4, 5, 0, 1, 2, 3]
    trained = perturb_heads(parent, 2)
    reference = nnx.state(nnx.eval_shape(lambda: build(6, 4, columns))).to_pure_dict()
    student = with_tree(6, rm.expand_tree(trained, reference, perturbation=0.05, seed=7), 4, columns)
    teacher = with_tree(4, trained)
    actions = jax.random.normal(jax.random.key(1), (4, 50, 32))
    mask = jnp.zeros((4, 50, 32)).at[..., :14].set(1)
    ctl = dict(lam=np.float32(0.5), stick=np.float32(0.1), task_to_new=np.array([-1, 4, 5], np.int32))
    loss, metrics = rm.growth_loss(student, obs, actions, mask, jnp.array([True, False, False, True]), jnp.array([0, 1, 2, 0]),
                                   jax.random.key(0), ctl, parent=teacher, capacity=2, parent_columns=4, parent_experts=4,
                                   router_weight=1., retention_weight=1., train=False)
    assert np.isfinite(float(loss))
    assert float(metrics["loss_keep"]) >= 0 and float(metrics["loss_feature"]) < 1e-6  # student prefix == parent prefix at init
