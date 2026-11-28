"""SPARE: a shared pi0.5 generalist G plus a library of residual action experts.

    v = v_G + Delta_k,   k = router top-1 over the experts, chosen once per action chunk

Every expert is a complete gemma_300m action branch that reads the frozen VLM prefix (tokens and per-layer KV cache)
and the stop-gradient generalist velocity sg(v_G). Its output head and its v_G input projection start at zero, so a
freshly initialized expert leaves the policy exactly equal to G.

The router attention-pools the stop-gradient prefix tokens. Its stage-1 output layer scores G alone plus the K stage-1
experts (column 0, G alone, is never deployed). Every later stage appends router columns through extension heads,

    logit_new = logsumexp(previous logits) + ext(h),

with kernel 0 and bias -4, so a new column starts closed and the parent's top-1 route is unchanged. A column maps to a
physical expert (`column_experts`): a stage that adds experts also appends one reuse column per old expert, so new
tasks can be routed to an old expert without using new capacity.

Training objectives:
  stage1_loss      stage 1: G and K experts from pi05_base, task-group warm-up then router self-assignment
  expansion_loss   one appended expert, everything else frozen (RoboCasa stages 2-3)
  growth_loss      appended experts + reuse columns with the shared VLM prefix trained, old tasks anchored to the frozen
                   parent on replay samples by output, feature and routing terms (RoboTwin stages 2-3)
"""
import math

from flax import nnx
from flax import traverse_util
import flax.nnx.bridge as nnx_bridge
import jax
import jax.numpy as jnp
import numpy as np

from openpi.models import gemma
from openpi.models import model as native_model
from openpi.models import pi0
from openpi.shared import nnx_utils

EXT_BIAS = -4.0


# ---------------------------------------------------------------------------------------------------- modules


class Router(nnx.Module):
    """Attention-pool the prefix tokens, then score G alone plus each expert column."""

    def __init__(self, context_width, width, outputs, rngs, extensions=0):
        self.width = width
        self.key = nnx.Linear(context_width, width, rngs=rngs)
        self.value = nnx.Linear(context_width, width, rngs=rngs)
        self.query = nnx.Param(jax.random.normal(rngs.params(), (width,)) * .02)
        self.hidden = nnx.Linear(width, width, rngs=rngs)
        # Zero output: the router starts uniform and learns only from assignment targets.
        self.out = nnx.Linear(width, outputs, kernel_init=nnx.initializers.zeros, rngs=rngs)
        if extensions:  # absent in stage 1, so stage-1 trees have no `ext` leaves
            self.ext = [nnx.Linear(width, 1, kernel_init=nnx.initializers.zeros,
                                   bias_init=nnx.initializers.constant(EXT_BIAS), rngs=rngs) for _ in range(extensions)]

    def __call__(self, tokens, mask, extensions=None):
        """Logits (B, outputs + extensions); `extensions` < all reproduces an earlier stage's router exactly."""
        x = tokens.astype(jnp.float32)
        attention = jnp.einsum("bld,d->bl", self.key(x), self.query.value) / math.sqrt(self.width)
        attention = jax.nn.softmax(jnp.where(mask, attention, -1e30), -1)
        pooled = jnp.einsum("bl,bld->bd", attention, self.value(x))
        hidden = nnx.swish(self.hidden(pooled))
        logits = self.out(hidden)
        heads = list(getattr(self, "ext", []))
        for head in heads[:len(heads) if extensions is None else extensions]:
            logits = jnp.concatenate([logits, jax.nn.logsumexp(logits, -1, keepdims=True) + head(hidden)], -1)
        return logits


class ResidualExpert(nnx.Module):
    """A pi0.5 action branch (stream-1 Gemma, action/time projections) without a VLM copy, conditioned on sg(v_G).

    The suffix embedding is pi0.5's own; an independent zero-initialized projection of the generalist velocity is added
    to every action token. Attention over the shared prefix KV, adaRMS time conditioning and the output projection are
    the native implementation.
    """

    def __init__(self, config, rngs):
        self.shard_suffix_activations = False
        self.action_horizon = config.action_horizon
        self.action_dim = config.action_dim
        action_cfg = gemma.get_config(config.action_expert_variant)
        prefix_cfg = gemma.get_config(config.paligemma_variant)
        self.llm = nnx_bridge.ToNNX(gemma.Module(
            configs=[prefix_cfg, action_cfg], embed_dtype=config.dtype, adarms=True, shard_activations=False))
        suffix = jnp.zeros((1, 1, action_cfg.width), dtype=config.dtype)
        cache = tuple(jnp.zeros((action_cfg.depth, 1, 1, action_cfg.num_kv_heads, action_cfg.head_dim), dtype=config.dtype)
                      for _ in range(2))
        self.llm.lazy_init(
            [None, suffix], positions=jnp.ones((1, 1), jnp.int32), mask=jnp.ones((1, 1, 2), bool), kv_cache=cache,
            adarms_cond=[None, jnp.zeros((1, action_cfg.width), dtype=config.dtype)], rngs=rngs)
        self.action_in_proj = nnx.Linear(config.action_dim, action_cfg.width, rngs=rngs)
        self.time_mlp_in = nnx.Linear(action_cfg.width, action_cfg.width, rngs=rngs)
        self.time_mlp_out = nnx.Linear(action_cfg.width, action_cfg.width, rngs=rngs)
        self.action_out_proj = nnx.Linear(action_cfg.width, config.action_dim, rngs=rngs)
        self.g_in_proj = nnx.Linear(config.action_dim, action_cfg.width, use_bias=False,
                                    kernel_init=nnx.initializers.zeros, rngs=rngs)

    @property
    def pi05(self):
        return True

    def embed_suffix(self, observation, inputs, timestep):
        noisy, g = inputs
        if noisy.shape != g.shape:
            raise ValueError(f"G velocity and noisy action shapes differ: {g.shape}, {noisy.shape}")
        suffix, mask, ar, cond = pi0.Pi0.embed_suffix(self, observation, noisy, timestep)
        suffix = suffix.at[:, -self.action_horizon:].add(self.g_in_proj(jax.lax.stop_gradient(g)))
        return suffix, mask, ar, cond


def masked_position_error(prediction, target, valid_mask):
    """Per-position squared error averaged over the valid action dimensions (NaN-safe), and whether it is valid."""
    mask = jnp.broadcast_to(jnp.asarray(valid_mask, bool), target.shape)
    delta = jnp.where(mask, prediction, 0.0) - jnp.where(mask, target, 0.0)
    count = jnp.sum(mask, -1)
    error = jnp.sum(jnp.square(delta), -1) / jnp.maximum(count, 1)
    return error, count > 0


def branch_velocity(branch, context, observation, inputs, time):
    """Flow velocity of G (a pi0.Pi0) or of an expert over the cached prefix context."""
    suffix, suffix_mask, suffix_ar, cond = branch.embed_suffix(observation, inputs, time)
    suffix_attention = pi0.make_attn_mask(suffix_mask, suffix_ar)
    prefix_attention = jnp.broadcast_to(context["mask"][:, None, :],
                                        (suffix.shape[0], suffix.shape[1], context["mask"].shape[1]))
    attention = jnp.concatenate([prefix_attention, suffix_attention], -1)
    positions = jnp.sum(context["mask"], -1)[:, None] + jnp.cumsum(suffix_mask, -1) - 1
    llm = branch.PaliGemma.llm if isinstance(branch, pi0.Pi0) else branch.llm
    (_, output), _ = llm([None, suffix], positions=positions, mask=attention,
                         kv_cache=context["kv"], adarms_cond=[None, cond], deterministic=True)
    return branch.action_out_proj(output[:, -branch.action_horizon:])


class ResidualMoE(nnx.Module):
    def __init__(self, config, num_experts, router_width, rngs, base_experts=None, column_experts=None):
        """config: openpi Pi0Config (pi05). base_experts: the stage-1 expert count (router `out` has 1 + base columns).

        column_experts: the expert (0..K-1) each router column 1..C deploys. Default: column m+1 -> expert m (C = K).
        A growth stage appends columns for its new experts and reuse columns that point at old experts."""
        base_experts = num_experts if base_experts is None else base_experts
        columns = tuple(range(num_experts)) if column_experts is None else tuple(int(e) for e in column_experts)
        if columns[:base_experts] != tuple(range(base_experts)) or set(columns) != set(range(num_experts)):
            raise ValueError(f"column_experts must start with the base experts and cover all {num_experts}: {columns}")
        self.num_experts = num_experts
        self.base_experts = base_experts
        self.column_experts = columns
        self.action_horizon = config.action_horizon
        self.base = pi0.Pi0(config, rngs)
        self.experts = [ResidualExpert(config, rngs) for _ in range(num_experts)]
        self.router = Router(gemma.get_config(config.paligemma_variant).width, router_width, base_experts + 1, rngs,
                             extensions=len(columns) - base_experts)

    @property
    def num_columns(self):
        return len(self.column_experts)

    @property
    def identity_columns(self):
        return self.column_experts == tuple(range(self.num_experts))

    def top1_weights(self, probs):
        """(B, 1+C) router probabilities -> (B, 1+K) one-hot weights of G and the experts: G plus the expert of the
        highest-scoring column (column 0, G alone, is not a candidate)."""
        mapping = jnp.asarray(self.column_experts[:probs.shape[-1] - 1])
        k = int(max(self.column_experts[:probs.shape[-1] - 1])) + 1
        return jax.nn.one_hot(1 + mapping[jnp.argmax(probs[:, 1:], -1)], k + 1)

    def prepare_context(self, observation, detach=True):
        prefix, mask, ar = self.base.embed_prefix(observation)
        positions = jnp.cumsum(mask, -1) - 1
        (tokens, _), kv = self.base.PaliGemma.llm(
            [prefix, None], positions=positions, mask=pi0.make_attn_mask(mask, ar), deterministic=True)
        context = dict(tokens=tokens, mask=mask, kv=kv)
        return jax.tree.map(jax.lax.stop_gradient, context) if detach else context

    def velocities(self, context, observation, noisy, time, train_g=False, num_experts=None, detach_experts=True,
                   vectorize_experts=False):
        """G's velocity (B,H,D) and the first `num_experts` (default all) experts' residuals (B,K,H,D).

        With train_g, G (and through it the VLM prefix) receives gradient. Experts read a detached prefix unless
        detach_experts is False (growth_loss: the prefix then also learns through the experts' losses)."""
        g = branch_velocity(self.base, context, observation, noisy, time)
        if not train_g:
            g = jax.lax.stop_gradient(g)
        expert_context = jax.tree.map(jax.lax.stop_gradient, context) if detach_experts else context
        experts = self.experts[:num_experts or self.num_experts]
        expert_inputs = (noisy, jax.lax.stop_gradient(g))
        if vectorize_experts:
            graphdef = nnx.graphdef(experts[0])
            states = jax.tree.map(lambda *values: jnp.stack(values), *(nnx.state(expert) for expert in experts))

            def expert_velocity(state):
                return branch_velocity(nnx.merge(graphdef, state), expert_context, observation, expert_inputs, time)

            residuals = jnp.moveaxis(jax.vmap(expert_velocity)(states), 0, 1)
        else:
            residuals = jnp.stack([branch_velocity(e, expert_context, observation, expert_inputs, time) for e in experts], 1)
        return g, residuals

    def router_logits(self, context, num_experts=None):
        """(B, 1+C) logits; num_experts < K gives the logits of the ancestor stage with that many experts (only for
        the default one-column-per-expert map)."""
        if num_experts is None or num_experts == self.num_experts:
            extensions = None
        elif self.identity_columns:
            extensions = num_experts - self.base_experts
        else:
            raise NotImplementedError("Ancestor logits of a growth stage with reuse columns")
        return self.router(jax.lax.stop_gradient(context["tokens"]), context["mask"], extensions)

    def sample_actions(self, observation, noise, *, num_steps=10, num_experts=None):
        """Euler integration from t=1 to 0 of v_G + Delta_k with the router's top-1 expert, chosen once per chunk.
        num_experts < K runs the ancestor stage exactly."""
        context = self.prepare_context(observation)
        k = num_experts or self.num_experts
        mix = self.top1_weights(jax.nn.softmax(self.router_logits(context, k), -1))[:, 1:]
        dt = -1.0 / num_steps

        def step(carry):
            x, time = carry
            g, residuals = self.velocities(context, observation, x, jnp.broadcast_to(time, x.shape[0]), num_experts=k)
            return x + dt * (g + jnp.einsum("bk,bkhd->bhd", mix, residuals)), time + dt

        return jax.lax.while_loop(lambda carry: carry[1] >= -dt / 2, step, (noise, 1.0))[0]


# ---------------------------------------------------------------------------------------------------- trainable sets


G_PREFIX = nnx_utils.PathRegex(r"base/PaliGemma/img/.*|base/PaliGemma/llm/(?!.*_1(?:/|$)).*")  # SigLIP + Gemma stream 0


def expansion_trainable(num_experts, base_experts):
    """Only the newest expert and the newest router extension head."""
    newest, head = str(num_experts - 1), str(num_experts - base_experts - 1)

    def newest_only(path, _):
        path = tuple(str(p) for p in path)
        return path[:2] == ("experts", newest) or path[:3] == ("router", "ext", head)

    return nnx.All(nnx.Param, newest_only)


def growth_trainable(experts, heads):
    """Only the given (new) experts and router extension heads."""
    experts, heads = {str(e) for e in experts}, {str(h) for h in heads}

    def selected(path, _):
        path = tuple(str(p) for p in path)
        return (path[0] == "experts" and path[1] in experts) or (path[:2] == ("router", "ext") and path[2] in heads)

    return nnx.All(nnx.Param, selected)


def prefix_growth_trainable(experts, heads, old=False, g_action=False):
    """growth_trainable plus the shared VLM prefix; with old the parent's experts and with g_action G's action branch
    train as well (absorption). The router trunk and the parent's router columns always stay frozen."""
    trainable = nnx.Any(growth_trainable(experts, heads), nnx.All(nnx.Param, G_PREFIX))
    if g_action:
        trainable = nnx.Any(trainable, nnx.All(nnx.Param, lambda path, _: str(path[0]) == "base"))
    if old:
        trainable = nnx.Any(trainable, nnx.All(nnx.Param, lambda path, _: str(path[0]) == "experts"))
    return trainable


def parameter_group(path, parent_experts):
    """Reporting group of a parameter path."""
    head = str(path[0])
    if head == "base":
        return "g_prefix" if G_PREFIX(path, None) else "g_action"
    if head == "experts":
        return "old_experts" if int(str(path[1])) < parent_experts else "new_experts"
    return head


def group_norms(tree, parent_experts, name):
    """Global norm of each parameter group of a trainable-shaped State."""
    squares = {}
    for path, leaf in tree.flat_state().items():
        if leaf.value is None:
            continue
        group = parameter_group(path, parent_experts)
        squares[group] = squares.get(group, 0.) + jnp.sum(jnp.square(leaf.value))
    return {f"{name}_{group}": jnp.sqrt(value) for group, value in squares.items()}


# ---------------------------------------------------------------------------------------------------- shared pieces


def per_sample_error(prediction, target, mask):
    error, valid = masked_position_error(prediction, target, mask)
    return jnp.sum(jnp.where(valid, error, 0), -1) / jnp.maximum(jnp.sum(valid, -1), 1)


def flow_draw(rng, actions, mask):
    """tau ~ Beta(1.5, 1), x_tau = tau eps + (1 - tau) A, target u = eps - A."""
    noise_rng, time_rng = jax.random.split(rng)
    safe = jnp.where(mask, actions, 0.)
    noise = jax.random.normal(noise_rng, actions.shape)
    time = jax.random.beta(time_rng, 1.5, 1, actions.shape[:-2]) * .999 + .001
    noisy = time[:, None, None] * noise + (1 - time[:, None, None]) * safe
    return noisy, time, noise - safe


def candidate_errors(model, context, observation, actions, mask, rngs, train_g=False):
    """Per-sample flow errors of every candidate under shared (t, noise) draws.

    Returns the first draw's errors with gradient (B,K+1; column 0 = G alone), the stop-gradient mean over all draws
    (B,K+1), and the first draw's residuals (B,K,H,D).
    """
    draws = []
    for index, rng in enumerate(rngs):
        noisy, time, target = flow_draw(rng, actions, mask)
        g, residuals = model.velocities(context, observation, noisy, time, train_g=train_g)
        if index:
            g, residuals = jax.lax.stop_gradient(g), jax.lax.stop_gradient(residuals)
        errors = [per_sample_error(g, target, mask)]
        errors += [per_sample_error(g + residuals[:, m], target, mask) for m in range(model.num_experts)]
        draws.append((jnp.stack(errors, -1), residuals))
    mean = jax.lax.stop_gradient(sum(d[0] for d in draws) / len(draws))
    return draws[0][0], mean, draws[0][1]


def pooled_features(context):
    """L2-normalized masked mean of the prefix outputs (probe diagnostic)."""
    tokens = context["tokens"].astype(jnp.float32)
    mask = context["mask"][..., None]
    mean = jnp.sum(jnp.where(mask, tokens, 0), 1) / jnp.maximum(jnp.sum(mask, 1), 1)
    return mean / jnp.maximum(jnp.linalg.norm(mean, axis=-1, keepdims=True), 1e-6)


def _subset_mean(values, selected):
    selected = selected.reshape(selected.shape + (1,) * (values.ndim - 1))
    return jnp.sum(jnp.where(selected, values, 0), 0) / jnp.maximum(jnp.sum(selected), 1)


def top1(logits):
    """Deployed candidate 1..K: the highest-scoring expert column (G alone is never deployed)."""
    return 1 + jnp.argmax(logits[:, 1:], -1)


def select_residual(residuals, choice):
    """residuals (B,K,H,D), candidate (B,) in 1..K -> (B,H,D)."""
    return jnp.take_along_axis(residuals, (choice - 1)[:, None, None, None], 1)[:, 0]


# ---------------------------------------------------------------------------------------------------- stage 1


def route_assign(logits, pseudo, ctl, rng):
    """Router-driven assignment: the router's top expert (balance bias on the logits, epsilon exploration), or the
    task-group pseudo-label with probability lam. G alone is never a candidate."""
    num = logits.shape[-1] - 1
    explore_rng, pick_rng, label_rng, tie_rng = jax.random.split(rng, 4)
    # A zero-initialized router gives exactly tied logits; break ties randomly instead of always picking expert 1.
    ties = 1e-6 * jax.random.uniform(tie_rng, logits[:, 1:].shape)
    scores = jax.lax.stop_gradient(logits[:, 1:]) + ctl["bias"] + ties
    router_choice = 1 + jnp.argmax(scores, -1)
    explore = jax.random.bernoulli(explore_rng, ctl["eps"], router_choice.shape)
    router_choice = jnp.where(explore, 1 + jax.random.randint(pick_rng, router_choice.shape, 0, num), router_choice)
    use_label = jax.random.bernoulli(label_rng, ctl["lam"], router_choice.shape)
    return jnp.where(use_label, pseudo, router_choice), router_choice, use_label


def sticky_target(mean_errors, current, best_expert, margin):
    """Self-assignment target with hysteresis: keep the current expert unless the best one beats it by a relative
    margin, so flow-draw noise in the error estimate does not flip samples between experts."""
    current_error = jnp.take_along_axis(mean_errors, current[:, None], 1)[:, 0]
    best_error = jnp.take_along_axis(mean_errors, best_expert[:, None], 1)[:, 0]
    return jnp.where(best_error < (1 - margin) * current_error, best_expert, current)


def stage1_loss(model, observation, actions, mask, tasks, rng, ctl, router_weight):
    """Stage 1 (G trainable from pi05_base): every sample trains G + its assigned expert.

    The router decides which expert trains on each sample (or the sample's task-group label with probability lam,
    the warm-up); the router learns, by cross-entropy, the lowest-error expert with hysteresis (or the label).
    """
    aug_rng, draw_a, draw_b, assign_rng = jax.random.split(rng, 4)
    observation = native_model.preprocess_observation(aug_rng, observation, train=True)
    mask = jnp.broadcast_to(jnp.asarray(mask, bool), actions.shape)
    context = model.prepare_context(observation, detach=False)
    errors, mean_errors, _ = candidate_errors(model, context, observation, actions, mask, (draw_a, draw_b), train_g=True)
    pseudo = 1 + ctl["task_to_group"][tasks]
    logits = model.router_logits(context)
    best_expert = 1 + jnp.argmin(mean_errors[:, 1:], -1)
    choice, self_choice, use_label = route_assign(logits, pseudo, ctl, assign_rng)
    # Hysteresis is measured from the router's own pick (before exploration), not from an explored expert.
    current = 1 + jnp.argmax(jax.lax.stop_gradient(logits[:, 1:]) + ctl["bias"], -1)
    router_target = jnp.where(use_label, pseudo, sticky_target(mean_errors, current, best_expert, ctl["stick"]))
    onehot = jax.nn.one_hot(choice, model.num_experts + 1)
    assigned = jnp.sum(onehot * errors, -1)
    loss_expert = jnp.mean(assigned)
    log_probs = jax.nn.log_softmax(logits, -1)
    loss_router = -jnp.mean(jnp.sum(jax.nn.one_hot(router_target, model.num_experts + 1) * log_probs, -1))
    probs = jnp.exp(log_probs)
    self_onehot = jax.nn.one_hot(self_choice, model.num_experts + 1)
    expert_self = self_onehot[:, 1:]
    metrics = dict(
        loss_expert=loss_expert, loss_router=loss_router, err_g=jnp.mean(errors[:, 0]),
        err_assigned=jnp.mean(jnp.sum(onehot * mean_errors, -1)), err_best_expert=jnp.mean(jnp.min(mean_errors[:, 1:], -1)),
        err_by_candidate=jnp.mean(mean_errors, 0), usage=jnp.mean(onehot, 0), self_usage=jnp.mean(self_onehot, 0),
        self_expert_share=jnp.sum(expert_self, 0) / jnp.maximum(jnp.sum(expert_self), 1),
        pseudo_usage=jnp.mean(jax.nn.one_hot(pseudo - 1, model.num_experts), 0),
        agree_best_pseudo=jnp.mean(best_expert == pseudo), router_acc=jnp.mean(jnp.argmax(logits, -1) == choice),
        router_target_acc=jnp.mean(jnp.argmax(logits, -1) == router_target), choice_is_best=jnp.mean(choice == best_expert),
        router_p_mean=jnp.mean(probs, 0), router_p_max=jnp.mean(jnp.max(probs, -1)))
    return loss_expert + router_weight * loss_router, metrics


def probe_outputs(model, observation, actions, mask, rng, num_draws):
    """Forward-only stage-1 diagnostics on a fixed probe batch (no augmentation)."""
    observation = native_model.preprocess_observation(None, observation, train=False)
    mask = jnp.broadcast_to(jnp.asarray(mask, bool), actions.shape)
    context = model.prepare_context(observation)
    _, mean_errors, residuals = candidate_errors(model, context, observation, actions, mask,
                                                 tuple(jax.random.split(rng, num_draws)))
    probs = jax.nn.softmax(model.router_logits(context), -1)
    noisy, time, target = flow_draw(rng, actions, mask)
    g, residuals = model.velocities(context, observation, noisy, time)
    mixed = per_sample_error(g + jnp.einsum("bk,bkhd->bhd", probs[:, 1:], residuals), target, mask)
    flat = residuals.reshape(*residuals.shape[:2], -1)
    pair = jnp.mean(jnp.square(flat[:, :, None] - flat[:, None]), -1)  # (B,K,K)
    norm = jnp.mean(jnp.square(flat), -1)  # (B,K)
    return dict(errors=mean_errors, probs=probs, mixed_error=mixed, pair_distance=pair, residual_norm=norm)


# ---------------------------------------------------------------------------------------------------- later stages


def parent_replay_target(parent_logits, parent_column_experts, parent_g, parent_residuals):
    """The frozen parent's deployed velocity on replay samples. parent_logits (B, 1+C) over G and the parent's C router
    columns; parent_column_experts (C,) the physical expert (0-based) of each column, reuse columns included;
    parent_residuals (B, K_parent, H, D). Returns (column 1..C, expert 0..K_parent-1, stop-gradient velocity)."""
    column = top1(parent_logits)
    expert = jnp.asarray(parent_column_experts, jnp.int32)[column - 1]
    return column, expert, jax.lax.stop_gradient(parent_g + select_residual(parent_residuals, expert + 1))


def parent_velocity(logits, g, residuals):
    """The frozen parent's deployed (top-1) velocity from a K-expert student whose G, old experts and old router columns
    are the parent: logits[:, :K] are exactly the parent's logits (recursive extension columns)."""
    k = residuals.shape[1]
    choice = top1(jax.lax.stop_gradient(logits[:, :k]))
    return jax.lax.stop_gradient(g + select_residual(residuals[:, :k - 1], choice)), choice


def expansion_loss(model, observation, actions, mask, is_replay, rng, *, router_weight, retention_weight, train=True,
                   num_draws=2, stick=0.):
    """One appended expert; G, the old experts, the router trunk and the old columns are the frozen parent.

    (a) The newest expert (G + Delta_K) regresses the demonstration flow on new samples and the parent's deployed
        velocity (G + its top-1 old expert at the same x_t, t) on replay samples.
    (b) Router CE: new samples -> the lowest-error expert (mean over draws), kept on the currently deployed expert unless
        the best one is better by the relative margin `stick`; replay samples -> the parent's top-1 expert.
    (c) Retention: mean over replay samples of p_new^2.
    """
    aug_rng, *draw_rngs = jax.random.split(rng, 1 + num_draws)
    observation = native_model.preprocess_observation(aug_rng if train else None, observation, train=train)
    mask = jnp.broadcast_to(jnp.asarray(mask, bool), actions.shape)
    is_replay = jnp.asarray(is_replay, bool)
    k = model.num_experts
    context = model.prepare_context(observation)
    logits = model.router_logits(context)  # gradient reaches only the newest extension head
    candidates, first = [], None
    for index, draw in enumerate(draw_rngs):
        noisy, time, flow = flow_draw(draw, actions, mask)
        g, residuals = model.velocities(context, observation, noisy, time)
        if index:
            residuals = jax.lax.stop_gradient(residuals)
        else:
            first = (g, residuals, flow)
        candidates.append(jnp.stack([per_sample_error(g + residuals[:, m], flow, mask) for m in range(k)], -1))
    g, residuals, flow = first
    parent_v, parent_choice = parent_velocity(logits, g, residuals)
    target = jnp.where(is_replay[:, None, None], parent_v, flow)
    new_error = per_sample_error(g + residuals[:, -1], target, mask)
    loss_new = jnp.mean(new_error)

    errors = jax.lax.stop_gradient(sum(candidates) / len(candidates))  # (B,K) vs demonstration, experts 1..K
    best = 1 + jnp.argmin(errors, -1)
    current = top1(jax.lax.stop_gradient(logits))
    pick = lambda column: jnp.take_along_axis(errors, (column - 1)[:, None], -1)[:, 0]
    best = jnp.where(pick(best) < (1 - stick) * pick(current), best, current)
    router_target = jnp.where(is_replay, parent_choice, best)
    log_probs = jax.nn.log_softmax(logits, -1)
    loss_router = -jnp.mean(jnp.take_along_axis(log_probs, router_target[:, None], -1)[:, 0])
    p_new = jnp.exp(log_probs[:, -1])
    loss_retention = _subset_mean(jnp.square(p_new), is_replay)

    new = ~is_replay
    choice = top1(jax.lax.stop_gradient(logits))  # deployed top-1 of the student
    deployed = g + select_residual(jax.lax.stop_gradient(residuals), choice)
    deploy_vs_parent = per_sample_error(deployed, parent_v, mask)
    usage = jax.nn.one_hot(choice - 1, k)
    acc = (choice == router_target).astype(jnp.float32)
    metrics = dict(
        loss_new_expert=loss_new, loss_router=loss_router, loss_retention=loss_retention,
        new_expert_native_err_new=_subset_mean(new_error, new), new_expert_distill_err_replay=_subset_mean(new_error, is_replay),
        err_by_expert_new=_subset_mean(errors, new), err_by_expert_replay=_subset_mean(errors, is_replay),
        err_g_new=_subset_mean(per_sample_error(g, flow, mask), new), err_best_new=_subset_mean(jnp.min(errors, -1), new),
        err_parent_deploy_new=_subset_mean(pick(parent_choice), new), err_deploy_new=_subset_mean(pick(choice), new),
        err_deploy_replay=_subset_mean(pick(choice), is_replay), err_parent_deploy_replay=_subset_mean(pick(parent_choice), is_replay),
        deploy_vs_parent_replay=_subset_mean(deploy_vs_parent, is_replay), deploy_vs_parent_new=_subset_mean(deploy_vs_parent, new),
        usage_new=_subset_mean(usage, new), usage_replay=_subset_mean(usage, is_replay),
        parent_usage_replay=_subset_mean(jax.nn.one_hot(parent_choice - 1, k), is_replay),
        best_usage_new=_subset_mean(jax.nn.one_hot(best - 1, k), new),
        new_selected_new=_subset_mean((choice == k).astype(jnp.float32), new),
        new_selected_replay=_subset_mean((choice == k).astype(jnp.float32), is_replay),
        router_acc=jnp.mean(acc), router_acc_new=_subset_mean(acc, new), router_acc_replay=_subset_mean(acc, is_replay),
        p_new_new=_subset_mean(p_new, new), p_new_replay=_subset_mean(p_new, is_replay),
        p_new_max_replay=jnp.max(jnp.where(is_replay, p_new, 0)), router_p_mean=jnp.mean(jnp.exp(log_probs), 0),
        replay_fraction=jnp.mean(is_replay.astype(jnp.float32)))
    return loss_new + router_weight * loss_router + retention_weight * loss_retention, metrics


def _relative_drift(student, teacher, batch_axis):
    """Per-sample mean squared change of a feature tensor relative to the teacher's mean square (batch on batch_axis)."""
    student = jnp.moveaxis(student.astype(jnp.float32), batch_axis, 0)
    teacher = jnp.moveaxis(teacher.astype(jnp.float32), batch_axis, 0)
    flat = lambda x: x.reshape(x.shape[0], -1)
    return jnp.mean(jnp.square(flat(student - teacher)), -1) / (jnp.mean(jnp.square(flat(teacher)), -1) + 1e-6)


GROWTH_RECIPES = {
    # (loss_version, train_old_experts, train_g_action)
    ("legacy", False, False): "expansion: new experts + prefix train; G action branch and old experts frozen",
    ("normalized_v1", True, True): "absorption: G action branch and old experts also train",
}


def growth_loss(model, observation, actions, mask, is_replay, tasks, rng, ctl, *, parent, capacity, parent_columns,
                parent_experts, router_weight, retention_weight, keep_weight=1., feature_weight=1., train=True, num_draws=2,
                train_old=False, train_g_action=False, loss_version="legacy"):
    """Growth stage with the shared VLM prefix trained.

    The student keeps the parent's experts and router columns and appends new experts, a closed column for each, and
    one closed reuse column per old expert. Assignment of a new sample (one H50 chunk): its task's warm-up expert (a new
    expert) with probability ctl["lam"], else the expert with the lowest flow error over all experts, old or new
    (sticky margin ctl["stick"] relative to the router's currently deployed expert). The router learns that expert's
    latest column (its own column for a new expert, the reuse column for an old one).

    The prefix (SigLIP and the Gemma prefix stream) trains through G and, on the first flow draw, through the experts.
    The fixed parent (the stage-start model, its own prefix) reads the replay samples of the batch (`capacity` rows, the
    same augmented images, noisy actions and flow times). Old tasks are protected on those replay samples:

        L_keep    = MSE(G + Delta_a0 through the trained prefix, sg(parent G0 + Delta0_a0))           (output)
        L_feature = relative squared change of the prefix tokens and every layer's K/V vs the parent  (feature)
        L_router  = CE(new chunks -> assigned column) over new samples
                    + CE(replay chunks -> the parent's top-1 column) over replay samples              (routing)
        L_ret     = (sum of new-column probabilities)^2 over replay samples                           (retention)

    and each new expert also regresses the parent's velocity on the replay samples; a0 is the parent's top-1 expert.

    legacy (expansion, train_old = train_g_action = False):
        L = sum_new_experts mean(assigned new + replay KD) + L_keep + L_feature + L_router + L_ret
    normalized_v1 (absorption, train_old = train_g_action = True; G's action branch and the old experts train):
        L = L_action (G + Delta_choice over every new sample) + mean_new_experts(replay KD) + L_keep + L_feature
            + L_router + L_ret
    """
    if (loss_version, bool(train_old), bool(train_g_action)) not in GROWTH_RECIPES:
        raise ValueError(f"Unsupported growth recipe {(loss_version, train_old, train_g_action)}; "
                         f"use one of {sorted(GROWTH_RECIPES)}")
    aug_rng, label_rng, *draw_rngs = jax.random.split(rng, 2 + num_draws)
    observation = native_model.preprocess_observation(aug_rng if train else None, observation, train=train)
    mask = jnp.broadcast_to(jnp.asarray(mask, bool), actions.shape)
    is_replay = jnp.asarray(is_replay, bool)
    new = ~is_replay
    k = model.num_experts
    mapping = jnp.asarray(model.column_experts)
    latest = {}
    for column, expert in enumerate(model.column_experts, 1):
        latest[expert] = column
    column_of = jnp.asarray([latest[e] for e in range(k)])
    context = model.prepare_context(observation, detach=False)
    logits = model.router_logits(context)  # the router reads detached tokens: it never trains the prefix
    candidates, first = [], None
    for index, draw in enumerate(draw_rngs):
        noisy, time, flow = flow_draw(draw, actions, mask)
        g, residuals = model.velocities(context, observation, noisy, time, train_g=not index, detach_experts=bool(index),
                                        vectorize_experts=True)
        if index:
            g, residuals = jax.lax.stop_gradient(g), jax.lax.stop_gradient(residuals)
        else:
            first = (g, residuals, noisy, time, flow)
        candidates.append(jnp.stack([per_sample_error(g + residuals[:, m], flow, mask) for m in range(k)], -1))
    g, residuals, noisy, time, flow = first
    errors = jax.lax.stop_gradient(sum(candidates) / len(candidates))  # (B,K) vs demonstration
    take = lambda values, index: jnp.take_along_axis(values, index[:, None], -1)[:, 0]
    frozen = jax.lax.stop_gradient(logits)
    deployed_column = 1 + jnp.argmax(frozen[:, 1:], -1)
    deployed = mapping[deployed_column - 1]
    best = jnp.argmin(errors, -1)
    self_choice = jnp.where(take(errors, best) < (1 - ctl["stick"]) * take(errors, deployed), best, deployed)
    pseudo = jnp.asarray(ctl["task_to_new"])[tasks]
    use_label = (pseudo >= 0) & jax.random.bernoulli(label_rng, ctl["lam"], pseudo.shape)
    choice = jnp.where(use_label, pseudo, self_choice)

    replay_first = jnp.argsort(new.astype(jnp.int8))[:capacity]
    pick = lambda value: jnp.take(value, replay_first, 0)
    valid = pick(is_replay)
    replay_observation = jax.tree.map(pick, observation)
    parent_context = parent.prepare_context(replay_observation)
    parent_g, parent_residuals = parent.velocities(parent_context, replay_observation, pick(noisy), pick(time))
    # parent_column (1-based router column, reuse columns included) is the routing target; parent_expert (0-based
    # physical expert) indexes every residual. The child keeps the parent's expert order.
    parent_column, parent_expert, parent_v = parent_replay_target(parent.router_logits(parent_context), parent.column_experts,
                                                                  parent_g, parent_residuals)
    g_r, residuals_r, mask_r = pick(g), pick(residuals), pick(mask)

    loss_keep = _subset_mean(per_sample_error(g_r + select_residual(residuals_r, parent_expert + 1), parent_v, mask_r), valid)
    drift_tokens = _relative_drift(pick(context["tokens"]), parent_context["tokens"], 0)
    student_kv = jax.tree.leaves(jax.tree.map(lambda value: jnp.take(value, replay_first, 1), context["kv"]))  # (layers, batch, ...)
    drift_kv = jnp.mean(jnp.stack([_relative_drift(s, t, 1) for s, t in zip(student_kv, jax.tree.leaves(parent_context["kv"]))]), 0)
    loss_feature = _subset_mean(0.5 * (drift_tokens + drift_kv), valid)

    loss_new, assigned, new_kd_terms = 0., [], []
    for m in range(parent_experts, k):
        on_new = new & (choice == m)
        error_new = per_sample_error(g + residuals[:, m], flow, mask)
        error_replay = per_sample_error(g_r + residuals_r[:, m], parent_v, mask_r)
        new_kd_terms.append(_subset_mean(error_replay, valid))
        summed = jnp.sum(jnp.where(on_new, error_new, 0)) + jnp.sum(jnp.where(valid, error_replay, 0))
        loss_new = loss_new + summed / jnp.maximum(jnp.sum(on_new) + jnp.sum(valid), 1)
        assigned.append(_subset_mean((choice == m).astype(jnp.float32), new))
    on_old = new & (choice < parent_experts)

    log_probs = jax.nn.log_softmax(logits, -1)
    router_ce_new = -take(log_probs, column_of[choice])
    router_ce_replay = -take(pick(log_probs), parent_column)  # the parent's column, not its expert
    loss_router = _subset_mean(router_ce_new, new) + _subset_mean(router_ce_replay, valid)
    p_new = jnp.sum(jnp.exp(log_probs[:, parent_columns + 1:]), -1)
    loss_retention = _subset_mean(jnp.square(pick(p_new)), valid)

    deploy_v = g + select_residual(jax.lax.stop_gradient(residuals), 1 + deployed)
    reuse_column = deployed_column > parent_columns
    metrics = dict(
        loss_new_experts=loss_new, loss_keep=loss_keep, loss_feature=loss_feature, loss_router=loss_router,
        loss_retention=loss_retention, feature_drift_tokens=_subset_mean(drift_tokens, valid), feature_drift_kv=_subset_mean(drift_kv, valid),
        deploy_vs_parent_replay=_subset_mean(per_sample_error(pick(deploy_v), parent_v, mask_r), valid),
        router_agree_replay=_subset_mean((pick(deployed) == parent_expert).astype(jnp.float32), valid),
        parent_reuse_column_replay=_subset_mean((parent_column > parent_experts).astype(jnp.float32), valid),
        err_by_expert_new=_subset_mean(errors, new), err_g_new=_subset_mean(per_sample_error(g, flow, mask), new),
        err_best_new=_subset_mean(jnp.min(errors, -1), new), err_deploy_new=_subset_mean(take(errors, deployed), new),
        usage_new=_subset_mean(jax.nn.one_hot(deployed, k), new), usage_replay=_subset_mean(jax.nn.one_hot(pick(deployed), k), valid),
        choice_usage_new=_subset_mean(jax.nn.one_hot(choice, k), new),
        new_expert_assigned_new=jnp.asarray(assigned, dtype=jnp.float32),
        router_acc_new=_subset_mean((deployed_column == column_of[choice]).astype(jnp.float32), new),
        router_expert_acc_new=_subset_mean((deployed == choice).astype(jnp.float32), new),
        router_best_expert_hit_new=_subset_mean((deployed == best).astype(jnp.float32), new),
        router_flow_regret_new=_subset_mean(take(errors, deployed) - jnp.min(errors, -1), new),
        loss_router_new=_subset_mean(router_ce_new, new),
        loss_router_replay=_subset_mean(router_ce_replay, valid),
        new_column_selected_new=_subset_mean(reuse_column.astype(jnp.float32), new),
        new_column_selected_replay=_subset_mean(pick(reuse_column).astype(jnp.float32), valid),
        p_new_new=_subset_mean(p_new, new), p_new_replay=_subset_mean(pick(p_new), valid),
        pseudo_used_new=_subset_mean(use_label.astype(jnp.float32), new), replay_fraction=jnp.mean(is_replay.astype(jnp.float32)))
    if loss_version == "normalized_v1":
        loss_old = _subset_mean(per_sample_error(g + select_residual(residuals, 1 + choice), flow, mask), on_old)
        loss_action = _subset_mean(per_sample_error(g + select_residual(residuals, 1 + choice), flow, mask), new)
        # Average the replay distillation over the appended experts, so the expert count does not rescale it.
        loss_new_kd = sum(new_kd_terms) / max(len(new_kd_terms), 1)
        metrics.update(loss_old_experts=loss_old, old_assigned_new=_subset_mean(on_old.astype(jnp.float32), new),
                       loss_action=loss_action, loss_new_kd=loss_new_kd, count_new=jnp.sum(new), count_replay=jnp.sum(valid),
                       count_new_by_expert=jnp.sum(jax.nn.one_hot(choice, k) * new[:, None], 0))
        total = (loss_action + loss_new_kd + keep_weight * loss_keep + feature_weight * loss_feature
                 + router_weight * loss_router + retention_weight * loss_retention)
    else:
        total = (loss_new + keep_weight * loss_keep + feature_weight * loss_feature + router_weight * loss_router
                 + retention_weight * loss_retention)
    return total, metrics


# ---------------------------------------------------------------------------------------------------- parameter trees


def restore_numpy(path):
    """Restore an orbax PyTree as numpy arrays, independent of the topology it was saved on."""
    import orbax.checkpoint as ocp
    with ocp.PyTreeCheckpointer() as checkpointer:
        metadata = checkpointer.metadata(path)
        tree = getattr(metadata, "tree", metadata)
        item = {key: tree[key] for key in tree}
        args = jax.tree.map(lambda _: ocp.ArrayRestoreArgs(restore_type=np.ndarray), item)
        return checkpointer.restore(path, ocp.args.PyTreeRestore(item=item, restore_args=args))


def int_keys(tree):
    """Orbax stores list indices as strings; nnx pure dicts use ints."""
    if not isinstance(tree, dict):
        return tree
    return {(int(k) if isinstance(k, str) and k.isdigit() else k): int_keys(v) for k, v in tree.items()}


def str_keys(tree):
    if not isinstance(tree, dict):
        return tree
    return {str(k): str_keys(v) for k, v in tree.items()}


def merge_trees(*trees):
    """Union of pure dicts with disjoint leaves."""
    flat = {}
    for tree in trees:
        flat.update(traverse_util.flatten_dict(int_keys(tree)))
    return traverse_util.unflatten_dict(flat)


def align_checkpoint_keys(loaded, reference):
    """Recover the integer list indices of an NNX pure dict from an orbax tree with string keys, strictly."""
    if not isinstance(reference, dict):
        return loaded
    if not isinstance(loaded, dict):
        raise ValueError("Checkpoint dictionary schema mismatch")
    result = {}
    used = set()
    for key, value in reference.items():
        stored_key = key
        if isinstance(key, int):
            if key in loaded and str(key) in loaded:
                raise ValueError("Ambiguous numeric checkpoint index")
            if key not in loaded and str(key) in loaded:
                stored_key = str(key)
        if stored_key not in loaded:
            raise KeyError(f"Missing checkpoint key: {key}")
        used.add(stored_key)
        result[key] = align_checkpoint_keys(loaded[stored_key], value)
    if set(loaded) != used:
        raise ValueError(f"Unexpected checkpoint keys: {set(loaded) - used}")
    return result


def expert_init(base_pure, expert_reference, perturbation, seed):
    """Every expert starts as a copy of G's action branch with its own perturbation and a zero head.

    The output head and the v_G projection are zero, so the deployed output equals G at step 0 whatever the hidden
    perturbation; the perturbation (relative to each matrix's RMS, seeded per expert) breaks expert symmetry.
    """
    native = traverse_util.flatten_dict(base_pure)
    output = {}
    for index, reference in expert_reference.items():
        rng = np.random.default_rng(seed + 1000 * int(index))
        for path, ref in traverse_util.flatten_dict(reference).items():
            if ref is None:
                output[(index, *path)] = None
                continue
            if path[0] == "g_in_proj":
                output[(index, *path)] = np.zeros(ref.shape, ref.dtype)
                continue
            original = ("PaliGemma", "llm", *path[1:]) if path[0] == "llm" else path
            if original not in native:
                raise KeyError(f"G misses expert leaf {path} mapped to {original}")
            value = np.asarray(native[original])
            if tuple(value.shape) != tuple(ref.shape):
                raise ValueError(f"Expert/G shape mismatch {path}: {ref.shape} vs {value.shape}")
            if path[0] == "action_out_proj":
                value = np.zeros(ref.shape, ref.dtype)
            elif perturbation and value.ndim > 1 and any(str(k).startswith(("q_einsum_", "kv_einsum_", "mlp_")) for k in path):
                source = value.astype(np.float32)
                rms = float(np.sqrt(np.mean(source * source)))
                if rms > 0:
                    value = source + rng.normal(0, perturbation * rms, source.shape)
            output[(index, *path)] = np.asarray(value).astype(ref.dtype)
    return traverse_util.unflatten_dict(output)


def expand_tree(parent, reference, *, perturbation, seed, ext_bias=EXT_BIAS):
    """Parent inference tree (K experts, C columns) -> the reference topology (K+n experts, C+h columns). Every parent
    leaf is copied exactly; each new expert is G's action branch (RMS perturbation of the hidden matrices, seeded per
    expert, zero output head and v_G projection); each new router extension head has kernel 0 and bias ext_bias, so
    every new column starts closed and the parent's top-1 route is unchanged."""
    parent = int_keys(parent)
    k, total = len(parent["experts"]), len(reference["experts"])
    if set(parent["experts"]) != set(range(k)) or set(reference["experts"]) != set(range(total)) or total < k:
        raise ValueError("Expansion appends experts to contiguous expert ids")
    new = expert_init(parent["base"], {m: reference["experts"][m] for m in range(k, total)}, perturbation, seed)
    ext = dict(parent["router"].get("ext", {}))
    heads = reference["router"]["ext"]
    if len(heads) <= len(ext):
        raise ValueError("Expansion appends at least one router column")
    for index in range(len(ext), len(heads)):
        head = heads[index]
        ext[index] = dict(kernel=np.zeros(head["kernel"].shape, head["kernel"].dtype),
                          bias=np.full(head["bias"].shape, ext_bias, head["bias"].dtype))
    return dict(parent, experts={**parent["experts"], **new}, router=dict(parent["router"], ext=ext))
