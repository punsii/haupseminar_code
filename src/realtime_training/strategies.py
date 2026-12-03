"""Deciding where to add and remove Gaussians, with one interface over gsplat's two ways.

A scene starts as a sparse cloud of points from COLMAP - far too few, and in the wrong
places, to look good. Training therefore has to keep editing the population: splitting
Gaussians where the image is still blurry, deleting ones that have faded to invisible.
gsplat calls this a "strategy", and ships two. Pick with --strategy:

  default  The approach from the original Gaussian Splatting paper. Where the rendering
           is still wrong, it splits or copies Gaussians to add detail; Gaussians that
           have become nearly transparent get deleted. Two consequences: the population
           grows without any ceiling, and it periodically dims every Gaussian at once as
           a way of forcing the useless ones to reveal themselves. It stops editing the
           population partway through training and just polishes what is left.
           Reproduces published quality figures, so use it for the offline baseline.

  mcmc     A later method that treats training as random exploration rather than greedy
           splitting (MCMC = Markov-chain Monte Carlo, the family of algorithms it
           borrows from). It holds the Gaussian count at a fixed ceiling: instead of
           adding new ones it moves faded ones to where they are needed, and jitters
           positions slightly to help them settle. Because the count never grows, memory
           use and the time to draw a frame both stay flat - which is what a real-time
           system needs. Needs two extra penalty terms in the loss to stay stable.

The two have slightly different calling conventions, which this wrapper hides:
  - only `default` wants the scene size when setting up
  - only `mcmc` wants the current position learning rate on each step
  - only `mcmc` needs the extra penalty terms (see regularizer())

Live training uses LiveMCMC below instead: the same MCMC scheme, but every part of it acts
only on the Gaussians visible in the current step.
"""
import math

import torch
from gsplat.strategy import DefaultStrategy, MCMCStrategy


class Densifier:
    def __init__(self, kind, extent, total_steps, cap_max=1_000_000,
                 opacity_reg=0.01, scale_reg=0.01, absgrad=False, verbose=False):
        self.kind = kind
        self.opacity_reg = opacity_reg
        self.scale_reg = scale_reg

        if kind == "default":
            # Scale the reference schedule (30k-step run) to whatever budget we have.
            s = max(total_steps / 30_000, 1e-3)
            self.strategy = DefaultStrategy(
                refine_start_iter=int(500 * s),
                refine_stop_iter=int(15_000 * s),
                refine_every=max(1, int(100 * s)),
                reset_every=max(1, int(3_000 * s)),
                absgrad=absgrad,
                verbose=verbose,
            )
            self.state = self.strategy.initialize_state(scene_scale=extent)
        elif kind == "mcmc":
            s = max(total_steps / 30_000, 1e-3)
            self.strategy = MCMCStrategy(
                cap_max=cap_max,
                refine_start_iter=int(500 * s),
                refine_stop_iter=int(25_000 * s),
                refine_every=max(1, int(100 * s)),
                verbose=verbose,
            )
            self.state = self.strategy.initialize_state()
        else:
            raise ValueError(f"unknown strategy {kind!r} (expected 'default' or 'mcmc')")

    def check(self, splats):
        self.strategy.check_sanity(splats.params, splats.opts)

    def regularizer(self, splats):
        """Extra penalty terms added to the loss.

        Nothing for `default`. The mcmc strategy needs a mild push towards low opacity and
        small size, otherwise it drifts towards a few huge, fully opaque blobs.
        """
        if self.kind != "mcmc":
            return 0.0
        p = splats.params
        return (self.opacity_reg * p["opacities"].sigmoid().abs().mean()
                + self.scale_reg * p["scales"].exp().abs().mean())

    def pre_backward(self, splats, step, info):
        """Call after rendering but before loss.backward().

        This asks gsplat to hold on to a quantity it would otherwise discard: how much
        each Gaussian wants to move across the screen. That is the signal used later to
        decide where the image still lacks detail.
        """
        self.strategy.step_pre_backward(splats.params, splats.opts, self.state, step, info)

    def post_backward(self, splats, step, info):
        """Call after loss.backward() and the optimizer step. This is where the Gaussian
        population actually changes size."""
        if self.kind == "mcmc":
            self.strategy.step_post_backward(
                splats.params, splats.opts, self.state, step, info, lr=splats.means_lr(),
            )
        else:
            self.strategy.step_post_backward(
                splats.params, splats.opts, self.state, step, info, packed=splats.packed,
            )


class LiveMCMC:
    """MCMC densification for live training, restricted to the Gaussians visible in a step.

    gsplat's MCMCStrategy touches every Gaussian: position noise on all of them every step,
    relocation targets sampled from the whole scene, and our penalty terms average over
    all of them. In a step that renders only a crop around the moving object, that would
    keep moving the rest of the scene with no image evidence. Here all four act only on
    `vis`, the Gaussians the step's render actually drew:

      penalties   opacity and scale terms averaged over visible Gaussians only
      relocation  faded visible Gaussians move onto strong visible ones
      adding      new Gaussians are copies of visible ones, up to cap_max
      noise       position noise on visible Gaussians only (only faded ones get any:
                  above opacity 0.15 the gate is < 1e-6, so those are skipped)

    The schedule suits an open-ended stream: refine every `refine_every` steps from the
    start, never stop. The model is pre-trained, so there is no warm-up.

    The formulas are gsplat's (v1.5.3 MCMCStrategy and strategy.ops): opacity/scale of a
    relocated or copied Gaussian come from gsplat's compute_relocation; the noise is
    gsplat's covariance-shaped noise, scaled by lr * noise_lr and gated towards faded
    Gaussians. Only the choice of which Gaussians take part differs.
    """

    def __init__(self, cap_max, refine_every=10, min_opacity=0.005, noise_lr=5e5,
                 grow_rate=0.05, opacity_reg=0.01, scale_reg=0.01, device="cuda"):
        self.cap_max = cap_max
        self.refine_every = refine_every
        self.min_opacity = min_opacity
        self.noise_lr = noise_lr
        self.grow_rate = grow_rate
        self.opacity_reg = opacity_reg
        self.scale_reg = scale_reg
        n_max = 51  # same table size as gsplat's MCMCStrategy
        self.binoms = torch.tensor(
            [[float(math.comb(n, k)) if k <= n else 0.0 for k in range(n_max)]
             for n in range(n_max)], device=device)

    def is_refine_step(self, step):
        return self.refine_every > 0 and (step + 1) % self.refine_every == 0

    def regularizer(self, splats, vis):
        p = splats.params
        return (self.opacity_reg * p["opacities"][vis].sigmoid().mean()
                + self.scale_reg * p["scales"][vis].exp().mean())

    @torch.no_grad()
    def post_backward(self, splats, step, vis, lr):
        """After the optimizer step. Returns (relocated, added) counts."""
        relocated = added = 0
        if self.is_refine_step(step):
            relocated = self._relocate(splats, vis)
            added = self._add(splats, vis)
        self._noise(splats, vis, lr * self.noise_lr)
        return relocated, added

    # --- internals -------------------------------------------------------------
    def _relocation(self, splats, sampled):
        """New opacity and scale for Gaussians that get split into several copies."""
        from gsplat.relocation import compute_relocation

        p = splats.params
        ratios = torch.bincount(sampled)[sampled] + 1
        ratios = ratios.clamp(max=self.binoms.shape[0] - 1).int()
        new_op, new_scales = compute_relocation(
            opacities=p["opacities"].sigmoid()[sampled],
            scales=p["scales"].exp()[sampled],
            ratios=ratios,
            binoms=self.binoms,
        )
        eps = torch.finfo(torch.float32).eps
        return new_op.clamp(min=self.min_opacity, max=1.0 - eps), new_scales

    def _sample(self, splats, candidates, n):
        idx = candidates.nonzero(as_tuple=True)[0]
        op = splats.params["opacities"].sigmoid()[idx]
        return idx[torch.multinomial(op, n, replacement=True)]

    def _relocate(self, splats, vis):
        op = splats.params["opacities"].sigmoid()
        dead = vis & (op <= self.min_opacity)
        alive = vis & (op > self.min_opacity)
        n = int(dead.sum().item())
        if n == 0 or not bool(alive.any()):
            return 0
        dead_idx = dead.nonzero(as_tuple=True)[0]
        sampled = self._sample(splats, alive, n)
        new_op, new_scales = self._relocation(splats, sampled)
        for k, p in splats.params.items():
            d = p.data
            if k == "opacities":
                d[sampled] = torch.logit(new_op)
            elif k == "scales":
                d[sampled] = torch.log(new_scales)
            d[dead_idx] = d[sampled]
            for v in _row_state(splats.opts[k], p):
                v[sampled] = 0
                v[dead_idx] = 0
        return n

    def _add(self, splats, vis):
        n_now = splats.n
        n = min(self.cap_max, int((1.0 + self.grow_rate) * n_now)) - n_now
        candidates = vis & (splats.params["opacities"].sigmoid() > self.min_opacity)
        if n <= 0 or not bool(candidates.any()):
            return 0
        sampled = self._sample(splats, candidates, n)
        new_op, new_scales = self._relocation(splats, sampled)
        for k in list(splats.params.keys()):
            d = splats.params[k].data
            if k == "opacities":
                d[sampled] = torch.logit(new_op)
            elif k == "scales":
                d[sampled] = torch.log(new_scales)
            _replace_param(splats, k, torch.cat([d, d[sampled]]),
                           lambda v: torch.cat([v, torch.zeros_like(v[:n])]))
        return n

    # Opacity above which the noise gate below is < 1e-6 (sigmoid(-13.8)); those Gaussians
    # are skipped, which keeps most of them out of the 3x3 matrix work every step.
    NOISE_MAX_OPACITY = 0.15

    def _noise(self, splats, vis, scaler):
        p = splats.params
        op_all = p["opacities"].sigmoid()
        if len(vis) < len(op_all):  # Gaussians added this step: not in vis, not noised
            vis = torch.cat([vis, vis.new_zeros(len(op_all) - len(vis))])
        idx = (vis & (op_all < self.NOISE_MAX_OPACITY)).nonzero(as_tuple=True)[0]
        if len(idx) == 0:
            return
        op = op_all[idx]
        s = p["scales"].exp()[idx]
        R = _quat_to_rotmat(p["quats"][idx])
        M = R * s[:, None, :]          # R @ diag(s)
        cov = M @ M.transpose(1, 2)    # R diag(s^2) R^T
        gate = 1.0 / (1.0 + torch.exp(-100.0 * ((1.0 - op) - 0.995)))
        noise = torch.randn_like(p["means"][idx]) * gate[:, None] * scaler
        p["means"].data[idx] += torch.einsum("bij,bj->bi", cov, noise)


def _row_state(opt, param):
    """Optimizer state tensors with one row per Gaussian (exp_avg, exp_avg_sq)."""
    st = opt.state.get(param, {})
    return [v for v in st.values()
            if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == param.shape[0]]


def _replace_param(splats, key, data, state_fn):
    """Swap in a resized parameter and resize its optimizer state the same way."""
    old = splats.params[key]
    new = torch.nn.Parameter(data, requires_grad=old.requires_grad)
    opt = splats.opts[key]
    st = opt.state.pop(old, None)
    if st:
        for sk, v in list(st.items()):
            if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == old.shape[0]:
                st[sk] = state_fn(v)
        opt.state[new] = st
    opt.param_groups[0]["params"] = [new]
    splats.params[key] = new


def _quat_to_rotmat(q):
    """(w, x, y, z) quaternions [N, 4], not necessarily unit -> rotation matrices [N, 3, 3]."""
    w, x, y, z = torch.nn.functional.normalize(q, dim=-1).unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], dim=-1).reshape(-1, 3, 3)
