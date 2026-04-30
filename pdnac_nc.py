"""
PDNAC-NC — Primal-Dual Natural Actor-Critic with Neural Critic.

Implementation of Algorithm 1 from
  "Global Convergence of Average Reward Constrained MDPs with Neural Critic
   and General Policy Parameterization" (UAI 2026)

Adapted to consume Safety-Gymnasium's 6-tuple step return.

Key design choices (line numbers refer to Algorithm 1 in the paper):

 * Critic estimation (lines 4-16):
   - Joint parameter ξ_g = [η_g; ζ_g] for g ∈ {r, c}.
   - η_g approximates the average reward/cost J_g(θ_k).
   - ζ_g parameterises a neural Q-function in the NTK ball S_R.
   - Updates use an MLMC gradient (eq. 26) over a Geom(1/2)-length rollout.
   - Parameters projected back onto S_R after each step (eq. 27).

 * NPG estimation (lines 17-28):
   - Solves the quadratic min_ω 0.5 ω^T F(θ_k) ω - ω^T ∇J_g(θ_k)  (eq. 11)
     stochastically, with MLMC.
   - Single-sample Fisher and policy-gradient estimators are eqs. (28)-(31).

 * Primal-dual update (lines 30-32):
       ω_k     = ω_r + λ_k * ω_c
       θ_{k+1} = θ_k + α * ω_k
       λ_{k+1} = Proj_[0, 2/δ_s]( λ_k - β * η_c )

The trajectory is *continuing*: between inner iterations we don't reset the
environment, we just keep stepping the same chain under π_{θ_k} (lines 6 / 13:
s_0 ← s^{ℓ_kh}_kh).
"""
from __future__ import annotations

import numpy as np
import torch
from tqdm import trange

from hparams import HyperParams as hp
from utils.utils import (
    compute_cost_paper,
    flat_grad,
    flat_params,
    log_density,
    update_model,
)


# ============================================================
# Helpers
# ============================================================
def _to_t(x, device):
    return torch.as_tensor(x, dtype=torch.float32, device=device)


def _sample_geom_half():
    """Draw P ~ Geom(1/2) on {1, 2, 3, ...}.  P(P=k) = 2^{-k}."""
    return int(np.random.geometric(0.5))


# ============================================================
# Trajectory rollout under the current policy θ_k
# ============================================================
class TrajectoryStream:
    """
    Continuing trajectory generator under a fixed policy.
    Reset only on episode termination; we maintain a cursor `state`.

    Each call to `collect(n)` returns a list of `n` transitions.
    Compatible with our SafeEnvAdapter's 6-tuple step API.
    """

    def __init__(self, env, actor, running_state, device,
                 cost_limit, max_episode_steps, render_freq=None):
        self.env = env
        self.actor = actor
        self.running_state = running_state
        self.device = device
        self.cost_limit = cost_limit
        self.max_episode_steps = max_episode_steps
        self.render_freq = render_freq  # render every N steps if set
        self._step = 0

        s, _ = self.env.reset()
        self.state = self.running_state(s)

    def collect(self, n):
        transitions = []
        for _ in range(n):
            with torch.no_grad():
                mu, std, _ = self.actor(self.state.unsqueeze(0))
                action = torch.normal(mu, std).squeeze(0)
            a_np = action.detach().cpu().numpy()
            ns, reward, env_cost, term, trunc, _ = self.env.step(a_np)
            done = bool(term or trunc)
            cost_paper = compute_cost_paper(env_cost, self.cost_limit,
                                            self.max_episode_steps)
            next_state = self.running_state(ns)

            transitions.append({
                "state": self.state,
                "action": action,
                "reward": float(reward),
                "cost": cost_paper,        # paper convention: c >= 0 is "safe"
                "env_cost": float(env_cost),  # raw cost for logging
                "next_state": next_state,
                "done": done,
            })

            self._step += 1
            if self.render_freq and self._step % self.render_freq == 0:
                try:
                    self.env.render()
                except Exception:
                    pass

            if done:
                s, _ = self.env.reset()
                self.state = self.running_state(s)
            else:
                self.state = next_state
        return transitions


# ============================================================
# Single-sample gradient pieces
# ============================================================
# Module-level pointer to the actor so the critic-update routine can sample
# a' ~ pi_{theta_k}(.|s'). Set by `train_model` each outer iteration.
_actor_for_target = None


def _critic_single_sample(critic, transition, eta, c_gamma, signal_key):
    """
    Single-sample stochastic gradient of the joint critic objective wrt
    ξ = [η, ζ] at one transition. (eqs. 21-25)
    """
    s = transition["state"].unsqueeze(0)
    a = transition["action"].unsqueeze(0)
    g = transition[signal_key]
    s_next = transition["next_state"].unsqueeze(0)
    done = transition["done"]

    # eta gradient: c_gamma * (eta - g(s,a))     (eq. 21 with eq. 25 scaling)
    grad_eta = c_gamma * (eta - g)

    # zeta gradient: semi-gradient TD with bootstrap target
    with torch.no_grad():
        if done:
            q_next = torch.zeros(1, 1, device=s.device)
        else:
            mu_p, std_p, _ = _actor_for_target(s_next)
            a_next = torch.normal(mu_p, std_p)
            q_next = critic(s_next, a_next)

    q_pred = critic(s, a)
    delta = q_pred + eta - g - q_next.detach()  # TD error
    loss = 0.5 * delta.pow(2).squeeze()

    zeta_grads = torch.autograd.grad(loss, critic.parameters(), retain_graph=False)
    return grad_eta, [zg.detach() for zg in zeta_grads]


def _avg_zeta_grads(grad_lists):
    n = len(grad_lists)
    if n == 0:
        return None
    avg = [torch.zeros_like(g) for g in grad_lists[0]]
    for grads in grad_lists:
        for i, g in enumerate(grads):
            avg[i] += g
    return [a / n for a in avg]


# ============================================================
# MLMC critic gradient (eq. 26)
# ============================================================
def _mlmc_critic_grad(critic, transitions_full, eta, c_gamma, signal_key,
                      P, Tmax):
    n_full = 2 ** P

    g_eta_0, g_zeta_0 = _critic_single_sample(
        critic, transitions_full[0], eta, c_gamma, signal_key)

    if n_full > Tmax or len(transitions_full) < n_full:
        return g_eta_0, g_zeta_0

    if P == 0:
        return g_eta_0, g_zeta_0

    eta_grads, zeta_grads = [], []
    for tr in transitions_full[:n_full]:
        ge, gz = _critic_single_sample(critic, tr, eta, c_gamma, signal_key)
        eta_grads.append(ge)
        zeta_grads.append(gz)

    eta_P = sum(eta_grads) / n_full
    zeta_P = _avg_zeta_grads(zeta_grads)

    half = n_full // 2
    eta_Pm1 = sum(eta_grads[:half]) / half
    zeta_Pm1 = _avg_zeta_grads(zeta_grads[:half])

    grad_eta_mlmc = g_eta_0 + n_full * (eta_P - eta_Pm1)
    grad_zeta_mlmc = [
        gz0 + n_full * (zP - zPm1)
        for gz0, zP, zPm1 in zip(g_zeta_0, zeta_P, zeta_Pm1)
    ]
    return grad_eta_mlmc, grad_zeta_mlmc


# ============================================================
# NPG single-sample estimators (eqs. 28-31)
# ============================================================
def _npg_single_sample(actor, critic, transition, eta_g, omega, signal_key):
    s = transition["state"].unsqueeze(0)
    a = transition["action"].unsqueeze(0)
    g = transition[signal_key]
    s_next = transition["next_state"].unsqueeze(0)
    done = transition["done"]

    mu, std, logstd = actor(s)
    logp = log_density(a, mu, std, logstd).squeeze()
    score = flat_grad(torch.autograd.grad(logp, actor.parameters(),
                                          retain_graph=False, create_graph=False))
    score = score.detach()

    with torch.no_grad():
        q_sa = critic(s, a).squeeze()
        if done:
            q_next = torch.zeros_like(q_sa)
        else:
            mu_p, std_p, _ = actor(s_next)
            a_next = torch.normal(mu_p, std_p)
            q_next = critic(s_next, a_next).squeeze()
        adv = g - eta_g + q_next - q_sa            # eq. (30)

    grad_J = adv * score                           # eq. (29)
    fisher_omega = score * (score @ omega)         # F * ω via outer product
    grad_f = fisher_omega - grad_J                 # eq. (31)
    return grad_f.detach()


def _mlmc_npg_grad(actor, critic, transitions_full, eta_g, omega,
                   signal_key, Q, Tmax):
    n_full = 2 ** Q
    g0 = _npg_single_sample(actor, critic, transitions_full[0],
                            eta_g, omega, signal_key)
    if n_full > Tmax or len(transitions_full) < n_full or Q == 0:
        return g0

    grads = [_npg_single_sample(actor, critic, tr, eta_g, omega, signal_key)
             for tr in transitions_full[:n_full]]
    g_Q = torch.stack(grads).mean(0)
    half = n_full // 2
    g_Qm1 = torch.stack(grads[:half]).mean(0)
    return g0 + n_full * (g_Q - g_Qm1)


# ============================================================
# One epoch of PDNAC-NC = lines 4-32 of Algorithm 1
# ============================================================
def pdnac_nc_epoch(env, actor, critic_r, critic_c, lam,
                   running_state, device, k, render_freq=None):
    global _actor_for_target
    _actor_for_target = actor

    Tmax = hp.Tmax
    H = hp.inner_loops_H

    # Initialise inner-loop state (line 4)
    eta = {"reward": 0.0, "cost": 0.0}
    critic_r.set_flat_params(critic_r.init_params.clone())
    critic_c.set_flat_params(critic_c.init_params.clone())

    n_params = sum(p.numel() for p in actor.parameters())
    omega = {
        "reward": torch.zeros(n_params, device=device),
        "cost":   torch.zeros(n_params, device=device),
    }

    # Continuing trajectory under π_{θ_k}
    stream = TrajectoryStream(env, actor, running_state, device,
                              cost_limit=hp.cost_limit,
                              max_episode_steps=hp.max_episode_steps,
                              render_freq=render_freq)

    # ===========================================================
    # PHASE 1 — Critic estimation (lines 5-16)
    # ===========================================================
    for _ in trange(H, desc=f"[k={k}] critic", leave=False):
        for signal, critic in [("reward", critic_r), ("cost", critic_c)]:
            P = _sample_geom_half()
            n_full = 2 ** P
            ell = n_full if n_full <= Tmax else 1

            transitions = stream.collect(ell)

            grad_eta, grad_zeta = _mlmc_critic_grad(
                critic, transitions, eta[signal], hp.c_gamma, signal,
                P=P if n_full <= Tmax else 0, Tmax=Tmax,
            )

            eta[signal] = eta[signal] - hp.gamma_xi * grad_eta

            with torch.no_grad():
                for p, gz in zip(critic.parameters(), grad_zeta):
                    p.data.add_(gz, alpha=-hp.gamma_xi)
            critic.project_to_ntk_ball()

    # ===========================================================
    # PHASE 2 — NPG estimation (lines 17-28)
    # ===========================================================
    for _ in trange(H, desc=f"[k={k}]   NPG", leave=False):
        for signal, critic in [("reward", critic_r), ("cost", critic_c)]:
            Q = _sample_geom_half()
            n_full = 2 ** Q
            ell = n_full if n_full <= Tmax else 1
            transitions = stream.collect(ell)

            grad_f = _mlmc_npg_grad(
                actor, critic, transitions, eta[signal], omega[signal],
                signal_key=signal,
                Q=Q if n_full <= Tmax else 0, Tmax=Tmax,
            )

            omega[signal] = omega[signal] - hp.gamma_omega * grad_f

    # ===========================================================
    # Combine into Lagrangian NPG direction (line 30)
    # ===========================================================
    omega_k = omega["reward"] + lam * omega["cost"]
    return omega_k, eta["cost"], {
        "eta_r": eta["reward"], "eta_c": eta["cost"],
        "omega_r_norm": float(omega["reward"].norm()),
        "omega_c_norm": float(omega["cost"].norm()),
    }


# ============================================================
# Public training entry point (called from main.py)
# ============================================================
def train_model(actor, critic_r, critic_c, lam, env, running_state,
                device, k, render_freq=None):
    """Run one outer iteration k of PDNAC-NC and return new (lambda, info)."""
    omega_k, eta_c, info = pdnac_nc_epoch(
        env, actor, critic_r, critic_c, lam,
        running_state, device, k, render_freq=render_freq,
    )

    # ---- primal step (line 31): θ_{k+1} = θ_k + α · ω_k ----
    with torch.no_grad():
        params = flat_params(actor)
        new_params = params + hp.alpha * omega_k
        update_model(actor, new_params)

    # ---- dual step (line 32): λ_{k+1} = Π_[0, 2/δ_s](λ_k - β · η_c) ----
    lam_new = lam - hp.beta * eta_c
    lam_new = float(np.clip(lam_new, 0.0, 2.0 / hp.delta_s))

    info.update({
        "lambda": lam_new,
        "omega_k_norm": float(omega_k.norm()),
    })
    return lam_new, info
