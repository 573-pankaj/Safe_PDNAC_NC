"""
C-NPG  —  Constrained Truncated Natural Policy Gradient.

Same as TNPG but the natural-gradient direction is computed against the
Lagrangian objective L(θ, λ) = J_r(θ) + λ J_c(θ). Concretely the natural
gradient

    ω = F(θ)^{-1} ( ∇_θ J_r(θ)  +  λ · ∇_θ J_c(θ) )

is found by Conjugate Gradient on the surrogate

    E[ (R_r + λ R_c) · log π_θ(a|s) ] / (1 + λ),

so we get a single combined direction in one CG solve. Normalisation by
(1 + λ) follows SafePO. The dual variable λ is updated by main.py
(line 32 of Algorithm 1).
"""
import numpy as np
import torch

from hparams import HyperParams as hp
from utils.utils import (
    flat_grad, flat_hessian, flat_params, kl_divergence, log_density,
    split_memory, update_model,
)


def _compute_returns(signal, masks, device):
    signal = torch.as_tensor(signal, dtype=torch.float32, device=device)
    masks = torch.as_tensor(masks, dtype=torch.float32, device=device)
    returns = torch.zeros_like(signal)
    running = 0.0
    for t in reversed(range(len(signal))):
        running = signal[t] + hp.gamma * running * masks[t]
        returns[t] = running
    return (returns - returns.mean()) / (returns.std() + 1e-8)


def _train_critic(critic, states_t, returns, optim_, device):
    criterion = torch.nn.MSELoss()
    n = len(states_t)
    arr = np.arange(n)
    for _ in range(5):
        np.random.shuffle(arr)
        for i in range(n // hp.batch_size):
            idx = torch.as_tensor(arr[hp.batch_size * i: hp.batch_size * (i + 1)],
                                  dtype=torch.long, device=device)
            v = critic(states_t[idx])
            loss = criterion(v, returns.unsqueeze(1)[idx])
            optim_.zero_grad()
            loss.backward()
            optim_.step()


def _objective(actor, returns, states_t, actions_t):
    """E[R · log π] (gradient ascent direction)."""
    mu, std, logstd = actor(states_t)
    logp = log_density(actions_t, mu, std, logstd)
    return (returns.unsqueeze(1) * logp).mean()


def _fisher_vector_product(actor, states, p):
    p = p.detach()
    kl = kl_divergence(actor, actor, states).mean()
    kl_grad = flat_grad(torch.autograd.grad(kl, actor.parameters(), create_graph=True))
    kl_grad_p = (kl_grad * p).sum()
    kl_hessian_p = flat_hessian(torch.autograd.grad(kl_grad_p, actor.parameters()))
    return kl_hessian_p + 0.1 * p


def _conjugate_gradient(actor, states, b, nsteps, device, residual_tol=1e-10):
    x = torch.zeros_like(b, device=device)
    r = b.clone()
    p = b.clone()
    rdotr = torch.dot(r, r)
    for _ in range(nsteps):
        Avp = _fisher_vector_product(actor, states, p)
        denom = torch.dot(p, Avp)
        if denom.abs() < 1e-12:
            break
        alpha = rdotr / denom
        x += alpha * p
        r -= alpha * Avp
        new_rdotr = torch.dot(r, r)
        beta = new_rdotr / rdotr
        p = r + beta * p
        rdotr = new_rdotr
        if rdotr < residual_tol:
            break
    return x


def train_model(actor, critic_r, critic_c, lam, memory,
                actor_optim, critic_r_optim, critic_c_optim, device):
    states, actions, rewards, costs, masks = split_memory(memory)
    states_t = torch.as_tensor(states, dtype=torch.float32, device=device)
    actions_t = torch.as_tensor(actions, dtype=torch.float32, device=device)

    returns_r = _compute_returns(rewards, masks, device)
    returns_c = _compute_returns(costs, masks, device)
    _train_critic(critic_r, states_t, returns_r, critic_r_optim, device)
    _train_critic(critic_c, states_t, returns_c, critic_c_optim, device)

    # Lagrangian combined return (SafePO-style normalisation)
    combined = returns_r + lam * returns_c
    if hp.lagrangian_normalize:
        combined = combined / (1.0 + lam)

    # CG step on the Lagrangian surrogate
    obj = _objective(actor, combined, states_t, actions_t)
    obj_grad = flat_grad(torch.autograd.grad(obj, actor.parameters()))
    step_dir = _conjugate_gradient(actor, states, obj_grad.data, nsteps=10, device=device)

    params = flat_params(actor)
    update_model(actor, params + 0.5 * step_dir)
