"""
C-TRPO  —  Constrained TRPO (a.k.a. RCPO / TRPO-Lagrangian).

Computes a TRPO trust-region step against the Lagrangian surrogate

    E[ (A_r + λ · A_c) / (1 + λ) · π_θ(a|s) / π_{θ_old}(a|s) ],

where A_r and A_c are GAE advantages for the reward and cost critics V_r
and V_c respectively. All other ingredients — KL trust region with backtracking
line search, Fisher-vector-product Hessian via CG — are the classical
Schulman et al. (2015) recipe.

The dual variable λ is updated by main.py (line 32 of Algorithm 1).

Reference: Tessler, Mankowitz, Mannor, "Reward Constrained Policy
Optimization" (ICLR 2019). We follow SafePO's variant.
"""
import numpy as np
import torch

from hparams import HyperParams as hp
from model import Actor
from utils.utils import (
    flat_grad, flat_hessian, flat_params, kl_divergence, log_density,
    split_memory, update_model,
)


def _gae(signal, masks, values, device):
    """GAE returns + advantages for one signal (reward or cost)."""
    signal = torch.as_tensor(signal, dtype=torch.float32, device=device)
    masks = torch.as_tensor(masks, dtype=torch.float32, device=device)
    returns = torch.zeros_like(signal)
    advants = torch.zeros_like(signal)
    running_returns = 0.0
    previous_value = 0.0
    running_advants = 0.0
    for t in reversed(range(len(signal))):
        running_returns = signal[t] + hp.gamma * running_returns * masks[t]
        running_tderror = (signal[t] + hp.gamma * previous_value * masks[t]
                           - values.data[t])
        running_advants = (running_tderror
                           + hp.gamma * hp.lamda * running_advants * masks[t])
        returns[t] = running_returns
        previous_value = values.data[t]
        advants[t] = running_advants
    advants = (advants - advants.mean()) / (advants.std() + 1e-8)
    return returns, advants


def _train_critic(critic, states_t, returns, advants, optim_, device):
    criterion = torch.nn.MSELoss()
    n = len(states_t)
    arr = np.arange(n)
    for _ in range(5):
        np.random.shuffle(arr)
        for i in range(n // hp.batch_size):
            idx = torch.as_tensor(arr[hp.batch_size * i: hp.batch_size * (i + 1)],
                                  dtype=torch.long, device=device)
            tgt = returns.unsqueeze(1)[idx] + advants.unsqueeze(1)[idx]
            v = critic(states_t[idx])
            loss = criterion(v, tgt)
            optim_.zero_grad()
            loss.backward()
            optim_.step()


def _surrogate_loss(actor, advants, states_t, old_policy, actions_t):
    mu, std, logstd = actor(states_t)
    new_policy = log_density(actions_t, mu, std, logstd)
    return (advants.unsqueeze(1) * torch.exp(new_policy - old_policy)).mean()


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

    # ---- per-signal GAE + critic update ----
    values_r = critic_r(states_t)
    returns_r, advants_r = _gae(rewards, masks, values_r, device)
    _train_critic(critic_r, states_t, returns_r, advants_r, critic_r_optim, device)

    values_c = critic_c(states_t)
    returns_c, advants_c = _gae(costs, masks, values_c, device)
    _train_critic(critic_c, states_t, returns_c, advants_c, critic_c_optim, device)

    # ---- Lagrangian combined advantage (SafePO normalisation) ----
    advants = advants_r + lam * advants_c
    if hp.lagrangian_normalize:
        advants = advants / (1.0 + lam)

    # ---- TRPO trust-region step on the Lagrangian surrogate ----
    mu, std, logstd = actor(states_t)
    old_policy = log_density(actions_t, mu, std, logstd).detach()

    loss = _surrogate_loss(actor, advants, states_t, old_policy, actions_t)
    loss_grad = flat_grad(torch.autograd.grad(loss, actor.parameters()))
    step_dir = _conjugate_gradient(actor, states, loss_grad.data, nsteps=10, device=device)

    params = flat_params(actor)
    shs = 0.5 * (step_dir * _fisher_vector_product(actor, states, step_dir)).sum(0, keepdim=True)
    shs_clamped = torch.clamp(shs / hp.max_kl, min=1e-8)
    step_size = 1.0 / torch.sqrt(shs_clamped)[0]
    full_step = step_size * step_dir

    old_actor = Actor(actor.num_inputs, actor.num_outputs).to(device)
    update_model(old_actor, params)
    expected_improve = (loss_grad * full_step).sum(0, keepdim=True)

    flag = False
    fraction = 1.0
    for _ in range(10):
        new_params = params + fraction * full_step
        update_model(actor, new_params)
        new_loss = _surrogate_loss(actor, advants, states_t, old_policy, actions_t)
        loss_improve = new_loss - loss
        kl = kl_divergence(actor, old_actor, states).mean()
        scaled = expected_improve * fraction
        ratio = loss_improve / (scaled + 1e-8)
        if kl < hp.max_kl and ratio > 0.5:
            flag = True
            break
        fraction *= 0.5

    if not flag:
        update_model(actor, flat_params(old_actor))
