"""
C-PPO  —  PPO-Lagrangian  (Constrained PPO).

The de-facto safe-RL baseline used in the Safety-Gym / SafePO benchmarks
(Ray, Achiam, Amodei, 2019).

Identical to PPO but
  * we maintain two value functions V_r and V_c, each trained with PPO's
    clipped value loss against its own discounted returns;
  * the actor's clipped surrogate uses the Lagrangian advantage

        A_combined = (A_r + λ · A_c) / (1 + λ),

    where λ is the dual variable of the constraint and the (1 + λ)
    normalisation follows SafePO (lagrange.py).

Dual update happens in main.py once per epoch (line 32 of Algorithm 1):
    λ ← Π_[0, 2/δ_s]( λ - β · Ĵ_c(θ) ).
"""
import numpy as np
import torch

from hparams import HyperParams as hp
from utils.utils import log_density, split_memory


def _gae(signal, masks, values, device):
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


def train_model(actor, critic_r, critic_c, lam, memory,
                actor_optim, critic_r_optim, critic_c_optim, device):
    states, actions, rewards, costs, masks = split_memory(memory)
    states_t = torch.as_tensor(states, dtype=torch.float32, device=device)
    actions_t = torch.as_tensor(actions, dtype=torch.float32, device=device)

    # ---- per-signal GAE ----
    values_r = critic_r(states_t)
    returns_r, advants_r = _gae(rewards, masks, values_r, device)

    values_c = critic_c(states_t)
    returns_c, advants_c = _gae(costs, masks, values_c, device)

    # ---- Lagrangian combined advantage (SafePO normalisation) ----
    advants = advants_r + lam * advants_c
    if hp.lagrangian_normalize:
        advants = advants / (1.0 + lam)

    # ---- snapshot old policy & old values for clipping ----
    mu, std, logstd = actor(states_t)
    old_policy = log_density(actions_t, mu, std, logstd).detach()
    old_values_r = critic_r(states_t).detach()
    old_values_c = critic_c(states_t).detach()

    criterion = torch.nn.MSELoss()
    n = len(states)
    arr = np.arange(n)

    for _ in range(10):
        np.random.shuffle(arr)
        for i in range(n // hp.batch_size):
            idx = torch.as_tensor(arr[hp.batch_size * i: hp.batch_size * (i + 1)],
                                  dtype=torch.long, device=device)

            inp = states_t[idx]
            ret_r = returns_r.unsqueeze(1)[idx]
            ret_c = returns_c.unsqueeze(1)[idx]
            adv = advants.unsqueeze(1)[idx]
            act = actions_t[idx]
            old_v_r = old_values_r[idx]
            old_v_c = old_values_c[idx]
            old_policy_b = old_policy[idx]

            # ---- clipped surrogate (Lagrangian advantage) ----
            mu_n, std_n, logstd_n = actor(inp)
            new_policy = log_density(act, mu_n, std_n, logstd_n)
            ratio = torch.exp(new_policy - old_policy_b)
            surrogate = ratio * adv.detach()
            clipped_ratio = torch.clamp(ratio, 1.0 - hp.clip_param, 1.0 + hp.clip_param)
            clipped_surr = clipped_ratio * adv.detach()
            actor_loss = -torch.min(surrogate, clipped_surr).mean()

            # ---- clipped value loss for V_r ----
            v_r = critic_r(inp)
            v_r_clip = old_v_r + torch.clamp(v_r - old_v_r, -hp.clip_param, hp.clip_param)
            critic_r_loss = torch.max(criterion(v_r_clip, ret_r),
                                      criterion(v_r, ret_r)).mean()

            # ---- clipped value loss for V_c ----
            v_c = critic_c(inp)
            v_c_clip = old_v_c + torch.clamp(v_c - old_v_c, -hp.clip_param, hp.clip_param)
            critic_c_loss = torch.max(criterion(v_c_clip, ret_c),
                                      criterion(v_c, ret_c)).mean()

            # ---- backprop each separately ----
            critic_r_optim.zero_grad()
            (0.5 * critic_r_loss).backward()
            critic_r_optim.step()

            critic_c_optim.zero_grad()
            (0.5 * critic_c_loss).backward()
            critic_c_optim.step()

            actor_optim.zero_grad()
            actor_loss.backward()
            actor_optim.step()
