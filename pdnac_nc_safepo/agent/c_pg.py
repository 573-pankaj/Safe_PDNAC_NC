"""
C-PG  —  Constrained Vanilla Policy Gradient (REINFORCE-Lagrangian).

Solves the same CMDP saddle point as PDNAC-NC,

    max_θ  min_{λ≥0}  L(θ, λ) = J_r(θ) + λ J_c(θ),

with a vanilla REINFORCE primal step. Two value baselines V_r, V_c are
trained to reduce variance for each return signal independently. The
combined surrogate the policy ascends is the Lagrangian return

    R_combined = R_r + λ · R_c,

normalised by (1 + λ) à la SafePO so the gradient scale stays bounded
when λ is large.

Dual step (line 32 of Algorithm 1) is performed by main.py.
"""
import numpy as np
import torch

from hparams import HyperParams as hp
from utils.utils import log_density, split_memory


def _compute_returns(signal, masks, device):
    """γ-discounted Monte-Carlo returns for a single signal, then standardised."""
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


def train_model(actor, critic_r, critic_c, lam, memory,
                actor_optim, critic_r_optim, critic_c_optim, device):
    states, actions, rewards, costs, masks = split_memory(memory)
    states_t = torch.as_tensor(states, dtype=torch.float32, device=device)
    actions_t = torch.as_tensor(actions, dtype=torch.float32, device=device)

    # ---- per-signal returns + value-baseline training ----
    returns_r = _compute_returns(rewards, masks, device)
    returns_c = _compute_returns(costs, masks, device)
    _train_critic(critic_r, states_t, returns_r, critic_r_optim, device)
    _train_critic(critic_c, states_t, returns_c, critic_c_optim, device)

    # ---- Lagrangian combined return (SafePO-style normalisation) ----
    combined = returns_r + lam * returns_c
    if hp.lagrangian_normalize:
        combined = combined / (1.0 + lam)

    # ---- REINFORCE policy gradient on the Lagrangian ----
    mu, std, logstd = actor(states_t)
    logp = log_density(actions_t, mu, std, logstd)
    loss = -(combined.unsqueeze(1) * logp).mean()

    actor_optim.zero_grad()
    loss.backward()
    actor_optim.step()
