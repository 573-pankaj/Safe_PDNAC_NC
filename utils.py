"""
Utility functions shared by all algorithms.

All tensors stay on the policy's device unless explicitly asked to leave
(e.g. for env.step which wants a numpy array).

The compute_cost_paper helper bridges Safety-Gymnasium's "cost ≥ 0, want
J_c ≤ cost_limit" convention with the paper's "J_c ≥ 0" convention:
    c_paper(s, a) = (cost_limit / max_episode_steps) - cost_env(s, a)
so J_c_paper ≥ 0  ⇔  J_c_env ≤ cost_limit.
"""
import math
import os

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Sampling / scoring
# ---------------------------------------------------------------------------
def get_action(mu, std):
    """Sample an action ~ N(mu, std^2). Returns a numpy array for env.step."""
    action = torch.normal(mu, std)
    return action.detach().cpu().numpy()


def log_density(x, mu, std, logstd):
    """Log-prob of x under a diagonal Gaussian (logstd = log std)."""
    var = std.pow(2)
    log_2pi = math.log(2.0 * math.pi)
    log_density = -(x - mu).pow(2) / (2.0 * var) - 0.5 * log_2pi - logstd
    return log_density.sum(1, keepdim=True)


# ---------------------------------------------------------------------------
# CMDP constraint cost — bridges SafePO's "minimise cost" with the paper's
# "J_c >= 0" convention.
# ---------------------------------------------------------------------------
def compute_cost_paper(env_cost, cost_limit, max_episode_steps):
    """
    Convert Safety-Gymnasium's per-step cost into the paper's per-step
    constraint signal.

    Args:
        env_cost: scalar cost from env.step(...) (typically 0 or 1).
        cost_limit: episodic cost budget (SafePO default 25.0).
        max_episode_steps: typical episode horizon (Safety-Gym default 1000).

    Returns:
        c_paper(s, a) = cost_limit/max_episode_steps - env_cost
        which is positive when the agent is "below budget" at this step.
    """
    per_step_budget = cost_limit / max_episode_steps
    return float(per_step_budget - float(env_cost))


# ---------------------------------------------------------------------------
# Memory tools
# ---------------------------------------------------------------------------
def split_memory(memory):
    """Stack a list of [state, action, reward, cost, mask] entries into numpy arrays."""
    if not memory:
        return tuple()
    num_entry = len(memory[0])
    cols = [[] for _ in range(num_entry)]
    for m in memory:
        for i in range(num_entry):
            cols[i].append(m[i])
    out = []
    for col in cols:
        if isinstance(col[0], torch.Tensor):
            arr = torch.stack([e.detach() for e in col]).cpu().numpy()
            out.append(arr)
        else:
            out.append(np.asarray(col))
    return tuple(out)


# ---------------------------------------------------------------------------
# Flat-parameter helpers (NPG / TRPO / PDNAC-NC)
# ---------------------------------------------------------------------------
def flat_grad(grads):
    return torch.cat([g.contiguous().view(-1) for g in grads if g is not None])


def flat_hessian(hessians):
    return torch.cat([h.contiguous().view(-1) for h in hessians if h is not None]).data


def flat_params(model):
    return torch.cat([p.data.view(-1) for p in model.parameters()])


def update_model(model, new_params):
    idx = 0
    for p in model.parameters():
        n = p.numel()
        p.data.copy_(new_params[idx: idx + n].view(p.shape))
        idx += n


# ---------------------------------------------------------------------------
# KL divergence between two diagonal Gaussian policies
# ---------------------------------------------------------------------------
def kl_divergence(new_actor, old_actor, states):
    device = next(new_actor.parameters()).device
    if not torch.is_tensor(states):
        states = torch.as_tensor(states, dtype=torch.float32, device=device)
    else:
        states = states.to(device)

    mu, std, logstd = new_actor(states)
    mu_old, std_old, logstd_old = old_actor(states)
    mu_old = mu_old.detach()
    std_old = std_old.detach()
    logstd_old = logstd_old.detach()

    # KL( pi_old || pi_new ) for diagonal Gaussians
    kl = (
        logstd_old - logstd
        + (std_old.pow(2) + (mu_old - mu).pow(2)) / (2.0 * std.pow(2))
        - 0.5
    )
    return kl.sum(1, keepdim=True)


# ---------------------------------------------------------------------------
# Checkpoint I/O
# ---------------------------------------------------------------------------
def save_checkpoint(state, filename="checkpoint.pth.tar"):
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    torch.save(state, filename)
