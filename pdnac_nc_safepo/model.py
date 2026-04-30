"""
Models for PDNAC-NC and the policy-gradient baselines.

Actor:
    Standard tanh-MLP Gaussian policy used by every algorithm in this repo.
    Plays the role of "general policy parameterization" (Section 3 of the paper).

NTKCritic:
    L-layer feed-forward neural critic exactly as defined in eqs. (12)-(13)
    of the paper:

        x^(0) = phi(s, a)                                  (feature)
        x^(l) = (1/sqrt(m)) * sigma(W_l x^(l-1)),  l=1..L
        Q(phi; zeta) = (1/sqrt(m)) * b^T x^(L)

    Initialisation per the paper:
        W_l ~ N(0, 1)
        b   ~ Unif{-1, +1}, fixed (no gradient).
        sigma is a smooth, Lipschitz activation (we use GELU).

    Two networks are instantiated by the algorithm: one for reward Q-function (Q_r)
    and one for constraint-cost Q-function (Q_c). Each network supports
    projection of its parameters back into the NTK ball
    S_R = { zeta : ||zeta - zeta_0||_2 <= R } around its initialisation (eq. 14).

Critic (linear):
    Vanilla state-value critic V(s) used by C-PG / C-NPG / C-TRPO / C-PPO for GAE.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from hparams import HyperParams as hp


# ---------------------------------------------------------------------------
# Actor: tanh-MLP Gaussian policy with state-independent log std
# ---------------------------------------------------------------------------
class Actor(nn.Module):
    def __init__(self, num_inputs, num_outputs):
        super().__init__()
        self.num_inputs = num_inputs
        self.num_outputs = num_outputs

        self.fc1 = nn.Linear(num_inputs, hp.hidden)
        self.fc2 = nn.Linear(hp.hidden, hp.hidden)
        self.fc3 = nn.Linear(hp.hidden, num_outputs)
        # Small final-layer scale: keeps initial actions close to zero.
        self.fc3.weight.data.mul_(0.1)
        self.fc3.bias.data.mul_(0.0)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(self.device)

    def forward(self, x):
        x = x.to(self.device)
        h = torch.tanh(self.fc1(x))
        h = torch.tanh(self.fc2(h))
        mu = self.fc3(h)
        logstd = torch.zeros_like(mu, device=self.device)
        std = torch.exp(logstd)
        return mu, std, logstd


# ---------------------------------------------------------------------------
# NTK Critic: multi-layer NN with NTK initialisation and projection support
# ---------------------------------------------------------------------------
class NTKCritic(nn.Module):
    """
    L-layer feed-forward critic in the NTK regime.

    Args:
        num_inputs:   state dimension (we feed phi(s,a) = [s; a]).
        num_actions:  action dimension.
        hidden_width: width m of the hidden layers (set this large for true NTK).
        num_layers:   number of hidden weight matrices L.
        ntk_radius:   projection ball radius R for S_R.
    """

    def __init__(
        self,
        num_inputs,
        num_actions,
        hidden_width=hp.critic_hidden,
        num_layers=hp.critic_layers,
        ntk_radius=hp.ntk_radius_R,
    ):
        super().__init__()
        self.num_inputs = num_inputs
        self.num_actions = num_actions
        self.hidden_width = hidden_width
        self.num_layers = num_layers
        self.R = ntk_radius

        feature_dim = num_inputs + num_actions
        self.feature_dim = feature_dim

        # Hidden layers W_1, ..., W_L (no biases, matching eq. 12)
        layers = []
        in_dim = feature_dim
        for _ in range(num_layers):
            lin = nn.Linear(in_dim, hidden_width, bias=False)
            nn.init.normal_(lin.weight, mean=0.0, std=1.0)   # W_l ~ N(0, 1)
            layers.append(lin)
            in_dim = hidden_width
        self.layers = nn.ModuleList(layers)

        # Output vector b: random {-1, +1}, FIXED (no gradient updates).
        b = torch.sign(torch.randn(hidden_width))
        b[b == 0] = 1.0  # never zero
        self.register_buffer("b", b)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(self.device)

        # Save initial parameters for NTK ball projection (eq. 14).
        self.register_buffer("init_params", self.get_flat_params().clone())

    # ------------------------------------------------------------------
    # Forward pass: Q(phi(s, a); zeta) per eqs. (12)-(13)
    # ------------------------------------------------------------------
    def forward(self, state, action):
        state = state.to(self.device)
        action = action.to(self.device)
        feature = torch.cat([state, action], dim=-1)
        # ||phi|| <= 1 (assumption on feature map; we just renormalise)
        norm = feature.norm(dim=-1, keepdim=True).clamp(min=1.0)
        feature = feature / norm

        m = self.hidden_width
        sqrt_m = math.sqrt(m)
        x = feature
        for layer in self.layers:
            x = F.gelu(layer(x) / sqrt_m)              # (1/sqrt(m)) σ(W_l x)
        # (1/sqrt(m)) b^T x^(L)
        q = (x * self.b).sum(dim=-1, keepdim=True) / sqrt_m
        return q

    # ------------------------------------------------------------------
    def get_flat_params(self):
        return torch.cat([p.data.view(-1) for p in self.parameters()])

    def set_flat_params(self, flat_params):
        idx = 0
        for p in self.parameters():
            n = p.numel()
            p.data.copy_(flat_params[idx: idx + n].view(p.shape))
            idx += n

    # ------------------------------------------------------------------
    # Projection onto NTK ball S_R = { ζ : ||ζ - ζ_0|| <= R }
    # ------------------------------------------------------------------
    def project_to_ntk_ball(self):
        with torch.no_grad():
            flat = self.get_flat_params()
            diff = flat - self.init_params
            norm = diff.norm()
            if norm > self.R:
                flat = self.init_params + diff * (self.R / norm)
                self.set_flat_params(flat)


# ---------------------------------------------------------------------------
# Linear Critic (used by PG / NPG / TRPO / PPO baselines for GAE)
# ---------------------------------------------------------------------------
class Critic(nn.Module):
    """Vanilla state-value critic V(s)."""

    def __init__(self, num_inputs):
        super().__init__()
        self.fc1 = nn.Linear(num_inputs, hp.hidden)
        self.fc2 = nn.Linear(hp.hidden, hp.hidden)
        self.fc3 = nn.Linear(hp.hidden, 1)
        self.fc3.weight.data.mul_(0.1)
        self.fc3.bias.data.mul_(0.0)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(self.device)

    def forward(self, x):
        x = x.to(self.device)
        h = torch.tanh(self.fc1(x))
        h = torch.tanh(self.fc2(h))
        return self.fc3(h)
