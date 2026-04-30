"""
Hyperparameters for PDNAC-NC and baseline algorithms — SafePO edition.

PDNAC-NC theoretical schedule (Theorem 6.5 of UAI 2026 paper):
    alpha = beta = Theta(T^{-1/4})
    K = H = Theta(T^{1/2})
    Tmax = T

We use practical values that respect these orderings while keeping training
tractable on a single RTX GPU. All defaults match the SafePO benchmark conventions
(cost_limit = 25.0, max_episode_steps = 1000, etc.) so results are directly
comparable to PPO-Lag / TRPO-Lag / FOCOPS / RCPO numbers from
https://github.com/PKU-Alignment/Safe-Policy-Optimization
"""


class HyperParams:
    # ============================================================
    # Shared (PG / NPG / TRPO / PPO / PDNAC-NC)
    # ============================================================
    gamma = 0.99           # discount (used by baselines; PDNAC-NC uses average reward)
    lamda = 0.95           # GAE lambda (SafePO uses 0.95)
    hidden = 64            # actor hidden width
    actor_lr = 3e-4
    critic_lr = 3e-4
    batch_size = 64
    l2_rate = 1e-3         # L2 weight decay for critic optimiser
    max_kl = 0.01          # TRPO trust region & PDNAC-NC NPG step normalisation
    clip_param = 0.2       # PPO clipping
    rollout_steps = 2048   # transitions collected per epoch (SafePO style)

    # ============================================================
    # CMDP constraint — Safety-Gymnasium / SafePO conventions
    # ============================================================
    # The Safety-Gymnasium step() returns a per-step `cost` ∈ {0, 1} (or
    # continuous in some envs). The episodic cost limit is `cost_limit`,
    # so the per-step constraint budget is cost_limit / max_episode_steps.
    #
    # We define our paper's smooth surrogate:
    #     c_paper(s, a) = (cost_limit / max_episode_steps) - cost_env(s, a)
    # so that
    #     J_paper_c(θ) ≥ 0  ⇔  J_env_c(θ) ≤ cost_limit
    # which lines up our paper's "J_c ≥ 0" formulation with SafePO's
    # "J_c ≤ cost_limit" convention without changing any algorithm code.
    cost_limit = 25.0              # SafePO default
    max_episode_steps = 1000       # Safety-Gym default

    # Slater parameter δ_s controls dual variable cap λ ∈ [0, 2/δ_s]
    delta_s = 0.1                  # → λ_max = 20.0

    # ============================================================
    # PDNAC-NC specific (Algorithm 1)
    # ============================================================
    # Outer / inner loops
    outer_loops_K = 1000           # K in paper
    inner_loops_H = 50             # H per phase
    Tmax = 128                     # MLMC truncation T_max

    # Step sizes (paper sets α = β = Θ(T^{-1/4}); we use sane defaults)
    alpha = 1e-2                   # primal step on theta (line 31)
    beta = 1e-2                    # dual step on lambda (line 32)
    gamma_xi = 3e-4                # critic LR  γ_ξ (line 15)
    gamma_omega = 3e-4             # NPG LR     γ_ω (line 27)

    # Average-reward scaling in combined critic gradient (eq. 25)
    c_gamma = 1.0

    # ============================================================
    # Neural critic (NTK regime)
    # ============================================================
    critic_hidden = 256            # width m (the larger, the more "NTK-like")
    critic_layers = 2              # number of hidden layers L
    ntk_radius_R = 5.0             # projection ball S_R radius (eq. 14)

    # ============================================================
    # SafePO-style Lagrangian baselines (used by C-PG / C-NPG / C-TRPO / C-PPO)
    # ============================================================
    # SafePO normalises the combined advantage by (1 + λ) to stop the policy
    # gradient from blowing up when λ is large; we follow that convention.
    lagrangian_normalize = True

    # Initial λ for the baselines (PDNAC-NC always starts λ_0 = 0 per Algorithm 1).
    lambda_init = 0.001

    # ============================================================
    # Logging / evaluation
    # ============================================================
    eval_steps = 2048              # transitions per deterministic evaluation
    eval_freq_baseline = 1         # eval every N epochs for baselines
    eval_freq_pdnac = 5            # eval every N outer iterations for PDNAC-NC
    save_freq = 100                # checkpoint every N epochs
