"""
Constrained policy-gradient agents.

Every algorithm here solves the same CMDP saddle point as PDNAC-NC, with
the same dual update (line 32 of Algorithm 1):
    λ ← Π_[0, 2/δ_s]( λ - β · Ĵ_c(θ) ).

Only the *primal step* differs.

  * pdnac_nc : Algorithm 1 (this paper) — neural critic + MLMC NPG.
  * c_pg     : REINFORCE-Lagrangian (two value baselines).
  * c_npg    : Truncated Natural PG-Lagrangian.
  * c_trpo   : RCPO / TRPO-Lagrangian (Tessler, Mankowitz, Mannor, ICLR 2019).
  * c_ppo    : PPO-Lagrangian — the SafePO Safety-Gym standard baseline.
"""
