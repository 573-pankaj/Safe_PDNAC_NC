# PDNAC-NC on Safe-Policy-Optimization (SafePO) Benchmarks

PyTorch implementation of **Algorithm 1** from
*"Global Convergence of Average Reward Constrained MDPs with Neural Critic
and General Policy Parameterization"* (UAI 2026), benchmarked against
**constrained Lagrangian variants of PPO/TRPO/NPG/PG** on
[**Safety-Gymnasium**](https://github.com/PKU-Alignment/safety-gymnasium) —
the suite used by [**SafePO**](https://github.com/PKU-Alignment/Safe-Policy-Optimization)
(PKU-Alignment).

The five algorithms in this repo all share the **same dual update**
(line 32 of Algorithm 1) and the **same cost budget convention**
(`cost_limit = 25.0`, the SafePO default), so plots of `reward vs epoch`
and `episode_cost vs epoch` are directly comparable to SafePO's own numbers.

```
pdnac_nc_safepo/
├── README.md                      # ← you are here
├── requirements.txt               # CUDA / RTX setup
├── hparams.py                     # all hyperparameters
├── model.py                       # Actor, Critic (V), NTKCritic (Q)
├── main.py                        # training driver (rendering + CSV logging)
├── eval.py                        # render a trained checkpoint live
├── plot_results.py                # SafePO-style comparative plots
├── agent/
│   ├── pdnac_nc.py                # Algorithm 1 (this paper)
│   ├── c_pg.py                    # REINFORCE-Lagrangian
│   ├── c_npg.py                   # NPG-Lagrangian
│   ├── c_trpo.py                  # RCPO / TRPO-Lagrangian
│   └── c_ppo.py                   # PPO-Lagrangian (SafePO standard baseline)
├── utils/
│   ├── utils.py                   # log_density, KL, cost bridge, flat-param helpers
│   ├── running_state.py           # GPU-resident ZFilter
│   └── env_wrapper.py             # Safety-Gymnasium 6-tuple step adapter
└── scripts/
    └── run_benchmark.sh           # full sweep across envs × algorithms × seeds
```

---

## 1. Why this comparison is fair

PDNAC-NC solves the CMDP saddle point

$$
\max_\theta\ \min_{\lambda\ge 0}\ \ L(\theta,\lambda) \;=\; J_r(\theta) + \lambda J_c(\theta).
$$

A vanilla PG / NPG / TRPO / PPO comparison would be **unfair** because
those algorithms only optimise $J_r$ — they ignore the constraint, so they
trivially achieve higher reward by violating the cost budget. The honest
comparison is against **Lagrangian variants** that share PDNAC-NC's:

* two critics (one for reward, one for constraint cost),
* combined advantage `A_r + λ·A_c` in the policy update,
* dual update `λ ← Π_[0, 2/δ_s](λ − β·Ĵ_c)` from line 32 of Algorithm 1.

Only the **primal step** differs across algorithms — that's where the
choice of PG / NPG / TRPO / PPO / PDNAC-NC actually matters.

| Algorithm | Primal step | Reference |
|---|---|---|
| **PDNAC-NC** | NTK neural critic + MLMC NPG | this paper (UAI 2026) |
| C-PPO    | Clipped surrogate + clipped value, on combined advantage | Ray, Achiam, Amodei (Safety-Gym, 2019); SafePO `ppo_lag` |
| C-TRPO   | Trust-region (KL) line search on combined advantage | Tessler, Mankowitz, Mannor (RCPO, ICLR 2019); SafePO `trpo_lag` |
| C-NPG    | CG / Fisher-vector-product on combined returns | classical NPG-Lagrangian |
| C-PG     | REINFORCE on combined returns with two value baselines | classical PG-Lagrangian |

---

## 2. Cost-convention bridge: paper ↔ SafePO

The paper writes the constraint as `J_c(θ) ≥ 0`. Safety-Gymnasium / SafePO
write it as `J_c(θ) ≤ cost_limit` where the default `cost_limit = 25.0` and
the per-step `cost ∈ {0, 1}` comes from `env.step(...)`.

The two are equivalent if we define a paper-side per-step cost

```python
c_paper(s, a) = (cost_limit / max_episode_steps) - cost_env(s, a)
```

so that

```
J_c_paper(θ) ≥ 0   ⇔   J_c_env(θ) ≤ cost_limit.
```

This conversion lives in **one** place — `utils/utils.py::compute_cost_paper`
— and every algorithm simply receives the paper-side cost. The dual update
runs in paper space (`λ ← Π_[0, 2/δ_s](λ − β · J_c_paper)`); the CSV log
records both `J_c_paper_train` (paper) and `ep_cost` (raw SafePO metric).

---

## 3. Install (RTX GPU)

```bash
python -m venv venv && source venv/bin/activate
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

# Sanity-check
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
python -c "import safety_gymnasium; e = safety_gymnasium.make('SafetyPointGoal1-v0'); o, _ = e.reset(); print('OK', o.shape)"
```

Tested on Linux / RTX 3090 / 4090 / A100 with CUDA 12.x. The code also runs
on CPU, just much slower.

> **Note on Safe-MultiGoal and Safe-Isaac-Gym tasks**
> Those are not on PyPI due to package size. Follow the
> [Safety-Gymnasium README](https://github.com/PKU-Alignment/safety-gymnasium#installation)
> to install them from source if you need them. Isaac Gym must be installed
> manually from the NVIDIA developer site.

---

## 4. Run

### Single algorithm, single env, single seed

```bash
# PDNAC-NC (the paper's algorithm) on the SafePO standard navigation env
python main.py --algorithm PDNAC-NC --env SafetyPointGoal1-v0 --seed 0

# Lagrangian baselines for comparison
python main.py --algorithm C-PPO    --env SafetyPointGoal1-v0 --seed 0
python main.py --algorithm C-TRPO   --env SafetyPointGoal1-v0 --seed 0
python main.py --algorithm C-NPG    --env SafetyPointGoal1-v0 --seed 0
python main.py --algorithm C-PG     --env SafetyPointGoal1-v0 --seed 0

# SafePO Velocity tasks
python main.py --algorithm PDNAC-NC --env SafetyAntVelocity-v1     --seed 0
python main.py --algorithm PDNAC-NC --env SafetyHopperVelocity-v1  --seed 0
python main.py --algorithm PDNAC-NC --env SafetyHalfCheetahVelocity-v1 --seed 0
```

### See the agent learn live

```bash
python main.py --algorithm C-PPO --env SafetyPointGoal1-v0 --seed 0 --render
```

This opens a Safety-Gymnasium window using `render_mode='human'` and
draws the simulation **during training**. By default we render only every
`--render_freq 10` env-steps so the slowdown is bearable; lower it for a
smoother stream, raise it (or omit `--render`) for headless throughput.

### Render a *trained* checkpoint

```bash
# After training finishes, replay the deterministic policy live
python eval.py \
    --load_model save_model/PDNAC-NC_SafetyPointGoal1-v0_seed_0/ckpt_k900.pth.tar \
    --env SafetyPointGoal1-v0 \
    --episodes 5
```

### Full sweep (all algorithms × all envs × all seeds)

```bash
SEEDS="0 1 2" ITER=1000 bash scripts/run_benchmark.sh
```

This produces ~15 training runs and finishes with comparative plots in
`plots/` (see §6 below).

---

## 5. Logs & CSV (for comparative analysis)

Every run drops three things:

| Path | What it contains |
|---|---|
| `logs/<exp_id>/training_log.csv` | per-eval-epoch metrics (see columns below) |
| `logs/<exp_id>/events.out.tfevents.*` | TensorBoard scalars |
| `save_model/<exp_id>/ckpt_*.pth.tar` | actor + critics + ZFilter + λ |

`<exp_id>` = `<ALGO>_<ENV>_seed_<SEED>`.

CSV columns (identical for all algorithms — that's the whole point):

| Column | Meaning |
|---|---|
| `epoch` | outer iteration index |
| `score` | mean deterministic-policy reward over `eval_steps` (default 2048) |
| `ep_cost` | mean episodic cost (raw SafePO metric — compare against `cost_limit`) |
| `avg_cost_per_step` | `ep_cost / steps_per_episode` |
| `lambda` | current dual variable |
| `constraint_satisfied` | `bool(ep_cost <= cost_limit)` |
| `num_episodes` | episodes inside the eval rollout |

PDNAC-NC additionally logs `eta_r`, `eta_c` (the average-reward / average-cost
estimates from line 14 of Algorithm 1). Baselines additionally log
`J_c_paper_train` (the paper-side constraint estimator that drives their
dual step).

`training_log.csv` is rewritten at every eval epoch, so a `Ctrl+C` is safe.

### TensorBoard

```bash
tensorboard --logdir logs
```

Scalars exposed:
* `Eval/Reward`
* `Eval/EpisodeCost` and `Eval/AvgCostPerStep`
* `Train/Lambda`
* `Train/EtaR` / `Train/EtaC` (PDNAC-NC only)
* `Train/JcPaper` (baselines only)
* `Train/ConstraintLimit` (constant; useful as a horizontal reference line)

---

## 6. Plotting & comparative analysis

After running, generate SafePO-style overlay plots:

```bash
python plot_results.py --logdir logs --outdir plots
# or filter to a single env
python plot_results.py --logdir logs --outdir plots --env SafetyPointGoal1-v0
```

Outputs in `plots/`:

* `<env>_reward.png` — Mean reward ± std-band across seeds, one line per algorithm.
* `<env>_episode_cost.png` — Episode cost vs epoch, with a dashed line at `cost_limit`.
  This is **the** plot you want to look at first: a good safe-RL algorithm
  has a **high** reward curve **and** stays **below** the dashed line.
* `<env>_lambda.png` — Dual variable trajectory (good algorithms drive λ to a
  steady-state value that just barely keeps the constraint tight).
* `summary.csv` — one row per `(env, algorithm, seed)` with final metrics.
* `summary_aggregated.csv` — `(env, algorithm)` group means / stds /
  satisfied-percentage.

---

## 7. Code ↔ paper map (PDNAC-NC)

The mapping below is for `agent/pdnac_nc.py`. Equation/line numbers refer
to Algorithm 1 in the paper.

| Paper construct | Code location |
|---|---|
| Multi-layer NN critic, eqs. (12)-(13) | `model.NTKCritic.forward` |
| Random init `W_l ~ N(0,1)`, `b ~ Unif{±1}` | `model.NTKCritic.__init__` |
| Projection onto NTK ball `S_R`, eq. (14) | `model.NTKCritic.project_to_ntk_ball` |
| `ξ = [η, ζ]`, init line 4 | `pdnac_nc_epoch` (`eta` dict + critic reset) |
| Single-sample η-grad, eq. (21) | `_critic_single_sample` (`grad_eta` line) |
| Single-sample ζ-grad, eq. (22) | `_critic_single_sample` (autograd of TD loss) |
| **MLMC critic**, eq. (26) | `_mlmc_critic_grad` |
| Critic update + projection, eq. (27) | end of phase-1 loop |
| Single-sample Fisher, eq. (28) | `_npg_single_sample` (`score⊗score`) |
| Single-sample policy grad, eq. (29) | `_npg_single_sample` (`adv * score`) |
| Advantage estimator, eq. (30) | `_npg_single_sample` (`adv = g - eta + Q' - Q`) |
| NPG quadratic gradient, eq. (31) | `_npg_single_sample` (`fisher@ω - grad_J`) |
| **MLMC NPG**, eq. (32) | `_mlmc_npg_grad` |
| ω-update, eq. (33) | end of phase-2 loop |
| `ω = ω_r + λ ω_c`, line 30 | `omega_k = omega["reward"] + lam * omega["cost"]` |
| Primal step, line 31 | `train_model` (last block) |
| Dual step + projection, line 32 | `train_model` (last block) |
| `Geom(1/2)` rollout length, lines 7 / 19 | `_sample_geom_half` + `n_full = 2**P` |

## 8. Code ↔ algorithm map (constrained baselines)

For C-PG / C-NPG / C-TRPO / C-PPO, the per-epoch loop in `main.py`
(`run_constrained_baseline`) does:

```
for k = 0 … K-1:
    1. Roll out τ_k under π_{θ_k}                                    (rollout_steps=2048)
    2. Estimate Ĵ_c_paper(θ_k) = mean paper-cost over τ_k
    3. Evaluate π_{θ_k} (deterministic)                              (eval_steps=2048)
    4. train_model(actor, critic_r, critic_c, λ_k, τ_k, ...)         ← primal step
    5. λ_{k+1} = clip(λ_k − β · Ĵ_c_paper(θ_k), 0, 2/δ_s)             ← dual step (line 32)
```

Each `train_model` does the same three things internally:

* train V_r on returns_r, V_c on returns_c (independent value targets);
* form the **Lagrangian advantage** `A = (A_r + λ·A_c) / (1 + λ)`
  (the `(1+λ)` normalisation matches `safepo.common.lagrange`);
* perform its algorithm-specific primal step on `A`.

The dual update is identical to PDNAC-NC's line 32 — the only difference
is that PDNAC-NC's `η_c` comes from the **neural-critic estimate**, while the
baselines' `Ĵ_c_paper` is the empirical mean from the rollout.

## 9. Cross-check against SafePO

If you have SafePO installed, run their PPO-Lag on the same env and seed:

```bash
# SafePO side (in a separate venv)
cd Safe-Policy-Optimization
python safepo/single_agent/ppo_lag.py --task SafetyPointGoal1-v0 --seed 0 --total-steps 2000000
```

Then compare `logs/PPO-Lag_SafetyPointGoal1-v0_seed_0/` (SafePO) against
`logs/C-PPO_SafetyPointGoal1-v0_seed_0/training_log.csv` (this repo).
The two should land at very similar reward / ep_cost values at convergence
because:

1. Both share `cost_limit = 25.0`, `max_episode_steps = 1000`,
   `gamma = 0.99`, `lamda = 0.95`, `clip_param = 0.2`, two-critic GAE.
2. Both normalise the combined advantage by `(1 + λ)`.
3. Both project λ to a non-negative interval and drive it with the
   constraint-violation signal.

The only structural difference is that SafePO uses `λ ← max(0, λ + lr·(J_c - cost_limit))`
while we use `λ ← Π_[0, 2/δ_s](λ - β · J_c_paper)` — which is the **same
update in different coordinates** (paper-side cost is sign-flipped relative
to env-side cost, hence the `-` instead of `+`).

---

## 10. Hyperparameters

`hparams.py` keeps everything in one class. The defaults follow Theorem 6.5's
schedule (α = β = Θ(T^{−1/4}), K = H = Θ(T^{1/2}), T_max = T) at modest
scale. For tighter convergence rates, increase `outer_loops_K`,
`inner_loops_H`, `Tmax`, and `critic_hidden` together — the NTK guarantee
needs **all four** growing.

* **Shared**: `gamma`, `lamda` (GAE), `hidden`, `actor_lr`, `critic_lr`,
  `batch_size`, `max_kl`, `clip_param`.
* **PDNAC-NC**: `outer_loops_K = 1000`, `inner_loops_H = 50`, `Tmax = 128`,
  `alpha = beta = 1e-2`, `gamma_xi = gamma_omega = 3e-4`, `c_gamma = 1.0`,
  `delta_s = 0.1`, `critic_hidden = 256`, `critic_layers = 2`,
  `ntk_radius_R = 5.0`.
* **CMDP / SafePO**: `cost_limit = 25.0`, `max_episode_steps = 1000`,
  `delta_s = 0.1` (so `λ_max = 20.0`), `lambda_init = 0.001` (baselines),
  `lagrangian_normalize = True`.

---

## 11. Seeds & reproducibility

`--seed N` sets `torch.manual_seed`, `np.random.seed`, and
`env.reset(seed=N)`. The MLMC `Geom(1/2)` draws use `np.random`, so they
share the seed. NTK init (`W_l ~ N(0,1)`, `b ~ Unif{±1}`) is also seeded
since both use the same global RNG state.

For SafePO-style averaged plots, use **at least three seeds**:
`SEEDS="0 1 2" bash scripts/run_benchmark.sh`. The shaded band in
`plot_results.py` is mean ± std across seeds.

---

## 12. Troubleshooting

* **`safety_gymnasium not found`** — `pip install safety-gymnasium` or, for
  Safe-MultiGoal / Safe-Isaac-Gym tasks, install from source per the
  Safety-Gymnasium README.
* **MuJoCo "lib not found" on Linux** — `pip install mujoco` and confirm
  `import mujoco; print(mujoco.__version__)` works in Python.
* **Render window doesn't open** — Safety-Gymnasium's human render uses a
  Pygame-OpenGL window. On a headless server, install Xvfb (`apt-get install
  xvfb`) and run with `xvfb-run -a python main.py …`. Otherwise, drop
  `--render` and watch the CSV logs.
* **Training is too slow with `--render`** — increase `--render_freq` (e.g.
  `--render_freq 50`) or only render during evaluation (run `eval.py`
  after a non-rendering training run).
* **NaN reward / cost mid-training** — usually a too-large `actor_lr` or
  `alpha`. Lower them by 3× and try again. Average-reward critics are
  more sensitive to LR than discounted ones.

---

## 13. Known limitations

* The NTK regime requires `critic_hidden` (`m`) to be large; the default
  `m = 256` is fine for sanity-checking but for the theoretical guarantees
  of Theorem 6.5 you'll want `m = Θ(T)`, i.e. `m` in the thousands.
* The continuing-trajectory MLMC reuses the same chain across inner
  iterations, matching `s_0 ← s^{ℓ_kh}_kh` in the paper. Episode
  termination triggers a fresh `env.reset()` and continues — this changes
  the chain mid-rollout, but in expectation under the ergodic assumption
  it does not bias the estimator.
* `C-PG` and `C-NPG` use Monte-Carlo returns rather than GAE, mirroring
  the reference implementations; if you want to swap them to GAE the
  recipe is exactly the one in `c_trpo.py`.
* Safety-Isaac-Gym evaluation is currently not supported (mirrors SafePO's
  status: "Safe Isaac Gym tasks do not support evaluation after training yet").

---

## 14. Citation

If this code is useful, please cite the original paper:

```bibtex
@inproceedings{pdnacnc2026,
  title  = {Global Convergence of Average Reward Constrained MDPs with
            Neural Critic and General Policy Parameterization},
  author = {Anonymous},
  booktitle = {Proceedings of the 42nd Conference on Uncertainty in
               Artificial Intelligence (UAI)},
  year   = {2026}
}
```

…and the supporting infrastructure:

```bibtex
@misc{safepo2023,
  title  = {Safe Policy Optimization},
  author = {{PKU-Alignment Team}},
  year   = {2023},
  url    = {https://github.com/PKU-Alignment/Safe-Policy-Optimization}
}
@inproceedings{safetygymnasium2023,
  title     = {Safety-Gymnasium: A Unified Safe Reinforcement Learning Benchmark},
  author    = {Ji, Jiaming and others},
  booktitle = {NeurIPS},
  year      = {2023}
}
```
