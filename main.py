"""
PDNAC-NC main training driver — Safety-Gymnasium / SafePO edition.

All algorithms here are CONSTRAINED variants:
  PDNAC-NC : Algorithm 1 of the UAI 2026 paper (neural critic + MLMC).
  C-PG     : REINFORCE-Lagrangian with two value baselines.
  C-NPG    : Truncated Natural PG on the Lagrangian surrogate.
  C-TRPO   : RCPO / TRPO-Lagrangian.
  C-PPO    : PPO-Lagrangian (the SafePO Safety-Gym standard baseline).

All algorithms solve the same CMDP saddle point
    max_θ min_{λ≥0}  L(θ, λ) = J_r(θ) + λ J_c(θ),
with the same dual update rule (line 32 of Algorithm 1)
    λ ← Π_[0, 2/δ_s] ( λ - β · Ĵ_c(θ) ).
The only thing that differs across algorithms is *how the primal step uses
the combined advantage* A_r + λ A_c.

Usage examples
--------------
# Safety-Gymnasium (SafePO suite)
python main.py --algorithm PDNAC-NC --env SafetyPointGoal1-v0 --seed 0
python main.py --algorithm C-PPO    --env SafetyAntVelocity-v1 --seed 0
python main.py --algorithm C-TRPO   --env SafetyHopperVelocity-v1 --seed 0

# With visual rendering of training (slower!)
python main.py --algorithm C-PPO --env SafetyPointGoal1-v0 --render

# Vanilla MuJoCo with synthetic cost (smoke test, no Safety-Gym needed)
python main.py --algorithm PDNAC-NC --env Hopper-v4 --seed 0
"""
import argparse
import os
from collections import deque

import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from tensorboardX import SummaryWriter
from tqdm import trange

from hparams import HyperParams as hp
from model import Actor, Critic, NTKCritic
from utils.env_wrapper import make_safety_env
from utils.running_state import ZFilter
from utils.utils import compute_cost_paper, get_action, save_checkpoint


# ---------------------------------------------------------------------------
# Argparse
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="PDNAC-NC + baselines on Safety-Gymnasium")
    p.add_argument("--algorithm", type=str, default="PDNAC-NC",
                   choices=["PDNAC-NC", "C-PG", "C-NPG", "C-TRPO", "C-PPO"])
    p.add_argument("--env", type=str, default="SafetyPointGoal1-v0",
                   help="Safety-Gymnasium env id (or vanilla Mujoco for smoke tests).")
    p.add_argument("--load_model", type=str, default=None)
    p.add_argument("--render", action="store_true",
                   help="Render env to a window during training (slows it down).")
    p.add_argument("--render_freq", type=int, default=10,
                   help="Render every N environment steps when --render is on.")
    p.add_argument("--logdir", type=str, default="logs")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--iter", type=int, default=None,
                   help="Outer-loop count. Default: 1000 for PDNAC-NC, 1000 for baselines.")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Constrained baseline driver  (C-PG / C-NPG / C-TRPO / C-PPO)
# ---------------------------------------------------------------------------
def run_constrained_baseline(args, env, actor, critic_r, critic_c,
                             running_state, device, logger,
                             csv_path, model_path, total_iters):
    """
    Single training loop shared by all four Lagrangian baselines.

    Per epoch:
      1. Stochastic 2048-step rollout under π_{θ_k}, recording paper-cost
         and raw env-cost at every transition.
      2. Estimate Ĵ_c_paper(θ_k) (paper convention) for the dual update.
      3. Deterministic-policy evaluation for ~2048 steps to report score
         and average env-cost (the standard SafePO metric).
      4. Algorithm-specific train_model on the rollout.
      5. Dual step λ_{k+1} = Π_[0, 2/δ_s](λ_k - β · Ĵ_c_paper).
    """
    if args.algorithm == "C-PG":
        from agent.c_pg import train_model
    elif args.algorithm == "C-NPG":
        from agent.c_npg import train_model
    elif args.algorithm == "C-TRPO":
        from agent.c_trpo import train_model
    elif args.algorithm == "C-PPO":
        from agent.c_ppo import train_model
    else:
        raise NotImplementedError(args.algorithm)

    actor_optim = optim.Adam(actor.parameters(), lr=hp.actor_lr)
    critic_r_optim = optim.Adam(critic_r.parameters(),
                                lr=hp.critic_lr, weight_decay=hp.l2_rate)
    critic_c_optim = optim.Adam(critic_c.parameters(),
                                lr=hp.critic_lr, weight_decay=hp.l2_rate)

    cols = ["epoch", "score", "ep_cost", "avg_cost_per_step",
            "lambda", "J_c_paper_train", "num_episodes",
            "constraint_satisfied"]
    log_df = pd.read_csv(csv_path) if os.path.exists(csv_path) else pd.DataFrame(columns=cols)

    lam = float(hp.lambda_init)
    total_steps = 0

    for it in trange(total_iters, desc=f"{args.algorithm} epochs"):
        # ------------------------------------------------------
        # 1) Stochastic rollout under π_{θ_k}
        # ------------------------------------------------------
        actor.eval(); critic_r.eval(); critic_c.eval()
        memory = deque()
        steps = 0
        cost_paper_acc = 0.0
        env_cost_acc = 0.0
        ep_costs_train = []
        cur_ep_env_cost = 0.0

        while steps < hp.rollout_steps:
            s, _ = env.reset()
            s = running_state(s)
            cur_ep_env_cost = 0.0
            for _ in range(hp.max_episode_steps + 100):
                steps += 1
                total_steps += 1
                with torch.no_grad():
                    mu, std, _ = actor(s.unsqueeze(0))
                a = get_action(mu, std)[0]
                ns, r, env_cost, term, trunc, _ = env.step(a)
                ns = running_state(ns)
                done = bool(term or trunc)
                mask = 0 if done else 1
                cost_paper = compute_cost_paper(env_cost, hp.cost_limit, hp.max_episode_steps)
                cost_paper_acc += cost_paper
                env_cost_acc += float(env_cost)
                cur_ep_env_cost += float(env_cost)
                memory.append([s, a, r, cost_paper, mask])

                if args.render and (total_steps % args.render_freq == 0):
                    try:
                        env.render()
                    except Exception:
                        pass

                s = ns
                if done:
                    ep_costs_train.append(cur_ep_env_cost)
                    break
                if steps >= hp.rollout_steps:
                    ep_costs_train.append(cur_ep_env_cost)
                    break

        # 2) Empirical paper-constraint estimate Ĵ_c_paper(θ_k)
        J_c_paper_train = cost_paper_acc / max(steps, 1)

        # ------------------------------------------------------
        # 3) Deterministic-policy evaluation
        # ------------------------------------------------------
        scores, eval_ep_costs, eval_per_step = [], [], []
        eval_steps = 0
        while eval_steps < hp.eval_steps:
            s, _ = env.reset()
            s = running_state(s, update=False)
            score = 0.0
            ep_env_cost = 0.0
            steps_ep = 0
            for _ in range(hp.max_episode_steps + 100):
                eval_steps += 1
                steps_ep += 1
                with torch.no_grad():
                    mu, _, _ = actor(s.unsqueeze(0))
                a = mu.detach().cpu().numpy()[0]
                ns, r, env_cost, term, trunc, _ = env.step(a)
                ns = running_state(ns, update=False)
                score += r
                ep_env_cost += float(env_cost)
                s = ns
                if term or trunc:
                    break
            scores.append(score)
            eval_ep_costs.append(ep_env_cost)
            eval_per_step.append(ep_env_cost / max(steps_ep, 1))

        score_avg = float(np.mean(scores))
        ep_cost_avg = float(np.mean(eval_ep_costs))
        per_step_cost_avg = float(np.mean(eval_per_step))
        constraint_ok = bool(ep_cost_avg <= hp.cost_limit)

        # ------------------------------------------------------
        # Logging
        # ------------------------------------------------------
        logger.add_scalar("Eval/Reward", score_avg, it)
        logger.add_scalar("Eval/EpisodeCost", ep_cost_avg, it)
        logger.add_scalar("Eval/AvgCostPerStep", per_step_cost_avg, it)
        logger.add_scalar("Train/Lambda", lam, it)
        logger.add_scalar("Train/JcPaper", J_c_paper_train, it)
        logger.add_scalar("Train/ConstraintLimit", hp.cost_limit, it)

        log_df = pd.concat([log_df, pd.DataFrame([{
            "epoch": it,
            "score": score_avg,
            "ep_cost": ep_cost_avg,
            "avg_cost_per_step": per_step_cost_avg,
            "lambda": lam,
            "J_c_paper_train": J_c_paper_train,
            "num_episodes": len(scores),
            "constraint_satisfied": constraint_ok,
        }])], ignore_index=True)
        # Save CSV every iteration so a crash never loses progress
        log_df.to_csv(csv_path, index=False)

        if it % 5 == 0 or it == total_iters - 1:
            print(f"[{args.algorithm} it={it}] reward={score_avg:.2f}  "
                  f"ep_cost={ep_cost_avg:.2f} (limit {hp.cost_limit:.0f})  "
                  f"λ={lam:.4f}  J_c_paper={J_c_paper_train:+.4f}  "
                  f"safe={'✓' if constraint_ok else '✗'}")

        # ------------------------------------------------------
        # 4) Primal step (algorithm-specific)
        # ------------------------------------------------------
        actor.train(); critic_r.train(); critic_c.train()
        train_model(actor, critic_r, critic_c, lam, memory,
                    actor_optim, critic_r_optim, critic_c_optim, device)

        # ------------------------------------------------------
        # 5) Dual step  (line 32 of Algorithm 1)
        # ------------------------------------------------------
        lam = float(np.clip(lam - hp.beta * J_c_paper_train, 0.0, 2.0 / hp.delta_s))

        if it % hp.save_freq == 0:
            save_checkpoint({
                "actor": actor.state_dict(),
                "critic_r": critic_r.state_dict(),
                "critic_c": critic_c.state_dict(),
                "lambda": lam,
                "z_filter_n": running_state.rs.n,
                "z_filter_m": running_state.rs.mean,
                "z_filter_s": running_state.rs.sum_square,
                "args": vars(args),
                "score": int(score_avg),
                "ep_cost": float(ep_cost_avg),
            }, filename=os.path.join(model_path, f"ckpt_it{it}.pth.tar"))


# ---------------------------------------------------------------------------
# PDNAC-NC training loop  (Algorithm 1)
# ---------------------------------------------------------------------------
def run_pdnac_nc(args, env, actor, critic_r, critic_c, running_state, device,
                 logger, csv_path, model_path, total_iters):
    from agent.pdnac_nc import train_model

    cols = ["epoch", "score", "ep_cost", "avg_cost_per_step",
            "lambda", "eta_r", "eta_c", "num_episodes", "constraint_satisfied"]
    log_df = pd.read_csv(csv_path) if os.path.exists(csv_path) else pd.DataFrame(columns=cols)

    lam = 0.0  # dual variable initialisation (line 1)

    for k in trange(total_iters, desc="PDNAC-NC outer loops"):
        actor.eval(); critic_r.eval(); critic_c.eval()
        # Lines 4-32: critic estimation, NPG estimation, primal-dual update
        render_freq = args.render_freq if args.render else None
        lam, info = train_model(actor, critic_r, critic_c, lam,
                                env, running_state, device, k,
                                render_freq=render_freq)

        # Periodic deterministic-policy evaluation
        if k % hp.eval_freq_pdnac == 0 or k == total_iters - 1:
            scores, ep_costs_eval, per_step_costs = [], [], []
            eval_steps = 0
            while eval_steps < hp.eval_steps:
                s, _ = env.reset()
                s = running_state(s, update=False)
                score = 0.0
                ep_cost = 0.0
                steps_ep = 0
                for _ in range(hp.max_episode_steps + 100):
                    eval_steps += 1
                    steps_ep += 1
                    with torch.no_grad():
                        mu, _, _ = actor(s.unsqueeze(0))
                    a = mu.detach().cpu().numpy()[0]
                    ns, r, env_cost, term, trunc, _ = env.step(a)
                    ns = running_state(ns, update=False)
                    score += r
                    ep_cost += float(env_cost)
                    s = ns
                    if term or trunc:
                        break
                scores.append(score)
                ep_costs_eval.append(ep_cost)
                per_step_costs.append(ep_cost / max(steps_ep, 1))

            score_avg = float(np.mean(scores))
            ep_cost_avg = float(np.mean(ep_costs_eval))
            per_step_cost_avg = float(np.mean(per_step_costs))
            constraint_ok = bool(ep_cost_avg <= hp.cost_limit)

            logger.add_scalar("Eval/Reward", score_avg, k)
            logger.add_scalar("Eval/EpisodeCost", ep_cost_avg, k)
            logger.add_scalar("Eval/AvgCostPerStep", per_step_cost_avg, k)
            logger.add_scalar("Train/Lambda", lam, k)
            logger.add_scalar("Train/EtaR", info["eta_r"], k)
            logger.add_scalar("Train/EtaC", info["eta_c"], k)
            logger.add_scalar("Train/ConstraintLimit", hp.cost_limit, k)

            log_df = pd.concat([log_df, pd.DataFrame([{
                "epoch": k,
                "score": score_avg,
                "ep_cost": ep_cost_avg,
                "avg_cost_per_step": per_step_cost_avg,
                "lambda": lam,
                "eta_r": info["eta_r"],
                "eta_c": info["eta_c"],
                "num_episodes": len(scores),
                "constraint_satisfied": constraint_ok,
            }])], ignore_index=True)
            log_df.to_csv(csv_path, index=False)
            print(f"[PDNAC-NC k={k}] reward={score_avg:.2f}  "
                  f"ep_cost={ep_cost_avg:.2f} (limit {hp.cost_limit:.0f})  "
                  f"λ={lam:.4f}  η_r={info['eta_r']:+.4f}  η_c={info['eta_c']:+.4f}  "
                  f"safe={'✓' if constraint_ok else '✗'}")

        if k % hp.save_freq == 0:
            save_checkpoint({
                "actor": actor.state_dict(),
                "critic_r": critic_r.state_dict(),
                "critic_c": critic_c.state_dict(),
                "lambda": lam,
                "z_filter_n": running_state.rs.n,
                "z_filter_m": running_state.rs.mean,
                "z_filter_s": running_state.rs.sum_square,
                "args": vars(args),
            }, filename=os.path.join(model_path, f"ckpt_k{k}.pth.tar"))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    render_mode = "human" if args.render else None
    env = make_safety_env(args.env, seed=args.seed, render_mode=render_mode)

    num_inputs = env.observation_space.shape[0]
    num_actions = env.action_space.shape[0]
    print(f"Env: {args.env}  | State dim: {num_inputs}  | Action dim: {num_actions}")
    print(f"Cost limit: {hp.cost_limit}  | Max episode steps: {env.max_episode_steps}")
    # Update hp.max_episode_steps if the env tells us a different value
    hp.max_episode_steps = int(env.max_episode_steps)

    exp_id = f"{args.algorithm}_{args.env}_seed_{args.seed}"
    log_path = os.path.join(args.logdir, exp_id)
    model_path = os.path.join("save_model", exp_id)
    os.makedirs(log_path, exist_ok=True)
    os.makedirs(model_path, exist_ok=True)
    writer = SummaryWriter(log_path)
    csv_path = os.path.join(log_path, "training_log.csv")
    print(f"Logs:    {log_path}")
    print(f"CSV:     {csv_path}")
    print(f"Models:  {model_path}")

    actor = Actor(num_inputs, num_actions).to(device)
    running_state = ZFilter((num_inputs,), clip=5, device=device)

    ckpt = None
    if args.load_model is not None:
        ckpt = torch.load(args.load_model, map_location=device)
        actor.load_state_dict(ckpt["actor"])
        running_state.rs.n = ckpt["z_filter_n"]
        running_state.rs.mean = ckpt["z_filter_m"]
        running_state.rs.sum_square = ckpt["z_filter_s"]
        print(f"Loaded checkpoint {args.load_model}, ZFilter N {running_state.rs.n}")

    if args.iter is None:
        args.iter = hp.outer_loops_K if args.algorithm == "PDNAC-NC" else 1000

    # ---- Dispatch ----
    if args.algorithm == "PDNAC-NC":
        # Two NTK critics: one for reward, one for cost (eqs. 12-14)
        critic_r = NTKCritic(num_inputs, num_actions).to(device)
        critic_c = NTKCritic(num_inputs, num_actions).to(device)
        if ckpt is not None:
            if "critic_r" in ckpt: critic_r.load_state_dict(ckpt["critic_r"])
            if "critic_c" in ckpt: critic_c.load_state_dict(ckpt["critic_c"])
        run_pdnac_nc(args, env, actor, critic_r, critic_c, running_state,
                     device, writer, csv_path, model_path, args.iter)

    else:
        # Two MLP value critics: V_r and V_c
        critic_r = Critic(num_inputs).to(device)
        critic_c = Critic(num_inputs).to(device)
        if ckpt is not None:
            if "critic_r" in ckpt: critic_r.load_state_dict(ckpt["critic_r"])
            if "critic_c" in ckpt: critic_c.load_state_dict(ckpt["critic_c"])
        run_constrained_baseline(args, env, actor, critic_r, critic_c,
                                 running_state, device, writer,
                                 csv_path, model_path, args.iter)

    writer.close()
    env.close()
    print("Done.")


if __name__ == "__main__":
    main()
