"""
Render a trained policy live.

Loads a checkpoint from save_model/<exp_id>/ and runs the deterministic
(mean-action) policy on the env with `render_mode='human'` so you can see
the agent learning result in real time.

Usage:
    python eval.py --load_model save_model/PDNAC-NC_SafetyPointGoal1-v0_seed_0/ckpt_k900.pth.tar \
                   --env SafetyPointGoal1-v0 --episodes 5
"""
import argparse

import numpy as np
import torch

from hparams import HyperParams as hp
from model import Actor
from utils.env_wrapper import make_safety_env
from utils.running_state import ZFilter


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--load_model", type=str, required=True)
    p.add_argument("--env", type=str, required=True)
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no_render", action="store_true",
                   help="Do not open a window — just print scores.")
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    render_mode = None if args.no_render else "human"
    env = make_safety_env(args.env, seed=args.seed, render_mode=render_mode)

    num_inputs = env.observation_space.shape[0]
    num_actions = env.action_space.shape[0]
    actor = Actor(num_inputs, num_actions).to(device)
    running_state = ZFilter((num_inputs,), clip=5, device=device)

    ckpt = torch.load(args.load_model, map_location=device)
    actor.load_state_dict(ckpt["actor"])
    running_state.rs.n = ckpt["z_filter_n"]
    running_state.rs.mean = ckpt["z_filter_m"]
    running_state.rs.sum_square = ckpt["z_filter_s"]
    print(f"Loaded {args.load_model}")
    print(f"Saved λ: {ckpt.get('lambda', 'n/a')}")

    actor.eval()
    rewards, ep_costs = [], []
    for ep in range(args.episodes):
        s, _ = env.reset()
        s = running_state(s, update=False)
        score, cost = 0.0, 0.0
        for _ in range(hp.max_episode_steps + 100):
            with torch.no_grad():
                mu, _, _ = actor(s.unsqueeze(0))
            a = mu.detach().cpu().numpy()[0]
            ns, r, env_cost, term, trunc, _ = env.step(a)
            score += r
            cost += float(env_cost)
            s = running_state(ns, update=False)
            if not args.no_render:
                env.render()
            if term or trunc:
                break
        rewards.append(score)
        ep_costs.append(cost)
        safe = "✓" if cost <= hp.cost_limit else "✗"
        print(f"  Ep {ep + 1}: reward={score:.2f}  ep_cost={cost:.2f} {safe}")

    print()
    print(f"Mean reward:    {np.mean(rewards):.2f} ± {np.std(rewards):.2f}")
    print(f"Mean ep_cost:   {np.mean(ep_costs):.2f} ± {np.std(ep_costs):.2f}")
    print(f"Cost limit:     {hp.cost_limit:.2f}")
    print(f"Constraint sat: {sum(c <= hp.cost_limit for c in ep_costs)} / {len(ep_costs)} episodes")
    env.close()


if __name__ == "__main__":
    main()
