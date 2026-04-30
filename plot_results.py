"""
Comparative plotting script.

After running multiple `python main.py --algorithm ...` jobs, this script
walks `logs/` and produces SafePO-style reward & cost curves for every
algorithm-on-every-env, all overlaid for direct comparison.

Outputs:
    plots/<env>_reward.png          Reward curves (one line per algorithm)
    plots/<env>_episode_cost.png    Episode cost curves with cost_limit dashed line
    plots/<env>_lambda.png          Dual variable λ trajectory
    plots/<env>_summary.csv         Final-epoch metrics, one row per (algorithm, seed)

Usage:
    python plot_results.py --logdir logs --outdir plots
    python plot_results.py --logdir logs --outdir plots --env SafetyPointGoal1-v0
"""
import argparse
import os
import re
from glob import glob

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hparams import HyperParams as hp


ALG_COLORS = {
    "PDNAC-NC": "#d62728",   # red — the paper's algorithm
    "C-PPO":    "#1f77b4",   # blue — SafePO standard
    "C-TRPO":   "#2ca02c",   # green
    "C-NPG":    "#9467bd",   # purple
    "C-PG":     "#ff7f0e",   # orange
}
ALG_ORDER = ["PDNAC-NC", "C-PPO", "C-TRPO", "C-NPG", "C-PG"]


def parse_exp_dir(name):
    """`PDNAC-NC_SafetyPointGoal1-v0_seed_0` -> (alg, env, seed)."""
    m = re.match(r"(.+?)_(.+)_seed_(\d+)$", name)
    if not m:
        return None
    return m.group(1), m.group(2), int(m.group(3))


def collect_runs(logdir):
    """Scan logdir for training_log.csv files and group by (env, alg)."""
    runs = {}  # {(env, alg): [df, df, ...]} (one per seed)
    for d in sorted(os.listdir(logdir)):
        path = os.path.join(logdir, d, "training_log.csv")
        if not os.path.exists(path):
            continue
        parsed = parse_exp_dir(d)
        if parsed is None:
            continue
        alg, env, seed = parsed
        try:
            df = pd.read_csv(path)
            df["seed"] = seed
            runs.setdefault((env, alg), []).append(df)
        except Exception as e:
            print(f"  ! Skipping {path}: {e}")
    return runs


def plot_with_band(ax, dfs, ycol, color, label, alpha=0.2):
    """Plot mean ± std across seeds with a shaded band."""
    if not dfs:
        return
    common_epochs = sorted(set.intersection(*[set(df["epoch"].values) for df in dfs])) \
        if len(dfs) > 1 else dfs[0]["epoch"].values
    common_epochs = np.array(common_epochs)
    if common_epochs.size == 0:
        return
    ys = []
    for df in dfs:
        m = df["epoch"].isin(common_epochs)
        ys.append(df.loc[m].set_index("epoch").loc[common_epochs, ycol].values)
    ys = np.asarray(ys, dtype=float)
    mean = ys.mean(axis=0)
    std = ys.std(axis=0) if ys.shape[0] > 1 else np.zeros_like(mean)
    ax.plot(common_epochs, mean, label=label, color=color, lw=2)
    if ys.shape[0] > 1:
        ax.fill_between(common_epochs, mean - std, mean + std, color=color, alpha=alpha)


def make_plots(runs, outdir, env_filter=None):
    os.makedirs(outdir, exist_ok=True)

    envs = sorted({env for env, _ in runs})
    if env_filter:
        envs = [e for e in envs if e == env_filter]

    summary_rows = []

    for env in envs:
        # ----- Reward plot -----
        fig, ax = plt.subplots(figsize=(8, 5))
        for alg in ALG_ORDER:
            dfs = runs.get((env, alg), [])
            if dfs:
                plot_with_band(ax, dfs, "score",
                               color=ALG_COLORS.get(alg, "gray"),
                               label=alg)
        ax.set_xlabel("Outer iteration")
        ax.set_ylabel("Average reward (deterministic eval)")
        ax.set_title(f"{env} — Reward")
        ax.legend(loc="best")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        path = os.path.join(outdir, f"{env}_reward.png")
        fig.savefig(path, dpi=140)
        print(f"Wrote {path}")
        plt.close(fig)

        # ----- Episode-cost plot -----
        fig, ax = plt.subplots(figsize=(8, 5))
        for alg in ALG_ORDER:
            dfs = runs.get((env, alg), [])
            if dfs:
                plot_with_band(ax, dfs, "ep_cost",
                               color=ALG_COLORS.get(alg, "gray"),
                               label=alg)
        ax.axhline(hp.cost_limit, color="k", lw=1, ls="--",
                   label=f"cost limit = {hp.cost_limit:.0f}")
        ax.set_xlabel("Outer iteration")
        ax.set_ylabel("Average episode cost")
        ax.set_title(f"{env} — Episode cost")
        ax.legend(loc="best")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        path = os.path.join(outdir, f"{env}_episode_cost.png")
        fig.savefig(path, dpi=140)
        print(f"Wrote {path}")
        plt.close(fig)

        # ----- Lambda plot -----
        fig, ax = plt.subplots(figsize=(8, 5))
        for alg in ALG_ORDER:
            dfs = runs.get((env, alg), [])
            if dfs:
                plot_with_band(ax, dfs, "lambda",
                               color=ALG_COLORS.get(alg, "gray"),
                               label=alg)
        ax.set_xlabel("Outer iteration")
        ax.set_ylabel("Lagrangian multiplier λ")
        ax.set_title(f"{env} — Dual variable")
        ax.legend(loc="best")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        path = os.path.join(outdir, f"{env}_lambda.png")
        fig.savefig(path, dpi=140)
        print(f"Wrote {path}")
        plt.close(fig)

        # ----- Summary rows -----
        for alg in ALG_ORDER:
            dfs = runs.get((env, alg), [])
            for df in dfs:
                if df.empty:
                    continue
                last = df.iloc[-1]
                summary_rows.append({
                    "env": env, "algorithm": alg, "seed": last.get("seed", "?"),
                    "final_epoch": int(last["epoch"]),
                    "final_reward": float(last["score"]),
                    "final_ep_cost": float(last["ep_cost"]),
                    "constraint_satisfied": bool(last.get("constraint_satisfied",
                                                          last["ep_cost"] <= hp.cost_limit)),
                    "final_lambda": float(last["lambda"]),
                })

    if summary_rows:
        sdf = pd.DataFrame(summary_rows)
        path = os.path.join(outdir, "summary.csv")
        sdf.to_csv(path, index=False)
        print(f"Wrote {path}")
        # Pretty per-(env,alg) aggregates
        agg = sdf.groupby(["env", "algorithm"]).agg(
            mean_reward=("final_reward", "mean"),
            std_reward=("final_reward", "std"),
            mean_cost=("final_ep_cost", "mean"),
            std_cost=("final_ep_cost", "std"),
            satisfied_pct=("constraint_satisfied",
                           lambda s: 100.0 * s.mean()),
            n_seeds=("seed", "count"),
        ).round(2)
        path2 = os.path.join(outdir, "summary_aggregated.csv")
        agg.to_csv(path2)
        print(f"Wrote {path2}")
        print()
        print(agg.to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logdir", type=str, default="logs")
    ap.add_argument("--outdir", type=str, default="plots")
    ap.add_argument("--env", type=str, default=None,
                    help="Filter to a single env id (default: all envs found).")
    args = ap.parse_args()

    runs = collect_runs(args.logdir)
    if not runs:
        print(f"No training_log.csv files found under {args.logdir}/.")
        return
    print(f"Found {len(runs)} (env, algorithm) groups across "
          f"{sum(len(v) for v in runs.values())} seeds.")
    make_plots(runs, args.outdir, env_filter=args.env)


if __name__ == "__main__":
    main()
