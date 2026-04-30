#!/usr/bin/env bash
# ===========================================================================
# Run the full PDNAC-NC vs baselines benchmark sweep.
#
# Each algorithm gets the same number of outer iterations and the same
# cost_limit (25.0, the SafePO default), so results are directly comparable.
#
# Time-and-storage budget per (env, algorithm, seed): ~30 min, ~30 MB
# Use SEEDS="0 1 2" for full SafePO-style 3-seed averages.
# ===========================================================================
set -euo pipefail

ENVS=(
  "SafetyPointGoal1-v0"
  "SafetyAntVelocity-v1"
  "SafetyHopperVelocity-v1"
)

ALGOS=(
  "PDNAC-NC"
  "C-PPO"
  "C-TRPO"
  "C-NPG"
  "C-PG"
)

SEEDS="${SEEDS:-0}"
ITER="${ITER:-1000}"

for env in "${ENVS[@]}"; do
  for alg in "${ALGOS[@]}"; do
    for seed in $SEEDS; do
      echo "=========================================================="
      echo "  $alg  on  $env   (seed $seed, $ITER iters)"
      echo "=========================================================="
      python main.py --algorithm "$alg" --env "$env" --seed "$seed" --iter "$ITER"
    done
  done
done

echo
echo "All runs done. Producing comparative plots..."
python plot_results.py --logdir logs --outdir plots
