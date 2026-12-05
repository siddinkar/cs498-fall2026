#!/bin/bash
# usage: bash slurm/evaluate.sh POLICY_SCRIPT RUN_DIR
# sweeps every checkpoint in RUN_DIR over 20 seeds, then renders two report rollouts

set -e
script=${1:-task3_policy.py}
run_dir=${2:-outputs/task3/pusht_train}

python -u task3_policy.py --mode sweep --checkpoint "$run_dir" --num-rollouts 20

picked=$(python slurm/pick_rollouts.py "$run_dir")
read -r best seeds <<< "$picked"
echo "best checkpoint: $best"
echo "report seeds: $seeds"

python -u "$script" --mode visualize \
  --checkpoint "$best" \
  --seeds "$seeds" \
  --output-dir "$run_dir/report_rollouts"
