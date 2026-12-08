#!/bin/bash
#SBATCH --job-name=t2_base
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=slurm/%x_%A_%a.out

# one baseline scene per array task, inference only, submit from final-track2/
# scoring runs in evaluate.sbatch on CPU nodes so no GPU time is spent on rendering
# sbatch --array=0-29 slurm/baseline.sbatch dev
# sbatch --array=0-9  slurm/baseline.sbatch val
# sbatch --array=0-19 slurm/baseline.sbatch test

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh

split="${1:?give a split: dev, val or test}"
algo="${ALGO:-baseline}"
scene="${split}_scene_$(printf '%03d' "$SLURM_ARRAY_TASK_ID")"
manifest="outputs/$algo/$scene/evaluation/mesh_manifest.json"

echo "scene $scene on $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# a finished scene is never regenerated, the remesh step is not repeatable
if [[ ! -f "$manifest" ]]; then
  time python scripts/student/run_baseline.py --scene "$scene" --algorithm-name "$algo"
fi

echo "SCENE_DONE $scene"
