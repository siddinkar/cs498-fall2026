#!/bin/bash
#SBATCH --job-name=t2_eval
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=slurm/%x_%A_%a.out

# score one finished Dev or Val scene per array task on CPU only, submit from final-track2/
# sbatch --array=0-2 slurm/evaluate.sbatch dev
# sbatch --array=0-9 slurm/evaluate.sbatch val
# set ALGO to score another method folder, for example ALGO=placed sbatch ...

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh

split="${1:?give a split: dev or val}"
algo="${ALGO:-baseline}"
scene="${split}_scene_$(printf '%03d' "$SLURM_ARRAY_TASK_ID")"
manifest="outputs/$algo/$scene/evaluation/mesh_manifest.json"
metrics="outputs/$algo/$scene/evaluation/reports/evaluation/default/metrics.json"

echo "scoring $scene of $algo on $(hostname)"
if [[ ! -f "$manifest" ]]; then
  echo "NO_MESHES_YET $scene"
  exit 1
fi

# a finished score is kept, the scorer refuses to overwrite it anyway
if [[ ! -f "$metrics" ]]; then
  time python scripts/student/evaluate.py --manifest "$manifest"
fi

echo "SCORE_DONE $scene"
