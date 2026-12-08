#!/bin/bash
#SBATCH --job-name=t2_eval
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=slurm/%x_%A_%a.out

# score a block of finished Dev or Val scenes per array task on CPU only, submit from final-track2/
# each task handles PER_JOB scenes, 10 by default, at about 4 minutes per scene
# sbatch --array=0-2 slurm/evaluate.sbatch dev     covers dev scenes 0 to 29
# sbatch --array=0   slurm/evaluate.sbatch val     covers val scenes 0 to 9
# set ALGO to score another method folder, for example ALGO=placed sbatch ...

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh

split="${1:?give a split: dev or val}"
algo="${ALGO:-baseline}"
per_job="${PER_JOB:-10}"
case "$split" in
  dev) total=30 ;;
  val) total=10 ;;
  *) echo "only dev and val have ground truth" >&2; exit 1 ;;
esac

echo "scoring task $SLURM_ARRAY_TASK_ID of $split for $algo on $(hostname)"

first=$((SLURM_ARRAY_TASK_ID * per_job))
for ((index = first; index < first + per_job && index < total; index++)); do
  scene="${split}_scene_$(printf '%03d' "$index")"
  manifest="outputs/$algo/$scene/evaluation/mesh_manifest.json"
  metrics="outputs/$algo/$scene/evaluation/reports/evaluation/default/metrics.json"
  if [[ ! -f "$manifest" ]]; then
    echo "NO_MESHES_YET $scene"
    continue
  fi
  # a finished score is kept, the scorer refuses to overwrite it anyway
  if [[ -f "$metrics" ]]; then
    echo "SCORE_ALREADY_DONE $scene"
    continue
  fi
  echo "===== $scene  $(date '+%H:%M:%S') ====="
  if time python scripts/student/evaluate.py --manifest "$manifest"; then
    echo "SCORE_DONE $scene"
  else
    echo "SCORE_FAILED $scene"
  fi
done

echo "BLOCK_FINISHED $split task $SLURM_ARRAY_TASK_ID"
