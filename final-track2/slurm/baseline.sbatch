#!/bin/bash
#SBATCH --job-name=t2_base
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=slurm/%x_%A_%a.out

# baseline inference for a block of scenes per array task, submit from final-track2/
# each task handles PER_JOB scenes, 3 by default, at about 21 minutes per scene
# sbatch --array=0-9 slurm/baseline.sbatch dev     covers dev scenes 0 to 29
# sbatch --array=0-3 slurm/baseline.sbatch val     covers val scenes 0 to 9
# sbatch --array=0-6 slurm/baseline.sbatch test    covers test scenes 0 to 19
# scoring runs in evaluate.sbatch on CPU nodes so no GPU time is spent on rendering

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh

split="${1:?give a split: dev, val or test}"
algo="${ALGO:-baseline}"
per_job="${PER_JOB:-3}"
case "$split" in
  dev) total=30 ;;
  val) total=10 ;;
  test) total=20 ;;
  *) echo "unknown split $split" >&2; exit 1 ;;
esac

echo "task $SLURM_ARRAY_TASK_ID of $split on $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

first=$((SLURM_ARRAY_TASK_ID * per_job))
failed=0
for ((index = first; index < first + per_job && index < total; index++)); do
  scene="${split}_scene_$(printf '%03d' "$index")"
  manifest="outputs/$algo/$scene/evaluation/mesh_manifest.json"
  # a finished scene is never regenerated, the remesh step is not repeatable
  if [[ -f "$manifest" ]]; then
    echo "SCENE_ALREADY_DONE $scene"
    continue
  fi
  echo "===== $scene  $(date '+%H:%M:%S') ====="
  # one failed scene must not stop the other scenes in this block
  if time python scripts/student/run_baseline.py --scene "$scene" --algorithm-name "$algo"; then
    echo "SCENE_DONE $scene"
  else
    echo "SCENE_FAILED $scene"
    failed=1
  fi
done

echo "BLOCK_FINISHED $split task $SLURM_ARRAY_TASK_ID"
exit "$failed"
