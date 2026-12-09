#!/bin/bash
#SBATCH --job-name=t2_variant
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=slurm/%x_%A_%a.out

# fusion with changed settings and mesh generation, reusing the depth and proposals of the baseline run
# submit from final-track2/, one scene per array task by default, about 25 minutes per scene
# sbatch --array=0-9  slurm/variant_gpu.sbatch val free_size_f12     covers val scenes 0 to 9
# sbatch --array=0-19 slurm/variant_gpu.sbatch test free_size_f12    covers test scenes 0 to 19

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh

split="${1:?give a split: dev, val or test}"
name="${2:?give a variant name from methods/variant.py}"
per_job="${PER_JOB:-1}"
case "$split" in
  dev) total=30 ;;
  val) total=10 ;;
  test) total=20 ;;
  *) echo "unknown split $split" >&2; exit 1 ;;
esac

echo "task $SLURM_ARRAY_TASK_ID of $split for $name on $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

first=$((SLURM_ARRAY_TASK_ID * per_job))
failed=0
for ((index = first; index < first + per_job && index < total; index++)); do
  scene="${split}_scene_$(printf '%03d' "$index")"
  manifest="outputs/$name/$scene/evaluation/mesh_manifest.json"
  if [[ -f "$manifest" ]]; then
    echo "SCENE_ALREADY_DONE $scene"
    continue
  fi
  # the saved depth and proposals of the baseline run are required
  if [[ ! -d "outputs/baseline/$scene/intermediates/perception/proposals" ]]; then
    echo "NO_BASELINE_STAGES $scene"
    failed=1
    continue
  fi
  echo "===== $scene  $(date '+%H:%M:%S') ====="
  if time python -m methods.variant full --name "$name" --scene "$scene"; then
    echo "SCENE_DONE $scene"
  else
    echo "SCENE_FAILED $scene"
    failed=1
  fi
done

echo "BLOCK_FINISHED $split task $SLURM_ARRAY_TASK_ID"
exit "$failed"
