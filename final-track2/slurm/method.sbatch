#!/bin/bash
#SBATCH --job-name=t2_method
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=slurm/%x_%A_%a.out

# run a method that refines finished baseline scenes and score it, CPU only, submit from final-track2/
# each task handles PER_JOB scenes, 4 by default, at about 6 minutes per scene with scoring
# sbatch --array=0-7 slurm/method.sbatch dev     covers dev scenes 0 to 29
# sbatch --array=0-2 slurm/method.sbatch val     covers val scenes 0 to 9
# sbatch --array=0-4 slurm/method.sbatch test    covers test scenes 0 to 19
# NAME picks the output folder under outputs/, solid by default
# METHOD picks the predict function, methods.solid:predict by default

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh

split="${1:?give a split: dev, val or test}"
name="${NAME:-solid}"
method="${METHOD:-methods.solid:predict}"
per_job="${PER_JOB:-4}"
case "$split" in
  dev) total=30 ;;
  val) total=10 ;;
  test) total=20 ;;
  *) echo "unknown split $split" >&2; exit 1 ;;
esac

# two packages beyond the course environment: mesh repair and mesh simplification
numpy_pin="numpy==$(python -c 'import numpy; print(numpy.__version__)')"
python -c "import pymeshfix" 2>/dev/null || uv pip install "pymeshfix==0.18.1" "$numpy_pin"
python -c "import fast_simplification" 2>/dev/null || uv pip install "fast-simplification==0.2.0" "$numpy_pin"

first=$((SLURM_ARRAY_TASK_ID * per_job))
for ((index = first; index < first + per_job && index < total; index++)); do
  scene="${split}_scene_$(printf '%03d' "$index")"
  source_manifest="outputs/baseline/$scene/evaluation/mesh_manifest.json"
  manifest="outputs/$name/$scene/evaluation/mesh_manifest.json"
  metrics="outputs/$name/$scene/evaluation/reports/evaluation/default/metrics.json"
  # this job has no GPU, so a scene without baseline meshes is skipped and not generated here
  if [[ ! -f "$source_manifest" ]]; then
    echo "NO_BASELINE_YET $scene"
    continue
  fi
  echo "===== $scene  $(date '+%H:%M:%S') ====="
  if [[ ! -f "$manifest" ]]; then
    python scripts/student/run_method.py --method "$method" \
      --scene "$scene" --output-root "outputs/$name" || { echo "METHOD_FAILED $scene"; continue; }
  fi
  # Test has no ground truth, so only Dev and Val are scored
  if [[ "$split" != "test" && ! -f "$metrics" ]]; then
    time python scripts/student/evaluate.py --manifest "$manifest" || echo "SCORE_FAILED $scene"
  fi
  echo "SCENE_DONE $scene"
done

echo "BLOCK_FINISHED $split task $SLURM_ARRAY_TASK_ID"
