#!/bin/bash
#SBATCH --job-name=t2_tiles
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:45:00
#SBATCH --output=slurm/%x_%A_%a.out

# tile detection added to the baseline proposals, then fusion and mesh generation, one scene per array task
# submit from final-track2/, about 20 minutes per scene
# sbatch --array=0-9  slurm/tiles.sbatch val     covers val scenes 0 to 9
# sbatch --array=0-19 slurm/tiles.sbatch test    covers test scenes 0 to 19

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh

split="${1:?give a split: dev, val or test}"
name="${2:-tiles_free_size_f12}"
case "$split" in
  dev) total=30 ;;
  val) total=10 ;;
  test) total=20 ;;
  *) echo "unknown split $split" >&2; exit 1 ;;
esac
index="$SLURM_ARRAY_TASK_ID"
if ((index >= total)); then
  echo "no scene $index in $split"
  exit 0
fi
scene="${split}_scene_$(printf '%03d' "$index")"

echo "task $index of $split for $name on $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

if [[ ! -d "outputs/baseline/$scene/intermediates/perception/proposals" ]]; then
  echo "NO_BASELINE_STAGES $scene"
  exit 1
fi

echo "===== $scene tiles  $(date '+%H:%M:%S') ====="
if ! time python -m methods.tiles --scene "$scene"; then
  echo "TILES_FAILED $scene"
  exit 1
fi

echo "===== $scene meshes  $(date '+%H:%M:%S') ====="
manifest="outputs/$name/$scene/evaluation/mesh_manifest.json"
log="outputs/$name/$scene/intermediates/reconstruction/logs/pipeline.log"
if [[ -f "$manifest" ]]; then
  echo "SCENE_ALREADY_DONE $scene"
elif time python -m methods.variant full --name "$name" --scene "$scene"; then
  echo "SCENE_DONE $scene"
elif grep -q "Cannot fit scene GLBs" "$log" 2>/dev/null; then
  # every mesh was generated and only the export size limit failed, which the tidy step handles
  count=$(ls outputs/$name/$scene/intermediates/reconstruction/objects/*/mesh_textured_world.glb 2>/dev/null | wc -l)
  echo "SCENE_MESHES_ONLY $scene $count meshes"
else
  echo "SCENE_FAILED $scene"
  exit 1
fi
grep -h "^FUSED" "outputs/$name/$scene/intermediates/perception/logs/fuse.log" | tail -1
