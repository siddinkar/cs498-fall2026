#!/bin/bash
#SBATCH --job-name=t2_preview
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=slurm/%x_%j.out

# fusion only, on CPU, for several fusion variants, then count found objects at the fused box level
# submit from final-track2/
# sbatch slurm/variant.sbatch val                          every variant in methods/variant.py
# sbatch slurm/variant.sbatch val "base f24 free_f24"      only these variants

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh

split="${1:?give a split: dev or val}"
names="${2:-base f24 f12 free free_f24 free_f12 free_size_f24 free_size_f12}"
case "$split" in
  dev) total=30 ;;
  val) total=10 ;;
  *) echo "only dev and val have ground truth" >&2; exit 1 ;;
esac

# four fusion runs at a time, each one uses a few threads
export OMP_NUM_THREADS=4
jobs=()
for name in $names; do
  for ((index = 0; index < total; index++)); do
    scene="${split}_scene_$(printf '%03d' "$index")"
    if [[ -f "outputs/baseline/$scene/intermediates/perception/objects.json" ]]; then
      jobs+=("$name $scene")
    fi
  done
done
printf '%s\n' "${jobs[@]}" | xargs -P 4 -L 1 bash -c 'python -m methods.variant preview --name "$0" --scene "$1" || echo "PREVIEW_FAILED $0 $1"'

python scripts/analysis/fusion_recall.py --preview outputs/preview --truth outputs/baseline --split "$split"
echo "PREVIEW_FINISHED"
