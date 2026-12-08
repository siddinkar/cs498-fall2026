#!/bin/bash
#SBATCH --job-name=t2_kaggle
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=slurm/%x_%j.out

# summarize Val or build the Test CSV for one method, submit from final-track2/
# sbatch slurm/kaggle.sbatch baseline val
# sbatch slurm/kaggle.sbatch baseline test

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh

algo="${1:?give the method folder name under outputs/}"
split="${2:?give a split: val or test}"

if [[ "$split" == "val" ]]; then
  # mean over all ten Val scenes, a missing scene counts as zero
  python scripts/student/summarize_scores.py \
    --predictions "outputs/$algo" --split val \
    --output "outputs/${algo}_val_summary.json"
  cat "outputs/${algo}_val_summary.json"
else
  python scripts/student/validate_submission.py \
    --predictions "outputs/$algo" --split test
  time python scripts/student/export_kaggle.py \
    --predictions "outputs/$algo" --split test \
    --output "outputs/${algo}_test_submission.csv" --device cpu
  wc -l "outputs/${algo}_test_submission.csv"
fi

echo "KAGGLE_STEP_DONE $algo $split"
