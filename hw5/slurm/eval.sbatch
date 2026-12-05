#!/bin/bash
#SBATCH --job-name=hw5_eval
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=slurm/%x_%j.out

set -e
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export SDL_VIDEODRIVER=dummy

eval "$(conda shell.bash hook)"
conda activate cs498-hw5
cd /scratch/sdinkar2/cs498-fall2026/hw5

# no arguments evaluates the required run
# for the bonus pass: bonus_flow_matching.py outputs/bonus_flow/pusht_train
bash slurm/evaluate.sh "$@"
