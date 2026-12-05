#!/bin/bash
#SBATCH --job-name=hw5_bonus
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=slurm/%x_%j.out

set -e
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export SDL_VIDEODRIVER=dummy

eval "$(conda shell.bash hook)"
conda activate cs498-hw5
cd /scratch/sdinkar2/cs498-fall2026/hw5

python -c "import torch; print(torch.__version__, 'CUDA:', torch.cuda.is_available())"
python -m unittest tests.test_bonus_flow_matching
python -u bonus_flow_matching.py --mode check
python -u bonus_flow_matching.py --mode smoke

# optional 15,000 step flow matching run, then the same sweep and rollouts
python -u bonus_flow_matching.py --mode train "$@"
bash slurm/evaluate.sh bonus_flow_matching.py outputs/bonus_flow/pusht_train
