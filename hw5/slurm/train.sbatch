#!/bin/bash
#SBATCH --job-name=hw5_train
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --output=slurm/%x_%j.out

set -e
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export SDL_VIDEODRIVER=dummy

eval "$(conda shell.bash hook)"
conda activate cs498-hw5
cd /scratch/sdinkar2/cs498-fall2026/hw5

python -c "import torch; print(torch.__version__, 'CUDA:', torch.cuda.is_available())"
python -c "import zarr, gymnasium, gym_pusht; print('simulator imports ok')"

# cheap checks first so a broken block stops the job in seconds
python -m unittest tests.test_task1_data tests.test_task2_diffusion tests.test_task3_policy
python -u task1_data.py
python -u task2_diffusion.py
python -u task3_policy.py --mode check
python -u task3_policy.py --mode smoke

# one simulator rollout with video on the smoke model, training continues if it fails
python -u task3_policy.py --mode visualize \
  --checkpoint outputs/task3/debug/smoke/model.pt \
  --seeds 100000 \
  --output-dir outputs/task3/debug/smoke/rollout_test \
  && echo "SIMULATOR PREFLIGHT OK" || echo "SIMULATOR PREFLIGHT FAILED"

# required 30,000 step run, then checkpoint sweep and report rollouts
python -u task3_policy.py --mode train "$@"
bash slurm/evaluate.sh task3_policy.py outputs/task3/pusht_train
