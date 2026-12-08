#!/bin/bash
#SBATCH --job-name=t2_setup
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=slurm/%x_%j.out

# installs both baseline runtimes and runs one Dev scene, submit from final-track2/
# every step skips work that is already done, so the job can be submitted again after a failure

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh

step() { echo; echo "===== $1  $(date '+%H:%M:%S') ====="; }

step "node"
hostname
nvidia-smi
df -h .
if curl -sSI --max-time 20 https://pypi.org > /dev/null; then
  echo "INTERNET OK"
else
  echo "NO INTERNET ON THIS NODE, the downloads below cannot run here"
  exit 1
fi

step "tools environment"
bash scripts/setup/tools.sh
source env/tools/.venv/bin/activate
python -m pytest tests -q || echo "PUBLIC TESTS FAILED, continuing with setup"

step "data"
python data/download_data.py --split all

step "ffmpeg"
if ! command -v ffmpeg > /dev/null || ! command -v ffprobe > /dev/null; then
  if [[ ! -x env/ffmpeg/bin/ffprobe ]]; then
    conda create -y --prefix "$TRACK2_ROOT/env/ffmpeg" -c conda-forge ffmpeg
  fi
  # link only the two programs so nothing else on PATH is shadowed
  mkdir -p env/ffmpeg_bin
  ln -sf "$TRACK2_ROOT/env/ffmpeg/bin/ffmpeg" env/ffmpeg_bin/ffmpeg
  ln -sf "$TRACK2_ROOT/env/ffmpeg/bin/ffprobe" env/ffmpeg_bin/ffprobe
  export PATH="$TRACK2_ROOT/env/ffmpeg_bin:$PATH"
fi
ffmpeg -version | head -n 1

step "perception runtime"
bash scripts/setup/perception.sh

step "reconstruction runtime"
bash scripts/setup/reconstruction.sh

step "evaluation tools"
bash scripts/setup/evaluation.sh

step "baseline check"
python scripts/student/run_baseline.py --scene dev_scene_000 --check

step "baseline on dev_scene_000"
time python scripts/student/run_baseline.py --scene dev_scene_000

step "evaluate dev_scene_000"
time python scripts/student/evaluate.py \
  --manifest outputs/baseline/dev_scene_000/evaluation/mesh_manifest.json

step "disk use"
du -sh env cache third_party data outputs
echo "SETUP_COMPLETE"
