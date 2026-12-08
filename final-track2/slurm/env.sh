#!/bin/bash
# shared shell setup for every Track 2 job, source it from final-track2/

if [[ ! -f scripts/student/run_baseline.py ]]; then
  echo "source slurm/env.sh from the final-track2 folder" >&2
  return 1
fi
export TRACK2_ROOT="$PWD"

# keep every download cache on scratch so the small home quota is never used
export UV_CACHE_DIR="$TRACK2_ROOT/cache/uv"
export UV_PYTHON_INSTALL_DIR="$TRACK2_ROOT/cache/uv_python"
export PIP_CACHE_DIR="$TRACK2_ROOT/cache/pip"
export CONDA_PKGS_DIRS="$TRACK2_ROOT/cache/conda_pkgs"
export HF_HOME="$TRACK2_ROOT/cache/hf"
export XDG_CACHE_HOME="$TRACK2_ROOT/cache/xdg"
export HF_HUB_DISABLE_XET=1
mkdir -p "$UV_CACHE_DIR" "$UV_PYTHON_INSTALL_DIR" "$PIP_CACHE_DIR" "$CONDA_PKGS_DIRS" "$HF_HOME" "$XDG_CACHE_HOME"

# parallel compile jobs for the native extensions, each one can use several GiB of memory
export MAX_JOBS="${MAX_JOBS:-4}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

eval "$(conda shell.bash hook)"

# ffmpeg and ffprobe links made by setup.sbatch when the node has no system copy
if [[ -d env/ffmpeg_bin ]]; then
  export PATH="$TRACK2_ROOT/env/ffmpeg_bin:$PATH"
fi

# the tools environment provides python, uv and the evaluation packages
if [[ -f env/tools/.venv/bin/activate ]]; then
  source env/tools/.venv/bin/activate
fi

export BLENDER_EXECUTABLE="$TRACK2_ROOT/env/blender/blender-4.2.0-linux-x64/blender"
