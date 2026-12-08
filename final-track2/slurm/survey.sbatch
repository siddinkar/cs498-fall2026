#!/bin/bash
#SBATCH --job-name=t2_survey
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=slurm/%x_%j.out

# survey every finished scene of a method on CPU only, submit from final-track2/
# sbatch slurm/survey.sbatch              surveys outputs/baseline
# set ALGO to survey another method folder
# read the result with: sed -n '/^SUMMARY/,$p' slurm/t2_survey_<job>.out

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh

algo="${ALGO:-baseline}"

# the repair check needs one extra package, pinned so that nothing else in the environment moves
if ! python -c "import pymeshfix" 2>/dev/null; then
  numpy_pin="numpy==$(python -c 'import numpy; print(numpy.__version__)')"
  uv pip install "pymeshfix==0.18.1" "$numpy_pin" || python -m pip install "pymeshfix==0.18.1" "$numpy_pin" || true
fi

# one thread per worker, the workers already fill the cores
export OMP_NUM_THREADS=1

if python -c "import numpy, pymeshfix; print('numpy', numpy.__version__, 'pymeshfix', pymeshfix.__version__)"; then
  time python scripts/analysis/survey.py --predictions "outputs/$algo" --repair --workers 12
else
  echo "REPAIR_PACKAGE_MISSING, running the survey without the repair check"
  time python scripts/analysis/survey.py --predictions "outputs/$algo" --workers 12
fi

echo "SURVEY_FINISHED"
