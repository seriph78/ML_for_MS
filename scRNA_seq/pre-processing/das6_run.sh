#!/bin/bash
# Wrapper for sbroker tasks on DAS-6 (fs4): NVIDIA driver path + caches on scratch,
# then run the given python script with the project's uv venv.
#   usage: das6_run.sh integrate_r2.py --tissue CSF --batch-key sample --accelerator gpu
set -euo pipefail
D=/cm/local/apps/cuda-driver/libs/current
export LD_LIBRARY_PATH="$D/lib64:${LD_LIBRARY_PATH:-}" PATH="$D/bin:$PATH"
export SCRATCH="/var/scratch/$USER" PYTHONUNBUFFERED=1
export MPLCONFIGDIR="$SCRATCH/mpl_cache" XDG_CACHE_HOME="$SCRATCH/xdg_cache" PYTHONPYCACHEPREFIX="$SCRATCH/pycache"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
cd "$(dirname "$0")"
echo "### $(hostname) GPU=${CUDA_VISIBLE_DEVICES:-?} $(date '+%F %T') :: $*"
exec .venv/bin/python "$@"
