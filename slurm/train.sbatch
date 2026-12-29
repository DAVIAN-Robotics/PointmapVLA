#!/bin/bash
# Fine-tune PointmapVLA on a Slurm cluster (one node, 4 GPUs).
#
#   CONFIG=examples/simBenchmarks/Robocasa_kitchen/train_files/pointmapvla_robocasa_kitchen.yaml \
#   RUN_ID=pointmapvla_robocasa_kitchen sbatch slurm/train.sbatch
#
# Environment knobs (all optional except CONFIG):
#   RUN_ID      run directory name under results/runs (default: the yaml's run_id)
#   CONDA_ENV   conda environment with the training stack (default: pointmapvla)
#   NGPU        number of GPUs (default: as many as --gres below asks for). See docs/training.md for
#               why 4 is the minimum and what to change for 8.
#
# Triton compiles kernels at run time. If your compute nodes have no C compiler, run the job in a
# container that has one, e.g. nvcr.io/nvidia/pytorch:25.04-py3 (with Pyxis: --container-image=...).
#
# Resubmitting the same CONFIG/RUN_ID resumes from the newest checkpoint in the run
# dir (`trainer.is_resume: true`), so a preempted or time-limited job is simply
# submitted again. Adjust --time to your scheduler: 20k RoboCasa steps take about
# 7 h 15 min and 30k LIBERO steps about 9 h on 4 B200 GPUs.
#SBATCH --job-name=pointmapvla_train
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-gpu=12
#SBATCH --mem=800G
#SBATCH --time=12:00:00
#SBATCH --output=slurm-%x-%j.out
# No `-u`: the activation scripts of some conda packages (cuda-nvcc, gcc) read unset variables.
set -eo pipefail

: "${CONFIG:?set CONFIG=<training yaml>}"
# Slurm runs a spool copy of this script, so locate the repository from the submit dir.
REPO="${REPO:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}"
cd "$REPO"

CONDA_ENV="${CONDA_ENV:-pointmapvla}"

if [[ -d "$CONDA_ENV" ]]; then
  # A path to an environment works without conda on PATH (another user's env, a shared install).
  export PATH="$CONDA_ENV/bin:$PATH"
else
  # shellcheck disable=SC1091
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate "$CONDA_ENV"
fi

export NGPU="${NGPU:-${SLURM_GPUS_ON_NODE:-4}}"
bash scripts/train.sh "$CONFIG" "$@"
