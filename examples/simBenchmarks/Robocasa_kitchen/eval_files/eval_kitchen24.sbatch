#!/bin/bash
#SBATCH --job-name=pointmapvla_robocasa24
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-gpu=28
#SBATCH --mem=360G
#SBATCH --time=03:00:00
#SBATCH --output=slurm-%x-%j.out
#
# RoboCasa Kitchen 24-task evaluation: 24 tasks x 50 episodes x
# 720 steps, action chunk 16, env seed 42, policy seed 0. Takes about 1 h 15 min on 2 B200 GPUs
# with 9 server/client pairs each. Every pair loads its own copy of the model (about 11 GB of
# weights), so lower PAIRS on GPUs with less memory.
#
# Submit from the repository root (the repo is taken from SLURM_SUBMIT_DIR):
#   sbatch --export=ALL,CKPT=DAVIAN-Robotics/PointmapVLA-RoboCasa \
#       examples/simBenchmarks/Robocasa_kitchen/eval_files/eval_kitchen24.sbatch
# Optional exports: OUT, PAIRS (9), K (2), EPS (50), POLICY_SEED (0), TASKS, SERVER_ENV, SIM_ENV,
# PORT_BASE.
# Kernels are JIT-compiled at run time. If your compute nodes have no C compiler, run the job in a
# container that has one, e.g. nvcr.io/nvidia/pytorch:25.04-py3 (with Pyxis: --container-image=...).
# Re-submitting the same command resumes: finished <Task>.json files are skipped.
set -euo pipefail

REPO=${REPO:-$SLURM_SUBMIT_DIR}
export CKPT=${CKPT:?set CKPT=<run dir | checkpoint file | HF repo id>}
GPUS=${CUDA_VISIBLE_DEVICES:-}
[[ "$GPUS" =~ ^[0-9,]+$ ]] || GPUS=$(seq -s, 0 $(( ${SLURM_GPUS_ON_NODE:-1} - 1 )))
export GPUS
# Jobs may share a node, so each one gets its own ports.
export PORT_BASE=${PORT_BASE:-$(( 20000 + SLURM_JOB_ID % 90 * 128 ))}
export PAIRS=${PAIRS:-9} K=${K:-2} EPS=${EPS:-50}
export OUT=${OUT:-$REPO/results/robocasa}
export PYTHONNOUSERSITE=1

bash "$REPO/scripts/eval/run_eval_robocasa.sh"
