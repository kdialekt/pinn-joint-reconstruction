#!/bin/bash
#SBATCH --job-name=pinn_lambda
#SBATCH --partition=master
#SBATCH --nodelist=treachery
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --array=0-3
#SBATCH --output=/users/kdialekt/Joint_reconstruction/dual_head_pinn/results/logs/lambda_%a_%j.out
#SBATCH --error=/users/kdialekt/Joint_reconstruction/dual_head_pinn/results/logs/lambda_%a_%j.err

# ── Lambda values (one per array task) ────────────────────────────────────────
LAMBDA_VALUES=(0 0.01 0.1 1.0)
LAMBDA=${LAMBDA_VALUES[$SLURM_ARRAY_TASK_ID]}

# ── Paths ─────────────────────────────────────────────────────────────────────
PROJECT=/users/kdialekt/Joint_reconstruction/dual_head_pinn
RESULTS=$PROJECT/results/lambda_${LAMBDA}

mkdir -p $RESULTS/ensemble
mkdir -p $RESULTS/figures
mkdir -p $PROJECT/results/logs

echo "============================================"
echo "SLURM array task : $SLURM_ARRAY_TASK_ID"
echo "Lambda           : $LAMBDA"
echo "Node             : $SLURMD_NODENAME"
echo "GPUs             : $CUDA_VISIBLE_DEVICES"
echo "Start time       : $(date)"
echo "============================================"

cd $PROJECT

# ── Run training ───────────────────────────────────────────────────────────────
python3 train_ensemble.py \
    --n_members 100 \
    --n_epochs 50000 \
    --lambda_physics $LAMBDA \
    --results_dir $RESULTS
    --n_workers 4

echo "============================================"
echo "Training done    : $(date)"
echo "============================================"

# ── Generate figures for this lambda ──────────────────────────────────────────
python3 plot_results.py \
    --results_dir $RESULTS \
    --lambda_physics $LAMBDA

echo "Figures done     : $(date)"
echo "============================================"
