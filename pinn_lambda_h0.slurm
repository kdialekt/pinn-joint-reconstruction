#!/bin/bash
#SBATCH --job-name=pinn_priors
#SBATCH --partition=master
#SBATCH --nodelist=treachery
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --array=0-1
#SBATCH --output=/users/kdialekt/Joint_reconstruction/dual_head_pinn/results/logs/prior_%a_%j.out
#SBATCH --error=/users/kdialekt/Joint_reconstruction/dual_head_pinn/results/logs/prior_%a_%j.err

PRIOR_VALUES=(SH0ES H0dN)
PRIOR=${PRIOR_VALUES[$SLURM_ARRAY_TASK_ID]}

PROJECT=/users/kdialekt/Joint_reconstruction/dual_head_pinn
RESULTS=$PROJECT/results/lambda_0.1_${PRIOR}

mkdir -p $RESULTS/ensemble
mkdir -p $RESULTS/figures
mkdir -p $PROJECT/results/logs

echo "============================================"
echo "SLURM array task : $SLURM_ARRAY_TASK_ID"
echo "Prior            : $PRIOR"
echo "Node             : $SLURMD_NODENAME"
echo "GPUs             : $CUDA_VISIBLE_DEVICES"
echo "Start time       : $(date)"
echo "============================================"

cd $PROJECT

python3 train_ensemble.py \
    --n_members 100 \
    --n_epochs 50000 \
    --lambda_physics 0.1 \
    --h0_prior $PRIOR \
    --results_dir $RESULTS \
    --n_workers 4

echo "Training done : $(date)"

python3 plot_results.py \
    --results_dir $RESULTS \
    --lambda_physics 0.1

echo "Figures done  : $(date)"
echo "============================================"
