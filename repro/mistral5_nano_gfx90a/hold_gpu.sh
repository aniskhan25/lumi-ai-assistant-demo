#!/bin/bash
#SBATCH --job-name=nano-dev
#SBATCH --account=project_462000131
#SBATCH --partition=dev-g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=14
#SBATCH --mem-per-gpu=60G
#SBATCH --time=02:00:00
#SBATCH --output=nano-dev-%j.out
# Holds two GCDs for bring-up; run steps with dev.sh (srun --jobid --overlap).
sleep infinity
