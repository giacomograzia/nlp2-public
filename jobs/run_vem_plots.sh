#!/bin/bash
#SBATCH --partition=gpu_h100
#SBATCH --job-name=vem_plots
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --mem=16G
#SBATCH --time=3:00:00
#SBATCH --output=slurm_output_vem_plots_%A.out

set -euo pipefail

cd /home/scur0416/brainPredicitivitySentenceEmbeddings

source .venv/bin/activate

python -m src.vem_plots
