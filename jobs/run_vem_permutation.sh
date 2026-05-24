#!/bin/bash
#SBATCH --partition=gpu_h100
#SBATCH --job-name=vem_perm
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --mem=16G
#SBATCH --time=6:00:00
#SBATCH --output=slurm_output_vem_perm_%A.out

set -euo pipefail

cd /home/scur0416/brainPredicitivitySentenceEmbeddings

source .venv/bin/activate

python -m src.vem_permutation --participant all --model all --n_perm 1000
