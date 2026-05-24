#!/bin/bash
#SBATCH --partition=rome
#SBATCH --job-name=vem_full_run
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=1:00:00
#SBATCH --output=/home/scur0417/brainPredicitivitySentenceEmbeddings/jobs/slurm_output_vem_full_run_%A.out

set -euo pipefail

cd /home/scur0417/brainPredicitivitySentenceEmbeddings

source .venv/bin/activate

python -m src.vem --participant all --model all --layer all
