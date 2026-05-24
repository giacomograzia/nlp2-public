#!/bin/bash
#SBATCH --partition=rome
#SBATCH --job-name=residual_vem
#SBATCH --ntasks=1
#SBATCH --time=2:00:00
#SBATCH --output=/home/scur0417/brainPredicitivitySentenceEmbeddings/jobs/slurm_output_residual_vem_%A.out

set -euo pipefail

cd /home/scur0417/brainPredicitivitySentenceEmbeddings

source .venv/bin/activate

python -m src.run_residual_vem --participant all --model all --layer all
