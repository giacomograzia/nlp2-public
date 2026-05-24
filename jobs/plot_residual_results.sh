#!/bin/bash
#SBATCH --partition=rome
#SBATCH --job-name=plot_residual
#SBATCH --ntasks=1
#SBATCH --time=0:15:00
#SBATCH --output=/home/scur0417/brainPredicitivitySentenceEmbeddings/jobs/slurm_output_plot_residual_%A.out

set -euo pipefail

cd /home/scur0417/brainPredicitivitySentenceEmbeddings

source .venv/bin/activate

python -m src.plot_residual_results
