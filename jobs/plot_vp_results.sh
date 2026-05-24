#!/bin/bash
#SBATCH --partition=rome
#SBATCH --job-name=plot_vp
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=0:15:00
#SBATCH --output=/home/scur0417/brainPredicitivitySentenceEmbeddings/jobs/slurm_output_plot_vp_%A.out

set -euo pipefail

cd /home/scur0417/brainPredicitivitySentenceEmbeddings

source .venv/bin/activate

python -m src.plot_vp_results
