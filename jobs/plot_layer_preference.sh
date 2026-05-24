#!/bin/bash
#SBATCH --partition=genoa
#SBATCH --job-name=plot_layer_pref
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=0:10:00
#SBATCH --output=/home/scur0417/brainPredicitivitySentenceEmbeddings/jobs/slurm_output_plot_layer_pref_%A.out

set -euo pipefail

cd /home/scur0417/brainPredicitivitySentenceEmbeddings

source .venv/bin/activate

python -m src.plot_layer_preference
