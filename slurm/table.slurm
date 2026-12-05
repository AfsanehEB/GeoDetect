#!/bin/bash
# sbatch slurm/table.slurm <table: 1|2|3> <model>
#SBATCH --job-name=geodetect
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=36G
#SBATCH --time=12:00:00
#SBATCH --output=geodetect-%j.out
# Set your own partition / account and activate your environment, e.g.
#   #SBATCH --partition=<gpu partition>
#   source activate geodetect
cd "$SLURM_SUBMIT_DIR"
bash scripts/table$1.sh $2
