#!/bin/bash
#SBATCH --job-name=cond_ablation_cnn_film_seed0-a1b2c3d4
#SBATCH --partition=a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/runs/slurm_logs/cond_ablation_cnn_film_seed0-a1b2c3d4.out
#SBATCH --error=/runs/slurm_logs/cond_ablation_cnn_film_seed0-a1b2c3d4.err
#SBATCH --account=optics

set -euo pipefail

module load cuda/12.2
source /opt/venv/bin/activate

python -m csc.launch.train --config /runs/configs/cond_ablation_cnn_film_seed0-a1b2c3d4.json --manifest /data/v2/study/manifest.json --workdir /runs
