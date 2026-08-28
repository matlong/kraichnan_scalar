#!/bin/bash
#SBATCH --job-name=diag
#SBATCH --account=thalabard-turbulence
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --partition=gpu
#SBATCH --gres=gpu:v100:4
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --output=/home/%u/logs/diag.%j.out
#SBATCH --error=/home/%u/logs/diag.%j.err

# Set parameters
run_dir="/workspace/$USER/kraichnan_scalar" 
data_dir="/workspace/$USER/kraichnan_scalar/results/1024x1024/alpha_0.5/Ck_1.0"

# Ensure log directory exists
if [ ! -d /home/$USER/logs ]; then
    mkdir -p /home/$USER/logs
fi

# Activate PyTroch+CUDA environment
module purge
module load miniconda
conda activate torch_gpu

# Run script
cd $run_dir
srun python scalar_stats.py "$data_dir"

# Deactivate environment
conda deactivate
