#!/bin/bash
# Run one GA config on SLURM, from the repository root:
#   sbatch -J GA_ABS_A scripts/jobs/job_GA.sh ABS_A /scratch/OPTIM/ARTICLE2/ABS_A
#SBATCH --wckey xfk89001          # Project ID
#SBATCH -N 1
#SBATCH -n 64                     # Number of MPI tasks
#SBATCH -c 1                      # Threads per task
#SBATCH --ntasks-per-node=64
#SBATCH -t 0-24:00:00             # Time limit
#SBATCH -o %x.o%j                 # Standard output (%x = job name, %j = job id)
#SBATCH -e %x.e%j                 # Error output
#SBATCH -q normal

set -x
ulimit -s unlimited

CONFIG=${1:?usage: sbatch scripts/jobs/job_GA.sh <CONFIG> [OUTPUT_FOLDER]}
OUT=${2:-RUNS/$CONFIG}

mpirun -np ${SLURM_NPROCS} python scripts/GA/main_launch_GA.py "$CONFIG" --out "$OUT"
