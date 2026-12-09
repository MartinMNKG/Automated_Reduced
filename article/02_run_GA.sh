#!/bin/bash
# Step 2 - the 6 genetic-algorithm optimisations of Sec. 5 (64 MPI tasks, 1500 generations each).
# Run from the repository root on a SLURM cluster:
#   bash article/02_run_GA.sh [OUTPUT_ROOT]
# Each run writes OUTPUT_ROOT/<RUN>/ (hist/, mech/Mech_gen_*.yaml, Processing_*.csv).
# Settings of the runs: "Article 2" block of scripts/GA/configs.py.
OUT_ROOT=${1:-RUNS/ARTICLE2}
for RUN in ABS_A RE_A OS_A ABS_B RE_B OS_B; do
    sbatch -J "GA_$RUN" scripts/jobs/job_GA.sh "$RUN" "$OUT_ROOT/$RUN"
done
