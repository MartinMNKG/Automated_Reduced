"""Step 3 - a posteriori evaluation of the GA runs (Sec. 5).

For every run, the best mechanism of each generation (mech/Mech_gen_<g>.yaml) is
re-simulated on the 9 reactors and scored with the three objectives (ABS^mm, RE, MSE).
The last generation is also stored as the optimised mechanism.

Writes data/GA/<RUN>/:
    fitness_total.csv.gz          gen, ABS, RE, MSE                  (fig_GA_convergence)
    fitness_{abs,re,mse}_species.csv.gz   per-species sums           (fig_GA_species_contribution)
    Processing_Optimized.csv.gz   profiles of the last generation    (fig_GA_boxplot)

    mpirun -np 64 python article/03_evaluate_GA.py RUNS/ARTICLE2
"""
import glob
import os
import re
import sys

import cantera as ct
import pandas as pd
from mpi4py import MPI

import common as c
from Database.Tools_0D import Sim0D, Processing_0D_data
from Database.utils import generate_test_cases_bifuel

comm = MPI.COMM_WORLD
rank, size = comm.Get_rank(), comm.Get_size()

runs_root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(c.ROOT, "RUNS", "ARTICLE2")
cases = generate_test_cases_bifuel(c.PRESSURE, c.TEMPERATURE, c.PHI, c.MIXTURE)
ref = c.load_database("Detailed")
columns = {"ABS": "ABS", "RE": "RE", "OS": "MSE"}


def generation(path):
    return int(re.search(r"Mech_gen_(\d+)\.yaml", path).group(1))


def simulate(path):
    gas, gas_eq = ct.Solution(path), ct.Solution(path)
    data = Sim0D(gas, gas_eq, c.FUEL1, c.FUEL2, c.OXIDIZER, cases, c.DT, c.TMAX, "", "", False)
    return Processing_0D_data(data, ref, cases, "", "", False)


for run in c.GA_RUNS:
    mechs = sorted(glob.glob(os.path.join(runs_root, run, "mech", "Mech_gen_*.yaml")), key=generation)
    if not mechs:
        if rank == 0:
            print(f"[{run}] no mechanism found in {runs_root}/{run}/mech, skipped")
        continue
    rows = {key: [] for key in ("total", "ABS", "RE", "OS")}
    for path in mechs[rank::size]:
        gen = generation(path)
        data = simulate(path)
        total = {"gen": gen}
        for key, (metric, do_log, norm) in c.OBJECTIVES.items():
            err = metric(ref, data, c.SPECIES, True, do_log, norm)[c.SPECIES].sum()
            total[columns[key]] = err.sum()
            rows[key].append({"gen": gen, **err.to_dict()})
        rows["total"].append(total)

    gathered = comm.gather(rows, root=0)
    if rank == 0:
        out = os.path.join(c.GA_DATA, run)
        os.makedirs(out, exist_ok=True)
        names = {"total": "fitness_total", "ABS": "fitness_abs_species",
                 "RE": "fitness_re_species", "OS": "fitness_mse_species"}
        for key, name in names.items():
            df = pd.DataFrame([r for part in gathered for r in part[key]]).sort_values("gen")
            df.to_csv(os.path.join(out, f"{name}.csv.gz"), index=False)
        simulate(mechs[-1]).to_csv(os.path.join(out, "Processing_Optimized.csv.gz"))
        print(f"[{run}] {len(mechs)} mechanisms evaluated -> {out}")
