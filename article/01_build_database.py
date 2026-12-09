"""Step 1 - 0D database of Sec. 3-4: detailed mechanism, Mech A and Mech B on the 9 reactors.

Writes data/database/Processing_{Detailed,MechA,MechB}.csv.gz. These files are
already provided in the repository; re-run only to regenerate them (a few minutes).

    python article/01_build_database.py
"""
import os

import cantera as ct

import common as c
from Database.Tools_0D import Sim0D, Processing_0D_ref, Processing_0D_data
from Database.utils import generate_test_cases_bifuel

cases = generate_test_cases_bifuel(c.PRESSURE, c.TEMPERATURE, c.PHI, c.MIXTURE)
os.makedirs(c.DATABASE, exist_ok=True)


def simulate(name):
    path = os.path.join(c.ROOT, "data", c.MECHANISMS[name])
    gas, gas_eq = ct.Solution(path), ct.Solution(path)
    return Sim0D(gas, gas_eq, c.FUEL1, c.FUEL2, c.OXIDIZER, cases, c.DT, c.TMAX, name, "", False)


ref = Processing_0D_ref(simulate("Detailed"), cases, c.LENGTH, "", "", False)
ref.to_csv(os.path.join(c.DATABASE, "Processing_Detailed.csv.gz"))
print("saved Processing_Detailed.csv.gz")
for name in ("MechA", "MechB"):
    data = Processing_0D_data(simulate(name), ref, cases, "", "", False)
    data.to_csv(os.path.join(c.DATABASE, f"Processing_{name}.csv.gz"))
    print(f"saved Processing_{name}.csv.gz")
