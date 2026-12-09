"""Named GA runs for scripts/GA/main_launch_GA.py.

Each entry of CONFIGS only lists what differs from DEFAULTS.
Mechanism files are looked up in data/.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'src')))
from Fitness.AED import Calculate_AED
from Fitness.AED_ML import Calculate_AED_ML, Calculate_AED_LOG, Calculate_AED_NORM
from Fitness.Brookesia import Calculate_Brookesia_MEAN, Calculate_Brookesia_MAX
from Fitness.ORCH import (
    Calculate_ORCH, Calculate_ORCH_LOG, Calculate_ORCH_COEF1, Calculate_ORCH_LOG_COEF1,
    Calculate_Relative_Error_Coef_1_0, Calculate_Relative_Error_Coef_1_0_LOG,
)
from Fitness.EEM import ABS, RE
from Fitness.OPTISMOKE import OPTISMOKE


# ---------------------------------------------------------------------------
# Shared inputs
# ---------------------------------------------------------------------------
SPECIES = ['Y_NH3', 'Y_H2', 'Y_O2', 'Y_H2O', 'Y_NO', 'Y_NO2', 'Y_N2O', 'Y_NNH', 'Y_HNO']
SPECIES_N2 = SPECIES + ['Y_N2']

# ORCh weights (Giovanni selection)
ORCH_WEIGHTS = {
    "Y_NO": 6.0, "Y_NH": 3.5, "Y_NH2": 3.5, "Y_NNH": 5.0, "Y_H2": 3.0,
    "Y_NH3": 3.0, "Y_O2": 3.0, "Y_OH": 3.0, "Y_O": 3.0, "Y_H": 3.0,
}
UNIT_WEIGHTS = {sp: 1 for sp in SPECIES}

# 0D cases from Luc database
CASES_LUC = dict(temperature=[1300], phi=[0.5, 1.5, 6, 13])


DEFAULTS = dict(
    # Cantera
    detailed="detailed.yaml",
    reduced="reduced.yaml",
    fuel1="NH3",
    fuel2="H2",
    oxidizer="O2:0.21, N2:0.78, AR : 0.01",
    # 0D
    tmax=0.1,
    dt=1e-6,
    length=1000,
    pressure=[1],
    temperature=[1000, 1200, 1400],
    phi=[0.8, 1, 1.2],
    mixture=[0.85],
    # GA
    pop_size=64,
    ngen=1500,
    elitism=0.10,      # fraction of pop_size
    cxpb=1,
    mutpb=0.5,
    type_fit="Mini",   # "Mini" for AED, AED_ML, ORCH, PMO, EEM / "Maxi" for Brookesia
)


def eem(species, do_log, norm_type):
    """Input format of the EEM-type fitness (ABS, RE, RMSE, IE, RE_A, OPTISMOKE)."""
    return {"species": species, "do_log": do_log, "norm_type": norm_type}


CONFIGS = {
    # --- Absolute error distribution, starting from STEC_B -----------------
    "AED":      dict(fitness=Calculate_AED,      input=SPECIES, reduced="STEC_B.yaml"),
    "AED_LOG":  dict(fitness=Calculate_AED_LOG,  input=SPECIES, reduced="STEC_B.yaml"),
    "AED_NORM": dict(fitness=Calculate_AED_NORM, input=SPECIES, reduced="STEC_B.yaml"),
    "AED_ML":   dict(fitness=Calculate_AED_ML,   input=SPECIES, reduced="STEC_B.yaml"),

    # --- Relative error, all weights = 1 ------------------------------------
    "RELATIVE":     dict(fitness=Calculate_Relative_Error_Coef_1_0,     input=UNIT_WEIGHTS, reduced="STEC_B.yaml"),
    "RELATIVE_LOG": dict(fitness=Calculate_Relative_Error_Coef_1_0_LOG, input=UNIT_WEIGHTS, reduced="STEC_B.yaml"),

    # --- Brookesia (maximised), Luc cases -----------------------------------
    "BROOKESIA_MEAN": dict(fitness=Calculate_Brookesia_MEAN, input=SPECIES, ngen=3500, type_fit="Maxi", **CASES_LUC),
    "BROOKESIA_MAX":  dict(fitness=Calculate_Brookesia_MAX,  input=SPECIES, ngen=3500, type_fit="Maxi", **CASES_LUC),

    # --- ORCh, Luc cases ----------------------------------------------------
    "ORCH":           dict(fitness=Calculate_ORCH,           input=ORCH_WEIGHTS, ngen=4000, **CASES_LUC),
    "ORCH_LOG":       dict(fitness=Calculate_ORCH_LOG,       input=ORCH_WEIGHTS, ngen=4000, **CASES_LUC),
    "ORCH_COEF1":     dict(fitness=Calculate_ORCH_COEF1,     input={},           ngen=4000, **CASES_LUC),
    "ORCH_COEF1_LOG": dict(fitness=Calculate_ORCH_LOG_COEF1, input={},           ngen=4000, **CASES_LUC),

    # --- Article 2: A = start from reduced.yaml, B = start from STEC_B.yaml --
    "ABS_A": dict(fitness=ABS,       input=eem(SPECIES_N2, True, "minmax")),
    "ABS_B": dict(fitness=ABS,       input=eem(SPECIES_N2, True, "minmax"), reduced="STEC_B.yaml"),
    "RE_A":  dict(fitness=RE,        input=eem(SPECIES_N2, False, None)),
    "RE_B":  dict(fitness=RE,        input=eem(SPECIES_N2, False, None), reduced="STEC_B.yaml"),
    "OS_A":  dict(fitness=OPTISMOKE, input=eem(SPECIES_N2, False, None)),
    "OS_B":  dict(fitness=OPTISMOKE, input=eem(SPECIES_N2, False, None), reduced="STEC_B.yaml"),

    # --- Quick local test ---------------------------------------------------
    "TEST": dict(fitness=Calculate_AED_ML, input=[], pop_size=10, ngen=10, temperature=[1000], phi=[1]),
}


def get_config(name):
    if name not in CONFIGS:
        raise KeyError(f"Unknown config '{name}'. Available: {', '.join(CONFIGS)}")
    return {**DEFAULTS, **CONFIGS[name]}
