import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import os

import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'src')))
from Fitness.EEM import RE, ABS
from Fitness.OPTISMOKE import OPTISMOKE

# ============================================================
# SETTINGS
# ============================================================
base_path = "/ifpengpfs/scratch/ifpen/kotlarcm/OPTIM/ARTICLE2"
folders_A = ["ABS_A", "OS_A", "RE_A"]
folders_B = ["ABS_B", "OS_B", "RE_B"]

csv_name = "fitness_total.csv"

species_cols = ['Y_NH3', 'Y_H2', 'Y_O2', 'Y_H2O',
                'Y_NO', 'Y_NO2', 'Y_N2O', 'Y_NNH', 'Y_HNO', 'Y_N2']

# Couleur fixe par type de dossier
type_colors = {
    "ABS": "red",
    "OS": "green",
    "RE": "blue"
}

# ============================================================
# LOAD REFERENCE DATA
# ============================================================
df_det = pd.read_csv(os.path.join(base_path, "ABS_A", "Processing_Detailed.csv"))

df_red_A = pd.read_csv(os.path.join(base_path, "ABS_A", "Processing_Start.csv"))
df_red_B = pd.read_csv(os.path.join(base_path, "ABS_B", "Processing_Start.csv"))

F_ref = {"ref_A": {}, "ref_B": {}}

for col in ["ABS", "RE", "OPTISMOKE"]:
    if col == "ABS":
        do_log = True
        norm_type = "minmax"
    else:
        do_log = False
        norm_type = None

    F_ref["ref_A"][col] = globals()[col](df_det, df_red_A, species_cols,
                                         flag_output=False, do_log=do_log, norm_type=norm_type)

    F_ref["ref_B"][col] = globals()[col](df_det, df_red_B, species_cols,
                                         flag_output=False, do_log=do_log, norm_type=norm_type)

# ============================================================
# CREATE SUBPLOTS 2x3
# ============================================================
fig, axes = plt.subplots(2, 3, figsize=(10,6), sharey=False)

fitness_list = ["ABS", "RE", "OPTISMOKE"]

for j, fitness in enumerate(fitness_list):
    
    if fitness == "ABS" :
        name = r"$\widehat{ABS}^{mm}$"
    if fitness == "RE" : 
        name= r"$RE$"
    if fitness == "OPTISMOKE" :
        name= r"$OS$"

    # ==========================
    # Row 0 = A
    # ==========================
    axA = axes[0, j]
    for folder in folders_A:
        csv_path = os.path.join(base_path, folder, "hist_full", csv_name)
        if not os.path.exists(csv_path):
            print(f"CSV manquant pour {folder}, skip")
            continue

        df = pd.read_csv(csv_path)

        df_norm = df.copy()
        df_norm[fitness] = df[fitness] / F_ref["ref_A"][fitness]

        mech_type = folder.split("_")[0]   # ABS / OS / RE
        label = f"{mech_type}"
        color = type_colors[mech_type]
        
        if mech_type == "ABS" :
            label = r"$\widehat{ABS}^{mm}$"
        if mech_type == "RE" : 
            label= r"$RE$"
        if mech_type == "OS" :
            label= r"$OS$"
        
        

        axA.plot(df_norm["gen"], df_norm[fitness], label=label, color=color,linewidth=2)
  
    axA.set_title(f"Mech : {name}(A)")
    axA.set_xlabel("Gen")
    axA.set_ylabel("F / F_ref")
    axA.grid(True)
    axA.set_yscale("log")
    axA.legend()

    # ==========================
    # Row 1 = B
    # ==========================
    axB = axes[1, j]
    for folder in folders_B:
        csv_path = os.path.join(base_path, folder, "hist_full", csv_name)
        if not os.path.exists(csv_path):
            print(f"CSV manquant pour {folder}, skip")
            continue

        df = pd.read_csv(csv_path)

        df_norm = df.copy()
        df_norm[fitness] = df[fitness] / F_ref["ref_B"][fitness]

        mech_type = folder.split("_")[0]
        label = f"{mech_type}"
        color = type_colors[mech_type]
        
        if mech_type == "ABS" :
            label = r"$\widehat{ABS}^{mm}$"
        if mech_type == "RE" : 
            label= r"$RE$"
        if mech_type == "OS" :
            label= r"$OS$"
        axB.plot(df_norm["gen"], df_norm[fitness], label=label, color=color,linewidth=2)

    axB.set_title(f"Mech : {name}(B)")
    axB.set_xlabel("Gen")
    axB.set_ylabel("F / F_ref")
    axB.grid(True)
    axB.set_yscale("log")
    axB.legend()

plt.tight_layout()

# Sauvegarde
out_file ="fitness_allfolders_subplot_2x3.png"
plt.savefig(out_file, dpi=300)
plt.close()
print(f"Plot sauvegardé -> {out_file}")