import pandas as pd 
import numpy as np
import seaborn as sns
import os 
import re
import matplotlib
matplotlib.use("Agg")  # Backend pour génération sans GUI
matplotlib.rcParams.update({"font.size":12})
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
from matplotlib.lines import Line2D
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'src')))
from Fitness.EEM import RE,ABS,RMSE,IE,RE_A,_preprocess_data







# Paramètres
detailed = pd.read_csv("Processing_Detailed.csv")
list_species = ["Y_H2O","Y_NH3","Y_OH","Y_HNO"]  # mettre tes espèces
notation=[r"$Y_{H_2O}$",r"$Y_{NH_3}$",r"$Y_{OH}$",r"$Y_{HNO}$"]
# list_species = ["Y_NH3"]
X = 50
T = 1000
Phi = 0.8
epsilon = 5e-4

df_subset = detailed.loc[
    (detailed["T_Init"] == T) & (detailed["Phi_Init"] == Phi),
    list_species+["common_grid","T_Init","Phi_Init"]
].iloc[X:]
time = df_subset["common_grid"].values

# Nouvelle grille temporelle
time_forward = time + epsilon
time_backward = time - epsilon

# Initialisation des DataFrames
df_forward = pd.DataFrame({"common_grid": time_forward})
df_backward = pd.DataFrame({"common_grid": time_backward})

dt = time[1] - time[0]  # résolution temporelle
shift_idx = int(round(epsilon / dt))

df_forward = df_subset.copy()
df_backward = df_subset.copy()

# Décaler les valeurs par indices
for sp in list_species:
    df_forward[sp].iloc[:-shift_idx] = df_subset[sp].iloc[shift_idx:].values
    df_forward[sp].iloc[-shift_idx:] = df_subset[sp].iloc[-1]  # ou np.nan

    df_backward[sp].iloc[shift_idx:] = df_subset[sp].iloc[:-shift_idx].values
    df_backward[sp].iloc[:shift_idx] = df_subset[sp].iloc[0]  # ou np.nan
    
    

# do_log = False # "True"
# norm_type="Standard"  #"minmax" or "standard"

# df_subset_change , df_backward_change = _preprocess_data(df_subset.copy(),df_backward.copy(),list_species,do_log,norm_type)
# df_subset_change,df_forward_change = _preprocess_data(df_subset.copy(),df_forward.copy(),list_species,do_log,norm_type)

# s= "Y_OH"


# fig, axs = plt.subplots(2, 2, figsize=(10, 8))  # 2x2 subplots
# axs = axs.flatten()  # pour parcourir facilement les axes

# for i, sp in enumerate(list_species):  # list_species contient 4 espèces
#     ax = axs[i]
#     ax.plot(df_subset_change["common_grid"], df_subset_change[sp], 'b--', label="Detailed")
#     ax.plot(df_subset_change["common_grid"], df_backward_change[sp], 'r--', label="Backward")
#     ax.plot(df_subset_change["common_grid"], df_forward_change[sp], 'g--', label="Forward")
#     ax.set_title(sp)
#     ax.set_xlim([0.02, 0.035])
#     ax.legend()
    
#     A_d = np.trapezoid(df_subset_change[sp],df_subset_change["common_grid"]) 
#     A_b= np.trapezoid(df_backward_change[sp],df_subset_change["common_grid"]) 
#     A_f= np.trapezoid(df_forward_change[sp],df_subset_change["common_grid"])
#     print(sp) 
#     print(A_d)
#     print(A_f)
#     print(np.abs(A_d- A_f)/np.maximum(np.abs(A_d),1e-12))

# plt.suptitle("Transformation Log : None // Norm : Standard")
# plt.tight_layout()
# plt.savefig(f"plot/subplot_{do_log}_{norm_type}.png", dpi=300)
# plt.close(fig)


do_log = True # "True"
norm_type=None  #"minmax" or "standard"

df_subset_change , df_backward_change = _preprocess_data(df_subset.copy(),df_backward.copy(),list_species,do_log,norm_type)
df_subset_change,df_forward_change = _preprocess_data(df_subset.copy(),df_forward.copy(),list_species,do_log,norm_type)
    
    

do_log = True # "True"
norm_type="minmax"  #"minmax" or "standard"

df_subset_change_minmax , df_backward_change_minmax = _preprocess_data(df_subset.copy(),df_backward.copy(),list_species,do_log,norm_type)
df_subset_change_minmax,df_forward_change_minmax = _preprocess_data(df_subset.copy(),df_forward.copy(),list_species,do_log,norm_type)

do_log = True # "True"
norm_type="standard"  #"minmax" or "standard"

df_subset_change_standard , df_backward_change_standard = _preprocess_data(df_subset.copy(),df_backward.copy(),list_species,do_log,norm_type)
df_subset_change_standard,df_forward_change_standard = _preprocess_data(df_subset.copy(),df_forward.copy(),list_species,do_log,norm_type)


for sp in list_species:
    # calcul du facteur des scalers
    sigma = df_subset_change_standard[sp].std(ddof=0)
    Astd = 1 / sigma
    
    Amm = 1 / (df_subset_change_minmax[sp].max() - df_subset_change_minmax[sp].min())
    
    ratio_scaler = Astd / Amm
    print(f"{sp}: Astd / Amm = {ratio_scaler}")
    
    # Vérification à partir des profils transformés
    delta_minmax = df_backward_change_minmax[sp] - df_subset_change_minmax[sp]
    delta_std = df_backward_change_standard[sp] - df_subset_change_standard[sp]
    
    # ratio point par point
    ratio_profiles = delta_minmax / delta_std
    
    print(f"{sp}: mean ratio from profiles = {ratio_profiles.mean():.5f}")