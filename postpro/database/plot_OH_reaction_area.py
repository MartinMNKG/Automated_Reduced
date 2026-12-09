import pandas as pd 
import numpy as np
import seaborn as sns
import os 
import re
import matplotlib
matplotlib.use("Agg")  # Backend pour génération sans GUI
matplotlib.rcParams.update({"font.size":12})
import matplotlib.pyplot as plt

from matplotlib.ticker import ScalarFormatter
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

# Ajouter les colonnes de condition
df_forward["T_Init"] = T
df_forward["Phi_Init"] = Phi
df_forward["common_grid"] =time
df_backward["T_Init"] = T
df_backward["Phi_Init"] = Phi
df_backward["common_grid"] =time

do_log = True # "True"
norm_type="standard"  #"minmax" or "standard"

Err = RE_A(df_subset,df_backward,list_species,True,do_log,norm_type)

df_subset_change , df_backward_change = _preprocess_data(df_subset.copy(),df_backward.copy(),list_species,do_log,norm_type)
df_subset_change,df_forward_change = _preprocess_data(df_subset.copy(),df_forward.copy(),list_species,do_log,norm_type)

s= "Y_OH"

x = df_subset_change["common_grid"]
y = df_subset_change[s]

plt.figure(figsize=(6,5))
plt.plot(x, y, 'k', label="Detailed")

# Ligne de référence y=0
plt.hlines(0, x.iloc[0], x.iloc[-1], 'k', 'dashed')

# Zones positives (au-dessus de 0)
plt.fill_between(x, y, 0, where=(y > 0), interpolate=True, color="green", alpha=0.4, label="Positive")

# Zones négatives (en dessous de 0)
plt.fill_between(x, y, 0, where=(y < 0), interpolate=True, color="red", alpha=0.4, label="Negative")
plt.text(0.032,-0.5,rf"$Area_{{OH}}$ = {np.trapezoid(y,x):.2e}")
plt.legend(loc='upper left')
plt.xlabel("Time (s)")
plt.ylabel(r"$Y_{OH}^{Detailed}$")
plt.xlim([0.02,0.04])
ax = plt.gca()
ax.xaxis.set_major_formatter(ScalarFormatter(useMathText=True))
ax.ticklabel_format(style="sci", axis="x", scilimits=(0,0))
plt.tight_layout()
plt.savefig("OH_REA_Detailed.png", dpi=300)

x = df_forward_change["common_grid"]
y = df_forward_change[s]

plt.figure(figsize=(6,5))
plt.plot(x, y, 'b', label="Forward")

# Ligne de référence y=0
plt.hlines(0, x.iloc[0], x.iloc[-1], 'k', 'dashed')

# Zones positives (au-dessus de 0)
plt.fill_between(x, y, 0, where=(y > 0), interpolate=True, color="green", alpha=0.4, label="Positive")

# Zones négatives (en dessous de 0)
plt.fill_between(x, y, 0, where=(y < 0), interpolate=True, color="red", alpha=0.4, label="Negative")
plt.text(0.032,-0.5,rf"$Area_{{OH}}$ = {np.trapezoid(y,x):.2e}")
plt.legend(loc='upper left')
plt.xlabel("Time (s)")
plt.ylabel(r"$Y_{OH}^{Forward}$")
plt.xlim([0.02,0.04])
ax = plt.gca()
ax.xaxis.set_major_formatter(ScalarFormatter(useMathText=True))
ax.ticklabel_format(style="sci", axis="x", scilimits=(0,0))
plt.tight_layout()
plt.savefig("OH_REA_Forward.png", dpi=300)