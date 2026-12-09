import pandas as pd 

import os 
import matplotlib.pyplot as plt
import matplotlib
from matplotlib.lines import Line2D

from EEM import ABS,RE 
from OPTISMOKE import OPTISMOKE

matplotlib.rcParams.update({"font.size":12})
def get_file(path:str) : 
    return pd.read_csv(os.path.join(path,"hist/Output_mpi_gen1500.csv"))

path = "/ifpengpfs/scratch/ifpen/kotlarcm/OPTIM/ARTICLE2"

df_ABS_A = get_file(os.path.join(path,"ABS_A"))
df_OS_A = get_file(os.path.join(path,"OS_A"))
df_RE_A = get_file(os.path.join(path,"RE_A"))

df_ABS_B = get_file(os.path.join(path,"ABS_B"))
df_OS_B = get_file(os.path.join(path,"OS_B"))
df_RE_B = get_file(os.path.join(path,"RE_B"))


D = pd.read_csv(os.path.join(path,"ABS_A/Processing_Detailed.csv"))
A = pd.read_csv(os.path.join(path,"ABS_A/Processing_Start.csv"))
B = pd.read_csv(os.path.join(path,"ABS_B/Processing_Start.csv"))

list_sp = ['Y_NH3', 'Y_H2', 'Y_O2', 'Y_H2O', 'Y_NO', 'Y_NO2', 'Y_N2O',  'Y_NNH', 'Y_HNO',"Y_N2"]

ref_ABS_A = ABS(D,A,list_sp,False,True,"minmax")
ref_RE_A = RE(D,A,list_sp,False,False,None)
ref_OS_A = OPTISMOKE(D,A,list_sp,False,False,None)

ref_ABS_B = ABS(D,B,list_sp,False,True,"minmax")
ref_RE_B = RE(D,B,list_sp,False,False,None)
ref_OS_B = OPTISMOKE(D,B,list_sp,False,False,None)


fig, ax = plt.subplots(figsize=(6.5, 4.2))

# ===== Courbes =====
ax.plot(df_ABS_B["gen"], df_ABS_B["min"]/ref_ABS_B, color="red",  lw=2)
ax.plot(df_OS_B["gen"],  df_OS_B["min"]/ref_OS_B,  color="green", lw=2)
ax.plot(df_RE_B["gen"],  df_RE_B["min"]/ref_RE_B,  color="blue", lw=2)

ax.plot(df_ABS_A["gen"], df_ABS_A["min"]/ref_ABS_A, color="red",   lw=2, ls=":")
ax.plot(df_OS_A["gen"],  df_OS_A["min"]/ref_OS_A,  color="green", lw=2, ls=":")
ax.plot(df_RE_A["gen"],  df_RE_A["min"]/ref_RE_A,  color="blue",  lw=2, ls=":")

# ===== Axes =====
ax.set_yscale("log")
ax.set_xlabel("Generation", fontsize=11)
ax.set_ylabel(r"$F_{\mathrm{obj}} / F_{\mathrm{ref}}$", fontsize=11)


# ===== LÉGENDE 1 : couleurs (fitness) =====
legend_colors = [
    Line2D([0], [0], color="red",   lw=2, label="ABS log + minmax"),
    Line2D([0], [0], color="green", lw=2, label="OptiSmoke"),
    Line2D([0], [0], color="blue",  lw=2, label="Relative Error"),
    Line2D([0], [0], color="black", lw=2, ls=":", label="Scheme A"),
    Line2D([0], [0], color="black", lw=2, ls="-", label="Scheme B"),
]

leg1 = ax.legend(
    handles=legend_colors,
    loc="upper center",
    bbox_to_anchor=(0.7, 1.18),
    frameon=True,
    ncol=3,
    fontsize=7,
    title="Objective function"
)
ax.add_artist(leg1)

# ===== LÉGENDE 2 : style de trait (scheme) =====


plt.tight_layout()
plt.savefig("Fit.png")

