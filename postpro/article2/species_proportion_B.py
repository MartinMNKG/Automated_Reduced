import pandas as pd 
import os 
import matplotlib.pyplot as plt
import glob
import re 
import matplotlib
matplotlib.use('Agg')

import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'src')))
from Fitness.EEM import RE, ABS, RMSE, IE, RE_A
from Fitness.OPTISMOKE import OPTISMOKE

path_ABS = "/ifpengpfs/scratch/ifpen/kotlarcm/OPTIM/ARTICLE2/ABS_B"
path_OS= "/ifpengpfs/scratch/ifpen/kotlarcm/OPTIM/ARTICLE2/OS_B"
path_RE= "/ifpengpfs/scratch/ifpen/kotlarcm/OPTIM/ARTICLE2/RE_B"


sp = [
    'Y_NH3', 'Y_H2', 'Y_O2', 'Y_H2O',
    'Y_NO', 'Y_NO2', 'Y_N2O', 'Y_NNH',
    'Y_HNO', 'Y_N2'
]

# =====================
# ABS
# =====================
fit_ABS = pd.read_csv(os.path.join(path_ABS, "hist/Output_mpi_gen1500.csv"))
REF_ABS = pd.read_csv(os.path.join(path_ABS, "Processing_Detailed.csv"))
START_ABS = pd.read_csv(os.path.join(path_ABS, "Processing_Start.csv"))
F_ref_ABS = ABS(REF_ABS, START_ABS, sp, False, True, "minmax")
F_ref_ABS_all = ABS(REF_ABS, START_ABS, sp, True, True, "minmax")

files_ABS= sorted(
    glob.glob(os.path.join(path_ABS, "hist_expand/*.csv")),
    key=lambda x: int(re.search(r'output_fit_gen(\d+)\.csv', x).group(1))
)


    
# =====================
# OS
# =====================
fit_OS = pd.read_csv(os.path.join(path_OS, "hist/Output_mpi_gen1500.csv"))
REF_OS = pd.read_csv(os.path.join(path_OS, "Processing_Detailed.csv"))
START_OS = pd.read_csv(os.path.join(path_OS, "Processing_Start.csv"))
F_ref_OS = OPTISMOKE(REF_OS, START_OS, sp, False, False, None)
F_ref_OS_all = OPTISMOKE(REF_OS, START_OS, sp, True, False, None)

files_OS= sorted(
    glob.glob(os.path.join(path_OS, "hist_expand/*.csv")),
    key=lambda x: int(re.search(r'output_fit_gen(\d+)\.csv', x).group(1))
)


    
# =====================
# RE
# =====================
fit_RE = pd.read_csv(os.path.join(path_RE, "hist/Output_mpi_gen1500.csv"))
REF_RE = pd.read_csv(os.path.join(path_RE, "Processing_Detailed.csv"))
START_RE = pd.read_csv(os.path.join(path_RE, "Processing_Start.csv"))
F_ref_RE = RE(REF_RE, START_RE, sp, False, False, None)
F_ref_RE_all = RE(REF_RE, START_RE, sp, True, False, None)

files_RE= sorted(
    glob.glob(os.path.join(path_RE, "hist_expand/*.csv")),
    key=lambda x: int(re.search(r'output_fit_gen(\d+)\.csv', x).group(1))
)


# for sp_i in sp:
#     prop = []
#     print(sp_i)
#     print((F_ref_RE_all[sp_i].sum()/F_ref_RE_all[sp].sum().sum()) *100)
#     prop.append((F_ref_RE_all[sp_i].sum()/F_ref_RE_all[sp].sum().sum()) *100)
#     for f in files_RE:
#         df = pd.read_csv(f)
#         prop.append((df[sp_i].sum().sum() / df[sp].sum().sum()) * 100)
#     print(prop[0:10])
    
# =====================
# PLOT
# =====================
fig, axes = plt.subplots(1, 3, figsize=(16, 5),sharey = True)

# ========== Subplot 1 ==========
ax1 = axes[0]
ax1.plot(fit_ABS["min"] / F_ref_ABS, label=r"fit $\widehat{ABS}^{mm}(B)$", color="black")
ax1.set_yscale("log")
ax1.set_ylabel("Normalized fitness")
ax1.set_title(r"$\widehat{ABS}^{mm}(B)$")
ax1b = ax1.twinx()
for sp_i in sp:
    prop = []
    prop.append((F_ref_ABS_all[sp_i].sum()/F_ref_ABS_all[sp].sum().sum()) *100)
    for f in files_ABS:
        df = pd.read_csv(f)
        prop.append((df[sp_i].sum().sum() / df[sp].sum().sum()) * 100)
    ax1b.plot(prop, linestyle="--", alpha=0.7, label=sp_i)

ax1b.set_ylabel("Species contribution (%)")
lines1, labels1 = ax1.get_legend_handles_labels()
ax1.legend(lines1, labels1, loc="best", fontsize=8)

# ========== Subplot 2 ==========
ax1 = axes[2]
ax1.plot(fit_RE["min"] / F_ref_RE, label="fit RE(B)", color="black")
ax1.set_yscale("log")
ax1.set_ylabel("Normalized fitness")
ax1.set_title("RE(B)")
ax1b = ax1.twinx()
for sp_i in sp:
    prop = []
    print(sp_i)
    print((F_ref_RE_all[sp_i].sum()/F_ref_RE_all[sp].sum().sum()) *100)
    prop.append((F_ref_RE_all[sp_i].sum()/F_ref_RE_all[sp].sum().sum()) *100)
    for f in files_RE:
        df = pd.read_csv(f)
        prop.append((df[sp_i].sum().sum() / df[sp].sum().sum()) * 100)
    print(prop)
    ax1b.plot(prop, linestyle="--", alpha=0.7, label=sp_i)
ax1b.set_ylabel("Species contribution (%)")

lines1, labels1 = ax1.get_legend_handles_labels()
ax1.legend(lines1, labels1, loc="best", fontsize=8)

# ========== Subplot 3 ==========
ax1 = axes[1]
ax1.plot(fit_OS["min"] / F_ref_OS, label="fit MSE(B)", color="black")
ax1.set_yscale("log")
ax1.set_ylabel("Normalized fitness")
ax1.set_title("MSE(B)")
ax1b = ax1.twinx()
for sp_i in sp:
    prop = []
    prop.append((F_ref_OS_all[sp_i].sum()/F_ref_OS_all[sp].sum().sum()) *100)
    for f in files_OS:
        df = pd.read_csv(f)
        prop.append((df[sp_i].sum().sum() / df[sp].sum().sum()) * 100)
    ax1b.plot(prop, linestyle="--", alpha=0.7, label=sp_i)

ax1b.set_ylabel("Species contribution (%)")

lines1, labels1 = ax1.get_legend_handles_labels()
ax1.legend(lines1, labels1, loc="best", fontsize=8)

# ========== Légende générale pour ax1b ==========
lines_ax1b, labels_ax1b = ax1b.get_legend_handles_labels()
fig.legend(lines_ax1b, labels_ax1b, loc="lower center", ncol=len(sp), 
           bbox_to_anchor=(0.5, -0.1), fontsize=14, title="Species")

plt.tight_layout()
fig.subplots_adjust(bottom=0.15)
plt.savefig("B_proportion.png", bbox_inches='tight')