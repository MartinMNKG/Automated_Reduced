import numpy as np
import pandas as pd
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

path_ABS = "/ifpengpfs/scratch/ifpen/kotlarcm/OPTIM/ARTICLE2/ABS_B"
path_OS  = "/ifpengpfs/scratch/ifpen/kotlarcm/OPTIM/ARTICLE2/OS_B"
path_RE  = "/ifpengpfs/scratch/ifpen/kotlarcm/OPTIM/ARTICLE2/RE_B"

def get_df(path):
    df_detailed = pd.read_csv(os.path.join(path,"Processing_Detailed.csv"))
    df_start = pd.read_csv(os.path.join(path, "Processing_Start.csv"))
    df_optim = pd.read_csv(os.path.join(path, "Processing_Optimized.csv"))
    return df_detailed,df_start, df_optim

df_detailed,df_start, df_optim_abs = get_df(path_ABS)
_,_,        df_optim_os  = get_df(path_OS)
_,_,        df_optim_re  = get_df(path_RE)

# species = [
#     'Y_NH3', 'Y_H2',  'Y_O2',  'Y_H2O',
#     'Y_NO',  'Y_NO2', 'Y_N2O', 'Y_NNH',
#     'Y_HNO', 'Y_N2'
# ]
# species = [
#     "Y_NO", "Y_NO2","Y_N2O","Y_NNH","Y_HNO"
# ]
species = ["Y_NO2",'Y_NNH',"Y_N2"]

couples = (
    df_start[['T_Init', 'Phi_Init']]
    .drop_duplicates()
    .sort_values(['T_Init', 'Phi_Init'])
    .values.tolist()
)

datasets = {
    'Ref' : df_detailed,
    'Start': df_start,
    'ABS':   df_optim_abs,
    'OS':    df_optim_os,
    'RE':    df_optim_re,
}
colors  = {'Ref':'black','Start': 'grey', 'ABS': 'tab:blue', 'OS': 'tab:orange', 'RE': 'tab:green'}
markers = {'Ref':'P'    ,'Start': 'o',    'ABS': 's',         'OS': '^',          'RE': 'D'}

output_dir = "plots_by_couple"
os.makedirs(output_dir, exist_ok=True)

# --- Un PNG par couple ---
for T, Phi in couples:
    # Disposition 2 colonnes x 5 lignes pour les 10 espèces
    fig, axes = plt.subplots(1,3, figsize=(10, 5), squeeze=False)
    axes_flat = axes.flatten()

    fig.suptitle(f"T_Init={T} K  |  Phi_Init={Phi}", fontsize=14, fontweight='bold')

    for idx, sp in enumerate(species):
        ax = axes_flat[idx]

        for label, df in datasets.items():
            subset = df[(df['T_Init'] == T) & (df['Phi_Init'] == Phi)]
            if subset.empty or sp not in subset.columns:
                continue
            ax.plot(
                subset.index,
                subset[sp],
                label=label,
                color=colors[label],
                marker=markers[label],
                markersize=4,
                linewidth=1.2,
                markevery=20,
            )

        ax.set_title(sp, fontsize=10, fontweight='bold')
        ax.set_xlabel("Index", fontsize=8)   # <-- remplace par ta colonne X si besoin
        ax.set_ylabel("Mass fraction", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(True, linestyle='--', alpha=0.4)

    # Légende commune sur la figure
    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc='lower center',
        ncol=len(datasets),
        fontsize=10,
        frameon=True,
        bbox_to_anchor=(0.5, 0.0)
    )

    plt.tight_layout(rect=[0, 0.04, 1, 0.97])

    fname = f"T{T}_Phi{Phi}.png".replace(".", "p")
    fpath = os.path.join(output_dir, fname)
    plt.savefig(fpath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {fpath}")

print("Tous les plots ont été générés dans le dossier:", output_dir)