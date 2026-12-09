import numpy as np 
import pandas as pd

def OPTISMOKE(D,R,species_cols,flag_output,do_log=False,norm_type=None): 
    result_true, results_false = [], []

    for (phi, T) in D.groupby(["Phi_Init","T_Init"]).groups.keys():
        D_sub = D[(D["Phi_Init"]==phi)&(D["T_Init"]==T)].sort_values("common_grid")
        R_sub = R[(R["Phi_Init"]==phi)&(R["T_Init"]==T)].sort_values("common_grid")
        if not np.allclose(D_sub["common_grid"].values,R_sub["common_grid"].values):
            
            raise ValueError(f"Grilles différentes pour Phi={phi}, T={T}")
        for sp in species_cols:
            err = np.abs(D_sub[sp].values - R_sub[sp].values)
            result_true.append({"Phi_Init":phi,"T_Init":T,"Species":sp,"OPTISMOKE":np.sum(err)/len(err)})
            results_false.append(np.sum(err)/len(err))
    df = pd.DataFrame(result_true)
    return df.pivot(index=["Phi_Init","T_Init"],columns="Species",values="OPTISMOKE").reset_index() if flag_output else np.sum(results_false)