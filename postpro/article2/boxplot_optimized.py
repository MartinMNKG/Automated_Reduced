import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import os
import colorsys
import matplotlib.colors as mc

from EEM import ABS, RE, OS

# ============================================================
# Helpers
# ============================================================

def get_file(path):
    return pd.read_csv(os.path.join("data", path, "Processing_Optimized.csv"))

def lighten_color(color, amount=0.7):
    try:
        c = mc.cnames[color]
    except KeyError:
        c = color
    h, l, s = colorsys.rgb_to_hls(*mc.to_rgb(c))
    return colorsys.hls_to_rgb(h, 1 - amount * (1 - l), s)

# ============================================================
# Data
# ============================================================

df_ABS_A = get_file("ABS_A")
df_RE_A  = get_file("RE_A")
df_OS_A  = get_file("OS_A")

df_ABS_B = get_file("ABS_B")
df_RE_B  = get_file("RE_B")
df_OS_B  = get_file("OS_B")

D = pd.read_csv("data/ABS_A/Processing_Detailed.csv")
A = pd.read_csv("data/ABS_A/Processing_Start.csv")
B = pd.read_csv("data/ABS_B/Processing_Start.csv")

species_cols = [
    'Y_NH3','Y_H2','Y_O2','Y_H2O',
    'Y_NO','Y_NO2','Y_N2O','Y_NNH','Y_HNO','Y_N2'
]

do_log=True
norm_type="minmax"

abs_A = ABS(D,A,species_cols,True,do_log,norm_type)
abs_ABS_A = ABS(D,df_ABS_A,species_cols,True,do_log,norm_type)
re_A = RE(D,A,species_cols,True,False,None)
re_RE_A = RE(D,df_RE_A,species_cols,True,False,None)
os_A = OS(D,A,species_cols,True,False,None)
os_OS_A = OS(D,df_OS_A,species_cols,True,False,None)

abs_B = ABS(D,B,species_cols,True,do_log,norm_type)
abs_ABS_B = ABS(D,df_ABS_B,species_cols,True,do_log,norm_type)
re_B = RE(D,B,species_cols,True,False,None)
re_RE_B = RE(D,df_RE_B,species_cols,True,False,None)
os_B = OS(D,B,species_cols,True,False,None)
os_OS_B = OS(D,df_OS_B,species_cols,True,False,None)

dfA = {
    r"$\widehat{ABS}^{mm}$":[abs_A,abs_ABS_A],
    "OS":[os_A,os_OS_A],
    "RE":[re_A,re_RE_A]
}
dfB = {
    r"$\widehat{ABS}^{mm}$":[abs_B,abs_ABS_B],
    "OS":[os_B,os_OS_B],
    "RE":[re_B,re_RE_B]
}

labelsA={
    r"$\widehat{ABS}^{mm}$":["Initial A",r"$\widehat{ABS}^{mm}(A)$"],
    "OS":["Initial A","OS(A)"],
    "RE":["Initial A","RE(A)"]
}
labelsB={
    r"$\widehat{ABS}^{mm}$":["Initial B",r"$\widehat{ABS}^{mm}(B)$"],
    "OS":["Initial B","OS(B)"],
    "RE":["Initial B","RE(B)"]
}

pal={
    r"$\widehat{ABS}^{mm}$":["#e41a1c","#377eb8"],
    "OS":["#4daf4a","#ff7f00"],
    "RE":["#984ea3","#f781bf"]
}

ylims={0:(1e-1,1e3),1:(1e-9,1e-1),2:(1e0,1e7)}

fig,axes=plt.subplots(2,3,figsize=(18,8))

for j,metric in enumerate([r"$\widehat{ABS}^{mm}$","OS","RE"]):
    for row,(dfs,labs,title,palette) in enumerate([
        (dfA,labelsA,"Mech A",pal[metric]),
        (dfB,labelsB,"Mech B",[lighten_color(c) for c in pal[metric]])
    ]):
        ax=axes[row,j]
        long=[]
        for d,l in zip(dfs[metric],labs[metric]):
            tmp=d[species_cols].melt(var_name="Species",value_name="Err")
            tmp["Source"]=l
            long.append(tmp)
        long=pd.concat(long,ignore_index=True)

        sns.boxplot(data=long,x="Species",y="Err",
                    hue="Source",palette=palette,
                    showfliers=False,ax=ax)

        ax.set_title(f"{title} : {metric}")
        ax.set_yscale("log")
        ax.set_ylim(*ylims[j])
        plt.setp(ax.get_xticklabels(),rotation=45)
        ax.set_xlabel("")
        ax.set_ylabel("Error")

plt.tight_layout()
plt.savefig("Boxplot_2x3_Shades.png",dpi=300,bbox_inches="tight")
print("Saved Boxplot_2x3_Shades.png")