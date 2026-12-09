import pandas as pd
import os

base_path = "/ifpengpfs/scratch/ifpen/kotlarcm/OPTIM/ARTICLE2"
folders = ["ABS_A", "OS_A", "RE_A", "ABS_B", "OS_B", "RE_B"]
csv_name = "fitness_total.csv"

all_data = []

# --- récupérer les références (gen min) pour A et B ---
ref_A = pd.read_csv(os.path.join(base_path, "ABS_A", "hist_full", csv_name))
ref_B = pd.read_csv(os.path.join(base_path, "ABS_B", "hist_full", csv_name))

F_ref_A = ref_A.loc[ref_A["gen"].idxmin(), ["ABS", "RE", "OPTISMOKE"]]
F_ref_B = ref_B.loc[ref_B["gen"].idxmin(), ["ABS", "RE", "OPTISMOKE"]]

for folder in folders:
    csv_path = os.path.join(base_path, folder, "hist_full", csv_name)
    if not os.path.exists(csv_path):
        print(f"Missing: {csv_path}")
        continue

    df = pd.read_csv(csv_path)
    df = df[["gen", "ABS", "RE", "OPTISMOKE"]].copy()
    df["case"] = folder

    if folder.endswith("_A"):
        df["ABS_norm"] = df["ABS"] / F_ref_A["ABS"]
        df["RE_norm"]  = df["RE"] / F_ref_A["RE"]
        df["OS_norm"]  = df["OPTISMOKE"] / F_ref_A["OPTISMOKE"]
    else:
        df["ABS_norm"] = df["ABS"] / F_ref_B["ABS"]
        df["RE_norm"]  = df["RE"] / F_ref_B["RE"]
        df["OS_norm"]  = df["OPTISMOKE"] / F_ref_B["OPTISMOKE"]

    all_data.append(df)

# --- concat final ---
df_all = pd.concat(all_data, ignore_index=True)

out_file = os.path.join(base_path, "fitness_all_cases.csv")
df_all.to_csv(out_file, index=False)

print(f"Saved -> {out_file}")