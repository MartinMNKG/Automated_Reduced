# On the role of error metrics in the assessment of chemical kinetic mechanisms

Scripts and data to reproduce the figures and tables of:

> M. Kotlarczik, M. Aubagnac, M. Mehl, L. Giarracca Mehl, L. Vervisch,
> *On the role of error metrics in the assessment of chemical kinetic mechanisms*,
> Combustion and Flame (2026).
> [ScienceDirect](https://www.sciencedirect.com/science/article/pii/S0010218026005171)

The study compares error metrics (RE, ABS, RMSE, RE_A, ratio) and data transformations
(log, standardisation, min-max) on NH3/H2 constant-pressure 0D reactors. It covers:

1. **A priori analysis:** a temporal shift of the detailed solution, then the comparison of two
   skeletal mechanisms (Mech A, Mech B).
2. **Optimisation:** a genetic algorithm run with three different objectives (ABS^mm, RE, MSE),
   starting from Mech A and from Mech B.

## Setup

| | |
|---|---|
| Reactors | 0D constant pressure, P = 1 atm, T = 1000 / 1200 / 1400 K, φ = 0.8 / 1.0 / 1.2 |
| Fuel / oxidiser | 85 % NH3 + 15 % H2 / air (O2 0.21, N2 0.78, Ar 0.01) |
| Detailed mechanism | `data/detailed.yaml` (C3MechV3.3) |
| Mech A | `data/reduced.yaml` |
| Mech B | `data/STEC_B.yaml` |
| Target species | NH3, H2, O2, H2O, NO, NO2, N2O, NNH, HNO, N2 |
| GA | 64 individuals, 1500 generations; settings in the "Article 2" block of `scripts/GA/configs.py` |

All shared settings and helpers live in [`common.py`](common.py).

## Quick start: figures only

The data needed by every figure ships with the repository (`article/data/`, about 17 MB).
From the repository root:

```bash
pip install -r requirements.txt
python article/make_figures.py
```

Figures (`.png`) and tables (`.csv`) are written to `article/output/`. You can also run a single
figure script, e.g. `python article/figures/fig_AvsB_ratio.py`.

## Full pipeline

| Step | Script | Output | Cost |
|---|---|---|---|
| 1 | `python article/01_build_database.py` | `data/database/Processing_{Detailed,MechA,MechB}.csv.gz` | minutes |
| 2 | `bash article/02_run_GA.sh RUNS/ARTICLE2` | `RUNS/ARTICLE2/<RUN>/mech/Mech_gen_*.yaml`, … | 6 SLURM jobs × 64 cores |
| 3 | `mpirun -np 64 python article/03_evaluate_GA.py RUNS/ARTICLE2` | `data/GA/<RUN>/*.csv.gz` | hours |
| 4 | `python article/make_figures.py` | `output/` | about 1 min |

Step 3 re-simulates the best mechanism of every generation. It scores each one with the three
objectives, which gives the a posteriori curves, and stores the last generation as the
optimised mechanism.

## Data

```
article/data/
├── database/
│   └── Processing_{Detailed,MechA,MechB}.csv.gz   # 9 reactors × 1000 points, interpolated on the grid of the detailed mechanism
└── GA/<RUN>/                                      # RUN = {ABS,RE,OS}_{A,B}
    ├── fitness_total.csv.gz                       # gen, ABS, RE, MSE of the best mechanism of each generation
    ├── fitness_{abs,re,mse}_species.csv.gz        # the same, per species
    └── Processing_Optimized.csv.gz                # profiles of the generation-1500 mechanism
```

- ABS is ABS with log + min-max (`ABS^mm`).
- RE is RE without any transformation.
- MSE is the OptiSMOKE++ error (`src/Fitness/OPTISMOKE.py`), named MSE in the paper.

The transformation scalers are always fitted on the detailed mechanism.

## Figures and tables

| Paper item | Thesis label | Script | Output |
|---|---|---|---|
| Temporal shift of NH3, H2O, HNO, OH with pointwise RE / ABS | `fig:D_shift` | `fig_temporal_shift.py` | `fig_temporal_shift.png` |
| Backward / forward error ratio per metric and transformation | `fig:species_errors` | `fig_backward_forward_ratio.py` | `fig_backward_forward_ratio.png` |
| Species error relative to H2O | `fig:ABS_RMSE_REA` | `fig_species_balance.py` | `fig_species_balance.png` |
| Transformed profiles (log, std, std(log), raw, mm) | `fig:Six_Profiles` | `fig_transformed_profiles.py` | `fig_transformed_profiles.png` |
| ABS vs ABS² | `fig:abs_abs2` | `fig_abs_vs_squared_error.py` | `fig_abs_vs_squared_error.png` |
| EEM(A)/EEM(B), all reactors | `fig:AvsB_Heatmap` | `fig_AvsB_ratio.py` | `fig_AvsB_ratio.png/.csv` |
| Ratio of ratios ABS^mm / RE_A^mm per reactor | `fig:Ratio_of_Ratio` | `fig_AvsB_consistency.py` | `fig_AvsB_consistency.png/.csv` |
| N2O profiles at φ = 0.8 + error table | `fig:N2O_profiles`, `tab:N2O_Phi0.8` | `fig_AvsB_profiles.py` | `fig_N2O_profiles.png`, `table_N2O_phi0.8.csv` |
| H2 profiles at T = 1200 K + error table | `fig:H2_T1200`, `tab:Err_H2_T1200` | `fig_AvsB_profiles.py` | `fig_H2_profiles.png`, `table_H2_T1200.csv` |
| GA convergence, 6 runs, normalised by the start mechanism | `fig:fitness_convergence` | `fig_GA_convergence.py` | `fig_GA_convergence.png` |
| Species contribution along the GA (A and B) | `fig:Proportion_AB` | `fig_GA_species_contribution.py` | `fig_GA_species_contribution_{A,B}.png` |
| Per-species error, initial vs optimised | `fig:boxplot_optim` | `fig_GA_boxplot.py` | `fig_GA_boxplot.png` |

## Notebooks

`notebooks/` holds the exploratory notebooks that came before these scripts: Factor,
Heatmap_Forward, Heatmap_AB, Pearson and Profiles_Optim. They read the same
`data/database` files. `Pearson.ipynb` and `Profiles_Optim.ipynb` also read GA runs that are
not part of this folder.
