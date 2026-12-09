
# Automated_Reduced

**Automated_Reduced** is a tool designed to generate large databases of canonical combustion cases using [Cantera](https://cantera.org/). It supports the following configurations:

- **0D Homogeneous Reactor**
- **1D Premixed Diffusion Flame**
- **1D Counterflow Diffusion Flame**

The tool automatically compares two chemical kinetic mechanisms by simulating each case, processing the results, and computing differences using various fitness functions.
It can also optimize a reduced scheme with a genetic algorithm in a selected canonical case

---

## 📁 Project Structure

```
Automated_Reduced/
├── data/                  # Mechanisms: detailed, reduced, STEC_A/B (.yaml) + CHEMKIN files (.dat)
├── src/
│   ├── Database/          # Simulate and process 0D / 1D cases
│   ├── Fitness/           # Fitness metrics: AED, AED_ML, ORCH, PMO, Brookesia, EEM, OPTISMOKE, Pearson
│   └── GA/                # Genetic algorithm (MPI)
├── scripts/
│   ├── database/          # Launch 0D / 1DPMX / 1DCF databases, compute 0D fitness
│   ├── GA/                # main_launch_GA.py + configs.py (one named config per optimisation)
│   └── jobs/              # SLURM job script
├── postpro/
│   ├── database/          # Database analysis (heatmaps, bar plots, Pearson, profiles...)
│   └── GA/                # Fitness history of a GA run
├── notebook/              # Visualisation notebooks
├── article/               # Scripts, data and figures of the Combustion and Flame 2026 article (see article/README.md)
└── requirements.txt
```

All scripts are meant to be run from the repository root.

To reproduce the figures of *On the role of error metrics in the assessment of chemical kinetic
mechanisms* (Combustion and Flame, 2026), see [`article/README.md`](article/README.md):

```bash
python article/make_figures.py
```

---

## 💻 Installation

Install required dependencies:

```bash
pip install -r requirements.txt
```

---

## 🚀 Running Simulations and Processing Data

You have two options:

1. **Launch and process a new database**
2. **Load an existing database and process the data**

You can also enable CSV export for both raw Cantera simulation results and processed data.

---

## 🔬 0D Homogeneous Reactor

To launch 0D homogeneous reactor simulations:

```bash
python scripts/database/main_launch_database_0D.py
```

### Input parameters:

- Range of initial pressures
- Range of initial temperatures
- Range of equivalence ratios (ϕ)
- Range of fuel mixture ratios (e.g., NH₃/H₂)

---

## 🔥 1D Premixed Diffusion Flame

To launch premixed flame simulations:

```bash
python scripts/database/main_launch_database_1DPMX.py
```

### Input parameters:

- Range of initial pressures
- Range of initial temperatures
- Range of equivalence ratios (ϕ)
- Range of fuel mixture ratios

---

## 🌪️ 1D Counterflow Diffusion Flame

To launch counterflow diffusion flame simulations:

```bash
python scripts/database/main_launch_database_1DCF.py
```

### Input parameters:

- Range of initial pressures
- Range of initial temperatures
- Range of fuel mixture ratios

The simulation automatically increases the global strain rate to approach flame extinction, storing all intermediate flame solutions.

---

# Genetic Algorithm 
This project performs automatic optimization of a reduced chemical mechanism for bifuel 0D combustion (e.g., NH₃ + H₂) using a Genetic Algorithm (GA). The algorithm compares 0D simulations between a detailed and reduced mechanism by minimizing an error metric present in the fitness folder 

The evaluation is parallelized with MPI (mpi4py) to speed up the population assessment.

```bash
python scripts/GA/main_launch_GA.py --list                       # available configs
mpirun -n 4 python scripts/GA/main_launch_GA.py TEST             # quick local test
mpirun -n 64 python scripts/GA/main_launch_GA.py ABS_A --out /scratch/OPTIM/ABS_A
python scripts/GA/main_launch_GA.py ABS_A --restart              # restart from last population
```

On a SLURM cluster:

```bash
sbatch -J GA_ABS_A scripts/jobs/job_GA.sh ABS_A /scratch/OPTIM/ARTICLE2/ABS_A
```

## 🧠 Configurations (`scripts/GA/configs.py`)

`DEFAULTS` holds the common parameters, each entry of `CONFIGS` only overrides what changes.
To add an optimisation, add one entry to `CONFIGS`.

| Config | Fitness | Start mechanism | Notes |
|---|---|---|---|
| `AED`, `AED_LOG`, `AED_NORM`, `AED_ML` | Absolute error distribution | STEC_B | |
| `RELATIVE`, `RELATIVE_LOG` | Relative error, all weights = 1 | STEC_B | |
| `BROOKESIA_MEAN`, `BROOKESIA_MAX` | Brookesia (maximised) | reduced | Luc cases, 3500 gen |
| `ORCH`, `ORCH_LOG`, `ORCH_COEF1`, `ORCH_COEF1_LOG` | ORCh | reduced | Luc cases, 4000 gen |
| `ABS_A/B`, `RE_A/B`, `OS_A/B` | EEM ABS / RE / OPTISMOKE | A = reduced, B = STEC_B | [article](article/README.md) |
| `TEST` | AED_ML | reduced | 10 individuals, 10 generations |

### Parameters

- **fitness / input**: fitness function and its input
    - list of species for AED, AED_ML, PMO, Brookesia (empty list = all species)
    - dict of species weights for ORCh / relative error
    - `{"species", "do_log", "norm_type"}` for EEM (ABS, RE, RMSE, IE, RE_A, OPTISMOKE)
- **type_fit**: `Mini` for AED, PMO, ORCh, EEM / `Maxi` for Brookesia
- **detailed / reduced**: mechanism files in `data/`
- **fuel1, fuel2, oxidizer**: e.g. `NH3`, `H2`, `O2:0.21, N2:0.78, AR:0.01`
- **0D**: `tmax`, `dt`, `length` (points per simulation), `pressure`, `temperature`, `phi`, `mixture`
- **GA**: `pop_size`, `ngen`, `elitism` (fraction of the population), `cxpb`, `mutpb`
- **Hardcoded** in `src/GA/main_GA.py`:
    - Bounds: ±10% of the reduced mechanism values
    - Gaussian mutation: mu = 0, sigma = 1, indpb = 0.1
    - Tournament size: 3
    - Blend: 0.5
    - Random seed: 1234 + MPI rank (`--seed` to change it)
