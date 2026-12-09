"""Launch the genetic algorithm with a named configuration (see configs.py).

    mpirun -n 64 python scripts/GA/main_launch_GA.py ABS_A --out /scratch/OPTIM/ABS_A
    mpirun -n 4  python scripts/GA/main_launch_GA.py TEST
    python scripts/GA/main_launch_GA.py --list
"""
import argparse
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from configs import CONFIGS, get_config
from Database.utils import generate_test_cases_bifuel
from GA.main_GA import Launch_GA


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", nargs="?", help="config name from configs.py")
    parser.add_argument("--out", help="output folder (default: RUNS/<config>)")
    parser.add_argument("--data", default=os.path.join(ROOT, "data"), help="folder containing the mechanisms")
    parser.add_argument("--restart", action="store_true", help="restart from the last saved population")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--list", action="store_true", help="list available configs")
    args = parser.parse_args()

    if args.list or not args.config:
        print("\n".join(CONFIGS))
        return

    cfg = get_config(args.config)
    out = args.out or os.path.join("RUNS", args.config)
    cases_0D = generate_test_cases_bifuel(cfg["pressure"], cfg["temperature"], cfg["phi"], cfg["mixture"])

    Launch_GA(
        out,
        cfg["fitness"],
        cfg["input"],
        os.path.join(args.data, cfg["detailed"]),
        os.path.join(args.data, cfg["reduced"]),
        cfg["fuel1"],
        cfg["fuel2"],
        cfg["oxidizer"],
        cfg["tmax"],
        cfg["dt"],
        cfg["length"],
        cases_0D,
        cfg["pop_size"],
        cfg["ngen"],
        max(1, int(cfg["pop_size"] * cfg["elitism"])),
        cfg["cxpb"],
        cfg["mutpb"],
        cfg["type_fit"],
        args.restart,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
