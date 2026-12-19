import argparse
import os
import sys
from pathlib import Path
from time import perf_counter
from importlib.util import find_spec

alternate = Path(sys.prefix) / "bin/python3.13"
if not find_spec("numpy") and alternate.exists() and sys.version_info[:2] != (3, 13):
    os.execv(alternate, [str(alternate), *sys.argv])

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from prepare_data import DATA, prepare
import classification
import distribution_shift
import double_descent
import neural_network
import figures


def main():
    parser = argparse.ArgumentParser(description="Analyze peptide exposure, survival probabilities and deletion predictions.")
    parser.add_argument("--small", action="store_true", help="Analyze 1,000 examples without neural networks or repeated shuffles")
    parser.add_argument("--only", choices=["prepare", "shift", "regression", "classification", "figures"])
    args = parser.parse_args()
    if args.only == "figures":
        figures.render()
        return
    out = DATA / ("subset" if args.small else "results")
    out.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    try:
        weights, frame = prepare(out, args.small)
    except FileNotFoundError as error:
        sys.exit(f"Blocked: {error}")
    if args.only in (None, "shift"):
        distribution_shift.experiment(weights, frame, out)
        if not args.small:
            distribution_shift.shuffle_experiment(out)
    if args.only in (None, "regression", "classification"):
        x = classification.encode(frame.index)
        groups = classification.splits(frame, out)
        if args.only != "classification":
            double_descent.experiment(frame, x, groups, out, args.small)
        if args.only != "regression":
            classification.experiment(frame, x, groups, out)
            if not args.small:
                neural_network.experiment(frame, x, out)
    if not args.small:
        figures.render(args.only)
    print(f"{out}: {perf_counter()-start:.2f}s")


if __name__ == "__main__":
    main()
