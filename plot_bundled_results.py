import argparse
import csv
import json
from pathlib import Path

import numpy as np

from plotting import export, state_l2_figure, interval_histogram_figure


def main():
    parser = argparse.ArgumentParser(description="Recreate figures from the included result tables.")
    parser.add_argument("--results", type=Path, default=Path(__file__).resolve().parent/"results")
    args = parser.parse_args()
    state = args.results/"different_approximation_errors"
    with (state/"state_l2_norm.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    time = np.array([float(r["time_seconds"]) for r in rows])
    names = ["numerical", "NO epoch 1", "NO epoch 100", "NO epoch 999", "ref10"]
    series = {name: np.array([float(r[name]) for r in rows]) for name in names}
    metadata = json.loads((state/"metadata.json").read_text())
    export(state_l2_figure(time, series, metadata.get("kernel_mse")), state/"state_l2_norm")
    intervals = args.results/"initial_conditions_300"
    series = {}
    for name, filename in [("numerical", "numerical.csv"), ("NO best", "no_best.csv"), ("ref10", "ref10.csv")]:
        with (intervals/filename).open(newline="") as stream:
            series[name] = list(csv.DictReader(stream))
    export(interval_histogram_figure(series), intervals/"inter_event_histogram")
    print("Saved title-free PNG, SVG, and PDF figures for both experiments.")


if __name__ == "__main__":
    main()
