import argparse
import json
from pathlib import Path

import numpy as np

from common import save_csv, save_json
from event_statistics import (load_compact_interval_statistics,
                              write_interval_statistics, plot_interval_statistics)
from plotting import export, state_l2_figure


def main():
    parser = argparse.ArgumentParser(description="Plot state L2 norms or three-method inter-event histograms.")
    parser.add_argument("--results", required=True)
    parser.add_argument("--epochs", type=int, nargs="+", default=[1, 100, 999])
    parser.add_argument("--pdf", action="store_true")
    parser.add_argument("--interval-bins", type=int)
    args = parser.parse_args()
    root = Path(args.results)
    experiment = json.loads((root/"experiment.json").read_text())
    study = experiment.get("arguments", {}).get("experiment", "baseline")
    if study == "initial-conditions":
        statistics = (load_compact_interval_statistics(root, args.interval_bins)
                      if experiment.get("result_storage", {}).get("mode") == "interval_statistics_only"
                      else write_interval_statistics(root, args.interval_bins or 30))
        labels = {(r["time_scale"], r["method"]):
                  {"ne_numerical": "numerical", "no": "NO best", "ref10_numerical": "ref10"}[r["method"]]
                  for r in statistics["summary"]}
        plot_interval_statistics(root, statistics, labels, export, args.pdf)
        print(f"Histograms: {root/'figures'}")
        return
    if study == "accuracy" and (experiment["arguments"].get("trials", 1) != 1
                                or experiment["arguments"].get("initial_seed") is not None):
        raise ValueError("The accuracy comparison requires one fixed initial condition")
    records = []
    for path in sorted(root.glob("*/result.json")):
        meta = json.loads(path.read_text())
        if meta["metadata"]["trial"] == 0:
            records.append((path.parent, meta))
    out = root/"figures"
    out.mkdir(exist_ok=True)
    for sid, scale in enumerate(sorted({m["metadata"]["time_scale"] for _, m in records})):
        series, time, mse = {}, None, {}
        group = [(p, m) for p, m in records if m["metadata"]["time_scale"] == scale]
        for path, meta in group:
            m = meta["metadata"]
            if m["method"] == "open_loop" or ("epoch" in m and m["epoch"] not in args.epochs):
                continue
            name = (f"NO epoch {m['epoch']}" if "epoch" in m else
                    {"ne_numerical": "numerical", "ref10_numerical": "ref10"}[m["method"]])
            with np.load(path/"trajectory.npz") as data:
                t, values = data["time"].copy(), data["state_norm"].copy()
            if time is not None and not np.array_equal(time, t):
                raise ValueError("Comparison trajectories must share the same time axis")
            if name in series:
                raise ValueError(f"Duplicate curve: {name}")
            time, series[name] = t, values
            if "epoch" in m and "common_probe_mean_mse" in m:
                mse[name] = m["common_probe_mean_mse"]
        if not series:
            raise ValueError("No selected state trajectories found")
        order = ["numerical", *[f"NO epoch {epoch}" for epoch in args.epochs], "ref10"]
        series = {name: series[name] for name in order if name in series}
        rows = [dict(time_seconds=float(t), **{name: float(y[i]) for name, y in series.items()})
                for i, t in enumerate(time)]
        save_csv(out/f"state_l2_norm_scale_{sid}.csv", rows)
        export(state_l2_figure(time, series, mse), out/f"state_l2_norm_scale_{sid}", args.pdf)
    if not records:
        raise ValueError("No state trajectories found")
    save_json(out/"plot_policy.json", dict(state_metric="physical state L2 norm",
        selected_epochs=args.epochs, titles=False, labels=dict(ne_numerical="numerical", ref10_numerical="ref10")))
    print(f"State L2 norms: {out}")


if __name__ == "__main__":
    main()
