from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from common import SCHEMA,save_csv,save_json

POLICY = dict(
    interval="successive applied updates, including t0=0 to the first online update",
    terminal_tail="right-censored at actual observed final time; excluded from completed intervals",
    pooling="all observed completed intervals, event-weighted; includes observed events in partial trajectories",
    no_event_trials="retained with zero completed intervals and their censored observation window",
    histogram="common log-spaced bins; density=count/(method_interval_count*linear_bin_width_seconds)",
    independent_units="initial conditions; pooled intervals are not independent replicates",
    scope="descriptive finite-horizon sampled-event statistics, not a continuum dwell-time certificate")


def case_intervals(meta,events,case):
    m,s = meta["metadata"],meta["summary"]
    if m["method"]=="open_loop":
        return [],None
    end = float(s["observed_final_time"])
    if not np.isfinite(end) or end<0:
        raise ValueError(f"Invalid observation horizon: {case}")
    updates = [float(e["applied_time"]) for e in events if e["kind"]=="online_update"]
    times = np.r_[0.,updates]
    if not np.isfinite(times).all() or np.any(np.diff(times)<=0) or times[-1]>end+1e-10:
        raise ValueError(f"Invalid or unordered event times: {case}")
    if len(updates)!=s["online_applications"]:
        raise ValueError(f"Event count differs from saved summary: {case}")
    identity = dict(case=case,method=m["method"],time_scale=m["time_scale"],trial=m["trial"],
                    initial_seed=m.get("initial_seed"),initial_sha256=m.get("initial_sha256"),
                    epoch=m.get("epoch"),status=s["status"])
    rows = [dict(identity,interval_index=i,start_time=float(a),end_time=float(b),
                 interval_seconds=float(b-a)) for i,(a,b) in enumerate(zip(times[:-1],times[1:]))]
    tail = max(0.,end-times[-1])
    trial = dict(identity,completed_intervals=len(rows),observed_final_time=end,
        last_event_time=float(times[-1]),terminal_tail_seconds=float(tail),
        terminal_tail_right_censored=bool(tail>1e-12),
        no_online_updates=not updates,
        min_interval_seconds=min((r["interval_seconds"] for r in rows),default=None),
        mean_interval_seconds=float(np.mean([r["interval_seconds"] for r in rows])) if rows else None,
        max_interval_seconds=max((r["interval_seconds"] for r in rows),default=None))
    return rows,trial


def summarize(intervals,trials,expected_trials,expected_methods=None,scales=None,bins=30,bin_floor=.01,horizon=15.):
    if bins<2 or expected_trials<1 or bin_floor<=0:
        raise ValueError("Require bins>=2, expected_trials>=1 and positive monitoring interval")
    seen = set()
    for row in trials:
        key = (row["time_scale"],row["method"],row["trial"])
        if key in seen:
            raise ValueError(f"Duplicate method/trial: {key}")
        seen.add(key)
        if not 0<=row["trial"]<expected_trials:
            raise ValueError(f"Trial index exceeds declared population: {key}")
    methods = expected_methods or sorted({r["method"] for r in trials})
    methods = [m for m in methods if m!="open_loop"]
    scales = scales or sorted({r["time_scale"] for r in trials})
    summaries,histograms,ecdfs = [],[],[]
    for scale in scales:
        pooled = [r["interval_seconds"] for r in intervals if r["time_scale"]==scale]
        lower = min([bin_floor,*pooled])
        upper = max([horizon,*pooled])
        if not upper>lower:
            upper = 2*lower
        # Outward rounding keeps samples on the end edges inside the bins.
        edges = np.geomspace(np.nextafter(lower,0.),np.nextafter(upper,np.inf),bins+1)
        for method in methods:
            runs = [r for r in trials if r["time_scale"]==scale and r["method"]==method]
            values = np.array([r["interval_seconds"] for r in intervals
                               if r["time_scale"]==scale and r["method"]==method])
            if len(values) and (not np.isfinite(values).all() or np.any(values<=0)):
                raise ValueError("Inter-event times must be finite and strictly positive")
            item = dict(time_scale=scale,method=method,expected_trials=expected_trials,
                observed_trials=len(runs),missing_trials=expected_trials-len(runs),
                complete_horizon_trials=sum(r["status"]=="complete" for r in runs),
                partial_trials=sum(r["status"]!="complete" for r in runs),
                trials_without_updates=sum(r["no_online_updates"] for r in runs),
                total_completed_intervals=len(values),
                right_censored_tails=sum(r["terminal_tail_right_censored"] for r in runs))
            names = ["min_seconds","q05_seconds","median_seconds","q95_seconds","max_seconds"]
            item.update(dict(zip(names,map(float,np.quantile(values,[0,.05,.5,.95,1]))))
                        if len(values) else {k:None for k in names})
            item["mean_seconds"] = float(values.mean()) if len(values) else None
            item["std_seconds"] = float(values.std()) if len(values) else None
            per_trial = [r["mean_interval_seconds"] for r in runs if r["completed_intervals"]]
            item["mean_of_trial_means_seconds"] = float(np.mean(per_trial)) if per_trial else None
            summaries.append(item)
            counts,_ = np.histogram(values,edges)
            assert counts.sum()==len(values)
            for i,count in enumerate(counts):
                mass = float(count/len(values)) if len(values) else 0.
                histograms.append(dict(time_scale=scale,method=method,bin_index=i,
                    left_seconds=float(edges[i]),right_seconds=float(edges[i+1]),count=int(count),
                    fraction=mass,probability_density_per_second=mass/(edges[i+1]-edges[i])))
            if len(values):
                unique,counts = np.unique(values,return_counts=True)
                ecdfs.extend(dict(time_scale=scale,method=method,interval_seconds=float(x),
                    cumulative_probability=float(y)) for x,y in zip(unique,np.cumsum(counts)/len(values)))
    return summaries,histograms,ecdfs


def write_interval_statistics(root,bins=30):
    root = Path(root)
    experiment = json.loads((root/"experiment.json").read_text())
    if experiment.get("result_storage",{}).get("mode")=="interval_statistics_only":
        return load_compact_interval_statistics(root,bins)
    if experiment.get("schema")!=SCHEMA:
        raise ValueError("Use current NE results; historical trigger/delay experiments cannot be pooled here")
    if experiment.get("arguments",{}).get("experiment")=="accuracy":
        raise ValueError("Approximation accuracy study is a fixed-initial-condition accuracy experiment; use the independent initial-conditions results for pooled intervals")
    arguments = experiment["arguments"]
    expected_trials = int(arguments["trials"])
    intervals,trials = [],[]
    for path in sorted(root.glob("*/result.json")):
        meta = json.loads(path.read_text())
        if meta["metadata"]["method"]=="open_loop":
            continue
        with open(path.parent/"events.csv",newline="") as stream:
            rows,trial = case_intervals(meta,list(csv.DictReader(stream)),path.parent.name)
        intervals.extend(rows);trials.append(trial)
    methods = experiment.get("expected_methods")
    summaries,histogram,ecdf = summarize(intervals,trials,expected_trials,methods,
        arguments.get("time_scales"),bins,arguments["monitor_period"],arguments["horizon"])
    save_csv(root/"inter_event_intervals.csv",intervals)
    save_csv(root/"inter_event_trials.csv",trials)
    save_csv(root/"inter_event_summary.csv",summaries)
    save_csv(root/"inter_event_histogram.csv",histogram)
    save_csv(root/"inter_event_ecdf.csv",ecdf)
    save_json(root/"inter_event_statistics.json",dict(policy=POLICY,expected_trials=expected_trials,
        bins=bins,verification_only=experiment.get("verification_only",False),summary=summaries,
        coverage="missing, zero-update and partial trials are reported explicitly"))
    return dict(intervals=intervals,trials=trials,summary=summaries,histogram=histogram,ecdf=ecdf,
                policy=POLICY,expected_trials=expected_trials)


def write_compact_interval_statistics(root,intervals,trials,bins=30):
    """Save drawing values and small audit tables, without per-case trajectories.

    Called after every case. Complete and partial outcomes are retained; no
    individual events, interval rows, trajectories or ECDF tables are written.
    The caller holds interval rows in memory until this study finishes.
    """
    root = Path(root)
    experiment = json.loads((root/"experiment.json").read_text())
    arguments = experiment["arguments"]
    if experiment.get("schema")!=SCHEMA or arguments.get("experiment")!="initial-conditions":
        raise ValueError("Compact interval output is only for the separate initial-conditions study")
    summaries,histogram,_ = summarize(intervals,trials,int(arguments["trials"]),
        experiment["expected_methods"],arguments.get("time_scales"),bins,
        arguments["monitor_period"],arguments["horizon"])
    for r in histogram:
        r["inter_event_time_seconds"] = .5*(r["left_seconds"]+r["right_seconds"])
        r["bin_width_seconds"] = r["right_seconds"]-r["left_seconds"]
    save_csv(root/"inter_event_trials.csv",trials)
    save_csv(root/"inter_event_summary.csv",summaries)
    save_csv(root/"inter_event_histogram.csv",histogram)
    # Standalone tables for plotting each method with the same bin edges.
    for method in experiment["expected_methods"]:
        save_csv(root/f"inter_event_probability_{method}.csv",
                 [r for r in histogram if r["method"]==method])
    policy = dict(POLICY,storage="histogram values and audit summaries only; no case directories",
        time_column="inter_event_time_seconds is the arithmetic bin centre, not the bin width",
        normalization="sum(bin_width_seconds*probability_density_per_second)=1 per nonempty method/scale",
        rebinning="not available: raw individual intervals are deliberately not saved")
    save_json(root/"inter_event_statistics.json",dict(policy=policy,expected_trials=int(arguments["trials"]),
        bins=bins,storage="interval_statistics_only",summary=summaries,
        verification_only=experiment.get("verification_only",False),
        coverage="missing, zero-update and partial trials are reported explicitly"))
    return dict(summary=summaries,histogram=histogram,ecdf=[],trials=trials,
                policy=policy,expected_trials=int(arguments["trials"]),storage="interval_statistics_only",
                interval_count=len(intervals))


def load_compact_interval_statistics(root,bins=None):
    """Read saved drawing tables; never scan absent per-case folders or rebin."""
    root = Path(root)
    saved = json.loads((root/"inter_event_statistics.json").read_text())
    if bins is not None and bins!=saved["bins"]:
        raise ValueError(f"This compact study saved {saved['bins']} bins and no raw intervals; use the saved bins")
    with open(root/"inter_event_histogram.csv",newline="") as stream:
        histogram = list(csv.DictReader(stream))
    for r in histogram:
        for k in r:
            if k!="method":
                r[k] = int(r[k]) if k in {"count","bin_index"} else float(r[k])
    for s in saved["summary"]:
        rows = [r for r in histogram if r["method"]==s["method"] and r["time_scale"]==s["time_scale"]]
        if len(rows)!=saved["bins"] or sum(r["count"] for r in rows)!=s["total_completed_intervals"]:
            raise ValueError("Compact interval histogram coverage/count mismatch")
        for r in rows:
            if not np.isclose(r["bin_width_seconds"],r["right_seconds"]-r["left_seconds"],rtol=1e-12,atol=0.):
                raise ValueError("Invalid histogram bin width")
            if r["count"]<0 or r["probability_density_per_second"]<0:
                raise ValueError("Invalid histogram count/density")
        area = sum(r["bin_width_seconds"]*r["probability_density_per_second"] for r in rows)
        if not np.isclose(area,1. if s["total_completed_intervals"] else 0.,rtol=1e-12,atol=1e-12):
            raise ValueError("Compact interval histogram density does not normalize")
    return dict(summary=saved["summary"],histogram=histogram,ecdf=[],
                policy=saved["policy"],expected_trials=saved["expected_trials"],
                storage="interval_statistics_only",
                interval_count=sum(s["total_completed_intervals"] for s in saved["summary"]))


def plot_interval_statistics(root,statistics,labels,export,pdf=False,verification_only=False):
    from plotting import interval_histogram_figure
    root = Path(root)
    out = root/"figures"
    out.mkdir(exist_ok=True)
    allowed = ["ne_numerical", "no", "ref10_numerical"]
    scales = sorted({r["time_scale"] for r in statistics["summary"]})
    for sid, scale in enumerate(scales):
        summary = [r for r in statistics["summary"] if r["time_scale"] == scale]
        if {r["method"] for r in summary} != set(allowed):
            raise ValueError("The initial-condition histogram compares exactly numerical, NO best and ref10")
        series = {}
        for method in allowed:
            name = labels.get((scale, method), method)
            series[name] = [r for r in statistics["histogram"]
                            if r["time_scale"] == scale and r["method"] == method]
        export(interval_histogram_figure(series), out/f"inter_event_histogram_scale_{sid}", pdf)


def main():
    p = argparse.ArgumentParser(description='Export completed inter-event interval distributions.')
    p.add_argument("--results",required=True)
    p.add_argument("--bins",type=int,default=30)
    args = p.parse_args()
    result = write_interval_statistics(args.results,args.bins)
    if result.get("storage")=="interval_statistics_only":
        print(f"Loaded compact density tables for {result['interval_count']} completed intervals")
    else:
        print(f"Saved {len(result['intervals'])} completed intervals from {len(result['trials'])} method/trial records")


if __name__=="__main__":
    main()
