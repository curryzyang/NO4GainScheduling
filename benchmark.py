from __future__ import annotations
import argparse
import numpy as np
from common import new_directory, save_json, save_csv, provenance, timed_kernel
from physics import trajectory
from kernel_solver import NumericalProvider


def main():
    p = argparse.ArgumentParser(description='Benchmark numerical kernel solves and neural operator inference.')
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", default="results/timing")
    p.add_argument("--grid", type=int, default=101)
    p.add_argument("--samples", type=int, default=100)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--seed", type=int, default=99)
    p.add_argument("--device", default="cuda")
    p.add_argument("--horizon", type=float, default=15.)
    p.add_argument("--time-scale", type=float, default=1.)
    p.add_argument("--no-project-boundaries", action="store_true")
    args = p.parse_args()
    if args.samples < 2 or args.warmup < 1 or args.grid < 5 or min(args.horizon,args.time_scale) <= 0:
        p.error("Invalid benchmark counts/grid/horizon")
    from model import Predictor
    model = Predictor(args.checkpoint, args.grid, args.device, not args.no_project_boundaries)
    numerical = NumericalProvider()
    providers = {"no": model, "numerical": numerical}
    profile0 = trajectory(0, args.grid, args.time_scale)
    for _ in range(args.warmup):
        model.kernel(profile0)
        numerical.kernel(profile0)
    model.synchronize()
    out = new_directory(args.out)
    rng = np.random.default_rng(args.seed)
    rows = []
    for i, t in enumerate(rng.uniform(0, args.horizon, args.samples)):
        profile = trajectory(t, args.grid, args.time_scale)
        for name in rng.permutation(["no", "numerical"]):
            _, duration = timed_kernel(providers[name], profile)
            rows.append(dict(sample=i, profile_time=t*args.time_scale, method=name, seconds=duration))
        if (i+1) % 10 == 0:
            print(f"Timing {i+1}/{args.samples}", flush=True)
    summary = []
    for name in providers:
        a = np.array([r["seconds"] for r in rows if r["method"] == name])
        summary.append(dict(method=name, mean_ms=1000*a.mean(), median_ms=1000*np.median(a),
                            p95_ms=1000*np.quantile(a, .95), max_ms=1000*a.max(), samples=len(a)))
    save_csv(out/"timings.csv", rows)
    save_csv(out/"summary.csv", summary)
    save_json(out/"benchmark.json", dict(provenance(args), summary=summary, checkpoint_sha256=model.fingerprint,
        cache_setup_seconds=model.setup_s,
        scope="parameter profile to four usable CPU kernel arrays: NO encoding/transfers/forward/decoding/boundary projection; numerical sparse assembly and both kernel pairs",
        excluded="Gain construction, feedback weights, Volterra matrices, model loading, trunk cache setup, warmup, monitoring, control evaluation and PDE integration",
        timing_policy="same 100 seeded profiles by default; warmed calls; random paired method order; CUDA synchronized"))
    by_name = {r["method"]:r for r in summary}
    save_json(out/"mean_comparison.json",dict(samples_per_method=args.samples,
        no_mean_kernel_ms=by_name["no"]["mean_ms"],numerical_mean_kernel_ms=by_name["numerical"]["mean_ms"],
        numerical_over_NO_speedup=by_name["numerical"]["mean_ms"]/by_name["no"]["mean_ms"]))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax = plt.subplots(figsize=(6,4),constrained_layout=True)
    values = [by_name["no"]["mean_ms"],by_name["numerical"]["mean_ms"]]
    ax.bar(["NO","Numerical"],values,color=["tab:orange","tab:blue"])
    for i,value in enumerate(values):
        ax.annotate(f"{value:.4g} ms",(i,value),xytext=(0,5),textcoords="offset points",ha="center")
    ax.set(ylabel="Mean kernel output time (ms)")
    fig.savefig(out/"mean_kernel_time.png",dpi=220)
    fig.savefig(out/"mean_kernel_time.pdf")
    plt.close(fig)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
