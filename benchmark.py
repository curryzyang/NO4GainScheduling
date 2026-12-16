"""Fixed-profile kernel timing: 100 fresh calls per method, CUDA synchronized."""
from __future__ import annotations
import argparse
import csv
from pathlib import Path
import numpy as np
from common import new_directory,save_json,save_csv,provenance,timed_kernel
from physics import trajectory
from kernel_solver import NumericalProvider


def validate_best(model):
    history = Path(model.checkpoint).parent/"history.csv"
    with history.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("Training history is empty")
    best = min(rows,key=lambda r:float(r["val_mse"]))
    if int(best["epoch"])!=model.bundle["epoch"] or not np.isclose(float(best["val_mse"]),model.bundle["best_val"],rtol=1e-9,atol=1e-14):
        raise ValueError("Use the checkpoint selected by the minimum validation MSE")
    return dict(epoch=int(best["epoch"]),val_mse=float(best["val_mse"]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",default="runs/mixed_40000/best.pt")
    p.add_argument("--out",default="results/kernel_timing")
    p.add_argument("--grid",type=int,default=101)
    p.add_argument("--time",type=float,default=8.)
    p.add_argument("--repeats",type=int,default=100)
    p.add_argument("--warmup",type=int,default=10)
    p.add_argument("--seed",type=int,default=99)
    p.add_argument("--device",default="cuda")
    args = p.parse_args()
    if args.repeats<2 or args.warmup<1 or args.grid<5 or not np.isfinite(args.time) or args.time<0:
        p.error("Invalid benchmark parameters")
    from model import Predictor
    import torch
    torch.set_num_threads(1)
    model = Predictor(args.checkpoint,args.grid,args.device)
    selection = validate_best(model)
    numerical = NumericalProvider()
    providers = {"no":model,"numerical":numerical}
    profile = trajectory(args.time,args.grid)
    for _ in range(args.warmup):
        for provider in providers.values():
            provider.kernel(profile)
    model.synchronize()
    out = new_directory(args.out)
    rng,rows = np.random.default_rng(args.seed),[]
    for i in range(args.repeats):
        for order,name in enumerate(rng.permutation(["no","numerical"])):
            k,seconds = timed_kernel(providers[name],profile)
            if not np.isfinite(k).all():
                raise FloatingPointError("Nonfinite kernel during timing")
            rows.append(dict(repeat=i,order=order,method=name,profile_time=args.time,seconds=seconds))
    summary = []
    for name in providers:
        a = np.array([r["seconds"] for r in rows if r["method"]==name])*1000
        summary.append(dict(method=name,samples=len(a),mean_ms=float(a.mean()),std_ms=float(a.std(ddof=1)),
                            median_ms=float(np.median(a)),p95_ms=float(np.quantile(a,.95)),
                            min_ms=float(a.min()),max_ms=float(a.max())))
    by_name = {r["method"]:r for r in summary}
    comparison = dict(repeats_per_method=args.repeats,profile_time=args.time,
        no_mean_ms=by_name["no"]["mean_ms"],numerical_mean_ms=by_name["numerical"]["mean_ms"],
        numerical_over_NO_speedup=by_name["numerical"]["mean_ms"]/by_name["no"]["mean_ms"])
    save_csv(out/"timings.csv",rows)
    save_csv(out/"summary.csv",summary)
    save_json(out/"mean_comparison.json",comparison)
    save_json(out/"benchmark.json",dict(provenance(args),summary=summary,selection=selection,
        checkpoint_sha256=model.fingerprint,grid=args.grid,profile_time=args.time,cache_setup_seconds=model.setup_s,
        torch_threads=torch.get_num_threads(),gpu=torch.cuda.get_device_name(0) if args.device.startswith("cuda") else None,
        scope="same frozen profile -> four CPU kernel arrays; NO encoding/transfers/projection included",
        excluded="model/trunk setup, warmup, Gain, control/monitoring matrices, closed-loop integration",
        timing_policy="random paired order, fresh numerical solves, CUDA synchronization; all measurements retained"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax = plt.subplots(figsize=(7,3.5),constrained_layout=True)
    means = [by_name[name]["mean_ms"] for name in ["no","numerical"]]
    ax.bar(["ETGS, NO kernels","ETGS, exact kernels"],means,color=["tab:orange","tab:blue"])
    for i,value in enumerate(means):
        ax.annotate(f"{value:.4g} ms",(i,value),xytext=(0,4),textcoords="offset points",ha="center")
    ax.set_ylabel("Mean kernel output time (ms)")
    for ext in ["png","pdf"]:
        fig.savefig(out/f"mean_kernel_time.{ext}",dpi=200)
    plt.close(fig)
    print(comparison,flush=True)


if __name__=="__main__":
    main()
