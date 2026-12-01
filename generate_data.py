from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import numpy as np

from common import SCHEMA, new_directory, save_json, sha256, provenance
from physics import from_record, features, pack, sample_records
from kernel_solver import solve_kernels


def one_sample(task):
    record, grid, sensors = task
    # Evaluate branch sensors analytically, rather than interpolate coarse targets.
    return features(from_record(record, sensors), sensors), pack(solve_kernels(from_record(record, grid)))


def main():
    parser = argparse.ArgumentParser(description='Generate frozen-time coefficient profiles and supervised numerical kernels.')
    parser.add_argument("--out", default="data/trajectory_10000")
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--grid", type=int, default=101)
    parser.add_argument("--sensors", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--scope", choices=["trajectory"], default="trajectory",
                        help="Fixed lambda=1, mu=2, q=1.2; no smooth coefficient perturbations")
    parser.add_argument("--horizon", type=float, default=15.)
    args = parser.parse_args()
    if min(args.grid, args.sensors) < 5 or args.samples < 20 or args.workers < 1 or not np.isfinite(args.horizon) or args.horizon <= 0:
        parser.error("Require grids>=5, samples>=20, workers>=1 and horizon>0")
    out = new_directory(args.out)
    records = sample_records(args.samples, args.seed, args.scope, args.horizon)
    save_json(out/"records.json", records)
    x = np.lib.format.open_memmap(out/"inputs.npy", mode="w+", dtype="float32",
                                 shape=(args.samples, 4*args.sensors+1))
    y = np.lib.format.open_memmap(out/"targets.npy", mode="w+", dtype="float32",
                                 shape=(args.samples, 4, args.grid*(args.grid+1)//2))
    tasks = ((r, args.grid, args.sensors) for r in records)
    executor = None
    if args.workers > 1:
        executor = ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn"))
        results = executor.map(one_sample, tasks, chunksize=4)
    else:
        results = map(one_sample, tasks)
    start = time.perf_counter()
    try:
        for i, (a, b) in enumerate(results):
            x[i], y[i] = a, b
            if (i+1) % 50 == 0 or i+1 == args.samples:
                elapsed = time.perf_counter()-start
                print(f"Generated {i+1}/{args.samples}; {elapsed:.1f}s; "
                      f"ETA {elapsed/(i+1)*(args.samples-i-1):.1f}s", flush=True)
                save_json(out/"status.json", dict(completed=i+1, total=args.samples, elapsed_s=elapsed))
    finally:
        if executor is not None:
            executor.shutdown()
        x.flush()
        y.flush()
    indices = np.random.default_rng(args.seed+1).permutation(args.samples)
    a, b = int(.8*args.samples), int(.9*args.samples)
    np.savez(out/"splits.npz", train=indices[:a], val=indices[a:b], test=indices[b:])
    metadata = dict(provenance(args), grid=args.grid, sensors=args.sensors,
                    samples=args.samples, scope=args.scope, horizon=args.horizon,
                    sampling=dict(time_distribution="Uniform(0,horizon)",
                        shared_sigma_time=True,fixed_parameters=dict(lam=1.,mu=2.,q=1.2,rho=.3),
                        sigma_perturbations=False,random_speeds_or_q=False,
                        target="numerical frozen-profile kernel at the sampled common time"),
                    branch_order=["lambda[sensors]", "mu[sensors]", "sigma_plus[sensors]",
                                  "sigma_minus[sensors]", "q"],
                    branch_dimension=4*args.sensors+1,
                    rho_role="control-law parameter only; excluded from the kernel operator input",
                    trunk_input="physical (x,xi), affinely normalized to (2*x-1,2*xi-1)",
                    input_topology="sup distance; original Ref10 time-trajectory profiles only, fixed lambda/mu/q",
                    kernel_order=["uu", "uv", "vu", "vv"], axes=["xi", "x"],
                    packing="numpy.triu_indices row-major; physical trunk (x,xi)",
                    convention="z=w+integral(Kw); U=integral((rho,-1)K w)",
                    elapsed_s=time.perf_counter()-start,
                    file_sha256={f: sha256(out/f) for f in
                                 ["inputs.npy", "targets.npy", "splits.npz", "records.json"]})
    save_json(out/"metadata.json", metadata)
    print(f"Dataset ready: {out}; train/val/test={a}/{b-a}/{args.samples-b}", flush=True)


if __name__ == "__main__":
    main()
