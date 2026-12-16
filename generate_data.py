"""Generate 40,000 static coefficient profiles and numerical four-kernel labels."""
from __future__ import annotations
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import time
import numpy as np
from common import new_directory,save_json,sha256,provenance
from sampling import sample_records,load_sampling_config
from physics import from_record,features,pack
from kernel_solver import solve_kernels


def one_sample(task):
    record,grid,sensors = task
    profile = from_record(record,grid)
    kernels = pack(solve_kernels(profile))
    if not np.isfinite(kernels).all():
        raise FloatingPointError("Nonfinite numerical kernel label")
    return features(profile,sensors),kernels


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",default="data/mixed_40000")
    p.add_argument("--samples",type=int,default=40000)
    p.add_argument("--grid",type=int,default=101)
    p.add_argument("--sensors",type=int,default=101)
    p.add_argument("--seed",type=int,default=20261207)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--config",type=Path,default=Path(__file__).parent/"configs/sampling.json")
    args = p.parse_args()
    if min(args.grid,args.sensors)<5 or args.samples<40 or args.workers<1:
        p.error("Require grids>=5, samples>=40, workers>=1")
    config = load_sampling_config(args.config)
    records,splits = sample_records(args.samples,args.seed,config)
    out = new_directory(args.out)
    save_json(out/"records.json",records)
    np.savez(out/"splits.npz",**splits)
    x = np.lib.format.open_memmap(out/"inputs.npy",mode="w+",dtype="float32",
                                 shape=(args.samples,4*args.sensors+1))
    y = np.lib.format.open_memmap(out/"targets.npy",mode="w+",dtype="float32",
                                 shape=(args.samples,4,args.grid*(args.grid+1)//2))
    tasks = ((r,args.grid,args.sensors) for r in records)
    executor = None
    if args.workers>1:
        executor = ProcessPoolExecutor(args.workers,mp_context=mp.get_context("spawn"))
        results = executor.map(one_sample,tasks,chunksize=4)
    else:
        results = map(one_sample,tasks)
    start = time.perf_counter()
    maxima = []
    try:
        for i,(a,b) in enumerate(results):
            x[i],y[i] = a,b
            maxima.append(float(np.max(np.abs(b))))
            if (i+1)%50==0 or i+1==args.samples:
                elapsed = time.perf_counter()-start
                print(f"Generated {i+1}/{args.samples}; {elapsed:.1f}s; ETA {elapsed/(i+1)*(args.samples-i-1):.1f}s",flush=True)
                save_json(out/"status.json",dict(status="running",completed=i+1,total=args.samples))
    finally:
        if executor is not None:
            executor.shutdown()
        x.flush();y.flush()
    counts = {split:{side:dict(Counter(records[int(i)][side]["family"] for i in ids))
                     for side in ["sigma_plus","sigma_minus"]} for split,ids in splits.items()}
    meta = dict(provenance(args),samples=args.samples,grid=args.grid,dx=1/(args.grid-1),sensors=args.sensors,
        scope="independent_stratified_static_function_families",sampling=config,sampling_config_sha256=sha256(args.config),
        physical_speed_scale_normalization=False,
        stratum_counts={s:dict(Counter(records[int(i)]["stratum"] for i in ids)) for s,ids in splits.items()},
        speed_mode_counts={s:dict(Counter(records[int(i)]["speed_mode"] for i in ids)) for s,ids in splits.items()},
        stratum_kernel_maximum_quantiles={s:{str(q):float(np.quantile(
            [m for r,m in zip(records,maxima) if r["stratum"]==s],q)) for q in [0,.5,.9,.99,1]}
            for s in config["mixture"]["order"] if any(r["stratum"]==s for r in records)},
        family_counts=counts,split_counts={k:len(v) for k,v in splits.items()},
        branch_order=["lambda[sensors]","mu[sensors]","sigma_plus[sensors]","sigma_minus[sensors]","q"],
        branch_dimension=4*args.sensors+1,input_time=False,q=1.2,rho=.3,
        kernel_order=["uu","uv","vu","vv"],axes=["xi","x"],
        packing="numpy.triu_indices row-major; queries (x,xi)",
        kernel_maximum_quantiles={str(q):float(np.quantile(maxima,q)) for q in [0,.5,.9,.99,1]},
        kernel_magnitude_filter=None,elapsed_s=time.perf_counter()-start,
        file_sha256={name:sha256(out/name) for name in ["records.json","splits.npz","inputs.npy","targets.npy"]})
    save_json(out/"metadata.json",meta)
    save_json(out/"status.json",dict(status="complete",completed=args.samples,total=args.samples))
    print(f"Dataset ready: {out}; splits={meta['split_counts']}",flush=True)


if __name__=="__main__":
    main()
