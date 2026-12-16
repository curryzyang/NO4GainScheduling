"""Fig.3/Table I main cases, Fig.4 delays, Fig.5 checkpoint comparisons."""
from __future__ import annotations
import argparse
import csv
import json
from dataclasses import replace
from pathlib import Path
import numpy as np
from common import new_directory,save_json,save_csv,provenance,load_trigger_config
from physics import trajectory,initial_state,quadrature,online_couplings
from kernel_solver import NumericalProvider,solve_kernels
from simulation import SimulationConfig,simulate,save_result
from evaluate import error_metrics

LABELS={"fixed_gains":"fixed gains (t = 0)","ref10_numerical":"Lyapunov-based ETGS",
        "ne_numerical":"ETGS, exact kernels","no_best":"ETGS, NO kernels"}
EPSILON_METRIC = "Max absolute kernel error over four channels, all grid nodes and common target profiles"


def compare_trajectories(result,reference):
    a,b=result["history"],reference["history"]
    n=min(len(a["time"]),len(b["time"]))
    if a["u"].shape[1:]!=b["u"].shape[1:] or not np.allclose(a["time"][:n],b["time"][:n]):
        raise ValueError("Comparison needs identical spatial and observation nodes")
    weights=quadrature(a["u"].shape[1]); t=b["time"][:n]
    diff=np.sum(((a["u"][:n]-b["u"][:n])**2+(a["v"][:n]-b["v"][:n])**2)*weights,axis=1)
    return dict(comparison_reference="ne_numerical",comparison_horizon_s=float(t[-1]),
        comparison_is_full_horizon=(len(a["time"])==len(b["time"]) and
                                   result["summary"]["status"]==reference["summary"]["status"]=="complete"),
        state_trajectory_relative_L2=float(np.sqrt(np.trapz(diff,t)/max(np.trapz(b["state_norm"][:n]**2,t),1e-300))),
        control_relative_L2=float(np.sqrt(np.trapz((a["control"][:n]-b["control"][:n])**2,t)/
                                          max(np.trapz(b["control"][:n]**2,t),1e-300))))


def validation_mse(model):
    path=Path(model.checkpoint).parent/"history.csv"
    with path.open(newline="") as f:
        rows=[r for r in csv.DictReader(f) if int(r["epoch"])==model.bundle["epoch"]]
    if len(rows)!=1:
        raise ValueError("Need exactly one history row for the checkpoint's own epoch")
    return float(rows[0]["val_mse"])


def load_models(paths,args,require_best=False):
    from model import Predictor
    import torch
    torch.set_num_threads(1)
    models=[Predictor(p,args.grid,args.device,not args.no_project_boundaries) for p in paths]
    if len({(m.bundle["training_run_id"],m.bundle["epoch"]) for m in models})!=len(models):
        raise ValueError("Use distinct checkpoints in an accuracy comparison")
    if len({m.bundle["training_run_id"] for m in models})>1 or len({m.bundle["dataset_fingerprint"] for m in models})>1:
        raise ValueError("All checkpoints must come from one training run and dataset")
    if require_best:
        from benchmark import validate_best
        validate_best(models[0])
    for m in models:
        m.warmup(trajectory(0,args.grid),repeats=10)
    return models


def common_probes(models,cfg,count,out):
    rows=[]
    for t in np.linspace(0,cfg.horizon,count):
        if not models:
            break
        profile=trajectory(t,cfg.grid,cfg.time_scale)
        reference=solve_kernels(profile)
        for i,m in enumerate(models):
            rows.append(dict(model_index=i,epoch=m.bundle["epoch"],time=float(t),
                             **error_metrics(m.kernel(profile),reference)))
    save_csv(out/"common_profile_errors.csv",rows)
    return {i:dict(common_probe_grid_max=max(r["grid_max"] for r in rows if r["model_index"]==i),
                   common_probe_mean_mse=float(np.mean([r["mse"] for r in rows if r["model_index"]==i])))
            for i in range(len(models))}


def save_best_profiles(path, result, cfg):
    history = result["history"]
    indices = np.linspace(0, len(history["time"])-1, min(601, len(history["time"])), dtype=int)
    time = history["time"][indices]
    x = np.linspace(0, 1, cfg.grid)
    sample_time = np.asarray([e["sample_time"] for e in result["events"] if e["status"]=="applied"])
    applied_time = np.asarray([e["applied_time"] for e in result["events"] if e["status"]=="applied"])
    plus, minus = online_couplings(time[:, None]*cfg.time_scale, x)
    sampled_plus, sampled_minus = online_couplings(sample_time[:, None]*cfg.time_scale, x)
    np.savez_compressed(path, x=x, time=time, sample_time=sample_time, applied_time=applied_time,
                        sigma_plus=plus, sigma_minus=minus, sampled_plus=sampled_plus,
                        sampled_minus=sampled_minus, u=history["u"][indices], v=history["v"][indices])


def run_cases(out,kind,cfg,cases,models,args,extra=None):
    """Cases carry only presentation metadata into the relocatable manifest."""
    out=new_directory(out)
    initial=initial_state(cfg.grid)
    np.savez_compressed(out/"initial_condition.npz",x=np.linspace(0,1,cfg.grid),state=initial)
    model_meta=[dict(path=m.checkpoint,sha256=m.fingerprint,setup_seconds=m.setup_s,**m.bundle) for m in models]
    save_json(out/"experiment.json",dict(provenance(args),simulation_config=cfg.__dict__,
        kernel_devices=dict(numerical="cpu",NO=args.device if models else None),
        checkpoints=model_meta,projection=not args.no_project_boundaries,
        physical_speed_scale_normalization=False,
        initial_condition="u0=3+10*exp(-20*(x-.3)^2); v0=3+10*(1-2*x)^2",
        boundary_policy="controller-specific inflow traces at t0; identical interior initial values",
        epsilon_policy="finite-profile finite-grid numerical-reference error; not a uniform continuum certificate",
        **(extra or {})))
    probes=common_probes(models,cfg,args.error_profiles,out) if kind!="delay" else {}
    manifest=dict(schema=provenance()["schema"],kind=kind,cases=[],table_methods=[],
        state_ylabel=r"$\|w(t,\cdot)\|_{L^2}$",
        paths="All case paths are relative to this manifest; no PyTorch needed to replot",
        **(extra or {}))
    rows=[];reference=None
    for case,provider,case_cfg in cases:
        print("Running",case["id"],flush=True)
        result=simulate(provider,case_cfg,initial)
        metadata=dict(case)
        if provider in models:
            i=models.index(provider)
            metadata.update(epoch=provider.bundle["epoch"],checkpoint_sha256=provider.fingerprint,
                            training_run_id=provider.bundle["training_run_id"],**probes.get(i,{}))
            if reference is not None:
                metadata.update(compare_trajectories(result,reference))
        if case["id"]=="ne_numerical":
            reference=result
        presentation = dict(case, path=case["id"])
        if kind=="accuracy" and provider in models:
            epsilon = metadata["common_probe_grid_max"]
            presentation.update(epsilon=epsilon, label=rf"$\epsilon={epsilon:.3g}$")
            metadata.update(epsilon=epsilon, label=presentation["label"])
        save_result(out/case["id"],result,metadata)
        if kind=="main" and case["id"]=="no_best":
            path = Path(case["id"])/"best_profiles.npz"
            save_best_profiles(out/path, result, case_cfg)
            manifest["best_profiles"] = path.as_posix()
        manifest["cases"].append(presentation)
        if kind=="main" and case["id"] in {"ref10_numerical","ne_numerical","no_best"}:
            manifest["table_methods"].append(case["id"])
        rows.append(dict(metadata,method=case["id"],**result["summary"]))
        save_csv(out/"summary.csv",rows)
        save_json(out/"plot_manifest.json",manifest)
        save_json(out/"status.json",dict(status="running",completed_cases=len(rows)))
        # Do not retain multiple full 150001x202 histories except the reference.
        del result
    diverged=sum(r["status"]!="complete" for r in rows)
    save_json(out/"status.json",dict(status="completed_with_divergence" if diverged else "complete",
        completed_cases=len(rows),diverged_cases=diverged))
    print("Saved trajectories, compact curves, events and plot manifest:",out,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("experiment",choices=["main","baseline","accuracy","delay"])
    p.add_argument("--checkpoint",default="runs/mixed_40000/best.pt")
    p.add_argument("--checkpoints",nargs="+")
    p.add_argument("--out",required=True)
    p.add_argument("--device",default="cuda")
    p.add_argument("--grid",type=int,default=101)
    p.add_argument("--horizon",type=float,default=15.)
    p.add_argument("--monitor-period",type=float,default=None)
    p.add_argument("--dt",type=float,default=1e-4)
    p.add_argument("--R-NO",dest="r_no",type=float)
    p.add_argument("--threshold-file",type=Path)
    p.add_argument("--ref10-R-L",type=float)
    p.add_argument("--error-profiles",type=int,default=31)
    p.add_argument("--no-project-boundaries",action="store_true")
    p.add_argument("--main-results",type=Path,default=Path("results/main"))
    p.add_argument("--solver-delay",type=float,help="Override the main exact-ETGS kernel ACT, in seconds")
    p.add_argument("--no-delay",type=float,help="Override the main NO-ETGS kernel ACT, in seconds")
    p.add_argument("--extra-delays",type=float,nargs="*",default=[.5,1.])
    args=p.parse_args()
    if args.error_profiles<2:
        p.error("Use at least two common error profiles")
    trigger=load_trigger_config(args.r_no,args.threshold_file)
    cfg=SimulationConfig(grid=args.grid,horizon=args.horizon,monitor_period=args.monitor_period,dt=args.dt,
        nu=trigger["nu"],R_NO=trigger["R_NO"],zeta=trigger.get("zeta",1.5),
        R_L=args.ref10_R_L if args.ref10_R_L is not None else trigger.get("R_L",.1))
    numerical=NumericalProvider()
    if args.experiment=="delay":
        # Main-run configs, ACTs and checkpoint fingerprint are authoritative.
        a=json.loads((args.main_results/"ne_numerical/result.json").read_text())
        b=json.loads((args.main_results/"no_best/result.json").read_text())
        cfg=SimulationConfig(**a["config"])
        if b["config"]!=a["config"]:
            p.error("The main numerical and NO cases must use identical simulation settings")
        args.grid=cfg.grid
        args.no_project_boundaries=not json.loads((args.main_results/"experiment.json").read_text())["projection"]
        models=load_models([args.checkpoint],args,require_best=True)
        if models[0].fingerprint!=b["metadata"]["checkpoint_sha256"]:
            p.error("Delay and main experiments must use the identical best checkpoint")
        def act(record,override):
            if override is not None:
                return override
            value=record["summary"]["kernel_ACT_ms"]
            if value is None:
                p.error("No online ACT in main run; lengthen it or explicitly override the delay for a smoke test")
            return value/1000
        solver_delay=act(a,args.solver_delay); no_delay=act(b,args.no_delay)
        if any(not np.isfinite(d) or d<0 for d in [solver_delay,no_delay]+args.extra_delays):
            p.error("Delays must be finite and nonnegative")
        delays=[]
        for d in [solver_delay]+args.extra_delays:
            if not any(np.isclose(d,x,rtol=0,atol=1e-14) for x in delays):
                delays.append(d)
        cases=[(dict(id=f"numerical_delay_{i}",label=f"exact kernels, Tc = {d:.6g} s",
                     role="solver_ACT" if i==0 else "solver_sweep",delay_seconds=d),
                numerical,replace(cfg,trigger="ne",delay_seconds=d)) for i,d in enumerate(delays)]
        cases.append((dict(id="no_delay",label=f"NO kernels, TcNO = {no_delay*1000:.6g} ms",
                           role="no_delay",delay_seconds=no_delay),models[0],
                      replace(cfg,trigger="ne",delay_seconds=no_delay)))
        run_cases(args.out,"delay",cfg,cases,models,args,dict(
            delay_source="main instantaneous closed-loop ONLINE usable-kernel ACT; initialization/Gain setup excluded",
            solver_delay_source="override" if args.solver_delay is not None else "measured_ACT",
            no_delay_source="override" if args.no_delay is not None else "measured_ACT",
            solver_delay_seconds=solver_delay,no_delay_seconds=no_delay))
        return
    cfg.validate()
    if args.experiment=="accuracy":
        paths=args.checkpoints or [f"runs/mixed_40000/epoch_{e:04d}.pt" for e in [10,100,1000,2000]]
        if len(paths)<2:
            p.error("Use at least two checkpoints")
        models=load_models(paths,args)
        cases=[(dict(id="ne_numerical",label="exact kernels",role="reference"),numerical,cfg)]
        for m in models:
            value=validation_mse(m); epoch=m.bundle["epoch"]
            cases.append((dict(id=f"no_epoch_{epoch}",
                               role="checkpoint",epoch=epoch,validation_mse=value),m,cfg))
        run_cases(args.out,"accuracy",cfg,cases,models,args,
                  dict(epsilon_metric=EPSILON_METRIC, epsilon_profiles=args.error_profiles))
    else:
        models=[] if args.experiment=="baseline" else load_models([args.checkpoint],args,require_best=True)
        cases=[(dict(id="ne_numerical",label=LABELS["ne_numerical"]),numerical,cfg),
               (dict(id="ref10_numerical",label=LABELS["ref10_numerical"]),numerical,replace(cfg,trigger="ref10")),
               (dict(id="fixed_gains",label=LABELS["fixed_gains"]),numerical,replace(cfg,trigger="fixed"))]
        if models:
            cases.append((dict(id="no_best",label=LABELS["no_best"],
                               validation_mse=validation_mse(models[0])),models[0],cfg))
        run_cases(args.out,"main",cfg,cases,models,args)


if __name__=="__main__":
    main()
