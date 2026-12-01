from __future__ import annotations
import argparse
import hashlib
from dataclasses import replace
from pathlib import Path
import numpy as np

from common import new_directory,save_json,save_csv,provenance,load_trigger_config,sha256
from physics import trajectory,initial_state
from kernel_solver import NumericalProvider,solve_kernels
from simulation import SimulationConfig,simulate,save_result
from evaluate import error_metrics
from accuracy_analysis import compare_trajectories
from event_statistics import case_intervals,write_compact_interval_statistics
from experiment_design import configure_study,study_methods,CachedStudyNumericalProvider


def initial_condition_bank(cells,trials,seed,initial_seed=None,random_initials=False):
    """Independent random spatial shapes; same saved bank for every method."""
    seeds = [(initial_seed+i if initial_seed is not None else
              (None if trials==1 and not random_initials else seed+i)) for i in range(trials)]
    states = np.stack([initial_state(cells,s) for s in seeds])
    rows = [dict(trial=i,initial_seed=s,
        initial_sha256=hashlib.sha256(np.asarray(w,dtype="<f8").tobytes()).hexdigest(),
        initial_norm=float(np.sqrt(np.sum(w*w)/cells))) for i,(s,w) in enumerate(zip(seeds,states))]
    if len({r["initial_sha256"] for r in rows})!=trials:
        raise ValueError("Initial conditions must be distinct")
    return states,rows


def main():
    p = argparse.ArgumentParser(description='Run fixed-initial-state accuracy comparisons or independent random-initial-state statistics.')
    p.add_argument("experiment",choices=["accuracy","initial-conditions","baseline"])
    p.add_argument("--checkpoints",nargs="+",default=[])
    p.add_argument("--out",required=True)
    p.add_argument("--device",default="cuda")
    p.add_argument("--grid",type=int,default=101)
    p.add_argument("--cells",type=int,default=40)
    p.add_argument("--horizon",type=float,default=15.)
    p.add_argument("--monitor-period",type=float,default=.01)
    p.add_argument("--dt",type=float,default=.01)
    p.add_argument("--R-NO",dest="r_no",type=float,default=None)
    p.add_argument("--threshold-file",type=Path)
    p.add_argument("--ref10-R-L",type=float,default=.5)
    p.add_argument("--time-scales",type=float,nargs="+",default=[1.])
    p.add_argument("--trials",type=int,default=None,help="accuracy: fixed at 1; initial-conditions: defaults to 300")
    p.add_argument("--seed",type=int,default=1234)
    p.add_argument("--initial-seed",type=int,default=None)
    p.add_argument("--allow-extrapolation",action="store_true")
    p.add_argument("--error-profiles",type=int,default=31)
    p.add_argument("--no-project-boundaries",action="store_true")
    p.add_argument("--cache-numerical-kernels",action="store_true",
                   help="Reuse numerical kernels across ICs in the independent three-method study; wall times are not benchmarks")
    args = p.parse_args()
    try:
        configure_study(args)
    except ValueError as exc:
        p.error(str(exc))
    if args.trials<1 or args.error_profiles<2 or not 0<args.ref10_R_L<1:
        p.error("Require trials>=1, error-profiles>=2 and 0<ref10-R-L<1")
    if not args.time_scales or not np.isfinite(args.time_scales).all() or min(args.time_scales)<=0:
        p.error("Time scales must be finite and positive")
    if len(set(args.time_scales))!=len(args.time_scales):
        p.error("Time scales must be distinct to define separate paired populations")
    if Path(args.out).exists():
        p.error("Output directory already exists; keep prior results and choose a new --out before loading models")
    print(f"Study={args.experiment}; initial_conditions={args.trials}; requested_checkpoints={len(args.checkpoints)}",flush=True)
    trigger = load_trigger_config(args.r_no,args.threshold_file)
    cfg = SimulationConfig(grid=args.grid,cells=args.cells,horizon=args.horizon,
        monitor_period=args.monitor_period,dt=args.dt,nu=trigger["nu"],R_NO=trigger["R_NO"],
        zeta=trigger.get("zeta",1.5),R_L=args.ref10_R_L)
    cfg.validate()
    replace(cfg,trigger="ref10").validate()
    unique,seen = [],set()
    for path in args.checkpoints:
        digest = sha256(path)
        if digest in seen:
            print(f"Skipping duplicate checkpoint content: {path}",flush=True)
        else:
            seen.add(digest);unique.append(path)
    if args.experiment=="accuracy" and len(unique)<2:
        p.error("Approximation accuracy study needs at least two distinct trained checkpoints")
    if args.experiment=="baseline" and len(unique)>1:
        p.error("Baseline accepts at most one checkpoint; use accuracy for multiple models")
    models = []
    if unique:
        from model import Predictor
        for index,f in enumerate(unique):
            print(f"Loading checkpoint {index+1}/{len(unique)}: {f}",flush=True)
            model = Predictor(f,args.grid,args.device,not args.no_project_boundaries,args.cells)
            print(f"  loaded epoch {model.bundle['epoch']}; setup={model.setup_s:.3f}s",flush=True)
            models.append(model)
        distinct = {}
        for model in models:
            key = (model.bundle["training_run_id"],model.bundle["epoch"])
            if key in distinct:
                print(f"Skipping duplicate training run/epoch: {model.checkpoint}",flush=True)
            else:
                distinct[key] = model
        models = list(distinct.values())
        if args.experiment=="accuracy" and len(models)<2:
            p.error("Need at least two distinct training epochs; best.pt can duplicate a saved epoch")
        if len({m.bundle["training_run_id"] for m in models})!=1:
            p.error("Use checkpoints from the same training run to isolate approximation accuracy")
        if len({m.bundle["dataset_fingerprint"] for m in models})!=1:
            p.error("Use checkpoints from the identical training dataset")
        if any(m.bundle["model_config"]!=models[0].bundle["model_config"] for m in models):
            p.error("Use the same architecture so this comparison isolates checkpoint accuracy")
        if any(s*args.horizon>m.bundle["training_domain"].get("horizon",0.) for s in args.time_scales for m in models) and not args.allow_extrapolation:
            p.error("Coefficient time exceeds the training horizon; expand training data or declare --allow-extrapolation")
        for m in models:
            m.warmup(trajectory(0,args.grid),repeats=3)
    out = new_directory(args.out)
    initial_bank,initial_rows = initial_condition_bank(args.cells,args.trials,args.seed,args.initial_seed,
        random_initials=args.experiment=="initial-conditions")
    np.savez_compressed(out/"initial_conditions.npz",u0=initial_bank[:,:args.cells],
        v0=initial_bank[:,args.cells:],trial=np.arange(args.trials),
        initial_seed=np.array([r["initial_seed"] if r["initial_seed"] is not None else -1 for r in initial_rows]))
    save_csv(out/"initial_conditions.csv",initial_rows)
    methods_for_study = study_methods(args.experiment,models)
    metadata = dict(provenance(args),trigger_config=trigger,
        experiment_kind=("accuracy_fixed_initial" if args.experiment=="accuracy" else
                         "three_methods_random_initials" if args.experiment=="initial-conditions" else "baseline"),
        experiment_design_version="fixed_accuracy_and_independent_initial_conditions",
        result_storage=dict(mode="interval_statistics_only" if args.experiment=="initial-conditions" else "full_trajectories",
            initial_conditions_study="pooled density drawing tables and small audit summaries; no per-case folders",
            accuracy_study="full single-IC trajectories, events and approximation-error comparisons"),
        triggering_condition="||T_hat_j D_j w||_L2 > nu*R_NO*||w||_L2",
        numerical_reference="same NE condition with numerical kernels",
        ref10_reference="2<omega T_j w,T_j D_j w> > nu*R_L*V_j",
        initialization="each method uses its own provider at t=0; common physical u/v initial condition",
        initial_conditions=dict(count=args.trials,
            file="initial_conditions.npz",sha256=sha256(out/"initial_conditions.npz"),
            seed_minus_one="deterministic sine initial condition",
            family=("fixed u0=.1*sin(3*pi*x), v0=-u0; exact cell averages"
                    if initial_rows[0]["initial_seed"] is None and args.trials==1 else
                    "random u0,v0: four sine modes, independent coefficients~Normal(0,.05^2); exact cell averages"),
            single_trial_default=("initial-conditions always uses a seeded random IC, including trials=1"
                                  if args.experiment=="initial-conditions" else
                                  "u0=.1*sin(3*pi*x),v0=-u0 unless --initial-seed is given"),
            pairing="identical saved initial state for every method, checkpoint and time scale"),
        expected_methods=methods_for_study,
        numerical_kernel_cache=dict(enabled=args.cache_numerical_kernels,
            scope="identical full-profile kernels shared across random ICs; gains rebuilt, physical dynamics unchanged",
            timing_interpretation="cached wall times cannot be used as numerical-vs-NO kernel benchmark"),
        physical_computation_delay_seconds=0.,
        monitoring="sampled on the monitoring grid; no continuum stability certificate",
        plant="Ref10 original speeds lambda=1,mu=2,q=1.2,rho=.3; original coupling time scale",
        discretization=dict(cells=args.cells,dx=1/args.cells,dt=args.dt,kernel_nodes=args.grid),
        projection=not args.no_project_boundaries,
        error_scope="common finite-profile finite-grid error relative to the numerical kernel solver, including x=1",
        checkpoints=[dict(path=m.checkpoint,sha256=m.fingerprint,setup_seconds=m.setup_s,**m.bundle) for m in models])
    save_json(out/"experiment.json",metadata)
    print(f"NE nu={cfg.nu:g}, R_NO={cfg.R_NO:g}, threshold_gain={cfg.nu*cfg.R_NO:g}; "
          f"dt={cfg.dt:g}, monitor={cfg.monitor_period:g}",flush=True)
    summaries,accuracy_rows = [],[]
    interval_rows,interval_trials = [],[]
    numerical = (CachedStudyNumericalProvider(args.cells) if args.cache_numerical_kernels
                 else NumericalProvider(args.cells))
    for scale_id,scale in enumerate(args.time_scales):
        errors = {}
        if args.experiment=="accuracy":
            probes = []
            for t in np.linspace(0,args.horizon,args.error_profiles):
                profile = trajectory(t,args.grid,scale)
                reference = solve_kernels(profile)
                for index,model in enumerate(models):
                    probes.append(dict(model_index=index,epoch=model.bundle["epoch"],time=float(t),
                                       **error_metrics(model.kernel(profile),reference)))
            save_csv(out/f"common_profile_errors_scale_{scale_id}.csv",probes)
            for index in range(len(models)):
                subset = [r for r in probes if r["model_index"]==index]
                errors[index] = dict(common_probe_grid_max=max(r["grid_max"] for r in subset),
                    common_probe_boundary_max=max(r["boundary_max"] for r in subset),
                    common_probe_mean_mse=float(np.mean([r["mse"] for r in subset])),
                    common_probe_count=len(subset),error_scope="finite common trajectory probes, not uniform continuum epsilon")
        for trial in range(args.trials):
            seed = initial_rows[trial]["initial_seed"]
            initial = initial_bank[trial]
            local = replace(cfg,time_scale=scale,initial_seed=seed)
            providers = {"ne_numerical":numerical,"ref10_numerical":numerical,"open_loop":None}
            providers.update({f"no_{i}_epoch_{m.bundle['epoch']}":m for i,m in enumerate(models)})
            if args.experiment=="initial-conditions":
                providers["no"] = models[0]
            methods = [(name,providers[name],"ref10" if name=="ref10_numerical" else "ne")
                       for name in methods_for_study]
            reference_result = None
            for name,provider,kind in methods:
                print(f"Running {name}; scale={scale:g}; trial={trial}",flush=True)
                result = simulate(provider,replace(local,trigger=kind),initial)
                if name=="ne_numerical":
                    reference_result = result
                extra = dict(method=name,trial=trial,initial_seed=seed,time_scale=scale,
                    initial_sha256=initial_rows[trial]["initial_sha256"],
                    trigger=kind,kernel_provider=getattr(provider,"name","open_loop"),
                    trigger_config=trigger,physical_computation_delay_seconds=0.)
                row = dict(method=name,time_scale=scale,trial=trial,**result["summary"])
                if provider in models:
                    index = models.index(provider)
                    comparison = compare_trajectories(result,reference_result)
                    info = dict(model_index=index,epoch=provider.bundle["epoch"],checkpoint=provider.checkpoint,
                                checkpoint_sha256=provider.fingerprint,**errors.get(index,{}),**comparison)
                    extra.update(info)
                    row.update(info)
                case = f"scale_{scale_id}_trial_{trial:04d}_{name}"
                row["case"] = case
                if args.experiment=="initial-conditions":
                    rows,trial_record = case_intervals(dict(metadata=extra,summary=result["summary"]),
                                                      result["events"],case)
                    interval_rows.extend(rows)
                    interval_trials.append(trial_record)
                    # Persist the current histogram and coverage after every case.
                    # Trajectories exist only in memory for this trial and are discarded.
                    write_compact_interval_statistics(out,interval_rows,interval_trials)
                else:
                    save_result(out/case,result,extra)
                summaries.append(row)
                if provider in models and args.experiment=="accuracy":
                    accuracy_rows.append(row)
                    save_csv(out/"accuracy_summary.csv",accuracy_rows)
                save_csv(out/"summary.csv",summaries)
                save_json(out/"status.json",dict(status="running",completed_cases=len(summaries)))
                print(f"  {result['summary']['status']}; final/initial={result['summary']['final_ratio']:.5g}; "
                      f"updates={result['summary']['online_requests']}",flush=True)
    status = dict(status="complete",completed_cases=len(summaries),
        diverged_cases=sum(r["status"]!="complete" for r in summaries),
        distinct_initial_conditions=args.trials,
        experiment_kind=metadata["experiment_kind"],
        scientific_interpretation="All outcomes retained; no monotonic accuracy/performance claim is assumed.")
    if args.experiment=="initial-conditions":
        status.update(completed_inter_event_intervals=len(interval_rows),
                      inter_event_statistics="inter_event_statistics.json",
                      result_storage="interval_statistics_only",per_case_trajectories_saved=False)
    if args.cache_numerical_kernels:
        status.update(numerical_kernel_solves=numerical.solves,numerical_kernel_lookups=numerical.lookups)
    save_json(out/"status.json",status)
    print(f"Results: {out}. Plot with: python plot_results.py --results {out}",flush=True)


if __name__=="__main__":
    main()
