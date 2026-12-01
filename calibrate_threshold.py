from __future__ import annotations
import argparse
from dataclasses import replace
from pathlib import Path
import numpy as np

from common import SCHEMA, new_directory, save_json, save_csv, provenance
from physics import Gain, trajectory, initial_state
from kernel_solver import solve_kernels
from simulation import SimulationConfig, simulate, save_result


class CachedNumericalProvider:
    """Calibration-only cache; no physical delays or timing claims."""
    name = "cached_numerical_calibration"
    def __init__(self,cells):
        self.cells = cells
        self.cache = {}
        self.misses = 0
        self.calls = 0

    def __call__(self,profile):
        key = (len(profile.x),round(profile.record["t"],12))
        self.calls += 1
        if key not in self.cache:
            self.cache[key] = solve_kernels(profile)
            self.misses += 1
        return Gain(profile,self.cache[key],self.cells)


def deviation(result,reference):
    a,b = result["history"],reference["history"]
    horizon = min(a["time"][-1],b["time"][-1])
    ids = b["time"] <= horizon+1e-12
    t = b["time"][ids]
    if len(t)<2:
        return None
    u = np.stack([np.interp(t,a["time"],a["u"][:,i]) for i in range(a["u"].shape[1])],axis=1)
    v = np.stack([np.interp(t,a["time"],a["v"][:,i]) for i in range(a["v"].shape[1])],axis=1)
    error = np.mean((u-b["u"][ids])**2+(v-b["v"][ids])**2,axis=1)
    denominator = np.trapz(b["state_norm"][ids]**2,t)
    return float(np.sqrt(np.trapz(error,t)/max(denominator,1e-300)))


def main():
    p = argparse.ArgumentParser(description='Select the sampled event threshold using numerical reference simulations.')
    p.add_argument("--out",required=True)
    p.add_argument("--grid",type=int,default=101)
    p.add_argument("--cells",type=int,default=40)
    p.add_argument("--horizon",type=float,default=15.)
    p.add_argument("--dt",type=float,default=.01)
    p.add_argument("--monitor-period",type=float,default=.01)
    p.add_argument("--nu",type=float,default=1.2)
    p.add_argument("--candidates",type=float,nargs="+",default=[.05,.1,.2,.5,.8])
    p.add_argument("--initial-seeds",type=int,nargs="*",default=[7,19])
    p.add_argument("--peak-growth-limit",type=float,default=1.05,
                   help="Maximum peak norm relative to the smallest-R reference, allowing its natural transient")
    p.add_argument("--final-ratio-limit",type=float,default=1e-4)
    p.add_argument("--energy-ratio-limit",type=float,default=1.10)
    p.add_argument("--trajectory-deviation-limit",type=float,default=.05)
    args = p.parse_args()
    candidates = sorted(set(args.candidates))
    if not candidates or min(candidates)<=0 or not np.isfinite(candidates).all():
        p.error("R_NO candidates must be finite and positive")
    if min(args.peak_growth_limit,args.final_ratio_limit,args.energy_ratio_limit,args.trajectory_deviation_limit)<=0:
        p.error("Selection limits must be positive")
    cfg = SimulationConfig(grid=args.grid,cells=args.cells,horizon=args.horizon,dt=args.dt,
                           monitor_period=args.monitor_period,nu=args.nu,R_NO=candidates[0])
    cfg.validate()
    out = new_directory(args.out)
    initials = [("sine",None)]+[(f"seed_{s}",s) for s in dict.fromkeys(args.initial_seeds)]
    plan = dict(provenance(args),candidates=candidates,initial_conditions=initials,
        reference_R_NO=candidates[0],
        selection="largest candidate passing every predeclared constraint for every initial condition",
        limits=dict(peak_ratio_to_reference=args.peak_growth_limit,final_ratio=args.final_ratio_limit,
                    state_energy_ratio_to_reference=args.energy_ratio_limit,
                    relative_state_trajectory_L2=args.trajectory_deviation_limit),
        continuous_theorem_certified=False,
        scope="fixed Ref10 speeds 1/2, original coefficient time scale, numerical kernels, sampled instantaneous updates")
    save_json(out/"plan.json",plan)
    provider = CachedNumericalProvider(args.cells)
    rows = []
    for label,seed in initials:
        reference = None
        for R in candidates:
            local_cfg = replace(cfg,R_NO=R,initial_seed=seed)
            result = simulate(provider,local_cfg,initial_state(args.cells,seed))
            if reference is None:
                reference = result
            summary = result["summary"]
            energy_ratio = summary["state_energy_integral"]/max(reference["summary"]["state_energy_integral"],1e-300)
            peak_ratio_to_reference = summary["peak_ratio"]/max(reference["summary"]["peak_ratio"],1e-300)
            dev = deviation(result,reference)
            accepted = (summary["status"]=="complete" and peak_ratio_to_reference<=args.peak_growth_limit
                and summary["final_ratio"]<=args.final_ratio_limit and energy_ratio<=args.energy_ratio_limit
                and dev is not None and dev<=args.trajectory_deviation_limit)
            row = dict(summary,initial=label,R_NO=R,accepted=accepted,state_energy_ratio=energy_ratio,
                       peak_ratio_to_reference=peak_ratio_to_reference,
                       relative_state_trajectory_L2=dev)
            rows.append(row)
            case = f"R_{R:g}_{label}".replace(".","p")
            save_result(out/case,result,dict(method="ne_numerical_calibration",initial=label,
                                          time_scale=1.,trial=0,R_NO=R,calibration_only=True))
            save_csv(out/"candidates.csv",rows)
            print(f"{label} R_NO={R:g}: updates={summary['online_requests']}, "
                  f"final_ratio={summary['final_ratio']:.4g}, energy_ratio={energy_ratio:.5g}, "
                  f"trajectory_deviation={dev:.5g}, accepted={accepted}",flush=True)
    feasible = [R for R in candidates if all(r["accepted"] for r in rows if r["R_NO"]==R)]
    selected = max(feasible) if feasible else None
    result = dict(plan=plan,selected_R_NO=selected,feasible_candidates=feasible,
                  logical_gain_calls=provider.calls,numerical_kernel_solves=provider.misses,
                  cache_scope="calibration only; wall times are not benchmark results")
    save_json(out/"selection.json",result)
    if selected is None:
        raise RuntimeError("No candidate passed; all outcomes retained. Do not silently relax the limits.")
    config = dict(schema=SCHEMA,trigger="ne",nu=args.nu,zeta=1.5,R_NO=selected,
        threshold_gain=args.nu*selected,source="empirical_numerical_NE_calibration",
        calibration=plan,selected_case_summaries=[r for r in rows if r["R_NO"]==selected],
        continuous_theorem_certified=False,
        limitation="Finite initial conditions, finite spatial/time grids and finite horizon; no guarantee for learned kernels or the continuum theorem.")
    save_json(out/"selected_trigger.json",config)
    print(f"Selected R_NO={selected:g}; nu*R_NO={args.nu*selected:g}; config={out/'selected_trigger.json'}",flush=True)


if __name__ == "__main__":
    main()
