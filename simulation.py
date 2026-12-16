"""Shared-grid instantaneous, fixed-gain and delayed ETGS simulations."""
from __future__ import annotations
from dataclasses import dataclass, asdict
import math
import time
from typing import Optional
import numpy as np
from common import save_json, save_csv, timed_kernel, DEFAULT_NU, DEFAULT_R_NO
from physics import Gain, trajectory, initial_state, monitor, signed_energy_monitor, norm, advance, quadrature


@dataclass
class SimulationConfig:
    grid: int = 101
    horizon: float = 15.
    monitor_period: Optional[float] = None
    dt: float = 1e-4
    nu: float = DEFAULT_NU
    R_NO: float = DEFAULT_R_NO
    zeta: float = 1.5
    R_L: float = .1
    trigger: str = "ne"
    time_scale: float = 1.
    delay_seconds: float = 0.

    def __post_init__(self):
        if self.monitor_period is None:
            self.monitor_period = self.dt

    def validate(self):
        vals = [self.horizon,self.monitor_period,self.dt,self.nu,self.R_NO,self.zeta,self.R_L,self.time_scale]
        if self.grid<5 or not np.isfinite(vals).all() or min(vals)<=0:
            raise ValueError("Require finite positive counts, time steps and parameters")
        if not np.isfinite(self.delay_seconds) or self.delay_seconds<0:
            raise ValueError("Delay must be finite and nonnegative")
        if self.trigger not in {"ne","ref10","fixed"} or not 0<self.R_L<1:
            raise ValueError("Use trigger=ne/ref10/fixed and 0<R_L<1")
        p = trajectory(0,self.grid)
        if self.dt*max(p.lam.max(),p.mu.max())*(self.grid-1)>1+1e-12:
            raise ValueError("Transport CFL must not exceed one")
        tau = float(np.sum((1/p.lam+1/p.mu)*quadrature(self.grid)))
        if self.trigger=="ref10" and not (p.q**2<self.zeta and self.zeta*p.rho**2*np.exp(tau*self.nu)<1):
            raise ValueError("Ref10 nominal boundary energy conditions fail")


def prepare_gain(provider, profile):
    """Time the usable kernels separately from feedback/monitor matrix setup."""
    kernels, kernel_s = timed_kernel(provider,profile)
    start = time.perf_counter()
    gain = Gain(profile,kernels)
    matrix_s = time.perf_counter()-start
    return gain, dict(kernel_seconds=kernel_s,gain_setup_seconds=matrix_s,
                      wall_seconds=kernel_s+matrix_s)


def inter_event_statistics(events):
    online = [r for r in events if r["kind"]=="online_update"]
    times = np.array([0.]+[r["request_time"] for r in online])
    iet = np.diff(times)
    return dict(events_excluding_initialization=len(online),
        events_including_initialization=len(online)+sum(r["kind"]=="provider_initialization" for r in events),
        iet_min_s=float(iet.min()) if len(iet) else None,
        iet_mean_s=float(iet.mean()) if len(iet) else None,
        iet_count=len(iet),
        iet_convention="Consecutive request times including t0=0; terminal horizon remainder excluded",
        kernel_ACT_ms=float(1000*np.mean([r["kernel_seconds"] for r in online])) if online else None,
        kernel_ACT_calls=len(online))


def simulate(provider,cfg,initial=None):
    cfg.validate()
    tic = time.perf_counter()
    p0 = trajectory(0,cfg.grid,cfg.time_scale)
    state = initial_state(cfg.grid) if initial is None else np.array(initial,dtype=float,copy=True)
    if state.shape!=(2*cfg.grid,) or not np.isfinite(state).all():
        raise ValueError("State must contain two fields on the shared endpoint-inclusive nodes")
    calls = []
    if provider is None:
        gain = Gain(p0,np.zeros((4,cfg.grid,cfg.grid)))
    else:
        gain,cost = prepare_gain(provider,p0)
        calls.append(dict(request_time=0.,sample_time=0.,ready_time=0.,applied_time=0.,
            **cost,trigger_lhs=None,trigger_rhs=None,kind="provider_initialization",status="applied"))
    gain.enforce_boundaries(state.reshape(2,cfg.grid))
    profile_time, previous, monitor_cost = 0., 0., 0.
    pending = None
    keys = ["time","state_norm","u","v","control","monitor_lhs_before","monitor_rhs_before",
            "profile_time_before","profile_time","is_monitor","triggered","busy","applications"]
    history = {k:[] for k in keys}
    status,failure = "complete",None
    for index in range(math.ceil(cfg.horizon/cfg.monitor_period)+1):
        t = min(index*cfg.monitor_period,cfg.horizon)
        applications=0
        before=profile_time
        try:
            # A gain is applied at its exact ready time, even between monitor ticks.
            # Integrate with OLD gains up to that time; do not round the delay to dt.
            if pending is not None and pending[2]["ready_time"]<=t+1e-14:
                new_gain, frozen_time, event = pending
                ready = min(t,event["ready_time"])
                state = advance(previous,state,ready,gain,cfg.dt,cfg.time_scale)
                gain,profile_time = new_gain,frozen_time
                gain.enforce_boundaries(state.reshape(2,cfg.grid))
                event.update(applied_time=float(ready),status="applied")
                previous=ready
                pending=None
                applications=1
            if t>previous+1e-14:
                state = advance(previous,state,t,gain,cfg.dt,cfg.time_scale)
        except FloatingPointError as exc:
            status,failure="diverged",str(exc)
            break
        physical,control = gain.lift(state)
        lhs=rhs=0.
        idle = provider is not None and cfg.trigger!="fixed" and pending is None
        mtic=time.perf_counter()
        if idle:
            current=trajectory(t,cfg.grid,cfg.time_scale)
            if cfg.trigger=="ref10":
                lhs,energy=signed_energy_monitor(gain,physical,current,cfg.nu,cfg.zeta)
                rhs=cfg.nu*cfg.R_L*energy
            else:
                lhs,wn=monitor(gain,physical,current)
                rhs=cfg.nu*cfg.R_NO*wn
        monitor_cost+=time.perf_counter()-mtic
        triggered=idle and t<cfg.horizon-1e-12 and lhs>rhs
        if triggered:
            new_gain,cost=prepare_gain(provider,current)
            event=dict(request_time=float(t),sample_time=float(t),
                ready_time=float(t+cfg.delay_seconds),applied_time=None,**cost,
                trigger_lhs=float(lhs),trigger_rhs=float(rhs),trigger=cfg.trigger,
                kind="online_update",status="pending")
            calls.append(event)
            if cfg.delay_seconds==0:
                gain,profile_time=new_gain,t
                gain.enforce_boundaries(state.reshape(2,cfg.grid))
                event.update(applied_time=float(t),status="applied")
                applications+=1
                physical,control=gain.lift(state)
            else:
                pending=(new_gain,t,event)
        row=dict(time=float(t),state_norm=norm(physical),u=physical[0].copy(),v=physical[1].copy(),
            control=control,monitor_lhs_before=float(lhs),monitor_rhs_before=float(rhs),
            profile_time_before=before,profile_time=profile_time,is_monitor=int(idle),
            triggered=int(triggered),busy=int(pending is not None),applications=applications)
        for name in history:
            history[name].append(row[name])
        previous=t
        if t>=cfg.horizon-1e-12:
            break
    if pending is not None:
        pending[2]["status"]="pending_at_horizon" if status=="complete" else "pending_at_failure"
    history={k:np.asarray(v) for k,v in history.items()}
    tt,yy,uu=history["time"],history["state_norm"],history["control"]
    online=[r for r in calls if r["kind"]=="online_update"]
    settling=None
    if yy[0]>0 and yy[-1]<=.02*yy[0] and status=="complete":
        outside=np.flatnonzero(yy>.02*yy[0])
        settling=float(tt[outside[-1]+1]) if len(outside) else 0.
    summary=dict(status=status,failure=failure,actual_dt=cfg.dt,initial_norm=float(yy[0]),
        final_norm=float(yy[-1]),observed_final_time=float(tt[-1]),
        final_ratio=float(yy[-1]/max(yy[0],1e-300)),peak_ratio=float(yy.max()/max(yy[0],1e-300)),
        state_energy_integral=float(np.trapz(yy**2,tt)),control_energy_integral=float(np.trapz(uu**2,tt)),
        settling_time_2pct_observed_horizon=settling,online_requests=len(online),
        online_applications=sum(r["applied_time"] is not None for r in online),
        pending_requests=sum(r["applied_time"] is None for r in online),
        total_gain_evaluations_including_provider_initialization=len(calls),
        solver="nodal_nonconservative_upwind_SSPRK2",representation="physical_u_v_nodal_values",
        nodes=cfg.grid,dx=1/(cfg.grid-1),kernel_nodes=cfg.grid,spatial_interpolation=False,
        nominal_CFL=float(max(p0.lam.max(),p0.mu.max())*cfg.dt*(cfg.grid-1)),
        trigger=cfg.trigger,nu=cfg.nu,R_NO=cfg.R_NO,R_L=cfg.R_L,zeta=cfg.zeta,
        threshold_gain=cfg.nu*cfg.R_NO if cfg.trigger=="ne" else None,
        gain_wall_seconds_total=float(sum(r["wall_seconds"] for r in online)),
        gain_wall_ms_mean=float(1000*np.mean([r["wall_seconds"] for r in online])) if online else None,
        physical_computation_delay_seconds=cfg.delay_seconds,
        delay_policy="single flight, ignore triggers while busy; apply coefficients frozen at request time",
        initialization_policy="initial kernels available at t0; initialization not physically delayed",
        monitor_wall_seconds_total=monitor_cost,simulation_wall_seconds=time.perf_counter()-tic,
        **inter_event_statistics(calls))
    return dict(history=history,events=calls,summary=summary,config=asdict(cfg))


def save_result(out,result,extra=None):
    out.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(out/"trajectory.npz",x=np.linspace(0,1,result["config"]["grid"]),**result["history"])
    np.savez_compressed(out/"curve.npz",**{k:result["history"][k] for k in ["time","state_norm","control"]})
    save_csv(out/"events.csv",result["events"])
    save_json(out/"result.json",dict(config=result["config"],summary=result["summary"],metadata=extra or {}))
    rows=({k:result["history"][k][i] for k in result["history"] if k not in {"u","v"}}
          for i in range(len(result["history"]["time"])))
    save_csv(out/"trajectory.csv",rows)
