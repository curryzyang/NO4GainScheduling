from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import time
import numpy as np

from common import save_json, save_csv, timed_gain, DEFAULT_NU, DEFAULT_R_NO
from physics import (Gain, trajectory, cell_profile, initial_state, monitor,
                     signed_energy_monitor, norm, advance)


@dataclass
class SimulationConfig:
    grid: int = 101
    horizon: float = 15.
    monitor_period: float = .01
    dt: float = .01
    cells: int = 40
    nu: float = DEFAULT_NU
    R_NO: float = DEFAULT_R_NO
    zeta: float = 1.5
    R_L: float = .5
    trigger: str = "ne"
    time_scale: float = 1.
    initial_seed: object = None

    def validate(self):
        vals = [self.horizon,self.monitor_period,self.dt,self.nu,self.R_NO,self.zeta,self.time_scale,self.R_L]
        if self.grid < 5 or self.cells < 5 or not np.isfinite(vals).all() or min(vals) <= 0:
            raise ValueError("Require finite positive counts, time steps, nu, R_NO and weights")
        if self.trigger not in {"ne","ref10"} or not 0 < self.R_L < 1:
            raise ValueError("Use trigger=ne/ref10 and 0<R_L<1 for the Ref10 reference")
        if self.trigger == "ref10" and not (1.2**2 < self.zeta and self.zeta*.3**2*np.exp(1.5*self.nu)<1):
            raise ValueError("Ref10 energy weights violate the nominal boundary conditions")
        if self.dt*2*self.cells > 1+1e-12:
            raise ValueError("Godunov CFL > 1 for speeds (1,2); require dt<=1/(2*cells)")


def simulate(provider, cfg, initial=None):
    cfg.validate()
    start_wall = time.perf_counter()
    p0 = trajectory(0,cfg.grid,cfg.time_scale)
    state = initial_state(cfg.cells,cfg.initial_seed) if initial is None else np.array(initial,dtype=float,copy=True)
    if state.shape != (2*cfg.cells,) or not np.isfinite(state).all():
        raise ValueError("Initial state must contain finite physical u/v cell averages")
    calls = []
    if provider is None:
        gain = Gain(p0,np.zeros((4,cfg.grid,cfg.grid)),cfg.cells)
    else:
        provider.cells = cfg.cells
        gain,cost = timed_gain(provider,p0)
        calls.append(dict(request_time=0.,sample_time=0.,applied_time=0.,wall_seconds=cost,
                          trigger_lhs=None,trigger_rhs=None,kind="provider_initialization"))
    profile_time = 0.
    history = {k:[] for k in ["time","state_norm","u","v","control","monitor_lhs_before",
        "monitor_rhs_before","profile_time_before","profile_time","is_monitor","triggered"]}
    status,failure = "complete",None
    monitor_cost = 0.
    previous = 0.
    for index in range(math.ceil(cfg.horizon/cfg.monitor_period)+1):
        t = min(index*cfg.monitor_period,cfg.horizon)
        if index:
            try:
                state = advance(previous,state,t,gain,cfg.dt,cfg.time_scale)
            except FloatingPointError as exc:
                status,failure = "diverged",str(exc)
                break
        physical,control = gain.lift(state)
        current = cell_profile(t,cfg.cells,cfg.time_scale)
        before = profile_time
        is_final = t >= cfg.horizon-1e-12
        is_monitor = abs(t-index*cfg.monitor_period)<1e-12
        tic = time.perf_counter()
        if provider is None:
            lhs,rhs = 0.,0.
        elif cfg.trigger == "ref10":
            lhs,energy = signed_energy_monitor(gain,physical,current,cfg.nu,cfg.zeta)
            rhs = cfg.nu*cfg.R_L*energy
        else:
            lhs,wn = monitor(gain,physical,current)
            rhs = cfg.nu*cfg.R_NO*wn
        monitor_cost += time.perf_counter()-tic
        triggered = provider is not None and is_monitor and not is_final and lhs > rhs
        if triggered:
            gain,cost = timed_gain(provider,trajectory(t,cfg.grid,cfg.time_scale))
            profile_time = t
            calls.append(dict(request_time=float(t),sample_time=float(t),applied_time=float(t),
                              wall_seconds=cost,trigger_lhs=lhs,trigger_rhs=rhs,
                              trigger=cfg.trigger,kind="online_update"))
            physical,control = gain.lift(state)
        row = dict(time=float(t),state_norm=norm(physical),u=physical[0].copy(),v=physical[1].copy(),
                   control=control,monitor_lhs_before=lhs,monitor_rhs_before=rhs,
                   profile_time_before=before,profile_time=profile_time,is_monitor=int(is_monitor),
                   triggered=int(triggered))
        for name in history:
            history[name].append(row[name])
        if is_final:
            break
        previous = t
    history = {k:np.asarray(v) for k,v in history.items()}
    tt,yy,uu = history["time"],history["state_norm"],history["control"]
    initial_norm = float(yy[0])
    denominator = max(initial_norm,1e-300)
    online = [e for e in calls if e["kind"] == "online_update"]
    settling = None
    if initial_norm > 0 and yy[-1] <= .02*initial_norm and status == "complete":
        outside = np.flatnonzero(yy > .02*initial_norm)
        settling = float(tt[outside[-1]+1]) if len(outside) else 0.
    summary = dict(status=status,failure=failure,actual_dt=cfg.dt,initial_norm=initial_norm,
        final_norm=float(yy[-1]),observed_final_time=float(tt[-1]),
        final_ratio=float(yy[-1]/denominator),peak_ratio=float(yy.max()/denominator),
        state_energy_integral=float(np.trapz(yy**2,tt)),
        control_energy_integral=float(np.trapz(uu**2,tt)),
        settling_time_2pct_observed_horizon=settling,
        online_requests=len(online),online_applications=len(online),
        total_gain_evaluations_including_provider_initialization=len(calls),
        solver="first_order_Godunov_finite_volume_Strang_local_source_exponential",
        representation="physical_u_v_cell_averages",cells=cfg.cells,dx=1/cfg.cells,
        nominal_CFL=2*cfg.dt*cfg.cells,trigger=cfg.trigger,nu=cfg.nu,R_NO=cfg.R_NO,
        threshold_gain=cfg.nu*cfg.R_NO if cfg.trigger=="ne" else None,
        gain_wall_seconds_total=float(sum(e["wall_seconds"] for e in online)),
        gain_wall_ms_mean=float(1000*np.mean([e["wall_seconds"] for e in online])) if online else None,
        physical_computation_delay_seconds=0.,monitor_wall_seconds_total=monitor_cost,
        simulation_wall_seconds=time.perf_counter()-start_wall)
    return dict(history=history,events=calls,summary=summary,config=asdict(cfg))


def save_result(out,result,extra=None):
    out.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(out/"trajectory.npz",**result["history"])
    save_csv(out/"events.csv",result["events"])
    save_json(out/"result.json",dict(config=result["config"],summary=result["summary"],metadata=extra or {}))
    rows = [{k:result["history"][k][i] for k in result["history"] if k not in {"u","v"}}
            for i in range(len(result["history"]["time"]))]
    save_csv(out/"trajectory.csv",rows)
