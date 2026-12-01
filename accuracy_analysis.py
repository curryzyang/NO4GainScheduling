from __future__ import annotations
import numpy as np


def compare_trajectories(result,reference):
    a,b = result["history"],reference["history"]
    if a["u"].shape[1:] != b["u"].shape[1:]:
        raise ValueError("Use the same physical cell grid for the paired trajectories")
    horizon = min(float(a["time"][-1]),float(b["time"][-1]))
    ids = b["time"] <= horizon+1e-12
    t = b["time"][ids]
    full = (result["summary"]["status"]==reference["summary"]["status"]=="complete"
            and abs(a["time"][-1]-b["time"][-1])<1e-10)
    metrics = dict(comparison_reference="ne_numerical",comparison_horizon_s=horizon,
                   comparison_is_full_horizon=full)
    if len(t)<2:
        return dict(metrics,state_trajectory_relative_L2=None,control_relative_L2=None)
    # Interpolation stays within the actual common observation interval.
    u = np.stack([np.interp(t,a["time"],a["u"][:,i]) for i in range(a["u"].shape[1])],axis=1)
    v = np.stack([np.interp(t,a["time"],a["v"][:,i]) for i in range(a["v"].shape[1])],axis=1)
    diff = np.mean((u-b["u"][ids])**2+(v-b["v"][ids])**2,axis=1)
    reference_energy = float(np.trapz(b["state_norm"][ids]**2,t))
    control = np.interp(t,a["time"],a["control"])
    control_reference_energy = float(np.trapz(b["control"][ids]**2,t))
    return dict(metrics,
        state_trajectory_relative_L2=float(np.sqrt(np.trapz(diff,t)/max(reference_energy,1e-300))),
        control_relative_L2=float(np.sqrt(np.trapz((control-b["control"][ids])**2,t)/
                                          max(control_reference_energy,1e-300))))
