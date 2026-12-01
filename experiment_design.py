import hashlib
import numpy as np
from kernel_solver import NumericalProvider,solve_kernels


def configure_study(args):
    """Validate the design before loading checkpoints or creating output."""
    if args.trials is None:
        args.trials = 300 if args.experiment=="initial-conditions" else 1
    if args.trials<1:
        raise ValueError("Require trials>=1")
    if args.experiment=="accuracy":
        if args.trials!=1 or args.initial_seed is not None:
            raise ValueError("Approximation accuracy study uses one fixed experimental initial condition; use initial-conditions for the separate 300-IC study")
        if len(args.checkpoints)<2:
            raise ValueError("Approximation accuracy study needs at least two checkpoints")
    elif args.experiment=="initial-conditions":
        if len(args.checkpoints)!=1:
            raise ValueError("The initial-conditions study compares Ref10, numerical NE and exactly one NO checkpoint")
    elif args.experiment=="baseline" and len(args.checkpoints)>1:
        raise ValueError("Baseline accepts at most one checkpoint")
    if args.cache_numerical_kernels and args.experiment!="initial-conditions":
        raise ValueError("Numerical caching is only for the independent initial-conditions study")


def study_methods(experiment,models):
    if experiment=="accuracy":
        return ["ne_numerical"]+[f"no_{i}_epoch_{m.bundle['epoch']}" for i,m in enumerate(models)]+["ref10_numerical"]
    if experiment=="initial-conditions":
        return ["ne_numerical","ref10_numerical","no"]
    return ["ne_numerical","ref10_numerical","open_loop"]+[
        f"no_{i}_epoch_{m.bundle['epoch']}" for i,m in enumerate(models)]


class CachedStudyNumericalProvider(NumericalProvider):
    """Reuse identical numerical kernels across ICs; no kernel-time benchmark."""
    name = "numerical_cached_across_initial_conditions"

    def __init__(self,cells=40):
        super().__init__(cells)
        self.cache = {}
        self.solves = 0
        self.lookups = 0

    def kernel(self,profile):
        profile.validate()
        fingerprint = hashlib.sha256()
        for a in [profile.x,profile.lam,profile.mu,profile.plus,profile.minus,
                  np.array([profile.q])]:
            fingerprint.update(np.asarray(a,dtype="<f8").tobytes())
        key = fingerprint.digest()
        self.lookups += 1
        if key not in self.cache:
            value = solve_kernels(profile)
            value.setflags(write=False)
            self.cache[key] = value
            self.solves += 1
        return self.cache[key]
