from argparse import Namespace
from types import SimpleNamespace
import unittest
import numpy as np
from experiment_design import configure_study,study_methods,CachedStudyNumericalProvider
from kernel_solver import NumericalProvider
from physics import initial_state,trajectory
from simulation import SimulationConfig,simulate


def options(experiment,checkpoints,trials=None,initial_seed=None,cache=False):
    return Namespace(experiment=experiment,checkpoints=checkpoints,trials=trials,
                     initial_seed=initial_seed,cache_numerical_kernels=cache)


class ExperimentDesignTests(unittest.TestCase):
    def test_accuracy_is_one_fixed_initial_with_both_numerical_references(self):
        args = options("accuracy",["epoch1","best"])
        configure_study(args)
        self.assertEqual(args.trials,1)
        models = [SimpleNamespace(bundle=dict(epoch=1)),SimpleNamespace(bundle=dict(epoch=10))]
        self.assertEqual(study_methods("accuracy",models),["ne_numerical","no_0_epoch_1","no_1_epoch_10","ref10_numerical"])
        for kwargs in [dict(trials=300),dict(initial_seed=1234),dict(cache=True)]:
            with self.assertRaises(ValueError):
                configure_study(options("accuracy",["epoch1","best"],**kwargs))

    def test_random_initial_study_has_exactly_three_methods_and_one_NO(self):
        args = options("initial-conditions",["best"])
        configure_study(args)
        self.assertEqual(args.trials,300)
        self.assertEqual(study_methods("initial-conditions",[]),["ne_numerical","ref10_numerical","no"])
        for checkpoints in [[],["epoch1","best"]]:
            with self.assertRaises(ValueError):
                configure_study(options("initial-conditions",checkpoints))

    def test_numeric_cache_preserves_events_and_trajectories(self):
        cfg = SimulationConfig(grid=9,cells=10,horizon=.6,dt=.01,monitor_period=.01,R_NO=.2)
        cached = CachedStudyNumericalProvider(cfg.cells)
        initial = initial_state(cfg.cells,1234)
        a = simulate(NumericalProvider(cfg.cells),cfg,initial)
        b = simulate(cached,cfg,initial)
        for name in ["time","u","v","control","triggered"]:
            np.testing.assert_array_equal(a["history"][name],b["history"][name])
        before = cached.solves
        simulate(cached,cfg,initial)
        self.assertEqual(cached.solves,before)
        self.assertGreater(cached.lookups,cached.solves)
        p = trajectory(0.,9)
        cached.kernel(p)
        k = cached.kernel(p)
        self.assertFalse(k.flags.writeable)
        p.plus = p.plus+.01
        cached.kernel(p)
        self.assertEqual(cached.solves,before+1)


if __name__=="__main__":
    unittest.main()
