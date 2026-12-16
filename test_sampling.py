"""Check family proportions, analytic resampling, envelopes and original coverage."""
import copy
from collections import Counter
import json
from pathlib import Path
import unittest
import numpy as np
from sampling import FAMILIES,WEIGHTS,SPEED_MODES,SPEED_FAMILIES,sample_records,evaluate_sigma,allocated_counts
from physics import from_record,features,sech2


def test_configuration():
    from sampling import load_sampling_config
    return load_sampling_config()


class SamplingTests(unittest.TestCase):
    def test_speed_augmentation_preserves_couplings_and_other_strata(self):
        config = copy.deepcopy(self.config)
        del config["speed_shapes"]
        original, _ = sample_records(1000, 123, config)
        augmented, splits = sample_records(1000, 123, self.config)
        seen = set()
        for before, after in zip(original, augmented):
            if after["stratum"] != "general":
                self.assertEqual(before, after)
                continue
            for key in ("sigma_plus", "sigma_minus", "rho", "q", "split"):
                self.assertEqual(before[key], after[key])
            for side in ("lambda", "mu"):
                seen.update(c["family"] for c in after[side].get("components", ()))
        self.assertEqual(seen, set(SPEED_FAMILIES))
        for ids in splits.values():
            general = [augmented[i] for i in ids if augmented[i]["stratum"] == "general"]
            self.assertEqual(Counter(r["speed_mode"] for r in general),
                             dict(zip(SPEED_MODES, allocated_counts(len(general), [.4, .1, .1, .4]))))

    @classmethod
    def setUpClass(cls):
        cls.config = test_configuration()
        cls.records,cls.splits = sample_records(40000,20261207,cls.config)

    def test_exact_mixture_and_general_family_proportions(self):
        self.assertEqual([len(v) for v in self.splits.values()],[32000,4000,4000])
        for split,ids in self.splits.items():
            strata=Counter(self.records[int(i)]["stratum"] for i in ids)
            self.assertEqual(strata,dict(zip(self.config["mixture"]["order"],
                                            allocated_counts(len(ids),self.config["mixture"]["weights"]))))
            general=[self.records[int(i)] for i in ids if self.records[int(i)]["stratum"]=="general"]
            for side in ["sigma_plus","sigma_minus"]:
                counts = Counter(r[side]["family"] for r in general)
                self.assertEqual(counts,dict(zip(FAMILIES,allocated_counts(len(general),WEIGHTS))))

    def test_target_speeds_and_difficult_pairs_are_represented(self):
        mix=self.config["mixture"]
        for split,ids in self.splits.items():
            target=[self.records[int(i)] for i in ids if self.records[int(i)]["stratum"]=="target"]
            self.assertEqual(sum(r["speed_mode"]=="exact" for r in target),
                             int(round(len(target)*mix["target_exact_speed_fraction"])))
            for r in target:
                for side in ["lambda","mu"]:
                    if r["speed_mode"]=="exact":
                        self.assertEqual(r[side],mix["target_speed"][side])
                    else:
                        for name,value in r[side].items():
                            lo,hi=mix["near_speed"][side][name]
                            self.assertTrue(lo<=value<=hi)
            lo,hi=mix["low_minus_offset"]
            self.assertGreaterEqual(sum(lo<=r["sigma_minus"]["offset"]<=hi for r in target),
                                    int(round(len(target)*mix["target_low_minus_fraction"])))
            hard=[self.records[int(i)] for i in ids if self.records[int(i)]["stratum"]=="hard"]
            pairs=Counter((r["sigma_plus"]["family"],r["sigma_minus"]["family"]) for r in hard)
            self.assertEqual(set(pairs),{tuple(p) for p,w in zip(mix["hard_pairs"],mix["hard_pair_weights"]) if w>0})

    def test_splits_disjoint_and_no_duplicate_functions(self):
        sets = [set(ids.tolist()) for ids in self.splits.values()]
        self.assertEqual(len(set.union(*sets)),40000)
        self.assertFalse(sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])
        fingerprints = []
        for r in self.records:
            r = {k:v for k,v in r.items() if k not in {"split","stratum","speed_mode"}}
            self.assertNotIn("time",r)
            fingerprints.append(json.dumps(r,sort_keys=True))
        self.assertEqual(len(set(fingerprints)),40000)

    def test_all_cross_family_combinations_present(self):
        pairs = {(r["sigma_plus"]["family"],r["sigma_minus"]["family"]) for r in self.records}
        self.assertEqual(len(pairs),25)

    def test_bounds_and_zero_phase(self):
        x = np.linspace(0,1,1001)
        for r in self.records[::20]:
            p = from_record(r,len(x))
            self.assertGreaterEqual(p.lam.min(),.5-1e-12)
            self.assertLessEqual(p.lam.max(),1.5+1e-12)
            self.assertGreaterEqual(p.mu.min(),1.5-1e-12)
            self.assertLessEqual(p.mu.max(),2.5+1e-12)
            self.assertEqual(p.q,1.2)
            for side,values in [("sigma_plus",p.plus),("sigma_minus",p.minus)]:
                lo,hi = self.config[side]["envelope"]
                self.assertGreaterEqual(values.min(),lo-1e-11)
                self.assertLessEqual(values.max(),hi+1e-11)
                if r[side]["family"]=="sinusoidal":
                    self.assertEqual(r[side]["phase"],0.)
                if r[side]["family"]=="polynomial":
                    self.assertLessEqual(max(map(abs,r[side]["higher_coefficients"])),
                                         .2*self.config[side]["original_spatial_change_max"])

    def test_analytic_sensor_resampling(self):
        for r in self.records[:20]:
            p = from_record(r,201)
            b = features(p,101)
            direct = features(from_record(r,101),101)
            np.testing.assert_array_equal(b,direct)

    def test_static_original_subfamilies_reproduce_original_sigmas(self):
        x = np.linspace(0,1,101)
        for t in [0.,2.,8.,15.,23.]:
            plus = dict(family="original",component="plus",offset=2.,span=.3*np.exp(2*np.sin(t)**2))
            minus = dict(family="original",component="minus",offset=1+5*sech2((t-8)**2)+.6*np.cos(np.pi*t),
                         span=5.,beta=5.,center=0.)
            np.testing.assert_allclose(evaluate_sigma(plus,x),2+.3*x*np.exp(2*np.sin(t)**2))
            np.testing.assert_allclose(evaluate_sigma(minus,x),minus["offset"]+5*sech2(5*x))

    def test_reproducibility(self):
        a,sa = sample_records(100,9,self.config)
        b,sb = sample_records(100,9,self.config)
        self.assertEqual(a,b)
        for k in sa:
            np.testing.assert_array_equal(sa[k],sb[k])


if __name__=="__main__":
    unittest.main(verbosity=2)
