import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
from physics import sample_records,from_record,pack
from kernel_solver import solve_kernels


class TrajectoryDatasetTests(unittest.TestCase):
    def test_10000_common_random_times_and_fixed_coefficients(self):
        records = sample_records(10000,20261201)
        self.assertEqual(records,sample_records(10000,20261201))
        times = np.array([r["t"] for r in records])
        np.testing.assert_array_equal(times,np.random.default_rng(20261201).uniform(0,15,10000))
        self.assertEqual(len(np.unique(times)),10000)
        for r in records:
            self.assertEqual(r["lam"],[1.,0.,0.])
            self.assertEqual(r["mu"],[2.,0.,0.])
            self.assertEqual(r["q"],1.2)
            self.assertEqual(r["plus_perturb"],[0.,0.,0.])
            self.assertEqual(r["minus_perturb"],[0.,0.,0.])
        # Direct analytic expressions, evaluated at the same sampled time.
        for r in records[::1379]:
            p = from_record(r,17);t,x = r["t"],p.x
            np.testing.assert_allclose(p.plus,2+.3*x*np.exp(2*np.sin(t)**2),rtol=1e-13)
            np.testing.assert_allclose(p.minus,1+5/np.cosh((t-8)**2)**2+
                                       .6*np.cos(np.pi*t)+5/np.cosh(5*x)**2,rtol=1e-13)
        with self.assertRaises(ValueError):
            sample_records(20,1,scope="family")

    def test_parallel_dataset_has_disjoint_splits_and_matching_kernel_targets(self):
        root = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/"dataset"
            subprocess.run([sys.executable,str(root/"generate_data.py"),"--out",str(out),
                "--samples","20","--grid","9","--sensors","8","--workers","2"],
                cwd=root,check=True,timeout=90,stdout=subprocess.PIPE,text=True)
            meta = json.loads((out/"metadata.json").read_text())
            self.assertEqual(meta["scope"],"trajectory")
            self.assertFalse(meta["sampling"]["sigma_perturbations"])
            records = json.loads((out/"records.json").read_text())
            x,y = np.load(out/"inputs.npy"),np.load(out/"targets.npy")
            self.assertEqual(x.shape,(20,33));self.assertEqual(y.shape,(20,4,45))
            np.testing.assert_array_equal(x[:,:8],1.)
            np.testing.assert_array_equal(x[:,8:16],2.)
            np.testing.assert_array_equal(x[:,-1],np.float32(1.2))
            for i in [0,19]:
                expected = pack(solve_kernels(from_record(records[i],9))).astype("float32")
                np.testing.assert_array_equal(y[i],expected)
            with np.load(out/"splits.npz") as z:
                self.assertEqual([len(z[k]) for k in ["train","val","test"]],[16,2,2])
                np.testing.assert_array_equal(np.sort(np.r_[z["train"],z["val"],z["test"]]),np.arange(20))


if __name__=="__main__":
    unittest.main()
