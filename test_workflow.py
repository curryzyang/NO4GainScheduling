"""Behavior checks for delay timing, fixed gains and the agreed architecture."""
import importlib.util
import unittest
from unittest.mock import patch
import numpy as np
import simulation
from physics import trajectory
from simulation import SimulationConfig,simulate,inter_event_statistics


class RecordingProvider:
    def __init__(self):
        self.samples=[]

    def kernel(self,p):
        self.samples.append(p.record["time"])
        k=np.zeros((4,len(p.x),len(p.x)))
        k[2]=np.triu(np.full((len(p.x),len(p.x)),.1+p.record["time"]))
        return k


def force_after_zero(gain,state,current):
    return (0.,1.) if current.record["time"]==0 else (1.,0.)


class DelayTests(unittest.TestCase):
    def test_exact_off_grid_application_busy_policy_and_frozen_sample(self):
        provider=RecordingProvider();segments=[]
        actual=simulation.advance
        def advance(*a,**k):
            segments.append((a[0],a[2],a[3].profile.record["time"]))
            return actual(*a,**k)
        cfg=SimulationConfig(grid=11,dt=.001,horizon=.0078,delay_seconds=.0025)
        with patch.object(simulation,"monitor",side_effect=force_after_zero),patch.object(simulation,"advance",side_effect=advance):
            r=simulate(provider,cfg)
        events=[e for e in r["events"] if e["kind"]=="online_update"]
        np.testing.assert_allclose([e["request_time"] for e in events],[.001,.004,.007],atol=1e-14)
        np.testing.assert_allclose([e["applied_time"] for e in events[:2]],[.0035,.0065],atol=1e-14)
        self.assertIsNone(events[-1]["applied_time"])
        self.assertEqual(r["summary"]["online_applications"],2)
        self.assertEqual(r["summary"]["pending_requests"],1)
        np.testing.assert_allclose(provider.samples,[0,.001,.004,.007],atol=1e-14)
        # Last piece before first application uses old gains; next uses request-time gains.
        self.assertTrue(any(abs(end-.0035)<1e-14 and frozen==0 for _,end,frozen in segments))
        self.assertTrue(any(abs(start-.0035)<1e-14 and abs(frozen-.001)<1e-14 for start,_,frozen in segments))
        self.assertEqual(r["summary"]["physical_computation_delay_seconds"],.0025)

    def test_fixed_gains_compute_once_and_control_changes(self):
        provider=RecordingProvider()
        cfg=SimulationConfig(grid=11,dt=.001,horizon=.008,trigger="fixed")
        with patch.object(simulation,"monitor",side_effect=AssertionError("Fixed gains cannot trigger")):
            r=simulate(provider,cfg)
        self.assertEqual(provider.samples,[0.])
        self.assertEqual(r["summary"]["online_requests"],0)
        np.testing.assert_array_equal(r["history"]["profile_time"],0.)
        self.assertGreater(np.ptp(r["history"]["control"]),0)
        self.assertFalse(np.array_equal(trajectory(0,11).minus,trajectory(.008,11).minus))

    def test_zero_delay_applies_at_request_and_no_pending(self):
        provider=RecordingProvider()
        with patch.object(simulation,"monitor",side_effect=force_after_zero):
            r=simulate(provider,SimulationConfig(grid=11,dt=.001,horizon=.004))
        events=[e for e in r["events"] if e["kind"]=="online_update"]
        self.assertTrue(events)
        self.assertTrue(all(e["request_time"]==e["applied_time"] for e in events))
        self.assertEqual(r["summary"]["pending_requests"],0)

    def test_event_counts_and_ACT_exclude_initialization(self):
        e=[dict(kind="provider_initialization",request_time=0,kernel_seconds=99),
           dict(kind="online_update",request_time=.2,kernel_seconds=.01),
           dict(kind="online_update",request_time=.5,kernel_seconds=.03)]
        s=inter_event_statistics(e)
        self.assertEqual(s["events_excluding_initialization"],2)
        self.assertEqual(s["events_including_initialization"],3)
        self.assertAlmostEqual(s["iet_min_s"],.2)
        self.assertAlmostEqual(s["iet_mean_s"],.25)
        self.assertAlmostEqual(s["kernel_ACT_ms"],20)


@unittest.skipIf(importlib.util.find_spec("torch") is None,"Requires PyTorch in the training environment")
class ModelTests(unittest.TestCase):
    def test_agreed_architecture_parameter_count_and_forward_backward(self):
        import torch
        from model import DeepONet
        torch.set_num_threads(1)
        m=DeepONet()
        layers=lambda module:[(p.in_features,p.out_features) for p in module if isinstance(p,torch.nn.Linear)]
        self.assertEqual(layers(m.branch),[(405,512),(512,512),(512,512),(512,512)])
        self.assertEqual(layers(m.trunk),[(2,256),(256,256),(256,128)])
        self.assertEqual(sum(p.numel() for p in m.parameters()),1095300)
        self.assertEqual(m.size_summary()["parameter_storage_bytes"],4381200)
        y=m(torch.randn(2,405),torch.rand(7,2))
        self.assertEqual(tuple(y.shape),(2,4,7))
        y.square().mean().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))

    def test_standardization_does_not_use_held_out_extreme_values(self):
        from model import DeepONet
        from train import normalization
        m=DeepONet(sensors=5,width=4,latent=2,branch_width=4)
        x=np.array([[1.]*21,[3.]*21,[1e9]*21],dtype=np.float32)
        y=np.array([np.full((4,3),2.),np.full((4,3),4.),np.full((4,3),1e9)],dtype=np.float32)
        normalization(m,x,y,np.array([0,1]))
        np.testing.assert_allclose(m.input_mean.numpy(),2.)
        np.testing.assert_allclose(m.input_std.numpy(),1.)
        np.testing.assert_allclose(m.output_mean.numpy(),3.)
        np.testing.assert_allclose(m.output_std.numpy(),1.)


if __name__=="__main__":
    unittest.main(verbosity=2)
