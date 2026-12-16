"""Independent checks for shared-grid quadrature, boundary algebra and PDE."""
from dataclasses import replace
import unittest
from unittest.mock import patch
import numpy as np
from scipy.integrate import quad
from physics import Profile,Gain,trajectory,quadrature,volterra_matrices,advance,spatial_rhs,norm,project_kernel_boundaries
from kernel_solver import solve_kernels
from simulation import SimulationConfig,simulate


class NumericalTests(unittest.TestCase):
    def test_shared_grid_and_volterra_quadrature(self):
        p = trajectory(0,101)
        k = np.zeros((4,101,101))
        i,j = np.triu_indices(101);k[:,i,j] = 1.
        gain = Gain(p,k)
        self.assertAlmostEqual(gain.dx,.01)
        np.testing.assert_array_equal(gain.profile.x,gain.stored.x)
        result = gain.transform(np.ones((2,101)))
        np.testing.assert_allclose(result,np.tile(1+2*p.x,(2,1)),rtol=1e-13)

    def test_feedback_boundary_implicit_endpoint(self):
        rng = np.random.default_rng(31)
        p = trajectory(0,101)
        k = np.triu(rng.normal(0,.1,(4,101,101)))
        gain = Gain(p,k)
        w = rng.normal(size=(2,101))
        gain.enforce_boundaries(w)
        _,control = gain.lift(w)
        self.assertAlmostEqual(w[0,0],p.q*w[1,0],places=12)
        self.assertAlmostEqual(w[1,-1],p.rho*w[0,-1]+control,places=12)

    def test_projection_keeps_raw_prediction_separate(self):
        p = trajectory(8,101)
        raw = np.zeros((4,101,101))
        projected = project_kernel_boundaries(raw,p)
        self.assertTrue(np.all(raw==0.))
        self.assertFalse(np.shares_memory(raw,projected))
        i = np.arange(101)
        np.testing.assert_allclose(projected[1,i,i],-p.plus/(p.lam+p.mu))
        np.testing.assert_allclose(projected[2,i,i],p.minus/(p.lam+p.mu))

    def test_variable_speed_kernel_boundary_data(self):
        p = trajectory(8,101)
        k = solve_kernels(p)
        ids = np.arange(101)
        np.testing.assert_allclose(k[1,ids,ids],-p.plus/(p.lam+p.mu),atol=1e-10)
        np.testing.assert_allclose(k[2,ids,ids],p.minus/(p.lam+p.mu),atol=1e-10)
        np.testing.assert_allclose(k[0,0,:],p.mu[0]/(p.lam[0]*p.q)*k[1,0,:],atol=1e-10)
        np.testing.assert_allclose(k[3,0,:],p.lam[0]*p.q/p.mu[0]*k[2,0,:],atol=1e-10)

    def test_constant_state_has_no_spurious_speed_derivative(self):
        p = trajectory(0,101)
        p = replace(p,plus=np.zeros(101),minus=np.zeros(101),q=1.,rho=.5,record=None)
        gain = Gain(p,np.zeros((4,101,101)))
        w = np.ones((2,101))
        rhs = spatial_rhs(0,w,gain,profile_provider=lambda t,n:p)
        np.testing.assert_allclose(rhs[0,1:],0.,atol=1e-13)
        # Exclude the boundary jump imposed by rho=.5 at the final node.
        np.testing.assert_allclose(rhs[1,:-2],0.,atol=1e-13)

    def test_variable_speed_manufactured_transport_converges(self):
        errors = []
        for n in [51,101,201]:
            x = np.linspace(0,1,n)
            lam = lambda s:1+.3*np.sin(2*np.pi*s)
            mu = lambda s:2+.5*np.cos(np.pi*s)
            tl = np.array([quad(lambda s:1/lam(s),0,float(a),epsabs=1e-11)[0] for a in x])
            tm = np.array([quad(lambda s:1/mu(s),0,float(a),epsabs=1e-11)[0] for a in x])
            rho = np.exp(-tl[-1]-tm[-1])
            p = Profile(x,lam(x),mu(x),np.zeros(n),np.zeros(n),1.,rho)
            gain = Gain(p,np.zeros((4,n,n)))
            initial = np.stack([np.exp(tl),np.exp(-tm)])
            duration = .2
            result = advance(0,initial.reshape(-1),duration,gain,.2/(n-1),
                             profile_provider=lambda t,count:p).reshape(2,n)
            exact = initial*np.exp(-duration)
            errors.append(norm(result-exact))
        self.assertLess(errors[1],.65*errors[0])
        self.assertLess(errors[2],.65*errors[1])

    def test_actual_cfl_and_inflow_checks(self):
        with self.assertRaises(ValueError):
            SimulationConfig(dt=.01).validate()
        SimulationConfig().validate()
        SimulationConfig(trigger="ref10").validate()

    def test_short_numerical_closed_loop(self):
        from kernel_solver import NumericalProvider
        result = simulate(NumericalProvider(),SimulationConfig(horizon=.05))
        self.assertEqual(result["summary"]["status"],"complete")
        self.assertFalse(result["summary"]["spatial_interpolation"])
        self.assertEqual(result["history"]["u"].shape,(501,101))
        np.testing.assert_allclose(result["history"]["time"],np.arange(501)*1e-4,atol=1e-14)
        for i,t in enumerate(result["history"]["time"]):
            self.assertAlmostEqual(result["history"]["u"][i,0],1.2*result["history"]["v"][i,0],places=12)
            self.assertAlmostEqual(result["history"]["v"][i,-1],.3*result["history"]["u"][i,-1]+result["history"]["control"][i],places=12)

    def test_monitor_runs_at_each_step_for_both_triggers(self):
        import simulation
        from kernel_solver import NumericalProvider
        # Include a shortened final step to check that no final observation is missed.
        for kind,monitor_name in [("ne","monitor"),("ref10","signed_energy_monitor")]:
            cfg = SimulationConfig(horizon=.00035,trigger=kind)
            with patch.object(simulation,"advance",wraps=simulation.advance) as advance_call, \
                 patch.object(simulation,monitor_name,wraps=getattr(simulation,monitor_name)) as monitor_call:
                result = simulate(NumericalProvider(),cfg)
            times = result["history"]["time"]
            np.testing.assert_allclose(times,[0.,.0001,.0002,.0003,.00035],atol=1e-14)
            self.assertEqual(monitor_call.call_count,len(times))
            self.assertEqual(advance_call.call_count,len(times)-1)
            for i,call in enumerate(advance_call.call_args_list):
                self.assertAlmostEqual(call.args[0],times[i],places=14)
                self.assertAlmostEqual(call.args[2],times[i+1],places=14)
                self.assertAlmostEqual(call.args[4],cfg.dt,places=14)


if __name__=="__main__":
    unittest.main(verbosity=2)
