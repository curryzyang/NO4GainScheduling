from __future__ import annotations
import argparse
import ast
import csv
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np

from common import save_json,load_trigger_config,SCHEMA
from physics import (trajectory,from_record,base_record,Gain,norm,monitor,features,coordinates,
                     initial_state,pack,unpack,advance,cell_profile,signed_energy_monitor)
from kernel_solver import solve_kernels,residuals,NumericalProvider
from simulation import simulate,SimulationConfig
from accuracy_analysis import compare_trajectories


def main():
    p = argparse.ArgumentParser(description='Verify kernel conventions, numerical integration, and experiment interfaces.')
    p.add_argument("--out",default="validation.json")
    p.add_argument("--with-torch",action="store_true")
    args = p.parse_args()
    root = Path(__file__).resolve().parent
    checks = []
    for path in root.glob("*.py"):
        ast.parse(path.read_text(),filename=str(path))
    checks.append(dict(name="all_python_syntax",status="PASS"))
    cfg_file = load_trigger_config()
    assert cfg_file["schema"]==SCHEMA and cfg_file["trigger"]=="ne"
    assert cfg_file["threshold_gain"]==cfg_file["nu"]*cfg_file["R_NO"]
    checks.append(dict(name="NE_threshold_is_nu_times_R_NO_without_Ce_factor",status="PASS"))

    rec = base_record(3.)
    rec.update(lam=[1.,.08,.04],mu=[2.,-.1,.06])
    errors = []
    for n in [21,41,81]:
        prof = from_record(rec,n);k = solve_kernels(prof);ii = np.arange(n)
        assert np.max(np.abs(k[1,ii,ii]+prof.plus/(prof.lam+prof.mu)))<1e-12
        assert np.max(np.abs(k[2,ii,ii]-prof.minus/(prof.lam+prof.mu)))<1e-12
        assert np.max(np.abs(k[0,0]-prof.mu[0]/(prof.lam[0]*prof.q)*k[1,0]))<1e-12
        assert np.max(np.abs(k[3,0]-prof.lam[0]*prof.q/prof.mu[0]*k[2,0]))<1e-12
        errors.append(residuals(prof,k))
    assert errors[2]<errors[1]<errors[0] and errors[2]<.4*errors[0]
    checks.append(dict(name="variable_speed_flux_kernel_boundaries_and_PDE_refinement",status="PASS",rms=errors))

    a = from_record(base_record(2.),17)
    r = dict(a.record,rho=.2);b = from_record(r,17)
    assert features(a,8).shape==(33,)
    np.testing.assert_array_equal(features(a,8),features(b,8))
    np.testing.assert_array_equal(solve_kernels(a),solve_kernels(b))
    coords = coordinates(3)
    np.testing.assert_allclose(coords,[[0,0],[.5,0],[1,0],[.5,.5],[1,.5],[1,1]])
    assert coordinates(101).shape==(5151,2)
    assert np.all(coords[:,1]<=coords[:,0])
    fixture = np.zeros((4,3,3))
    for i in range(3):
        for j in range(i,3):
            fixture[:,i,j] = 100*j+i
    for c,(x,xi) in enumerate(coords):
        assert pack(fixture)[0,c]==100*round(x*2)+round(xi*2)
    np.testing.assert_array_equal(fixture,unpack(pack(fixture),3))
    checks.append(dict(name="five_input_rho_independence_and_physical_x_xi_packing",status="PASS"))

    cells,n = 40,101
    prof = trajectory(0,n);gain = Gain(prof,solve_kernels(prof),cells)
    state = initial_state(cells,17);w,control = gain.lift(state)
    assert abs(control-(gain.fv_fu@w[0]+gain.fv_fv@w[1]))<1e-12
    current = cell_profile(.7,cells)
    d = np.stack([(current.plus-gain.stored.plus)*w[1],(current.minus-gain.stored.minus)*w[0]])
    matrix = np.eye(2*cells)+gain.fv_integral.transpose(0,2,1,3).reshape(2*cells,2*cells)
    expected = matrix@d.reshape(-1)
    np.testing.assert_allclose(monitor(gain,w,current)[0],np.sqrt(np.sum(expected**2)/cells),rtol=1e-12)
    z,e = gain.transform(w),gain.transform(d)
    weights = gain.energy_weights(1.2,1.5)
    lhs,V = signed_energy_monitor(gain,w,current)
    assert abs(lhs-2*np.sum(weights*z*e)/cells)<1e-12
    assert abs(V-np.sum(weights*z*z)/cells)<1e-12
    assert monitor(gain,w,cell_profile(0,cells))[0]==0
    checks.append(dict(name="independent_matrix_NE_monitor_and_signed_Ref10_reference",status="PASS"))

    import physics as physical
    source = physical.source_advance
    transport_errors = []
    try:
        physical.source_advance = lambda t,w,h,time_scale=1.: w
        rec = base_record(0.);rec["rho"] = 0.
        for count,dt in [(40,.01),(80,.005)]:
            profile = from_record(rec,101);g = Gain(profile,np.zeros((4,101,101)),count)
            w0 = initial_state(count).reshape(2,count);w0[1] = 0.
            got = advance(0.,w0.reshape(-1),.1,g,dt).reshape(2,count)
            edges = np.linspace(0,1,count+1)
            left,right = np.maximum(0,edges[:-1]-.1),np.maximum(0,edges[1:]-.1)
            exact = .1*(np.cos(3*np.pi*left)-np.cos(3*np.pi*right))/(3*np.pi/count)
            transport_errors.append(float(np.sqrt(np.mean((got[0]-exact)**2))))
            assert np.max(np.abs(got[1]))<1e-14
    finally:
        physical.source_advance = source
    assert transport_errors[1]<.7*transport_errors[0]
    checks.append(dict(name="Godunov_manufactured_advection_refinement",status="PASS",errors=transport_errors))

    cfg = SimulationConfig(grid=15,cells=10,horizon=.605,monitor_period=.01,dt=.01,R_NO=.02)
    for trigger in ["ne","ref10"]:
        zero = simulate(NumericalProvider(),replace(cfg,trigger=trigger),np.zeros(20))
        assert zero["summary"]["online_requests"]==0 and np.all(zero["history"]["state_norm"]==0)
    result = simulate(NumericalProvider(),cfg)
    assert result["summary"]["online_requests"]>0
    kernels = {}
    for i,t in enumerate(result["history"]["time"]):
        before = float(result["history"]["profile_time_before"][i])
        if before not in kernels:
            p0 = trajectory(before,cfg.grid)
            kernels[before] = Gain(p0,solve_kernels(p0),cfg.cells)
        w = np.stack([result["history"]["u"][i],result["history"]["v"][i]])
        gain = kernels[before]
        pnow = cell_profile(t,cfg.cells)
        d = np.stack([(pnow.plus-gain.stored.plus)*w[1],(pnow.minus-gain.stored.minus)*w[0]])
        T = np.eye(2*cfg.cells)+gain.fv_integral.transpose(0,2,1,3).reshape(2*cfg.cells,2*cfg.cells)
        lhs = np.sqrt(np.sum((T@d.reshape(-1))**2)/cfg.cells)
        rhs = cfg.nu*cfg.R_NO*np.sqrt(np.sum(w**2)/cfg.cells)
        assert np.isclose(lhs,result["history"]["monitor_lhs_before"][i],rtol=1e-12,atol=1e-14)
        assert np.isclose(rhs,result["history"]["monitor_rhs_before"][i],rtol=1e-12,atol=1e-14)
        expected = bool(result["history"]["is_monitor"][i] and t<cfg.horizon-1e-12 and lhs>rhs)
        assert bool(result["history"]["triggered"][i])==expected
    for event in result["events"]:
        assert event["request_time"]==event["sample_time"]==event["applied_time"]
    assert not result["history"]["is_monitor"][-1] and result["history"]["time"][-1]==cfg.horizon
    doubled = simulate(NumericalProvider(),cfg,2*initial_state(cfg.cells))
    np.testing.assert_array_equal(result["history"]["triggered"],doubled["history"]["triggered"])
    np.testing.assert_allclose(2*result["history"]["u"],doubled["history"]["u"],rtol=1e-12,atol=1e-14)
    identical = compare_trajectories(result,result)
    assert identical["comparison_is_full_horizon"] and identical["state_trajectory_relative_L2"]==0
    try:
        replace(cfg,cells=100).validate()
    except ValueError:
        pass
    else:
        raise AssertionError("CFL-unsafe settings were accepted")
    checks.append(dict(name="strict_NE_event_decisions_zero_state_homogeneity_instant_updates_and_CFL",status="PASS",
                       requests=result["summary"]["online_requests"]))

    from test_event_statistics import IntervalStatisticsTests
    from test_experiment_design import ExperimentDesignTests
    from test_trajectory_dataset import TrajectoryDatasetTests
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(IntervalStatisticsTests)
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(ExperimentDesignTests))
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(TrajectoryDatasetTests))
    tested = unittest.TextTestRunner(verbosity=1).run(suite)
    assert tested.wasSuccessful()
    checks.append(dict(name="fixed_IC_accuracy_and_three_method_300_IC_statistics_and_exact_cache",
                       status="PASS",tests=tested.testsRun))

    torch_status = "NOT_RUN locally; use --with-torch in the server environment"
    if args.with_torch:
        import torch
        from model import DeepONet
        model = DeepONet(sensors=8,width=16,latent=8)
        inp = torch.randn(2,33)
        query = torch.from_numpy(coordinates(9))
        emb = model.trunk_features(query)
        assert emb.shape==(45,8)
        np.testing.assert_allclose((2*query.numpy()-1)[0],[-1,-1])
        assert model(inp,query).shape==(2,4,45)
        torch.testing.assert_close(model(inp,query),model(inp,trunk=emb))
        model(inp,query).square().mean().backward()
        def run(*command):
            subprocess.run([sys.executable,*map(str,command)],cwd=root,check=True,timeout=120)
        with tempfile.TemporaryDirectory(prefix="noetc-ne-server-smoke-") as tmp:
            tmp = Path(tmp);data,run1,run2 = tmp/"data",tmp/"run1",tmp/"run2"
            run("generate_data.py","--out",data,"--samples",20,"--grid",9,"--sensors",8,"--workers",1)
            options = ["--data",data,"--device","cpu","--width",16,"--latent",8,"--queries",16,
                       "--batch-size",4,"--checkpoint-epochs",1,2,3]
            run("train.py",*options,"--out",run1,"--epochs",2)
            run("train.py",*options,"--out",run1,"--epochs",3,"--resume",run1/"last.pt")
            run("train.py",*options,"--out",run2,"--epochs",3)
            a = torch.load(run1/"last.pt",weights_only=True)["model_state"]
            b = torch.load(run2/"last.pt",weights_only=True)["model_state"]
            assert all(torch.equal(a[k],b[k]) for k in a)
            with open(run1/"history.csv") as f:
                assert [int(r["epoch"]) for r in csv.DictReader(f)]==[1,2,3]
            run("evaluate.py","--data",data,"--checkpoints",run1/"epoch_0001.pt",run1/"last.pt",
                "--grid",13,"--device","cpu","--out",tmp/"evaluation")
            run("run_experiments.py","accuracy","--checkpoints",run1/"epoch_0001.pt",run1/"last.pt",
                "--grid",9,"--cells",10,"--horizon",.15,"--error-profiles",3,
                "--device","cpu","--out",tmp/"accuracy")
            run("plot_results.py","--results",tmp/"accuracy","--epochs",1,3)
            run("run_experiments.py","initial-conditions","--checkpoints",run1/"last.pt",
                "--trials",3,"--grid",9,"--cells",10,"--horizon",.15,"--device","cpu",
                "--cache-numerical-kernels","--out",tmp/"initial_conditions")
            run("plot_results.py","--results",tmp/"initial_conditions")
        torch_status = "PASS: five-input/trunk shapes, cached forward, backprop, data/train/exact resume/evaluation/Approximation accuracy study/plots"
    save_json(args.out,dict(numerical_checks=checks,torch_checks=torch_status,
        limitation="Numerical checks do not certify continuum stability or a deployed NO uniform error."))
    print(json.dumps(dict(numerical_checks=checks,torch_checks=torch_status),indent=2))


if __name__=="__main__":
    main()
