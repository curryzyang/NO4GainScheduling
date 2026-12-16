"""Real small-model pipeline, resume equivalence, plots and portable return check."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile
from common import new_directory,save_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",default="results/smoke")
    p.add_argument("--device",default="cuda")
    args=p.parse_args()
    import torch
    root=new_directory(args.out).resolve()
    data,run=root/"data",root/"run"
    options=["--data",str(data),"--batch-size","4","--queries","32","--width","16",
             "--branch-width","16","--latent","8","--checkpoint-epochs","1","2","4","--device",args.device]
    simulation=["--grid","11","--dt",".001","--horizon",".3","--error-profiles","3","--device",args.device]
    commands=[
        ["generate_data.py","--out",str(data),"--samples","40","--grid","11","--sensors","11","--workers","1"],
        ["train.py",*options,"--memory-check","3","--memory-report",str(root/"memory_check.json")],
        ["train.py",*options,"--out",str(run),"--epochs","1"],
        ["train.py",*options,"--out",str(run),"--epochs","4","--resume",str(run/"last.pt")],
        ["train.py",*options,"--out",str(root/"uninterrupted"),"--epochs","4"],
        ["evaluate.py","--data",str(data),"--checkpoints",str(run/"best.pt"),
         "--out",str(root/"evaluation"),"--device",args.device],
        ["run_experiments.py","main","--checkpoint",str(run/"best.pt"),"--out",str(root/"main"),*simulation],
        ["run_experiments.py","accuracy","--checkpoints",str(run/"epoch_0001.pt"),
         str(run/"epoch_0002.pt"),str(run/"epoch_0004.pt"),"--out",str(root/"accuracy"),*simulation],
        ["run_experiments.py","delay","--checkpoint",str(run/"best.pt"),"--main-results",str(root/"main"),
         "--out",str(root/"delay"),"--solver-delay",".0025","--no-delay",".0015",
         "--extra-delays",".01",".02","--device",args.device],
        ["benchmark.py","--checkpoint",str(run/"best.pt"),"--grid","11","--out",str(root/"timing"),
         "--repeats","3","--warmup","1","--device",args.device],
        ["plot_results.py","--results",str(root)],
        ["plot_training_functions.py","--data",str(data)]
    ]
    for index,cmd in enumerate(commands):
        print("Running:",sys.executable," ".join(cmd),flush=True)
        subprocess.run([sys.executable,"-B",*cmd],check=True,cwd=Path(__file__).parent)
        save_json(root/"status.json",dict(status="running",completed=index+1,total=len(commands)))
    a=torch.load(run/"last.pt",map_location="cpu",weights_only=True)
    b=torch.load(root/"uninterrupted/last.pt",map_location="cpu",weights_only=True)
    if not all(torch.equal(v,b["model_state"][k]) for k,v in a["model_state"].items()):
        raise AssertionError("Resume and uninterrupted training differ")
    table=json.loads((root/"main/Table1.json").read_text())
    if {r["internal_method"] for r in table["rows"]}!={"ne_numerical","ref10_numerical","no_best"}:
        raise AssertionError("Table I must contain three ETGS methods and exclude fixed gains")
    from model import DeepONet
    formal_size=DeepONet().size_summary()
    if formal_size["trainable_parameters"]!=1095300:
        raise AssertionError("Formal default parameter count changed")
    save_json(root/"default_model_summary.json",formal_size)
    for name in ["main","delay","accuracy"]:
        manifest=json.loads((root/name/"plot_manifest.json").read_text())
        for c in manifest["cases"]:
            for file in ["trajectory.npz","trajectory.csv","curve.npz","events.csv","result.json"]:
                if not (root/name/c["path"]/file).exists():
                    raise AssertionError("Missing return data: "+file)
    accuracy=json.loads((root/"accuracy/plot_manifest.json").read_text())
    for case in accuracy["cases"]:
        if case["role"]=="checkpoint" and not case["label"].startswith(r"$\epsilon="):
            raise AssertionError("Checkpoint legend must carry numeric kernel accuracy")
    for file in ["plot_results.py","common.py"]:
        shutil.copy2(Path(__file__).parent/file,root/file)
    archive=root/"return_smoke.zip"
    subprocess.run([sys.executable,"-B","export_results.py","--root",str(root),"--out",str(archive)],
                   check=True,cwd=Path(__file__).parent)
    moved=root.parent/(root.name+"_relocated")
    moved.mkdir(exist_ok=False)
    with zipfile.ZipFile(archive) as z:
        if any(name.endswith((".npy","trajectory.npz","trajectory.csv")) for name in z.namelist()):
            raise AssertionError("Default return must exclude raw training arrays and trajectories")
        if "main/no_best/best_profiles.npz" not in z.namelist():
            raise AssertionError("Best profile source missing from return archive")
        z.extractall(moved)
    subprocess.run([sys.executable,"-B",str(moved/"plot_results.py"),"--results",str(moved),
                    "--formats","png","pdf"],check=True)
    save_json(root/"status.json",dict(status="complete",completed=len(commands),resume_bitwise_identical=True,
        archive_relocation_replot="PASS",table_excludes_fixed_gains=True,
        interpretation="40 samples, 11 nodes, small network, 4 epochs and 0.3 s; NOT formal accuracy/timing"))


if __name__=="__main__":
    main()
