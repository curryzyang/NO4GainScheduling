"""Common independent-test kernel errors, including x=1; no online exact solves."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np

from common import SCHEMA, new_directory, save_json, save_csv, sha256, provenance
from physics import from_record, pack, project_kernel_boundaries
from kernel_solver import solve_kernels


def error_metrics(predicted, reference):
    delta = predicted-reference
    rows = {}
    for i, name in enumerate(["uu", "uv", "vu", "vv"]):
        e = pack(delta)[i]
        r = pack(reference)[i]
        rows[f"{name}_mse"] = float(np.mean(e**2))
        rows[f"{name}_grid_max"] = float(np.max(np.abs(e)))
        rows[f"{name}_boundary_max"] = float(np.max(np.abs(delta[i, :, -1])))
        rows[f"{name}_relative_l2"] = float(np.linalg.norm(e)/max(np.linalg.norm(r), 1e-12))
    rows["mse"] = float(np.mean(pack(delta)**2))
    rows["grid_max"] = float(np.max(np.abs(pack(delta))))
    rows["boundary_max"] = float(np.max(np.abs(delta[:, :, -1])))
    rows["rmse"] = float(np.sqrt(rows["mse"]))
    rows["relative_l2"] = float(np.linalg.norm(pack(delta))/max(np.linalg.norm(pack(reference)),1e-12))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="data/mixed_40000")
    p.add_argument("--checkpoints", nargs="+", required=True)
    p.add_argument("--out", default="results/test_errors")
    p.add_argument("--device", default="cuda")
    p.add_argument("--grid", type=int, default=None, help="Optional refined reference grid")
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--limit", type=int, default=0, help="0 uses the full split")
    p.add_argument("--no-project-boundaries", action="store_true")
    args = p.parse_args()
    from model import Predictor
    data = Path(args.data)
    meta = json.loads((data/"metadata.json").read_text())
    if meta.get("schema") != SCHEMA:
        raise ValueError("Dataset schema mismatch")
    records = json.loads((data/"records.json").read_text())
    if sha256(data/"records.json") != meta["file_sha256"]["records.json"] or sha256(data/"splits.npz") != meta["file_sha256"]["splits.npz"]:
        raise ValueError("Dataset records or split checksum mismatch")
    ids = np.load(data/"splits.npz")[args.split]
    if args.limit > 0:
        ids = ids[:args.limit]
    n = args.grid or meta["grid"]
    models = [Predictor(f, n, args.device, False) for f in args.checkpoints]
    unique = {}
    for model in models:
        key = (model.bundle["training_run_id"],model.bundle["epoch"])
        if key in unique:
            print(f"Skipping duplicate training run/epoch: {model.checkpoint}",flush=True)
        else:
            unique[key] = model
    models = list(unique.values())
    if any(m.bundle["dataset_fingerprint"] != sha256(data/"metadata.json") for m in models):
        raise ValueError("Checkpoints must correspond to this exact dataset")
    out = new_directory(args.out)
    rows = []
    for j, i in enumerate(ids):
        profile = from_record(records[int(i)], n)
        reference = solve_kernels(profile)
        for model in models:
            raw = model.kernel(profile)
            predictions = [("raw",raw)]
            if not args.no_project_boundaries:
                predictions.append(("projected",project_kernel_boundaries(raw,profile)))
            for mode,prediction in predictions:
                rows.append(dict(checkpoint=model.checkpoint, checkpoint_sha256=model.fingerprint,
                                 epoch=model.bundle["epoch"], sample_id=int(i), grid=n,mode=mode,
                                 stratum=records[int(i)]["stratum"],
                                 speed_mode=records[int(i)]["speed_mode"],
                                 sigma_plus_family=records[int(i)]["sigma_plus"]["family"],
                                 sigma_minus_family=records[int(i)]["sigma_minus"]["family"],
                                 **error_metrics(prediction, reference)))
        if (j+1) % 10 == 0 or j+1 == len(ids):
            print(f"Evaluated {j+1}/{len(ids)} held-out profiles", flush=True)
    save_csv(out/"per_profile.csv", rows)
    aggregate = []
    for model in models:
        for mode in sorted({r["mode"] for r in rows}):
            subset = [r for r in rows if r["checkpoint_sha256"]==model.fingerprint and r["mode"]==mode]
            aggregate.append(dict(checkpoint=model.checkpoint, checkpoint_sha256=model.fingerprint,
                epoch=model.bundle["epoch"], profiles=len(subset), grid=n,mode=mode,
                grid_max=max(r["grid_max"] for r in subset),boundary_max=max(r["boundary_max"] for r in subset),
                mean_mse=float(np.mean([r["mse"] for r in subset])),
                mean_relative_l2=float(np.mean([r["relative_l2"] for r in subset])),
                p95_relative_l2=float(np.quantile([r["relative_l2"] for r in subset],.95)),
                p99_relative_l2=float(np.quantile([r["relative_l2"] for r in subset],.99)),
                median_profile_grid_max=float(np.median([r["grid_max"] for r in subset]))))
    save_csv(out/"summary.csv", aggregate)
    groups = []
    for key in sorted({(r["checkpoint_sha256"],r["mode"],r["sigma_plus_family"],r["sigma_minus_family"]) for r in rows}):
        subset = [r for r in rows if (r["checkpoint_sha256"],r["mode"],r["sigma_plus_family"],r["sigma_minus_family"])==key]
        groups.append(dict(checkpoint_sha256=key[0],mode=key[1],sigma_plus_family=key[2],sigma_minus_family=key[3],
            profiles=len(subset),mean_mse=float(np.mean([r["mse"] for r in subset])),
            grid_max=max(r["grid_max"] for r in subset),boundary_max=max(r["boundary_max"] for r in subset)))
    save_csv(out/"per_family_pair.csv",groups)
    strata=[]
    for key in sorted({(r["checkpoint_sha256"],r["mode"],r["stratum"],r["speed_mode"]) for r in rows}):
        subset=[r for r in rows if (r["checkpoint_sha256"],r["mode"],r["stratum"],r["speed_mode"])==key]
        errors=[r["relative_l2"] for r in subset]
        strata.append(dict(checkpoint_sha256=key[0],mode=key[1],stratum=key[2],speed_mode=key[3],
            profiles=len(subset),mean_mse=float(np.mean([r["mse"] for r in subset])),
            mean_relative_l2=float(np.mean(errors)),p95_relative_l2=float(np.quantile(errors,.95)),
            max_relative_l2=float(max(errors)),grid_max=max(r["grid_max"] for r in subset)))
    save_csv(out/"per_stratum.csv",strata)
    save_json(out/"evaluation.json", dict(provenance(args), dataset_fingerprint=sha256(data/"metadata.json"),
        projection="raw only" if args.no_project_boundaries else "raw and projected, separately", summary=aggregate,
        interpretation="Finite-profile finite-grid errors relative to a numerical kernel solver; not a continuous-domain uniform epsilon certificate. Refined grids also change reference discretization error."))


if __name__ == "__main__":
    main()
