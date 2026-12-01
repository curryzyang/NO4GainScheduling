from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np

from common import SCHEMA, new_directory, save_json, save_csv, sha256, provenance
from physics import from_record, pack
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
    return rows


def main():
    p = argparse.ArgumentParser(description='Evaluate kernel approximation errors on a dataset split.')
    p.add_argument("--data", default="data/trajectory_10000")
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
    models = [Predictor(f, n, args.device, not args.no_project_boundaries) for f in args.checkpoints]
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
            rows.append(dict(checkpoint=model.checkpoint, checkpoint_sha256=model.fingerprint,
                             epoch=model.bundle["epoch"], sample_id=int(i), grid=n,
                             **error_metrics(model(profile).k, reference)))
        if (j+1) % 10 == 0 or j+1 == len(ids):
            print(f"Evaluated {j+1}/{len(ids)} held-out profiles", flush=True)
    save_csv(out/"per_profile.csv", rows)
    aggregate = []
    for model in models:
        subset = [r for r in rows if r["checkpoint_sha256"] == model.fingerprint]
        aggregate.append(dict(checkpoint=model.checkpoint, checkpoint_sha256=model.fingerprint,
            epoch=model.bundle["epoch"], profiles=len(subset), grid=n,
            grid_max=max(r["grid_max"] for r in subset),
            boundary_max=max(r["boundary_max"] for r in subset),
            mean_mse=float(np.mean([r["mse"] for r in subset])),
            median_profile_grid_max=float(np.median([r["grid_max"] for r in subset]))))
    save_csv(out/"summary.csv", aggregate)
    save_json(out/"evaluation.json", dict(provenance(args), dataset_fingerprint=sha256(data/"metadata.json"),
        projection=not args.no_project_boundaries, summary=aggregate,
        interpretation="Finite-profile finite-grid errors relative to a numerical kernel solver; not a continuous-domain uniform epsilon certificate. Refined grids also change reference discretization error."))


if __name__ == "__main__":
    main()
