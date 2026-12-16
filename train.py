"""Train Cartesian DeepONet, save checkpoints, CSV/JSON logs and exact resume."""
from __future__ import annotations

import argparse
import csv
import json
import os
import signal
import time
import uuid
from pathlib import Path
import numpy as np
import torch

from common import SCHEMA, save_json, sha256, provenance
from model import DeepONet, resolve_device, synchronize
from physics import coordinates


def atomic_checkpoint(path, bundle):
    temp = Path(str(path)+".tmp")
    torch.save(bundle, temp)
    os.replace(temp, path)


def normalization(model, x, y, indices):
    values = np.asarray(x[indices], dtype=np.float64)
    model.input_mean.copy_(torch.from_numpy(values.mean(0).astype("float32")))
    std = values.std(0)
    std[std < 1e-6] = 1.
    model.input_std.copy_(torch.from_numpy(std.astype("float32")))
    total = np.zeros(4)
    square = np.zeros(4)
    count = 0
    for idx in np.array_split(indices, max(1, len(indices)//32)):
        block = np.asarray(y[idx], dtype=np.float64)
        total += block.sum(axis=(0, 2))
        square += (block**2).sum(axis=(0, 2))
        count += block.shape[0]*block.shape[2]
    mean = total/count
    std = np.sqrt(np.maximum(square/count-mean**2, 1e-8))
    model.output_mean.copy_(torch.from_numpy(mean.astype("float32")))
    model.output_std.copy_(torch.from_numpy(std.astype("float32")))


@torch.inference_mode()
def validate(model, x, y, indices, coords, batch_size, device):
    model.eval()
    square = 0.
    count = 0
    max_error = 0.
    for start in range(0, len(indices), batch_size):
        ids = indices[start:start+batch_size]
        inputs = torch.from_numpy(np.array(x[ids])).to(device)
        targets = torch.from_numpy(np.array(y[ids])).to(device)
        error = model(inputs, coords)-targets
        square += error.square().sum().item()
        count += error.numel()
        max_error = max(max_error, error.abs().max().item())
    return square/count, max_error


def train_batch(model, optimizer, x, y, ids, coords, boundary_ids, query_count, rng, device):
    m = min(query_count, y.shape[-1])
    if m == y.shape[-1]:
        qi = np.arange(m)
    else:
        nb = min(m//4, len(boundary_ids))
        bi = rng.choice(boundary_ids, nb, replace=False)
        pool = np.setdiff1d(np.arange(y.shape[-1]), bi, assume_unique=True)
        qi = np.concatenate([bi, rng.choice(pool, m-nb, replace=False)])
    bx = torch.from_numpy(np.array(x[ids])).to(device)
    by = torch.from_numpy(np.array(y[ids][:, :, qi])).to(device)
    target = (by-model.output_mean[None, :, None])/model.output_std[None, :, None]
    optimizer.zero_grad(set_to_none=True)
    loss = (model.normalized(bx, coords[qi])-target).square().mean()
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite training loss")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 10.)
    optimizer.step()
    return loss.item()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="data/mixed_40000")
    p.add_argument("--out", default="runs/mixed_40000")
    p.add_argument("--epochs", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--queries", type=int, default=1024)
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--branch-width", type=int, default=512)
    p.add_argument("--latent", type=int, default=128)
    p.add_argument("--activation", choices=["tanh", "relu"], default="tanh")
    p.add_argument("--lr", type=float, default=.001)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--step-size", type=int, default=200)
    p.add_argument("--gamma", type=float, default=.5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--device", default="cuda")
    p.add_argument("--resume", type=Path)
    p.add_argument("--memory-check", metavar="TRAIN_BATCHES", type=int,
                   help="Short run using full training and validation batch shapes, without checkpoints")
    p.add_argument("--memory-report", type=Path, default=Path("runs/memory_check.json"))
    p.add_argument("--checkpoint-epochs", type=int, nargs="+", default=[1, 5, 10, 25, 50, 100, 250, 500, 1000, 1500, 2000])
    args = p.parse_args()
    if min(args.epochs, args.batch_size, args.queries, args.width, args.branch_width, args.latent, args.step_size, args.threads) < 1:
        p.error("Counts must be positive")
    if not (args.lr > 0 and 0 < args.gamma <= 1 and args.weight_decay >= 0):
        p.error("Invalid optimizer settings")
    if args.memory_check is not None and (args.memory_check < 1 or args.resume):
        p.error("Memory check needs a positive batch count and a fresh model")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    # Avoid TF32-dependent changes in the checkpoint-error comparison.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    device = resolve_device(args.device)
    data, out = Path(args.data), Path(args.out)
    meta = json.loads((data/"metadata.json").read_text())
    if meta.get("schema") != SCHEMA:
        raise ValueError("Generate fresh NE five-input data with generate_data.py first")
    for name, expected in meta["file_sha256"].items():
        if sha256(data/name) != expected:
            raise ValueError(f"Dataset checksum mismatch: {name}")
    data_hash = sha256(data/"metadata.json")
    x = np.load(data/"inputs.npy", mmap_mode="r")
    y = np.load(data/"targets.npy", mmap_mode="r")
    if x.shape != (meta["samples"],4*meta["sensors"]+1):
        raise ValueError("NE branch data must contain four sensor profiles and q only")
    if y.shape != (meta["samples"],4,meta["grid"]*(meta["grid"]+1)//2):
        raise ValueError("Target shape/coordinate packing mismatch")
    with np.load(data/"splits.npz") as split:
        train_ids, val_ids = split["train"], split["val"]
    model = DeepONet(meta["sensors"], args.width, args.latent, args.activation, args.branch_width)
    normalization(model, x, y, train_ids)
    if args.memory_check is not None and min(len(train_ids), len(val_ids)) < args.batch_size:
        p.error("Memory check requires full-sized training and validation batches")
    cuda_check = args.memory_check is not None and device.type == "cuda"
    if cuda_check:
        torch.cuda.reset_peak_memory_stats(device)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, args.step_size, args.gamma)
    rng = np.random.default_rng(args.seed)
    coords = torch.from_numpy(coordinates(meta["grid"])).to(device)
    ii, jj = np.triu_indices(meta["grid"])
    boundary_ids = np.flatnonzero((jj == meta["grid"]-1) | (ii == jj) | (ii == 0))
    if args.memory_check is not None:
        report = dict(schema=SCHEMA, dataset_fingerprint=data_hash, device=str(device),
                      model_config=model.config, batch_size=args.batch_size,
                      train_queries=min(args.queries, y.shape[-1]), validation_queries=y.shape[-1])
        if cuda_check:
            free, total = torch.cuda.mem_get_info(device)
            report.update(gpu=torch.cuda.get_device_name(device), free_bytes_before_batches=free,
                          device_total_bytes=total)
        losses = []
        try:
            model.train()
            for _ in range(args.memory_check):
                ids = rng.choice(train_ids, size=args.batch_size, replace=False)
                losses.append(train_batch(model, optimizer, x, y, ids, coords, boundary_ids,
                                          args.queries, rng, device))
            val_loss, val_error = validate(model, x, y, val_ids[:args.batch_size], coords,
                                           args.batch_size, device)
            synchronize(device)
            if not np.isfinite([val_loss, val_error]).all():
                raise FloatingPointError("Nonfinite validation error")
            report.update(status="pass", train_loss=losses, validation_mse=val_loss,
                          validation_grid_max=val_error)
        except (RuntimeError, FloatingPointError) as exc:
            report.update(status="failed", error=str(exc), train_loss=losses)
            raise
        finally:
            if cuda_check:
                report.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                              peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
            save_json(args.memory_report, report)
            print(json.dumps(report, indent=2), flush=True)
        return
    epoch0, best = 0, float("inf")
    training_run_id = uuid.uuid4().hex
    if args.resume:
        bundle = torch.load(args.resume, map_location="cpu", weights_only=True)
        if bundle.get("schema") != SCHEMA or bundle["dataset_fingerprint"] != data_hash:
            raise ValueError("Resume requires the identical dataset and schema")
        if bundle["model_config"] != model.config:
            raise ValueError("Resume model dimensions/activation differ")
        # Restoring the optimizer also restores its LR; reject hidden CLI changes.
        keys = ["batch_size", "queries", "lr", "weight_decay", "step_size", "gamma", "seed"]
        if any(bundle["training_config"][k] != vars(args)[k] for k in keys):
            raise ValueError("Resume requires identical optimizer/batch/query/seed options")
        model.load_state_dict(bundle["model_state"])
        training_run_id = bundle["training_run_id"]
        optimizer.load_state_dict(bundle["optimizer"])
        scheduler.load_state_dict(bundle["scheduler"])
        rng.bit_generator.state = bundle["numpy_rng"]
        torch.set_rng_state(bundle["torch_rng"])
        if device.type == "cuda" and bundle["cuda_rng"]:
            torch.cuda.set_rng_state_all(bundle["cuda_rng"])
        epoch0, best = bundle["epoch"], bundle["best_val"]
        out.mkdir(parents=True, exist_ok=True)
        # Resume only last.pt from this directory, preventing duplicate CSV epochs.
        if args.resume.resolve() != (out/"last.pt").resolve():
            raise ValueError("Use --resume <out>/last.pt with the same --out directory")
    else:
        out.mkdir(parents=True, exist_ok=False)
    if args.epochs <= epoch0:
        raise ValueError("--epochs is the total target and must exceed the resumed epoch")
    stop = [False]
    def request_stop(signum, frame):
        stop[0] = True
        print("Stop requested; saving a resumable checkpoint after this epoch.", flush=True)
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    save_json(out/"settings.json", dict(provenance(args), model_config=model.config,
               training_run_id=training_run_id,
               dataset_fingerprint=data_hash, parameter_count=sum(a.numel() for a in model.parameters()),
               loss="normalized per-kernel MSE; validation is physical raw-grid MSE",
               deployment="known boundary data projected by default in Predictor"))
    save_json(out/"model_summary.json", model.size_summary())
    print("Model:", model.size_summary(), flush=True)
    csv_path = out/"history.csv"
    fields = ["epoch", "train_normalized_mse", "val_mse", "val_grid_max", "lr", "epoch_seconds"]
    if args.resume and csv_path.exists():
        with open(csv_path, newline="") as f:
            old_rows = [r for r in csv.DictReader(f) if int(r["epoch"]) <= epoch0]
        if [int(r["epoch"]) for r in old_rows] != list(range(1, epoch0+1)):
            raise ValueError("Resume history must contain one row per completed epoch")
        # Recover a crash between CSV flush and checkpoint replacement.
        with open(str(csv_path)+".tmp", "w", newline="") as f:
            writer_csv = csv.DictWriter(f, fields)
            writer_csv.writeheader()
            writer_csv.writerows(old_rows)
        os.replace(str(csv_path)+".tmp", csv_path)
    with open(csv_path, "a", newline="") as f:
        log = csv.DictWriter(f, fields)
        if f.tell() == 0:
            log.writeheader()
        try:
            for epoch in range(epoch0+1, args.epochs+1):
                start = time.perf_counter()
                model.train()
                indices = rng.permutation(train_ids)
                total_loss, seen = 0., 0
                for start_i in range(0, len(indices), args.batch_size):
                    ids = indices[start_i:start_i+args.batch_size]
                    loss = train_batch(model, optimizer, x, y, ids, coords, boundary_ids,
                                       args.queries, rng, device)
                    total_loss += loss*len(ids)
                    seen += len(ids)
                val, max_error = validate(model, x, y, val_ids, coords, args.batch_size, device)
                lr = optimizer.param_groups[0]["lr"]
                scheduler.step()
                improved = val < best
                best = min(best, val)
                synchronize(device)
                row = dict(epoch=epoch, train_normalized_mse=total_loss/seen,
                           val_mse=val, val_grid_max=max_error, lr=lr,
                           epoch_seconds=time.perf_counter()-start)
                log.writerow(row)
                f.flush()
                bundle = dict(schema=SCHEMA, epoch=epoch, best_val=best, model_config=model.config,
                    training_run_id=training_run_id,
                    training_domain=dict(scope=meta["scope"], sampling=meta["sampling"], grid=meta["grid"], sensors=meta["sensors"]),
                    dataset_fingerprint=data_hash, model_state=model.state_dict(),
                    training_config={k: vars(args)[k] for k in ["batch_size", "queries", "lr", "weight_decay", "step_size", "gamma", "seed"]},
                    optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                    numpy_rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state_all() if device.type == "cuda" else [])
                atomic_checkpoint(out/"last.pt", bundle)
                if improved:
                    atomic_checkpoint(out/"best.pt", bundle)
                    atomic_checkpoint(out/"best_weights.pt", {k:bundle[k] for k in
                        ["schema","epoch","best_val","model_config","training_run_id",
                         "dataset_fingerprint","model_state","training_domain"]})
                if epoch in args.checkpoint_epochs:
                    atomic_checkpoint(out/f"epoch_{epoch:04d}.pt", bundle)
                save_json(out/"checkpoint_sizes.json", {
                    "units":"bytes", "files":{p.name:p.stat().st_size for p in sorted(out.glob("*.pt"))},
                    "note":"best_weights.pt excludes optimizer/RNG; best.pt and last.pt include training state"})
                status = dict(row, best_val=best, total_epochs=args.epochs,
                              status="stopped" if stop[0] else ("complete" if epoch == args.epochs else "running"))
                save_json(out/"status.json", status)
                print(f"Epoch {epoch}/{args.epochs}: train={total_loss/seen:.6g} "
                      f"val_MSE={val:.6g} grid_max={max_error:.6g} "
                      f"{row['epoch_seconds']:.2f}s", flush=True)
                if stop[0]:
                    break
        except BaseException as e:
            save_json(out/"failure.json", dict(error=repr(e), utc=provenance()["utc"]))
            raise


if __name__ == "__main__":
    main()
