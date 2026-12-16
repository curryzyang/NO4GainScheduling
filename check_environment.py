"""Run on the server before training; exercise the actual CUDA kernels."""
from __future__ import annotations
import argparse
import platform
import subprocess
import sys
from pathlib import Path
from common import save_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="environment.json")
    p.add_argument("--allow-cpu", action="store_true")
    args = p.parse_args()
    import torch
    import numpy
    import scipy
    import matplotlib
    from model import DeepONet
    from common import SCHEMA
    report = dict(schema=SCHEMA,python=sys.version, platform=platform.platform(), torch=torch.__version__,
        numpy=numpy.__version__, scipy=scipy.__version__, matplotlib=matplotlib.__version__,
        cuda_runtime=torch.version.cuda,
        cuda_available=torch.cuda.is_available(), os_release=Path("/etc/os-release").read_text() if Path("/etc/os-release").exists() else None)
    if sys.version_info < (3, 10):
        raise RuntimeError("Server scripts target Python 3.10 or later")
    if not args.allow_cpu and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; install the cu128 wheel and an RTX5080-compatible NVIDIA driver")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        report.update(gpu=torch.cuda.get_device_name(0), capability=torch.cuda.get_device_capability(0),
                      compiled_architectures=torch.cuda.get_arch_list())
        try:
            report["nvidia_smi"] = subprocess.check_output(["nvidia-smi"], text=True, timeout=15)
        except (OSError, subprocess.SubprocessError) as e:
            report["nvidia_smi"] = str(e)
    model = DeepONet(sensors=8, width=16, latent=8).to(device)
    inputs = torch.randn(2, 33, device=device)
    coords = torch.rand(32, 2, device=device)
    loss = model(inputs, coords).square().mean()
    loss.backward()
    if device.type == "cuda":
        torch.cuda.synchronize()
    report["forward_backward_smoke"] = "PASS"
    report["default_model"]=DeepONet().size_summary()
    if report["default_model"]["trainable_parameters"]!=1095300:
        raise AssertionError("Default model parameter count must be 1,095,300")
    save_json(args.out, report)
    print(report, flush=True)


if __name__ == "__main__":
    main()
