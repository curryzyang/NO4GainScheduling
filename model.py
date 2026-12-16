"""NE five-input Cartesian DeepONet; physical (x,xi) trunk and four outputs.

This is a new architecture/schema. Archived DeepXDE weights are incompatible.
Steady-state deployment caches the fixed trunk, with cache setup reported apart.
"""
from __future__ import annotations

import time
from pathlib import Path
import numpy as np
import torch
from torch import nn

from common import SCHEMA, sha256, timed_gain
from physics import coordinates, features, unpack, Gain, project_kernel_boundaries


def mlp(widths, activation):
    layers = []
    for i, (a, b) in enumerate(zip(widths[:-1], widths[1:])):
        linear = nn.Linear(a, b)
        nn.init.xavier_normal_(linear.weight)
        nn.init.zeros_(linear.bias)
        layers.append(linear)
        if i < len(widths)-2:
            layers.append(nn.Tanh() if activation == "tanh" else nn.ReLU())
    return nn.Sequential(*layers)


class DeepONet(nn.Module):
    def __init__(self, sensors=101, width=256, latent=128, activation="tanh", branch_width=512):
        super().__init__()
        self.config = dict(sensors=sensors, width=width, latent=latent, activation=activation,
                           branch_width=branch_width)
        self.branch = mlp([4*sensors+1, branch_width, branch_width, branch_width, 4*latent], activation)
        self.trunk = mlp([2, width, width, latent], activation)
        self.bias = nn.Parameter(torch.zeros(4))
        self.register_buffer("input_mean", torch.zeros(4*sensors+1))
        self.register_buffer("input_std", torch.ones(4*sensors+1))
        self.register_buffer("output_mean", torch.zeros(4))
        self.register_buffer("output_std", torch.ones(4))

    def size_summary(self):
        """Actual tensor counts; storage excludes gradients/optimizer/activations."""
        parts = {name: sum(p.numel() for p in module.parameters())
                 for name, module in [("branch", self.branch), ("trunk", self.trunk)]}
        parts["output_bias"] = self.bias.numel()
        parameter_bytes = sum(p.numel()*p.element_size() for p in self.parameters())
        buffer_bytes = sum(p.numel()*p.element_size() for p in self.buffers())
        c = self.config
        return dict(trainable_parameters=sum(p.numel() for p in self.parameters() if p.requires_grad),
                    parameters_by_component=parts, parameter_storage_bytes=parameter_bytes,
                    parameter_storage_MB=parameter_bytes/1e6, parameter_storage_MiB=parameter_bytes/2**20,
                    normalization_buffer_bytes=buffer_bytes,
                    state_tensor_storage_bytes=parameter_bytes+buffer_bytes,
                    branch_layers=[4*c["sensors"]+1]+[c["branch_width"]]*3+[4*c["latent"]],
                    trunk_layers=[2,c["width"],c["width"],c["latent"]],
                    physical_speed_scale_normalization=False,
                    statistical_standardization="train-set input dimensions and four output channels")

    def trunk_features(self, coords):
        """Learned embedding: (x,xi) -> (2x-1,2xi-1) -> 2-width-width-latent MLP.

        The trunk is shared by all four kernels. There are no Fourier features,
        grid-index embeddings, or an x-dependent change of variables xi/x.
        """
        if coords.ndim != 2 or coords.shape[-1] != 2:
            raise ValueError("Trunk queries must have shape (points,2), ordered (x,xi)")
        return self.trunk(2*coords-1)

    def normalized(self, inputs, coords=None, trunk=None):
        if inputs.shape[-1] != 4*self.config["sensors"]+1:
            raise ValueError("NE branch input is four sampled profiles followed by q; rho is excluded")
        b = self.branch((inputs-self.input_mean)/self.input_std).reshape(-1, 4, self.config["latent"])
        if trunk is None:
            trunk = self.trunk_features(coords)
        return torch.einsum("bkp,mp->bkm", b, trunk) + self.bias[None, :, None]

    def forward(self, inputs, coords=None, trunk=None):
        y = self.normalized(inputs, coords, trunk)
        return y*self.output_std[None, :, None] + self.output_mean[None, :, None]


def resolve_device(name):
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; run check_environment.py or explicitly use --device cpu")
    return device


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class Predictor:
    name = "no"

    def __init__(self, checkpoint, n=101, device="cuda", project_boundaries=True):
        self.device = resolve_device(device)
        self.checkpoint = str(Path(checkpoint).resolve())
        self.fingerprint = sha256(checkpoint)
        start = time.perf_counter()
        bundle = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if bundle.get("schema") != SCHEMA:
            raise ValueError("Checkpoint schema mismatch: regenerate and train the NE five-input dataset")
        self.bundle = {k: bundle[k] for k in ["epoch", "best_val", "dataset_fingerprint", "model_config", "training_run_id"]}
        self.bundle["training_domain"] = bundle.get("training_domain", {})
        self.model = DeepONet(**bundle["model_config"]).to(self.device)
        self.model.load_state_dict(bundle["model_state"])
        self.model.eval()
        self.n = n
        self.project_boundaries = project_boundaries
        with torch.inference_mode():
            coords = torch.from_numpy(coordinates(n)).to(self.device)
            self.trunk = self.model.trunk_features(coords)
        synchronize(self.device)
        self.setup_s = time.perf_counter()-start

    @torch.inference_mode()
    def kernel(self, profile):
        """Return four CPU kernels without building feedback/Volterra matrices."""
        if len(profile.x) != self.n:
            raise ValueError("Predictor/grid mismatch")
        b = torch.from_numpy(features(profile, self.model.config["sensors"]))[None].to(self.device)
        flat = self.model(b, trunk=self.trunk)[0].cpu().numpy()
        k = unpack(flat, self.n)
        if self.project_boundaries:
            k = project_kernel_boundaries(k,profile)
        return k

    def __call__(self, profile):
        return Gain(profile, self.kernel(profile))

    def warmup(self, profile, repeats=10):
        for _ in range(repeats):
            self(profile)
        synchronize(self.device)

    def synchronize(self):
        synchronize(self.device)
