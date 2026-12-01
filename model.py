from __future__ import annotations

import time
from pathlib import Path
import numpy as np
import torch
from torch import nn

from common import SCHEMA, sha256, timed_gain
from physics import coordinates, features, unpack, Gain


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
    def __init__(self, sensors=100, width=256, latent=128, activation="tanh"):
        super().__init__()
        self.config = dict(sensors=sensors, width=width, latent=latent, activation=activation)
        self.branch = mlp([4*sensors+1, width, width, 4*latent], activation)
        self.trunk = mlp([2, width, width, latent], activation)
        self.bias = nn.Parameter(torch.zeros(4))
        self.register_buffer("input_mean", torch.zeros(4*sensors+1))
        self.register_buffer("input_std", torch.ones(4*sensors+1))
        self.register_buffer("output_mean", torch.zeros(4))
        self.register_buffer("output_std", torch.ones(4))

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

    def __init__(self, checkpoint, n=101, device="cuda", project_boundaries=True, cells=40):
        self.cells = cells
        self.device = resolve_device(device)
        self.checkpoint = str(Path(checkpoint).resolve())
        self.fingerprint = sha256(checkpoint)
        start = time.perf_counter()
        bundle = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if bundle.get("schema") != SCHEMA:
            raise ValueError("Checkpoint schema does not match the five-input kernel model")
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
            # Known incoming data are available from the coefficient profiles.
            i = np.arange(self.n)
            k[1, i, i] = -profile.plus/(profile.lam+profile.mu)
            k[2, i, i] = profile.minus/(profile.lam+profile.mu)
            k[0, 0, :] = profile.mu[0]/(profile.lam[0]*profile.q)*k[1, 0, :]
            k[3, 0, :] = profile.lam[0]*profile.q/profile.mu[0]*k[2, 0, :]
        return k

    def __call__(self, profile):
        return Gain(profile, self.kernel(profile),self.cells)

    def warmup(self, profile, repeats=10):
        for _ in range(repeats):
            self(profile)
        synchronize(self.device)

    def synchronize(self):
        synchronize(self.device)
