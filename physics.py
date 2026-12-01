from __future__ import annotations

from dataclasses import dataclass
import numpy as np


def sech2(z):
    e = np.exp(-2 * np.abs(z))
    return 4 * e / (1 + e) ** 2


@dataclass
class Profile:
    x: np.ndarray
    lam: np.ndarray
    mu: np.ndarray
    plus: np.ndarray
    minus: np.ndarray
    q: float = 1.2
    rho: float = 0.3
    record: object = None

    def validate(self):
        n = len(self.x)
        if n < 3 or not np.allclose(self.x, np.linspace(0, 1, n)):
            raise ValueError("Use a uniform endpoint-inclusive grid on [0,1], n>=3")
        arrays = (self.lam, self.mu, self.plus, self.minus)
        if any(a.shape != (n,) or not np.isfinite(a).all() for a in arrays):
            raise ValueError("Invalid coefficient profiles")
        if min(self.lam.min(), self.mu.min()) <= 0 or abs(self.q) < 1e-6:
            raise ValueError("Positive speeds and nonzero q required")
        if not np.isfinite([self.q, self.rho]).all() or abs(self.q*self.rho) >= 1:
            raise ValueError("Require finite q,rho and |q*rho|<1")
        return self


def base_record(t=0.):
    return dict(t=float(t), lam=[1., 0., 0.], mu=[2., 0., 0.],
                plus_perturb=[0., 0., 0.], minus_perturb=[0., 0., 0.], q=1.2, rho=.3)


def from_record(record, n):
    return on_grid(record, np.linspace(0., 1., n)).validate()


def on_grid(record, x):
    """Evaluate analytic profiles on kernel nodes or finite-volume cell centres."""
    n = len(x)
    basis = np.stack([np.ones(n), x, np.sin(np.pi*x)])
    t = record["t"]
    plus = 2 + .3*x*np.exp(2*np.sin(t)**2)
    minus = 1 + 5*sech2((t-8)**2) + .6*np.cos(np.pi*t) + 5*sech2(5*x)
    return Profile(x, np.asarray(record["lam"]) @ basis,
                   np.asarray(record["mu"]) @ basis,
                   plus + np.asarray(record["plus_perturb"]) @ basis,
                   minus + np.asarray(record["minus_perturb"]) @ basis,
                   record["q"], record["rho"], record)


def trajectory(t, n, time_scale=1.):
    return from_record(base_record(t*time_scale), n).validate()


def cell_profile(t, cells, time_scale=1.):
    return on_grid(base_record(t*time_scale), (np.arange(cells)+.5)/cells)


def sample_records(samples, seed, scope="trajectory", horizon=15.):
    """Freeze both original sigma profiles at one common random time per sample.

    Speeds and q are fixed at Ref10 values. Each sample evaluates the original
    analytic profiles without coefficient perturbations.
    """
    if scope != "trajectory":
        raise ValueError("Use scope=trajectory; coefficient perturbations are disabled")
    if samples < 1 or not np.isfinite(horizon) or horizon <= 0:
        raise ValueError("Require samples>=1 and a finite positive horizon")
    rng = np.random.default_rng(seed)
    return [base_record(t) for t in rng.uniform(0, horizon, size=samples)]


def features(profile, sensors):
    if profile.record is not None and len(profile.x) != sensors:
        profile = from_record(profile.record, sensors)
    x = np.linspace(0, 1, sensors)
    return np.concatenate([np.interp(x, profile.x, a)
                           for a in (profile.lam, profile.mu, profile.plus, profile.minus)]
                          + [np.array([profile.q])]).astype(np.float32)


def coordinates(n):
    """Queries (x,xi) in physical coordinates; storage uses k[channel,xi,x]."""
    xi, x = np.triu_indices(n)
    return np.stack([x/(n-1), xi/(n-1)], axis=-1).astype(np.float32)


def pack(k):
    n = k.shape[-1]
    i, j = np.triu_indices(n)
    return k[:, i, j]


def unpack(flat, n):
    if flat.shape != (4, n*(n+1)//2):
        raise ValueError("Expected four upper-triangle arrays")
    k = np.zeros((4, n, n), dtype=np.float64)
    i, j = np.triu_indices(n)
    k[:, i, j] = flat
    return k


def quadrature(n):
    weights = np.ones(n)/(n-1)
    weights[[0, -1]] *= .5
    return weights


def volterra_matrices(k):
    n = k.shape[-1]
    weights = np.tril(np.ones((n, n)))/(n-1)
    weights[:, 0] *= .5
    weights[np.diag_indices(n)] *= .5
    weights[0, :] = 0
    return k.reshape(2, 2, n, n).transpose(0, 1, 3, 2) * weights


class Gain:
    def __init__(self, profile, k, cells=40):
        n = len(profile.x)
        if k.shape != (4, n, n) or not np.isfinite(k).all():
            raise ValueError("Invalid kernel")
        self.profile, self.k = profile, np.asarray(k, dtype=np.float64)
        self.integral = volterra_matrices(self.k)
        self.cells = int(cells)
        self.centres = (np.arange(self.cells)+.5)/self.cells
        self.dx = 1/self.cells
        # Interpolate each kernel to (xi_j,x_i) on the cell-centre grid.
        x = self.centres
        lo = np.clip(np.searchsorted(profile.x, x)-1, 0, n-2)
        a = (x-profile.x[lo])/(profile.x[lo+1]-profile.x[lo])
        aa, bb = a[:, None], a[None, :]
        ki = ((1-aa)*(1-bb)*self.k[:, lo[:, None], lo[None, :]]
              + aa*(1-bb)*self.k[:, lo[:, None]+1, lo[None, :]]
              + (1-aa)*bb*self.k[:, lo[:, None], lo[None, :]+1]
              + aa*bb*self.k[:, lo[:, None]+1, lo[None, :]+1])
        same = (lo[:,None]==lo[None,:]) & (x[:,None]<=x[None,:])
        triangular = ((1-bb)*self.k[:,lo[:,None],lo[None,:]]
                      +(bb-aa)*self.k[:,lo[:,None],lo[None,:]+1]
                      +aa*self.k[:,lo[:,None]+1,lo[None,:]+1])
        ki[:,same] = triangular[:,same]
        # The diagonal lies on the triangular boundary; do not interpolate
        # through the zero-filled exterior of the kernel domain.
        ids = np.arange(self.cells)
        for c in range(4):
            ki[c, ids, ids] = np.interp(x, profile.x, np.diag(self.k[c]))
        weights = np.tril(np.ones((self.cells, self.cells)))*self.dx
        weights[ids, ids] *= .5
        self.fv_integral = ki.reshape(2, 2, self.cells, self.cells).transpose(0, 1, 3, 2)*weights
        boundary = np.array([np.interp(x, profile.x, self.k[c, :, -1]) for c in range(4)])
        self.fv_fu = self.dx*(profile.rho*boundary[0]-boundary[2])
        self.fv_fv = self.dx*(profile.rho*boundary[1]-boundary[3])
        self.stored = on_grid(profile.record, x) if profile.record is not None else Profile(
            x, *[np.interp(x, profile.x, f) for f in
                 (profile.lam, profile.mu, profile.plus, profile.minus)], profile.q, profile.rho)
        self._weights_cache = {}

    def transform(self, state):
        return state + np.einsum("abij,bj->ai", self.fv_integral, state, optimize=False)

    def lift(self, state):
        """Physical u/v cell averages; boundary traces are imposed as flux data."""
        w = np.asarray(state).reshape(2, self.cells)
        return w, float(self.fv_fu @ w[0]+self.fv_fv @ w[1])

    def energy_weights(self, nu, a):
        key = (nu, a)
        if key not in self._weights_cache:
            # Travel-time integrals on the analytic frozen speed profiles.
            p = self.profile
            dx = np.diff(p.x)
            phi = [np.r_[0., np.cumsum(.5*(1/s[:-1]+1/s[1:])*dx)] for s in (p.lam, p.mu)]
            self._weights_cache[key] = np.stack([
                np.exp(-nu*np.interp(self.centres,p.x,phi[0]))/self.stored.lam,
                a*np.exp(nu*np.interp(self.centres,p.x,phi[1]))/self.stored.mu])
        return self._weights_cache[key]


def norm(state):
    """L2 norm of the piecewise-constant physical finite-volume state."""
    return float(np.sqrt(np.sum(state**2)/state.shape[-1]))


def monitor(gain, state, current):
    d = np.stack([(current.plus-gain.stored.plus)*state[1],
                  (current.minus-gain.stored.minus)*state[0]])
    return norm(gain.transform(d)), norm(state)


def signed_energy_monitor(gain, state, current, nu=1.2, a=1.5):
    """Ref10 (44): 2<g T_j w, T_j D_j w> and V=<g T_j w,T_j w>."""
    d = np.stack([(current.plus-gain.stored.plus)*state[1],
                  (current.minus-gain.stored.minus)*state[0]])
    z, e = gain.transform(state), gain.transform(d)
    g = gain.energy_weights(nu, a)
    return float(2*np.sum(g*z*e)*gain.dx), float(np.sum(g*z*z)*gain.dx)


def initial_state(n, seed=None):
    """Exact cell averages of the declared smooth initial functions."""
    x = (np.arange(n)+.5)/n
    if seed is None:
        u = .1*np.sinc(3/(2*n))*np.sin(3*np.pi*x)
        v = -u
    else:
        rng = np.random.default_rng(seed)
        modes = np.sin(np.arange(1, 5)[:, None]*np.pi*x)*np.sinc(np.arange(1,5)[:,None]/(2*n))
        u, v = rng.normal(0, .05, (2, 4)) @ modes
    return np.concatenate([u, v])


def source_advance(t, w, h, time_scale=1.):
    """Midpoint-frozen exact local 2x2 exponential for the coupling source."""
    p = cell_profile(t+h/2, w.shape[-1], time_scale)
    product = p.plus*p.minus
    r = np.sqrt(np.abs(product))
    z = h*r
    positive = product >= 0
    c = np.where(positive, np.cosh(z), np.cos(z))
    b = np.empty_like(r)
    nonzero = r > 1e-14
    b[~nonzero] = h
    b[nonzero] = np.where(positive[nonzero], np.sinh(z[nonzero]), np.sin(z[nonzero]))/r[nonzero]
    return np.stack([c*w[0]+b*p.plus*w[1], c*w[1]+b*p.minus*w[0]])


def advance(t, state, end, gain, dt, time_scale=1.):
    """Godunov upwind fluxes and Strang coupling-source splitting.

    Transport uses piecewise-constant cell averages (first-order Godunov),
    not RK4. The source halves use local exact matrix exponentials with
    midpoint-frozen coefficients. Boundary inflows use the current physical
    state and the held kernel. Reject unsafe steps instead of hiding substeps.
    """
    p = gain.stored
    if not np.allclose(p.lam,p.lam[0]) or not np.allclose(p.mu,p.mu[0]):
        raise ValueError("This Godunov plant solver requires constant transport speeds")
    if dt*max(p.lam.max(),p.mu.max())/gain.dx > 1+1e-12:
        raise ValueError("Godunov CFL > 1: increase --cells spacing or decrease --dt")
    w = np.asarray(state).reshape(2,gain.cells).copy()
    while t < end-1e-14:
        h = min(dt, end-t)
        w = source_advance(t,w,h/2,time_scale)
        _, control = gain.lift(w)
        flux = np.empty((2,gain.cells+1))
        flux[0,0] = p.lam[0]*p.q*w[1,0]
        flux[0,1:] = p.lam[0]*w[0]
        flux[1,:-1] = -p.mu[0]*w[1]
        flux[1,-1] = -p.mu[0]*(p.rho*w[0,-1]+control)
        w = w-h/gain.dx*np.diff(flux,axis=1)
        w = source_advance(t+h/2,w,h/2,time_scale)
        if not np.isfinite(w).all() or np.max(np.abs(w)) > 1e12:
            raise FloatingPointError("Trajectory diverged beyond 1e12 or became nonfinite")
        t += h
    return w.reshape(-1)
