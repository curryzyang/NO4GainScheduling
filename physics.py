"""Shared nodal grid, analytic profiles and nonconservative upwind plant.

K[channel,xi,x], xi<=x; z=w+integral(Kw). No spatial interpolation is used.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


def sech2(z):
    e = np.exp(-2*np.abs(z))
    return 4*e/(1+e)**2


def online_couplings(t, x):
    return (2+.3*x*np.exp(2*np.sin(t)**2),
            1+5*sech2((t-8)**2)+.6*np.cos(np.pi*t)+5*sech2(5*x))


@dataclass
class Profile:
    x: np.ndarray
    lam: np.ndarray
    mu: np.ndarray
    plus: np.ndarray
    minus: np.ndarray
    q: float = 1.2
    rho: float = .3
    record: object = None

    def validate(self):
        n = len(self.x)
        if n < 3 or not np.allclose(self.x, np.linspace(0, 1, n)):
            raise ValueError("Use uniform endpoint-inclusive nodes on [0,1]")
        if any(a.shape != (n,) or not np.isfinite(a).all()
               for a in (self.lam, self.mu, self.plus, self.minus)):
            raise ValueError("Invalid coefficient arrays")
        if min(self.lam.min(), self.mu.min()) <= 0:
            raise ValueError("Transport speeds must be positive")
        if not np.isfinite([self.q,self.rho]).all() or abs(self.q)<1e-6 or abs(self.q*self.rho)>=1:
            raise ValueError("Require finite q,rho, q!=0 and |q*rho|<1")
        return self


def on_grid(record, x):
    """Evaluate the same analytic record directly on any set of coordinates."""
    x = np.asarray(x, dtype=float)
    if record["kind"] == "online_trajectory":
        t = record["time"]
        lam = 1+.3*np.sin(2*np.pi*x)
        mu = 2+.5*np.cos(np.pi*x)
        plus, minus = online_couplings(t, x)
    elif record["kind"] == "static_family":
        from sampling import evaluate_sigma, evaluate_speed
        lam = evaluate_speed(record["lambda"], x, "lambda")
        mu = evaluate_speed(record["mu"], x, "mu")
        plus = evaluate_sigma(record["sigma_plus"], x)
        minus = evaluate_sigma(record["sigma_minus"], x)
    else:
        raise ValueError("Unknown analytic coefficient record")
    return Profile(x,lam,mu,plus,minus,record["q"],record["rho"],record)


def from_record(record, n):
    return on_grid(record,np.linspace(0,1,n)).validate()


def trajectory(t, n=101, time_scale=1.):
    return from_record(dict(kind="online_trajectory",time=float(t*time_scale),q=1.2,rho=.3),n)


def features(profile, sensors=101):
    # Sensor values are analytic evaluations, never interpolated kernel values.
    if sensors != len(profile.x):
        if profile.record is None:
            raise ValueError("Resampling needs an analytic record")
        profile = from_record(profile.record,sensors)
    return np.concatenate([profile.lam,profile.mu,profile.plus,profile.minus,[profile.q]]).astype(np.float32)


def coordinates(n):
    xi,x = np.triu_indices(n)
    return np.stack([x/(n-1),xi/(n-1)],axis=-1).astype(np.float32)


def pack(k):
    i,j = np.triu_indices(k.shape[-1])
    return k[:,i,j]


def unpack(flat,n):
    if flat.shape != (4,n*(n+1)//2):
        raise ValueError("Expected four triangular kernels")
    result = np.zeros((4,n,n),dtype=float)
    i,j = np.triu_indices(n)
    result[:,i,j] = flat
    return result


def project_kernel_boundaries(k,profile):
    k = np.array(k,dtype=float,copy=True)
    i = np.arange(len(profile.x))
    k[1,i,i] = -profile.plus/(profile.lam+profile.mu)
    k[2,i,i] = profile.minus/(profile.lam+profile.mu)
    k[0,0,:] = profile.mu[0]/(profile.lam[0]*profile.q)*k[1,0,:]
    k[3,0,:] = profile.lam[0]*profile.q/profile.mu[0]*k[2,0,:]
    return k


def quadrature(n):
    weights = np.ones(n)/(n-1)
    weights[[0,-1]] *= .5
    return weights


def volterra_matrices(k):
    n = k.shape[-1]
    weights = np.tril(np.ones((n,n)))/(n-1)
    weights[:,0] *= .5
    weights[np.diag_indices(n)] *= .5
    weights[0,:] = 0.
    return k.reshape(2,2,n,n).transpose(0,1,3,2)*weights


class Gain:
    def __init__(self,profile,k):
        profile.validate()
        n = len(profile.x)
        if k.shape != (4,n,n) or not np.isfinite(k).all():
            raise ValueError("Invalid kernel/grid")
        self.profile = self.stored = profile
        self.k = np.asarray(k,dtype=float)
        self.n,self.dx = n,1/(n-1)
        self.integral = volterra_matrices(self.k)
        weights = quadrature(n)
        self.fu = weights*(profile.rho*self.k[0,:,-1]-self.k[2,:,-1])
        self.fv = weights*(profile.rho*self.k[1,:,-1]-self.k[3,:,-1])
        # Endpoint quadrature makes the inflow trace algebraically implicit.
        self.inflow_denominator = 1-self.fv[-1]
        if abs(self.inflow_denominator)<1e-8:
            raise FloatingPointError("Singular right-boundary feedback quadrature")
        self._weights_cache = {}

    def enforce_boundaries(self,w):
        w[0,0] = self.profile.q*w[1,0]
        w[1,-1] = (self.profile.rho*w[0,-1]+self.fu@w[0]+self.fv[:-1]@w[1,:-1])/self.inflow_denominator
        return w

    def lift(self,state):
        w = np.asarray(state).reshape(2,self.n)
        return w,float(self.fu@w[0]+self.fv@w[1])

    def transform(self,state):
        w = np.asarray(state).reshape(2,self.n)
        return w+np.einsum("abij,bj->ai",self.integral,w,optimize=False)

    def energy_weights(self,nu,a):
        key = (nu,a)
        if key not in self._weights_cache:
            phi = [np.r_[0.,np.cumsum(.5*(1/s[:-1]+1/s[1:])*self.dx)]
                   for s in (self.profile.lam,self.profile.mu)]
            self._weights_cache[key] = np.stack([np.exp(-nu*phi[0])/self.profile.lam,
                                                  a*np.exp(nu*phi[1])/self.profile.mu])
        return self._weights_cache[key]


def norm(state):
    w = np.asarray(state)
    return float(np.sqrt(np.sum(w*w*quadrature(w.shape[-1]))))


def monitor(gain,state,current):
    d = np.stack([(current.plus-gain.stored.plus)*state[1],
                  (current.minus-gain.stored.minus)*state[0]])
    return norm(gain.transform(d)),norm(state)


def signed_energy_monitor(gain,state,current,nu=1.2,a=1.5):
    d = np.stack([(current.plus-gain.stored.plus)*state[1],
                  (current.minus-gain.stored.minus)*state[0]])
    z,e = gain.transform(state),gain.transform(d)
    g = gain.energy_weights(nu,a)
    weights = quadrature(gain.n)
    return float(2*np.sum(g*z*e*weights)),float(np.sum(g*z*z*weights))


def initial_state(n=101):
    x = np.linspace(0,1,n)
    u = 3+10*np.exp(-20*(x-.3)**2)
    v = 3+10*(1-2*x)**2
    return np.concatenate([u,v])


def spatial_rhs(t,w,gain,time_scale=1.,profile_provider=None):
    """Discretize lambda*u_x and -mu*v_x directly, not conservative fluxes."""
    p = (trajectory(t,gain.n,time_scale) if profile_provider is None else profile_provider(t,gain.n))
    gain.enforce_boundaries(w)
    rhs = np.zeros_like(w)
    rhs[0,1:] = -p.lam[1:]*np.diff(w[0])/gain.dx+p.plus[1:]*w[1,1:]
    rhs[1,:-1] = p.mu[:-1]*np.diff(w[1])/gain.dx+p.minus[:-1]*w[0,:-1]
    return rhs


def advance(t,state,end,gain,dt,time_scale=1.,profile_provider=None):
    """First-order upwind in space, SSP-RK2 in time; fixed spatial speeds."""
    if dt<=0 or end<t or dt*max(gain.profile.lam.max(),gain.profile.mu.max())/gain.dx>1+1e-12:
        raise ValueError("Require positive dt and transport CFL<=1")
    w = np.asarray(state,dtype=float).reshape(2,gain.n).copy()
    gain.enforce_boundaries(w)
    while t<end-1e-14:
        h = min(dt,end-t)
        stage = w+h*spatial_rhs(t,w,gain,time_scale,profile_provider)
        gain.enforce_boundaries(stage)
        w = .5*w+.5*(stage+h*spatial_rhs(t+h,stage,gain,time_scale,profile_provider))
        gain.enforce_boundaries(w)
        if not np.isfinite(w).all() or np.max(np.abs(w))>1e12:
            raise FloatingPointError("State exceeded 1e12 or became nonfinite")
        t += h
    return w.reshape(-1)
