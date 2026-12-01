from types import SimpleNamespace
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve
from physics import Gain

def solve_pair(params, N_g):
    """Solve a coupled pair, stored with rows=xi and columns=x (upper triangle).

    mu(x) K_x - lam(xi) K_xi = a_1 K + a_2 L;
    mu(x) L_x + mu(xi) L_xi = b_1 K + b_2 L.
    Diagonal K=f; left edge L(x,0)=q*K(x,0).
    Four scalar kernels form a 2x2 matrix, solved as two coupled pairs.
    """
    Delta = 1 / (N_g - 1)
    numTot = int(N_g*(N_g + 1) / 2)

    # Map lower-triangular indices to global indices
    index_map = np.zeros((N_g, N_g))
    index_map[np.tril_indices(N_g)] = np.arange(1, numTot+1)
    index_map = np.transpose(index_map)

    dummy1 = np.tril(np.reshape(np.arange(1, (N_g**2)+1), (N_g, N_g))).transpose()
    glob_to_mat = dummy1[dummy1 > 0]
    glob_to_mat = np.array(sorted(glob_to_mat))

    indexes = np.kron(np.arange(1, (2*numTot)+1), np.ones(5)).reshape((2*numTot,5)).astype(int)
    indexes = indexes - 1
    weights = np.zeros((2*numTot, 5))
    RHS = np.zeros((2*numTot, 1))

    # Directional derivatives (characteristics)
    s_K_x, s_K_y = np.meshgrid(params.mu, -params.lam)
    s_L_x, s_L_y = np.meshgrid(params.mu, params.mu)

    s_K = np.sqrt(s_K_x**2 + s_K_y**2)
    s_L = np.sqrt(s_L_x**2 + s_L_y**2)

    # K: iterate over triangular region
    for indX in range(N_g):
        for indY in range(indX+1):
            glob_ind = int(index_map[indY, indX])
            if (indY == indX):
                # boundary condition on the diagonal
                weights[glob_ind-1, 0] = 1
                RHS[glob_ind-1] = params.f[indY]
            else:
                theta = np.arctan2(s_K_x[indY, indX], -s_K_y[indY, indX])
                if theta > np.pi / 4:
                    sigma = Delta / np.sin(theta)
                    d = sigma * np.cos(theta)
                    preFactor = (s_K[indY, indX] / sigma)
                    weights[glob_ind-1, 0] = preFactor
                    weights[glob_ind-1, 1] = -preFactor * d / Delta
                    indexes[glob_ind-1, 1] = int(index_map[indY + 1, indX - 1])-1
                    weights[glob_ind-1, 2] = -preFactor * (Delta - d) / Delta
                    indexes[glob_ind-1, 2] = int(index_map[indY, indX - 1])-1
                else:
                    sigma = Delta / np.cos(theta)
                    d = sigma * np.sin(theta)
                    preFactor = (s_K[indY, indX] / sigma)
                    weights[glob_ind-1, 0] = preFactor
                    weights[glob_ind-1, 1] = -preFactor * d / Delta
                    indexes[glob_ind-1, 1] = int(index_map[indY + 1, indX - 1])-1
                    weights[glob_ind-1, 2] = -preFactor * (Delta - d) / Delta
                    indexes[glob_ind-1, 2] = int(index_map[indY + 1, indX])-1

                # handle near-diagonal correction
                if indY == indX - 1:
                    if theta > np.pi / 4:
                        weights[glob_ind-1, 2] = weights[glob_ind-1, 2] + weights[glob_ind-1, 1]
                        weights[glob_ind-1, 0] = weights[glob_ind-1, 0] - weights[glob_ind-1, 1]
                        indexes[glob_ind-1, 1] = int(index_map[indY + 1, indX])-1
                    else:
                        weights[glob_ind-1, 2] = weights[glob_ind-1, 2] + weights[glob_ind-1, 1]
                        weights[glob_ind-1, 0] = weights[glob_ind-1, 0] - weights[glob_ind-1, 1]
                        indexes[glob_ind-1, 1] = int(index_map[indY, indX - 1])-1
    
    # L: iterate over triangular region
    for indX in range(N_g):
        for indY in range(indX + 1):
            glob_ind = int(index_map[indY, indX]) + numTot
            if indY == 0:
                # boundary condition on the bottom edge
                weights[glob_ind-1, 0] = -1
                weights[glob_ind-1, 1] = params.q
                indexes[glob_ind-1, 1] = glob_ind - numTot - 1
            else:
                theta = np.arctan2(s_L_y[indY, indX], s_L_x[indY, indX])
                if theta < np.pi / 4:
                    sigma = Delta / np.cos(theta)
                    d = sigma * np.sin(theta)
                    preFactor = (s_L[indY, indX] / sigma)
                    weights[glob_ind-1, 0] = preFactor
                    weights[glob_ind-1, 1] = -preFactor * (Delta - d) / Delta
                    indexes[glob_ind-1, 1] = int(index_map[indY, indX - 1]) + numTot - 1
                    weights[glob_ind-1, 2] = -preFactor * d / Delta
                    indexes[glob_ind-1, 2] = int(index_map[indY - 1, indX - 1]) + numTot - 1
                else:
                    sigma = Delta / np.sin(theta)
                    d = sigma * np.cos(theta)
                    preFactor = (s_L[indY, indX] / sigma)
                    weights[glob_ind-1, 0] = preFactor
                    weights[glob_ind-1, 1] = -preFactor * d / Delta
                    indexes[glob_ind-1, 1] = int(index_map[indY - 1, indX - 1]) + numTot - 1
                    weights[glob_ind-1, 2] = -preFactor * (Delta - d) / Delta
                    indexes[glob_ind-1, 2] = int(index_map[indY - 1, indX]) + numTot - 1

    # Source terms coupling K and L blocks
    for indX in range(N_g):
        for indY in range(indX+1):
            glob_ind = int(index_map[indY, indX])
            if indY != indX:
                weights[glob_ind-1, 3] = -params.a_1[indY, indX]
                weights[glob_ind-1, 4] = -params.a_2[indY, indX]
                indexes[glob_ind-1, 4] = glob_ind + numTot - 1

            if indY != 0:
                weights[glob_ind-1+numTot, 3] = -params.b_1[indY, indX]
                indexes[glob_ind-1+numTot, 3] = glob_ind - 1
                weights[glob_ind-1+numTot, 4] = -params.b_2[indY, indX]

    # Assemble sparse system and solve
    counter = 0
    A_coord_x = np.zeros(2*numTot * 5, dtype=int)
    A_coord_y = np.zeros(2*numTot * 5, dtype=int)
    A_vals = np.zeros(2*numTot * 5)
    b_coord_y = np.zeros(2*numTot, dtype=int)
    b_vals = np.zeros(2*numTot)

    for i in range(2*numTot):
        for j in range(5):
            A_coord_y[counter] = i
            A_coord_x[counter] = indexes[i, j]
            A_vals[counter] = weights[i, j]
            counter += 1
        b_coord_y[i] = i
        b_vals[i] = RHS[i][0]

    A = csr_matrix((A_vals, (A_coord_y, A_coord_x)), shape=(2*numTot, 2*numTot))
    b = csr_matrix((b_vals, (b_coord_y, np.zeros(2*numTot))), shape=(2*numTot, 1))

    x = spsolve(A, b)

    K = np.zeros((N_g, N_g))
    L = np.zeros((N_g, N_g))

    K_dummy = x[:numTot]
    L_dummy = x[numTot:2*numTot]

    K[np.tril_indices(N_g)] = K_dummy
    L[np.tril_indices(N_g)] = L_dummy
    K = K.transpose()
    L = L.transpose()

    return K, L

def solve_kernels(profile):
    """Solve two flux pairs (chi,p), then recover K=P Lambda^{-1}."""
    profile.validate()
    lam, mu, sp, sm = profile.lam, profile.mu, profile.plus, profile.minus
    n = len(profile.x)
    zero = np.zeros((n,n))
    def solve(s, o, a2, b1, b, h):
        par = SimpleNamespace(mu=s, lam=o, a_1=zero, b_2=zero,
            a_2=np.broadcast_to(a2[:,None], (n,n)),
            b_1=np.broadcast_to(b1[:,None], (n,n)), q=b, f=h)
        return solve_pair(par,n)
    chi1,p1 = solve(lam,mu,mu*sp/lam,lam*sm/mu,-1/profile.q,mu*sp/(lam+mu))
    chi2,p2 = solve(mu,lam,-lam*sm/mu,-mu*sp/lam,-profile.q,lam*sm/(lam+mu))
    return np.stack([p1/lam[:,None],-chi1/mu[:,None],
                     chi2/lam[:,None],-p2/mu[:,None]])


class NumericalProvider:
    name = "numerical"
    def __init__(self, cells=40):
        self.cells = cells
    def kernel(self, profile):
        return solve_kernels(profile)

    def __call__(self, profile):
        return Gain(profile, self.kernel(profile),self.cells)


def residuals(profile,k):
    """Interior finite-difference PDE residual; exclude stencil boundary layers."""
    n=len(profile.x);dx=1/(n-1)
    deriv_x=np.gradient(k,dx,axis=2)
    kl=k.copy()
    kl[[0,2]]*=profile.lam[None,:,None]
    kl[[1,3]]*=-profile.mu[None,:,None]
    deriv_xi=np.gradient(kl,dx,axis=1)
    signs=np.stack([profile.lam,profile.lam,-profile.mu,-profile.mu])[:,None,:]
    source=np.stack([k[1]*profile.minus[:,None],k[0]*profile.plus[:,None],
                     k[3]*profile.minus[:,None],k[2]*profile.plus[:,None]])
    r=signs*deriv_x+deriv_xi+source
    ii,jj=np.indices((n,n));mask=(ii>=2)&(jj-ii>=3)&(jj<n-2)
    return float(np.sqrt(np.mean(r[:,mask]**2)))
