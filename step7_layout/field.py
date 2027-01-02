"""A faster way to the same electric field: conjugate gradients with a better first guess of the inverse.  The answer still has to meet the same tolerance."""
import numpy as np, scipy.fft as F; from scipy.sparse.linalg import cg, LinearOperator
class Even:
    """answer for the same box with one even conductivity and an even reaction at the electrode: cosine transform across, exact along the growth direction"""
    def __init__(s, nx, ny, nz, g):
        s.n = nx, ny, nz; s.g = g; a = 2 - 2 * np.cos(np.pi * np.arange(nx) / nx); b = 2 - 2 * np.cos(np.pi * np.arange(ny) / ny); s.lam = (a[:, None] + b[None]).ravel(); s.gb = None
    def factor(s, gb):
        if s.gb is not None and abs(gb / s.gb - 1) < .2: return
        s.gb = gb; n = s.n[2]; D = np.repeat(s.lam[:, None] + 2, n, 1) * s.g; D[:, 0] += gb - s.g; D[:, -1] -= s.g; I = np.zeros((len(D), n, n)); i = np.arange(n); I[:, i, i] = D; I[:, i[1:], i[:-1]] = -s.g; I[:, i[:-1], i[1:]] = -s.g; s.I = np.linalg.inv(I).astype('f4')
    def __call__(s, r):
        nx, ny, nz = s.n; q = F.dctn(r.reshape(s.n).astype('f4'), axes=(0, 1), norm='ortho'); q = np.matmul(s.I, q.reshape(nx * ny, nz, 1)); return F.idctn(q.reshape(s.n), axes=(0, 1), norm='ortho').ravel().astype('f8')
def use(N, f):
    """let the field f be solved this way"""
    e = Even(f.nx, f.ny, f.nz, -np.median(f.A.data[f.A.data < 0])); d0 = f.A.diagonal()
    def linear(A, r):
        e.factor(max(float(np.median((A.diagonal() - d0)[f.bot])), 1e-3 * e.g)); D = A.diagonal(); M = LinearOperator(A.shape, e); x, info = cg(A, r, rtol=1e-2, maxiter=2000, M=M, callback=lambda _: count.__setitem__(0, count[0] + 1)); count[1] += 1
        if info: raise N.NoField('linear solver: %d' % info)
        return x
    N.linear = linear
count = [0, 0]
