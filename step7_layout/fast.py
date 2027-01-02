"""Faster solution of the electric field: the same equations and tolerance as net_dendrite.linear, but the conjugate gradients start from the exact solution of uniform LLZO (separable, solved by three small matrix products) instead of the diagonal"""
import numpy as np, scipy.sparse as sp; from scipy.sparse.linalg import LinearOperator, cg
def install(N):
    state = {}
    def linear(A, r):
        n = round(len(r)**(1 / 3)); D = A.diagonal()
        if n**3 != len(r): return N._linear(A, r)
        if 'Q' not in state:
            off = -A.diagonal(1)[:-1].reshape(-1)[:]; g = float(np.median(off[off > 0])); L = np.diag(np.r_[1, np.full(n - 2, 2.), 1]) - np.eye(n, k=1) - np.eye(n, k=-1); s = np.asarray(A.sum(1)).ravel().reshape(n, n, n)[:, :, 0]; Z = L * g; Z[0, 0] += np.median(s); a, Q = np.linalg.eigh(L * g); b, R = np.linalg.eigh(Z); state.update(Q=Q, R=R, e=1 / (a[:, None, None] + a[None, :, None] + b[None, None, :]))
        Q, R, e = state['Q'], state['R'], state['e']
        extra = np.maximum(np.asarray(A.sum(1)).ravel(), 0); extra = extra.reshape(n, n, n).copy(); extra[:, :, 0] = 0; w = 1 / np.sqrt(1 + extra.ravel() / D)                  # cells that hold a crack
        def M(v):
            v = (w * v).reshape(n, n, n); v = np.tensordot(Q.T, v, 1); v = np.matmul(Q.T, v); v = np.matmul(v, R) * e; v = np.matmul(v, R.T); v = np.matmul(Q, v); return w * np.tensordot(Q, v, 1).ravel()
        it = [0]; x, info = cg(A, r, rtol=1e-2, maxiter=20000, M=LinearOperator(A.shape, M, dtype=float), callback=lambda q: it.__setitem__(0, it[0] + 1)); state['n'] = state.get('n', 0) + it[0]; state['k'] = state.get('k', 0) + 1
        if info: raise N.NoField('linear solver: %d' % info)
        return x
    N._linear = N.__dict__.setdefault('_linear', N.linear); N.linear = linear; return state
def faster_open(T):
    """the same rank updates of the elastic matrix, done in place in blocks instead of in new arrays each time"""
    import inspect, textwrap
    def add(G, X, Y, m=192):
        for a in range(0, len(G), m): G[a:a + m] += X[a:a + m] @ Y
    def room(s, n):
        a = len(s.G); buf = getattr(s, 'buf', None)
        if buf is None or len(buf) < n: new = np.empty((n + max(n // 3, 300),) * 2); new[:a, :a] = s.G; s.buf = buf = new
        return buf[:n, :n]
    src = textwrap.dedent(inspect.getsource(T.Crack.open))
    for old, new in (("G = np.empty((a + b, a + b)); G[:a, :a] = s.G + CB @ (Q @ CB.T);", "G = room(s, a + b); add(G[:a, :a], CB, Q @ CB.T);"), ("W = G[:, j]; G -= W @ np.linalg.solve(np.diag(1 / dl) + W[j], W.T)", "W = G[:, j]; add(G, -W, np.linalg.solve(np.diag(1 / dl) + W[j], W.T))")): assert src.count(old) == 1, old; src = src.replace(old, new)
    ns = T.__dict__; ns.update(add=add, room=room); d = {}; exec(src, ns, d); T.Crack.open = d['open']
