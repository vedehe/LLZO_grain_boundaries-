"""
Step 3a. How hard can soft Li push inside an existing flaw?  (Extends [B20]; the balance below is not in either paper.)
Li that plates in a crack can flow back out to the electrode.  In a thin gap of opening w it sticks to both walls, so the pressure must rise inwards:
        w dp/dx = 2 k,      k = sy / sqrt(3)     (shear strength of Li; full sticking, so this is the largest pressure Li can hold)
The opening follows from the pressure by linear elasticity.  Both together fix p(x), with p = 0 at the mouth.
Edge crack of length a in LLZO; weight function h(u) = sqrt(2/(pi u)) (1 + .6147 u/a + .2502 (u/a)^2), u = distance from the tip (Bueckner).
Scaling: p = sqrt(sy E') P(x/a),  K = cK sqrt(sy E' a).  With Griffith, K^2 = Gamma E':   a_c = Gamma / (cK^2 sy).   E' drops out.
"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np, parameters as P
EP = P.E_LLZO / (1 - P.NU_LLZO**2)
def operators(n=200, q=60):
    """a = 1, E' = 1: nodes, opening matrix w = C p, K vector.  Midpoint cells graded towards mouth and tip; p constant in each cell"""
    t = np.linspace(0, np.pi, n + 1); xe = (1 - np.cos(t)) / 2; x = (xe[1:] + xe[:-1]) / 2
    def H(b):      # integral over each cell of h(b - s, b) ds for a crack of length b <= 1
        F = lambda u: np.sqrt(2 / np.pi) * (2 * np.sqrt(u) + .6147 * 2 / 3 * u**1.5 / b + .2502 * 2 / 5 * u**2.5 / b**2); return F(np.maximum(b - xe[:-1], 0)) - F(np.maximum(b - xe[1:], 0))
    g, wt = np.polynomial.legendre.leggauss(q); C = np.zeros((n, n))
    for i in range(n):            # w(x) = 2/E' int_x^1 h(x, b) K(b) db;  b = x + (1 - x) v^2 removes the square root
        v = (g + 1) / 2; b = x[i] + (1 - x[i]) * v**2; u = b - x[i]; hx = np.sqrt(2 / (np.pi * u)) * (1 + .6147 * u / b + .2502 * (u / b)**2); C[i] = 2 * ((wt / 2 * 2 * (1 - x[i]) * v * hx)[:, None] * np.array([H(q_) for q_ in b])).sum(0)
    return x, xe, C, H(1.)
def solve(cap=np.inf, ops=None):
    """self-consistent pressure for sy = E' = a = 1.  cap: largest pressure the overpotential allows, in units sqrt(sy E')"""
    x, xe, C, Kv = ops or operators(); p = np.full(len(x), .5); dx = np.diff(xe)
    for it in range(4000):
        w = C @ p; g = 2 / np.sqrt(3) * dx / w; new = np.minimum(np.cumsum(g) - g / 2, cap); d = abs(new - p).max(); p = p + .3 * (new - p)
        if d < 1e-10: break
    return x, p, C @ p, Kv @ p, d
if __name__ == '__main__':
    o = operators(); x, xe, C, Kv = o; print('check, uniform pressure: K/(p sqrt(pi a)) = %.4f (handbook 1.1215); mouth opening/(4 p a/E\') = %.3f (handbook 1.454)' % (Kv.sum() / np.sqrt(np.pi), (C @ np.ones(len(x)))[0] / 4))
    for n in (100, 200, 400): r = solve(ops=operators(n)); print('cells %d: cK = %.4f, mean pressure %.3f, near the tip %.3f sqrt(sy E\'), error %.0e' % (n, r[3], (r[1] * np.diff(operators(n, 2)[1])).sum(), r[1][-1], r[4]))
    cK = solve(ops=o)[3]; print("critical flaw a_c = %.2f Gamma/sy" % (1 / cK**2))
    print('\nLi yield MPa  Gamma J/m2   a_c um   mean pressure MPa   overpotential to hold the tip pressure mV'); p = solve(ops=o); mean = (p[1] * np.diff(xe)).sum()
    for sy in (.4, .7, 2.6, 10, 100):
        for G in (2.65, 3.5, 4.5, 5.9): s = np.sqrt(sy * 1e6 * EP); print('%8.1f %10.2f %12.3f %12.0f %18.0f' % (sy, G, G / (cK**2 * sy * 1e6) * 1e6, mean * s / 1e6, p[1][-1] * s * P.V_LI / P.F * 1e3))
