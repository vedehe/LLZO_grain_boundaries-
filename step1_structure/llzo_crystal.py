"""
Cubic Li7La3Zr2O12 crystal and its interatomic potential, as used in the two papers.
  [M22] Monismith, Qu, Dingreville, J. Mech. Phys. Solids 160, 104791 (2022)
  [B20] Barai et al., J. Electrochem. Soc. 167, 100537 (2020)
Framework: space group Ia-3d (230), a = 12.94 A [M22]. Zr 16a, La 24c, O 96h, Li 24d (tetrahedral) and 96h (octahedral).
Li is placed at random on its two sites with occupancies 0.542 and 0.448 [B20], which gives exactly 7 Li per formula unit.
([M22] prints 0.54 and 0.37, which would give 6.1 Li, but its atom counts are those of Li7La3Zr2O12.)
"""
import numpy as np
from ase.spacegroup import crystal
A = 12.94
SITES = dict(Zr=(0, 0, 0), La=(1/8, 0, 1/4), O=(-.0318, .0539, .1498), Li1=(3/8, 0, 1/4), Li2=(.0977, .6853, .5752))   # free coordinates: typical garnet LLZO values, then relaxed by the potential
TYPES = ['Li', 'La', 'Zr', 'O']; MASS = [6.94, 138.905, 91.224, 15.999]
CHARGE = dict(Li=1., La=2.5, Zr=2.65, O=-1.65)                                    # [M22] Table 1 (Klenk and Lai 2016)
BUCK = {(1, 4): (1087.29, .260, 0.), (2, 4): (2075.26, .326, 23.25), (3, 4): (1650.32, .311, 5.10), (4, 4): (4870., .240, 77.)}      # A (eV), rho (A), C (eV A^6)
OCC = (.542, .448)
def frac(site): return crystal('X', [SITES[site]], spacegroup=230, cellpar=[1, 1, 1, 90, 90, 90]).get_scaled_positions() % 1
CELL = {k: frac(k) for k in SITES}                                                # 16 Zr, 24 La, 96 O, 24 Li1, 96 Li2 per cubic cell
def choose_li(x1, x2, n, box, rng, dmin=2.):
    """pick n Li sites, tetrahedral share as in [B20], refusing neighbours closer than dmin where possible"""
    n1 = int(round(n * 3 * OCC[0] / 7)); x = np.vstack([x1, x2]); tag = np.r_[np.zeros(len(x1), int), np.ones(len(x2), int)]; want = [n1, n - n1]; got = [[], []]
    while dmin > 0:
        for i in rng.permutation(len(x)):
            t = tag[i]
            if len(got[t]) >= want[t] or i in got[t]: continue
            s = got[0] + got[1]
            if s:
                d = x[s] - x[i]; d -= box * np.round(d / box)
                if (np.hypot(np.hypot(d[:, 0], d[:, 1]), d[:, 2]) < dmin).any(): continue
            got[t].append(i)
        if [len(got[0]), len(got[1])] == want: return x[got[0] + got[1]]
        dmin -= .2
def bulk(n=(1, 1, 1), seed=0):
    """n cubic cells: symbols, positions, box"""
    rng = np.random.default_rng(seed); n = np.array(n); g = np.array(np.meshgrid(*[np.arange(k) for k in n], indexing='ij')).reshape(3, -1).T
    P = {k: ((c[None] + g[:, None]).reshape(-1, 3)) * A for k, c in CELL.items()}; box = n * A; li = choose_li(P['Li1'], P['Li2'], 56 * len(g), box, rng)
    s = ['Li'] * len(li) + ['La'] * len(P['La']) + ['Zr'] * len(P['Zr']) + ['O'] * len(P['O']); return np.array(s), np.vstack([li, P['La'], P['Zr'], P['O']]), box
class Sim:
    """a LAMMPS run with the Buckingham-Coulomb potential (Ewald summation by PPPM)"""
    def __init__(s, sym, x, box, cut=10., threads=1, acc=1e-5):
        import lammps
        s.l = lammps.lammps(cmdargs=['-screen', 'none', '-log', 'none'] + (['-sf', 'omp', '-pk', 'omp', str(threads)] if threads > 1 else [])); c = s.c
        c('units metal'); c('atom_style charge'); c('boundary p p p'); c('region b block 0 %.8f 0 %.8f 0 %.8f' % tuple(box)); c('create_box 4 b')
        t = [TYPES.index(k) + 1 for k in sym]; s.l.create_atoms(len(sym), list(range(1, len(sym) + 1)), t, (np.asarray(x) % box).ravel().tolist())
        for k in range(4): c('mass %d %g' % (k + 1, MASS[k])); c('set type %d charge %g' % (k + 1, CHARGE[TYPES[k]]))
        c('pair_style hybrid/overlay buck/coul/long %g zbl 1.0 1.6' % cut); c('pair_coeff * * buck/coul/long 0.0 1.0 0.0')
        for (i, j), v in BUCK.items(): c('pair_coeff %d %d buck/coul/long %g %g %g' % (i, j, *v))
        Z = dict(Li=3, La=57, Zr=40, O=8)                                         # nuclear repulsion below 1.6 A only: stops the Buckingham form from pulling atoms into each other
        for i in range(4):
            for j in range(i, 4): c('pair_coeff %d %d zbl %g %g' % (i + 1, j + 1, Z[TYPES[i]], Z[TYPES[j]]))
        c('kspace_style pppm %g' % acc); c('neighbor 2.0 bin'); c('thermo_style custom step pe press pxx pyy pzz lx ly lz temp'); c('thermo 100000'); s.sym = np.array(sym)
    def c(s, *a):
        for k in a: s.l.command(k)
    def minimise(s, relax_box=None, n=3000):
        if relax_box: s.c('fix bx all box/relax %s vmax 0.001' % relax_box)
        s.c('min_style cg', 'minimize 1e-10 1e-4 %d %d' % (n, 5 * n))
        if relax_box: s.c('unfix bx')
        return s.energy()
    def energy(s): s.c('run 0'); return s.l.get_thermo('pe')
    def th(s, k): return s.l.get_thermo(k)
    def x(s): return np.array(s.l.gather_atoms('x', 1, 3)).reshape(-1, 3)
    def box(s): lo, hi = s.l.extract_box()[:2]; return np.array(hi) - np.array(lo)
if __name__ == '__main__':
    s, x, b = bulk(); print({k: len(v) for k, v in CELL.items()}, {k: int((s == k).sum()) for k in TYPES}, 'charge', sum(CHARGE[k] for k in s))
    def near(a, c, n):
        p = x[s == a][0]; d = x[s == c] - p; d -= b * np.round(d / b); d = np.sort(np.linalg.norm(d, axis=1)); return np.round(d[d > .01][:n], 2)
    print('Zr-O', near('Zr', 'O', 7), '\nLa-O', near('La', 'O', 9), '\nLi-O', near('Li', 'O', 5), '\nLi-Li', near('Li', 'Li', 3))
