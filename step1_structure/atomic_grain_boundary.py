"""
Step 1a. Atomic structure of the Sigma5(310)/[001] symmetric tilt grain boundary of Li7La3Zr2O12, following Monismith et al. 2022, section 2.2:
  two grains with (310) planes facing each other, 36.9 degrees apart;  one grain is shifted over the other (gamma surface);
  atoms closer than 0.8 A are deleted;  only charge-neutral structures are kept;  each is relaxed;  the lowest energy wins.
Here also: every kept structure has the exact Li7La3Zr2O12 ratio, so its boundary energy is well defined.
x = boundary normal, y = along the boundary [1-30], z = tilt axis [001].  The cell is periodic, so it holds two boundaries, at x = 0 and x = half.
Usage: python atomic_grain_boundary.py first last      (candidate numbers; results in candidates/)
       python atomic_grain_boundary.py best            (picks the best one, writes the final files)
"""
import sys, glob, os, itertools
from llzo_crystal import *
R10 = np.sqrt(10); NX, NY, NZ = 5, 10, 1                                          # layers of a/sqrt10 per grain, along y, cells along z
def grain(mirror, rng, shift=0., layers=NX, w=.45, tries=60):
    """
    Slab of `layers` (310) layers with whole ZrO6 octahedra (every O of LLZO belongs to one Zr) and no electric dipole across it.
    A slab cut at a fixed plane is polar: the two boundaries of the cell would carry opposite charge and a false energy of about 10 J/m2.
    So units within w layers of the lower face may instead sit on the upper face (same crystal site, one lattice vector away); the split with the smallest dipole is used.
    """
    s = -1 if mirror else 1; e1, e2 = np.array([3, s, 0]) / R10, np.array([-s, 3, 0]) / R10; m = 7; g = np.array(list(itertools.product(range(-m, m), range(-m, m), range(-1, 2)))); T = np.array([1.5, .5 * s, .5]); lift = np.array([T @ e1, T @ e2, T[2]])
    P = {k: (lambda p: np.c_[p @ e1 - shift, p @ e2, p[:, 2]])((c[None] + g[:, None]).reshape(-1, 3)) + 1e-7 for k, c in CELL.items()}; L = np.array([layers / R10, NY / R10, NZ]); ins = lambda q: q[((q >= 0) & (q < L)).all(1)]
    from scipy.spatial import cKDTree
    zr, la, l1, l2 = [ins(P[k]) for k in ('Zr', 'La', 'Li1', 'Li2')]; ox = P['O'][cKDTree(P['O']).query(zr, 6)[1]] - zr[:, None]; best = None
    def split(q): f = (q[:, 0] < w / R10) & (rng.random(len(q)) < .5); return q + f[:, None] * lift
    q3 = [CHARGE[k] for k in ('La', 'Zr', 'O')]
    for _ in range(tries):
        z, a = split(zr), split(la); o = (z[:, None] + ox).reshape(-1, 3); fr = q3[0] * a[:, 0].sum() + q3[1] * z[:, 0].sum() + q3[2] * o[:, 0].sum(); nl = 7 * len(z) // 2     # framework dipole moment; Li must cancel it
        c = np.vstack([split(l1), split(l2)]); mean = -fr / nl; d = abs(mean - layers / R10 / 2 - w / R10 / 4)
        if best is None or d < best[0]: best = d, z, a, o, fr, nl
    _, z, a, o, fr, nl = best; best = None
    for _ in range(6):
        c1, c2 = split(l1), split(l2); li = choose_li(c1 * A, c2 * A, nl, np.array([1e9, L[1] * A, L[2] * A]), rng); d = abs(li[:, 0].sum() + fr * A) / (L[1] * L[2] * A * A)
        if best is None or d < best[0]: best = d, li
    d, li = best; return ['Li'] * len(li) + ['La'] * len(a) + ['Zr'] * len(z) + ['O'] * len(o), np.vstack([li, a * A, z * A, o * A]), d
RMIN = np.array([[2., 2.4, 2.4, 1.6], [2.4, 3., 3., 2.], [2.4, 3., 3., 1.8], [1.6, 2., 1.8, 2.3]])       # closest approach allowed across a new boundary (A)
def bicrystal(k, tries=60):
    """candidate k: two grains with random cut planes, Li arrangements and shift of one grain over the other; the best fitting of `tries` shifts (smallest opening without overlaps)"""
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(k); s1, x1, d1 = grain(False, rng, rng.uniform(0, 1 / R10)); s2, x2, d2 = grain(True, rng, rng.uniform(0, 1 / R10)); t = NX / R10 * A; Ly, Lz = R10 * A, NZ * A; t1, t2 = [np.array([TYPES.index(a) for a in s]) for s in (s1, s2)]; best = None
    def fits(lo, tl, hi, th, g):
        """no overlap between slab `lo` below and slab `hi` above, opened by g"""
        a, b = lo[:, 0] > lo[:, 0].max() - 5, hi[:, 0] < hi[:, 0].min() + 5; P, Q = lo[a], hi[b] + [t + g, 0, 0]; X0 = min(P[:, 0].min(), Q[:, 0].min()); bx = [200, Ly, Lz]; f = lambda U: np.c_[U[:, 0] - X0 + 20, U[:, 1] % Ly, U[:, 2] % Lz]
        D = cKDTree(f(P), boxsize=bx).sparse_distance_matrix(cKDTree(f(Q), boxsize=bx), 3., output_type='coo_matrix'); return not (D.data < RMIN[tl[a][D.row], th[b][D.col]]).any()
    for _ in range(tries):
        q = x2 + [0, *rng.uniform(0, [Ly, Lz])]; g = [next((v for v in np.arange(-1., 4., .25) if fits(*w, v)), 4.) for w in ((x1, t1, q, t2), (q, t2, x1, t1))]
        if best is None or sum(g) < sum(best[0]): best = g, q
    g, q = best; box = np.array([2 * t + sum(g), Ly, Lz]); return np.array(s1 + s2), np.vstack([x1, q + [t + g[0], 0, 0]]) % box, box
def write_data(f, s, x, box, title):
    with open(f, 'w') as h:
        h.write('%s\n\n%d atoms\n4 atom types\n\n0 %.6f xlo xhi\n0 %.6f ylo yhi\n0 %.6f zlo zhi\n\nMasses\n\n' % (title, len(s), *box)); h.writelines('%d %g  # %s\n' % (i + 1, MASS[i], TYPES[i]) for i in range(4)); h.write('\nAtoms # charge\n\n')
        h.writelines('%d %d %g %.5f %.5f %.5f\n' % (i + 1, TYPES.index(a) + 1, CHARGE[a], *q) for i, (a, q) in enumerate(zip(s, x % box)))
def write_xyz(f, s, x, box, title):
    with open(f, 'w') as h: h.write('%d\nLattice="%.5f 0 0 0 %.5f 0 0 0 %.5f" Properties=species:S:1:pos:R:3 pbc="T T T" %s\n' % (len(s), *box, title)); h.writelines('%s %.5f %.5f %.5f\n' % (a, *q) for a, q in zip(s, x % box))
def ebulk():
    """bulk energy per formula unit with the same Li procedure, and its scatter"""
    e = []
    for k in range(6): s, x, b = bulk((1, 1, 1), 50 + k); e.append(anneal(Sim(s, x, b), k) / 8)
    return np.array(e)
def anneal(m, seed, ps=3., T=900):
    """relax, let Li find its places for a few ps at 900 K (framework stays cubic), relax again with the box free"""
    m.minimise(n=400); m.c('velocity all create %g %d' % (T, seed + 7), 'timestep 0.001', 'fix 1 all npt temp %g %g 0.1 aniso 10000 1 1' % (T, T), 'run %d' % (ps * 1000), 'fix 1 all npt temp %g 10 0.1 aniso 1 1 1' % T, 'run %d' % (ps * 500), 'unfix 1'); return m.minimise('aniso 1.0')
if __name__ == '__main__':
    os.makedirs('candidates', exist_ok=True)
    if sys.argv[1] == 'bulk': e = ebulk(); np.save('candidates/bulk.npy', e); print('bulk %.4f +- %.4f eV per formula unit' % (e.mean(), e.std())); sys.exit()
    if sys.argv[1] == 'relax':                                                    # fast relaxation without annealing, as in the paper
        for k in range(int(sys.argv[2]), int(sys.argv[3])):
            s, x, box = bicrystal(k)
            try: m = Sim(s, x, box, acc=1e-4); m.minimise(n=100); e = m.minimise('aniso 1.0', n=300)
            except Exception as q: print('candidate', k, 'dropped:', str(q)[:60]); continue
            np.savez('candidates/r%04d.npz' % k, s=s, x=m.x(), box=m.box(), e=e)
    if sys.argv[1] == 'anneal':
        for f in sys.argv[2:]: z = np.load(f); m = Sim(z['s'], z['x'], z['box'], acc=1e-5); e = anneal(m, 1); np.savez(f.replace('/r', '/a'), s=z['s'], x=m.x(), box=m.box(), e=e); print(f, len(z['s']), 'atoms', e, flush=True)
    if sys.argv[1] == 'settle':                                                   # longer heating of an already good boundary
        for f in sys.argv[2:]: z = np.load(f); m = Sim(z['s'], z['x'], z['box'], acc=1e-4); e = anneal(m, 5, ps=10, T=1100); np.savez(f.replace('/a', '/b'), s=z['s'], x=m.x(), box=m.box(), e=e); print(f, e, flush=True)
    if sys.argv[1] == 'best':
        eb = np.load('candidates/bulk.npy').mean(); r = []
        for f in glob.glob('candidates/[ab]*.npz'): z = np.load(f); r.append(((float(z['e']) - len(z['s']) / 24 * eb) / (2 * z['box'][1] * z['box'][2]) * 16.0218, f)) if f != 'candidates/bulk.npy' else None
        r = sorted(q for q in r if q[0] > 0); g, f = r[0]; z = np.load(f); t = 'Li7La3Zr2O12 Sigma5(310) grain boundary, %.2f J/m2, from %s' % (g, os.path.basename(f)); write_data('best_boundary.data', z['s'], z['x'], z['box'], t); write_xyz('best_boundary.xyz', z['s'], z['x'], z['box'], 'comment="%s"' % t); np.savez('best_boundary.npz', energy=g, **z)
        n = [4, 16, 1]; G = np.array(list(itertools.product(*map(range, n)))); big = (z['x'][None] % z['box'] + G[:, None] * z['box']).reshape(-1, 3); write_data('fracture_cell_%d_atoms.data' % len(big), np.tile(z['s'], len(G)), big, z['box'] * n, t + ', repeated 4 x 16 as in the 2022 paper'); print(t, '| pool', np.round([q[0] for q in r], 2), '| cell', z['box'], '| big cell', len(big), 'atoms', z['box'] * n)
