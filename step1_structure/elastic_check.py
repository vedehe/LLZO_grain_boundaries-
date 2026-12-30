"""Does the potential give the published crystal?  Lattice constant and cubic elastic constants, compared with [M22]: C11, C12, C44 = 187, 93, 76 GPa.
Relaxed-ion strain test, averaged over the three axes and over random Li arrangements (one per seed given on the command line)."""
import sys; from llzo_crystal import *
def one(seed, e=.004):
    s, x, b = bulk(seed=seed); m = Sim(s, x, b, acc=1e-6); m.minimise(); m.c('velocity all create 900 %d' % (seed + 1), 'fix 1 all nvt temp 900 900 0.1', 'timestep 0.001', 'run 4000', 'unfix 1'); E = m.minimise('iso 1.0'); a = m.box()[0]; x0 = m.x(); C = np.zeros((3, 3)); C44 = []
    def stress(f=None, tilt=None, sign=1):
        q = Sim(s, x0, [a] * 3, acc=1e-6)
        if f is not None: q.c('change_box all x scale %g y scale %g z scale %g remap units box' % tuple(1 + f))
        if tilt: q.c('change_box all triclinic', 'change_box all %s final %g remap units box' % (tilt, sign * e * a))
        if tilt: q.c('kspace_style pppm 1e-6')
        q.c('thermo_style custom step pe press pxx pyy pzz pxy pxz pyz'); q.minimise(); return -np.array([q.th(k) for k in ('pxx', 'pyy', 'pzz', 'pxy', 'pxz', 'pyz')]) * 1e-4
    for i in range(3): f = np.eye(3)[i] * e; C[:, i] = (stress(f)[:3] - stress(-f)[:3]) / (2 * e)
    for k, t in ((3, 'xy'), (4, 'xz'), (5, 'yz')):
        r = [stress(None, t, g)[k] for g in (1, -1)]
        C44.append((r[0] - r[1]) / (2 * e))
    return E / 8, a, np.diag(C).mean(), (C.sum() - np.trace(C)) / 6, np.mean(C44)
if __name__ == '__main__':
    for k in sys.argv[1:]: print('Li arrangement %s: energy %.3f eV per formula unit, a = %.3f A, C11 %.0f C12 %.0f C44 %.0f GPa' % (k, *one(int(k))))
