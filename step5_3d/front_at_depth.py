"""Speed of the net-like dendrite when its front is already deep inside a thick pellet: a LOCAL 3D model of the front, with one resistance for the rest of the pellet.
It does not grow a dendrite through the pellet.  A 15 um wide net sits in a box S um wide.  The LLZO between the electrode and the box is replaced by its resistance, RI + z/kappa.  S = 15: the net fills the whole pellet.  S = 45: separate dendrites, 45 um apart.
Set by hand: the net itself, the distance between dendrites, and that Li already fills the lower end of the net (99 %) and does not flow back out there.
Left out: the Li behind the front (it hardly plates, because pressure stops it), and cracks.  So it tests whether current focusing can explain a speed; it does not predict the speed of a real dendrite.
usage: front_at_depth.py depth(um) S(um) current(mA/cm2) structure seconds      results of the runs so far: results/front_at_depth.txt"""
import os, sys; H_ = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H_, os.path.join(H_, '..')]
import numpy as np, channel_growth as C
z0, S, i, s, wall = float(sys.argv[1]), float(sys.argv[2]) * 1e-6, float(sys.argv[3]) * 10, int(sys.argv[4]), float(sys.argv[5])
wide = S > 16e-6; B, D = (12e-6 if wide else 6e-6), 20e-6; T = B + D + (18e-6 if wide else 6e-6)   # LLZO below the net, net, LLZO above
m = C.structure(s, L=15e-6, H=D); o = C.run(m, i, wall=wall, pellet=dict(width=S, thick=T, below=B, R=15e-4 + max(z0 * 1e-6 - B, 0) / C.KAPPA)); h = o['hist']; z = h[:, 1] * 1e6; far = i * (15e-4 + z0 * 1e-6 / C.KAPPA)
print('z0 %g um S %g i %.1f s%d: %s front %.1f, %.0f s | far voltage %.1f mV' % (z0, S * 1e6, i / 10, s, o['why'], z[-1], o['secs'], far * 1e3), flush=True)
for a in (3, 6, 9, 12, 15):
    if z.max() >= a + 3: ka, kb = np.argmax(z >= a), np.argmax(z >= a + 3); k = (ka + kb) // 2; print('   %d-%d um: %.1f nm/s, takes %.0f %% of i x 15um^2, pmax %.0f MPa, cell %.1f' % (a, a + 3, 3e3 / (h[kb, 0] - h[ka, 0]), 100 * h[k, 8] / i / (15e-6)**2, h[k, 3] / 1e6, 1e3 * h[k, 4]), flush=True)
