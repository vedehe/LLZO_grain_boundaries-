"""The 3D model of through_grains.py for the uncertainty study.  The model files are not changed; three things are set from outside:
  wet     the share of an empty patch next to lithium that counts as covered by lithium (0.001 in the model) is SET['wet'] of the model (on 31 Dec 2026, when the 120 settings were run, it was a fixed number and was replaced from here)
  field   the electric field is repeated until it no longer changes (1e-5 V) at every update.  The model of 31 Dec did two rounds only; since 1 Jan 2027 it repeats them itself, so this is only a second check
  record  the largest mismatch between the current that enters the LLZO and the current that reacts is kept in FIELD['worst'], and solver failures in FIELD['failed']"""
import os, sys, numpy as np; H = os.path.dirname(os.path.abspath(__file__)); ROOT = os.environ.get('MODEL', os.path.join(H, '..')); sys.path[:0] = [os.path.join(ROOT, 'step5_3d'), ROOT]
import net_dendrite as N, parameters as P
import through_grains as T
FIELD = dict(worst=0., failed=0, tight=True); _old = N.Field.update
def update(s, act, p, area, i0):
    for k in range(60 if FIELD['tight'] else 1):
        ph = s.phi.copy(); eta = _old(s, act, p, area, i0)
        if abs(s.phi - ph).max() < 1e-5: break
    else: FIELD['failed'] += FIELD['tight']
    ph = s.phi; top = s.b0 > 0; g = s.b0[top] / s.volt; into = (g * (s.volt - ph[top])).sum(); react = (N.bv(ph[s.bot], P.I0_BULK)[0] * s.h**2).sum() + (2 * N.bv(ph[s.cell[act]] - p * N.VF, i0)[0] * area).sum(); FIELD['worst'] = max(FIELD['worst'], abs(into - react) / max(abs(into), abs(react), 1e-30)); return eta
N.Field.update = update
