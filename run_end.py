"""One set of words for how a run ended, and one definition of the lithium front, for the 2D model (step 4) and the 3D models (step 5).

How a run ended
  crossed      the crack reached the far side of the LLZO.  This is a mechanical crossing: the lithium may still be behind (see front)
  side         the crack reached the side of the modelled piece.  What happens beyond is not known
  stopped      the crack stands still: every bit of lithium that plates is squeezed back out, so nothing changes any more
  no crack     the same, and nothing ever broke
  unresolved   the run ended by a time limit while the lithium was still changing
  cut off      the computer time was used up while the crack was still growing.  It only says that the crack got at least this far
  failed       the equations could not be solved.  Says nothing about the material
Only the first four are results.  A stop counts only if it is steady: over the last steps less than 1 part in 10^4 of the plated lithium stays, and the lithium in the crack changes by less than 1 % per 1000 s.

Lithium front
  the deepest place that lithium has reached: the gap there is at least half full, and it is joined to the electrode by other places that are at least half full
"""
import numpy as np, scipy.sparse as sp; from scipy.sparse.csgraph import connected_components
WORDS = dict(crossed='crack crossed', side='crack reached the side', stopped='grew, then stopped', none='no crack growth', unresolved='unresolved', cut='still growing at the computer time limit', failed='calculation failed')
RESULT = ('crossed', 'side', 'stopped', 'none')
def steady(h, back=15):
    """net share of the plated lithium that stays, and relative change of the lithium per 1000 s, over the last steps (columns 0, 6, 8 of hist: time, lithium in the crack, lithium plated)"""
    n = max(len(h) - back, 0); dt = h[-1, 0] - h[n, 0]; dv = h[-1, 6] - h[n, 6]; return abs(dv) / max(h[-1, 8] - h[n, 8], 1e-300), abs(dv) / max(h[-1, 6], 1e-300) / max(dt, 1e-300) * 1e3
def ended(why, h, new):
    """why: reason stored in the run;  h: hist;  new: number of pieces that broke"""
    why = str(why)
    if why in ('short', 'crossed', 'front'): return 'crossed'
    if why == 'side': return 'side'
    if why == 'time step': return 'failed'
    if why in ('computer time', 'limit'): return 'cut'
    if why == 'arrested': a, b = steady(h); return ('stopped' if new else 'none') if a < 1e-4 and b < 1e-2 else 'unresolved'
    if why == 'depth': return 'cut'
    raise ValueError('unknown end of run: ' + why)                      # never guess
def front(depth, thick, gap, pairs, mouth):
    """depth of every open place, lithium thickness, opening of the gap, pairs of neighbours (n, 2), and which places touch the electrode"""
    full = (thick >= .5 * gap) & (thick > .3e-9)
    if not (full & mouth).any(): return 0.
    n = len(full); k = full[pairs].all(1) if len(pairs) else np.zeros(0, bool); q = pairs[k] if len(pairs) else np.zeros((0, 2), int); lab = connected_components(sp.csr_matrix((np.ones(len(q)), (q[:, 0], q[:, 1])), (n, n)), directed=False)[1]; return float(depth[full & np.isin(lab, lab[full & mouth])].max())
def front3d(o, k):
    """lithium front in snapshot k of a run of through_grains.py or match_2d.py"""
    from scipy.spatial import cKDTree
    t, M, th, p, w = o['snaps'][k][:5]; x = o['x'][:M]; d = float(o['d']); return t, front(x[:, 2], np.asarray(th, float), np.asarray(w, float), cKDTree(x).query_pairs(1.35 * d, output_type='ndarray'), x[:, 2] < .75 * d)
def front2d(m, s):
    """lithium front in a snapshot of dendrite_growth.py; m: structure"""
    t, bk, th, w = s[:4]; bk = np.asarray(bk).astype(int); e = m['e'][bk]; y = m['x'][e][:, :, 1]; n = len(bk); own = sp.csr_matrix((np.ones(2 * n), (np.tile(np.arange(n), 2), e.T.ravel())), (n, len(m['x']))); I, J = sp.triu(own @ own.T, 1).nonzero(); return t, front(y.max(1), np.asarray(th, float), np.asarray(w, float), np.c_[I, J], y.min(1) < 1e-9)
