"""Pack saved 3D runs into one web page that can be turned and played:  export_view.py template.html out.html name=run.npz ..."""
import os, sys, json, base64; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, net_dendrite as N
b64 = lambda a: base64.b64encode(a.tobytes()).decode()
def pack_net(name, note, f, frames=80):
    import channel_growth as C
    o = np.load(f, allow_pickle=True); m = C.structure(int(o['seed']), float(o['open_']), float(o['miss']), float(o['w0'])); S = [s for s in o['snaps'] if (s[2] > 1e-9).any()]; h = o['hist']; tf = o['tfill'].copy(); last = S[-1]; used = np.zeros(len(m['x']), bool); first = np.full(len(m['x']), np.inf)
    for s in S: a = s[1][s[2] > .2 * m['w0'][s[1]]]; first[a] = np.minimum(first[a], s[0])
    order = np.argsort(first, kind='stable'); order = order[np.isfinite(first[order])]; pos = -np.ones(len(first), int); pos[order] = np.arange(len(order)); cs = np.array([(first <= s[0]).sum() for s in S]); keep = sorted({int(np.argmin(abs(cs - q))) for q in np.linspace(cs[0], cs[-1], frames)}); ts = max(S[k][2].max() for k in keep) * 1e9 / 255; xs = 1000 if m['H'] < 31e-6 else 500; lines = []
    for q in m['polys']: q = q * 1e6; w = np.roll(q, -1, 0); lines += np.stack([q, w], 1).reshape(-1).round(2).tolist()
    r = dict(name=name, note=note, L=m['L'] * 1e6, H=m['H'] * 1e6, d=m['d'] * 1e6, plane=False, net=True, xs=xs, ts=ts, lines=lines, x=b64((m['x'][order] * 1e6 * xs).round().astype('<i2')), n=b64((m['n'][order] * 127).round().astype('i1')), cnt=[], t=[], fr=[], mx=[], sq=[], cu='', th=''); th, cu = [], []
    for k in keep:
        t, a, v, p, i = S[k]; n = int(cs[k]); q = np.zeros(len(first)); c = q.copy(); q[a] = v; c[a] = i; j = min(np.searchsorted(h[:, 0], t), len(h) - 1); th.append(np.clip(np.ceil(q[order[:n]] * 1e9 / ts), 0, 255).astype('u1')); cc = c[order[:n]]; cu.append(np.clip(255 * cc / max(np.percentile(cc, 97), 1e-9), 0, 255).astype('u1')); r['cnt'].append(n); r['t'].append(round(float(t), 1)); r['fr'].append(float(h[j, 1] * 1e6)); r['mx'].append(float(np.percentile(v, 99) * 1e9)); r['sq'].append(float(100 * h[j, 6] / max(h[j, 7], 1e-30)))
    r['th'], r['cu'] = b64(np.concatenate(th)), b64(np.concatenate(cu)); return r
def pack(name, note, f, frames=72):
    o = np.load(f, allow_pickle=True); m = N.structure(int(o['seed']), float(o['gamma']), float(o['spread']), plane=bool(o['plane'])); act = o['act'].astype(int); S = o['snaps']; h = o['hist']; cnt = np.array([s[1] for s in S]); T = np.array([s[0] for s in S]); g = (cnt - cnt[0]) / max(cnt[-1] - cnt[0], 1) + .35 * T / T[-1]; keep = sorted({int(np.argmin(abs(g - q))) for q in np.linspace(g[0], g[-1], frames)}); xs = 1000 if m['H'] < 30e-6 else 500; ts = max(np.asarray(S[k][2], float).max() for k in keep) * 1e9 / 255
    lines = []
    for q in m['polys']: q = q * 1e6; w = np.roll(q, -1, 0); lines += np.stack([q, w], 1).reshape(-1).round(2).tolist()
    r = dict(name=name, note=note, L=m['L'] * 1e6, H=m['H'] * 1e6, d=m['d'] * 1e6, plane=bool(m['plane']), xs=xs, ts=ts, lines=[] if m['plane'] else lines, x=b64((m['x'][act] * 1e6 * xs).round().astype('<i2')), n=b64((m['n'][act] * 127).round().astype('i1')), cnt=[], t=[], fr=[], mx=[], sq=[]); th, cu = [], []
    for k in keep:
        t, n, v, p = S[k]; v, p = np.asarray(v, float), np.asarray(p, float); i = N.bv(np.where(v > 1e-9, float(o['volt']) - p * N.VF, 0), 1.)[0]; j = max(np.searchsorted(h[:, 0], t * (1 + 1e-12)) - 1, 0); th.append(np.clip(np.ceil(v * 1e9 / ts), 0, 255).astype('u1')); cu.append(np.clip(255 * i / N.bv(float(o['volt']), 1.)[0], 0, 255).astype('u1')); r['cnt'].append(int(n)); r['t'].append(round(float(t), 1)); r['fr'].append(float(m['x'][act[:n]][v > 1e-9, 2].max() * 1e6) if (v > 1e-9).any() else 0.); r['mx'].append(float(v.max() * 1e9)); r['sq'].append(float(100 * h[j, 7] / max(h[j, 8], 1e-30)))
    r['th'], r['cu'] = b64(np.concatenate(th)), b64(np.concatenate(cu)); return r
def pack_way(name, note, f, frames=70, view=27e-6):
    """a run of through_grains.py: lithium, the part of the crack that is still empty, and which parts lie on boundaries (0) or inside grains (255)"""
    o = np.load(f, allow_pickle=True); S = o['snaps']; h = o['hist']; x, n = o['x'], o['n']; H = float(o['H']); mid = x[:int(o['n0'])].mean(0); lo = np.array([np.clip((x[:, k].min() + x[:, k].max()) / 2 - view / 2, 0, float(o['L']) - view) for k in (0, 1)] + [0]); cnt = np.array([s[1] for s in S]); T = np.array([s[0] for s in S]); g = (cnt - cnt[0]) / max(cnt[-1] - cnt[0], 1) + .25 * T / T[-1]; keep = sorted({int(np.argmin(abs(g - q))) for q in np.linspace(g[0], g[-1], frames)}); ts = max(np.percentile(np.asarray(S[k][2], float), 99.5) for k in keep) * 1e9 / 255; xs = 1000; lines = []
    for q in o['polys']:
        q = np.asarray(q, float) - lo
        if (q[:, :2] > -1e-9).all() and (q[:, :2] < view + 1e-9).all(): q = q * 1e6; w = np.roll(q, -1, 0); lines += np.stack([q, w], 1).reshape(-1).round(2).tolist()
    r = dict(name=name, note=note, L=view * 1e6, H=H * 1e6, d=float(o['d']) * 1e6, plane=False, way=True, xs=xs, ts=ts, lines=lines, x=b64(((x - lo) * 1e6 * xs).round().astype('<i2')), n=b64((n * 127).round().astype('i1')), cnt=[], t=[], fr=[], ck=[], mx=[], sq=[]); th, cu = [], []; way = np.where(o['face'] >= 0, 0, 255).astype('u1')
    for k in keep:
        t, m, v = S[k][:3]; v = np.asarray(v, float); j = max(np.searchsorted(h[:, 0], t * (1 + 1e-12)) - 1, 0); th.append(np.clip(np.ceil(np.where(v > 1e-9, v, 0) * 1e9 / ts), 0, 255).astype('u1')); cu.append(way[:m]); r['cnt'].append(int(m)); r['t'].append(round(float(t), 1)); r['fr'].append(float(h[j, 1] * 1e6)); r['ck'].append(float(x[:m, 2].max() * 1e6)); r['mx'].append(float(np.percentile(v, 99) * 1e9)); r['sq'].append(float(100 * h[j, 7] / max(h[j, 8], 1e-30)))
    r['th'], r['cu'] = b64(np.concatenate(th)), b64(np.concatenate(cu)); return r
def write(template, out, runs): open(out, 'w', encoding='utf8').write(open(template, encoding='utf8').read().replace('/*DATA*/', json.dumps(dict(runs=runs), default=float))); print(out, round(os.path.getsize(out) / 1e6, 2), 'MB')
if __name__ == '__main__': write(sys.argv[1], sys.argv[2], [(lambda k: pack_net if 'open_' in k else pack_way if 'face' in k else pack)(np.load(json.loads(q)[2], allow_pickle=True))(*json.loads(q)) for q in sys.argv[3:]])
