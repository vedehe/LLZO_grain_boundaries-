"""Lowest cell current at which the crack grows by `far` (4 um), for one structure and layout.  Bracket 3 % wide or less.  Only a physical stop sets the lower end and only growth sets the upper end.
usage: limit.py out.jsonl structure layout spread start_mA [name=value of grow.py ...]"""
import sys, os, json, subprocess, tempfile; H = os.path.dirname(os.path.abspath(__file__)); out, s, layout, spread, i = sys.argv[1], int(sys.argv[2]), sys.argv[3], float(sys.argv[4]), float(sys.argv[5]); more = [a for a in sys.argv[6:]]; R = []
if not any(a.startswith('far=') for a in more): more.append('far=4')
def go(i):
    f = tempfile.mktemp(suffix='.jsonl'); subprocess.run([sys.executable, '-W', 'ignore', H + '/grow.py', f, str(s), layout, str(spread), 'mA=%r' % i, 'wall=400'] + more, check=True, stdout=subprocess.DEVNULL); r = json.loads(open(f).read()); os.remove(f); R.append({k: r[k] for k in ('mA', 'end', 'why', 'deeper', 't', 'secs', 'flaw', 'far', 'rct', 'li', 'mean')}); return r
def says(r): return 1 if r['end'] == 'grew' else -1 if r['end'] in ('stopped', 'none') else 0
step = 1.12
for _ in range(14):
    if R == []: go(i); continue
    lo = max([r['mA'] for r in R if says(r) < 0], default=None); hi = min([r['mA'] for r in R if says(r) > 0 and (lo is None or r['mA'] > lo)], default=None)
    if lo and hi:
        if hi / lo < 1.03: break
        i = (lo * hi)**.5
    elif hi: i = hi / step
    elif lo: i = lo * step
    else: break
    if any(abs(r['mA'] / i - 1) < 1e-3 for r in R): break
    go(i)
lo = max([r['mA'] for r in R if says(r) < 0], default=None); hi = min([r['mA'] for r in R if says(r) > 0 and (lo is None or r['mA'] > lo)], default=None); line = json.dumps(dict(structure=s, layout=layout, spread=spread, lo=lo, hi=hi, runs=R)); open(out, 'a').write(line + '\n'); print(line)
