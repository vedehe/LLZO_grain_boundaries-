"""Active learning against random choice, same number of runs: two rounds of 12 + 12.  The test runs (t...) are never used for picking.
usage: campaign.py        needs past.jsonl, first_out.jsonl (i...: first set, t...: test set), r.jsonl (random set)"""
import subprocess, sys, json, os, time
def split(src, tag, out): open(out, 'w').writelines(l for l in open(src) if json.loads(l)['id'][0] == tag)
while subprocess.run(['pgrep', '-f', 'run_point.py first.jsonl'], capture_output=True).stdout: time.sleep(2)
split('first_out.jsonl', 'i', 'i_out.jsonl'); split('first_out.jsonl', 't', 't_out.jsonl'); R = open('r.jsonl').readlines(); open('ar_out.jsonl', 'a').close()
for b in range(2):
    if not os.path.exists('a%d.jsonl' % b): split('ar_out.jsonl', 'a', 'a_out.jsonl'); subprocess.run([sys.executable, 'pick.py', '12', 'a%d_' % b, str(4000 + 100 * b), 'a%d.jsonl' % b, 'past', 'i_out', 'a_out'], check=True)
    A = open('a%d.jsonl' % b).readlines(); open('round.jsonl', 'w').writelines(x for p in zip(A, R[12 * b:12 * b + 12]) for x in p); subprocess.run([sys.executable, 'run_point.py', 'round.jsonl', 'ar_out.jsonl', '4'])
split('ar_out.jsonl', 'a', 'a_out.jsonl'); split('ar_out.jsonl', 'r', 'r_out.jsonl'); print('finished')
