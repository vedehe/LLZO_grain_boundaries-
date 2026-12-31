"""Speed of the net-like dendrite when its front is already deep inside a thick pellet (3D).
A 15 um wide net sits in a box S um wide.  The LLZO between the electrode and the box is replaced by its resistance, RI + z/kappa.  S = 15: the net fills the whole pellet.  S = 45: separate dendrites, 45 um apart.
The Li behind the front is not modelled (it hardly plates, because pressure stops it).  Boundaries do not crack here.
usage: front_at_depth.py depth(um) S(um) current(mA/cm2) structure seconds      results of the runs so far: results/front_at_depth.txt"""
import os, sys; H_ = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H_, os.path.join(H_, '..')]
import numpy as np, channel_growth as C, inspect, time
z0,S,i,s,wall=float(sys.argv[1]),float(sys.argv[2])*1e-6,float(sys.argv[3])*10,int(sys.argv[4]),float(sys.argv[5])
B,D=(12e-6 if S>16e-6 else 6e-6),20e-6; T=B+D+(18e-6 if S>16e-6 else 6e-6)   # LLZO below the net, net, LLZO above
src=inspect.getsource(C.run); RB=15e-4+max(z0*1e-6-B,0)/C.KAPPA
def rep(a,b):
    global src; assert src.count(a)>=1,a; src=src.replace(a,b)
rep("nx = 20; h = m['L'] / nx; nz = int(round(m['H'] / h))","nx = NX; h = SWID / nx; nz = int(round(THI / h))")
rep("j = np.minimum((x / h).astype(int)","j = np.minimum(((x + np.array([(SWID - m['L']) / 2] * 2 + [ZOFF])) / h).astype(int)")
rep("phi = np.full(NG, 2 / fRT * np.arcsinh(i_app / 2 / I0))","phi = np.full(NG, i_app * RB)")
rep("ib, gb = N.bv(phi[bot], I0)","ib, gb = phi[bot] / RB, np.full(len(bot), 1 / RB)")
rep("mth = mouth0 & on","mth = np.zeros(n, bool)")
rep("vol = np.zeros(n); p = np.zeros(n);","on = np.isin(lab, lab[np.array(big)]) & (x[:, 2] < 2 * d); vol = np.where(on & (x[:, 2] < 1.2 * d), .99 * W0 * A0, 0.); p = np.zeros(n);")
ns=dict(C.__dict__); ns.update(SWID=S,THI=T,ZOFF=B,RB=RB,NX=int(round(S/1.5e-6))); exec(src,ns)
m=C.structure(s,L=15e-6,H=D); o=ns['run'](m,i,wall=wall); h=o['hist']; z=h[:,1]*1e6; far=i*(15e-4+z0*1e-6/C.KAPPA)
print('z0 %g um S %g i %.1f s%d: %s front %.1f, %.0f s | far voltage %.1f mV'%(z0,S*1e6,i/10,s,o['why'],z[-1],o['secs'],far*1e3),flush=True)
for a in (3,6,9,12,15):
    if z.max()>=a+3: ka,kb=np.argmax(z>=a),np.argmax(z>=a+3); k=(ka+kb)//2; print('   %d-%d um: %.1f nm/s, takes %.0f %% of i x 15um^2, pmax %.0f MPa, cell %.1f'%(a,a+3,3e3/(h[kb,0]-h[ka,0]),100*h[k,8]/i/(15e-6)**2,h[k,3]/1e6,1e3*h[k,4]),flush=True)
