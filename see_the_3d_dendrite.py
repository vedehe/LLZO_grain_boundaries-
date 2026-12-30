"""
Open the 3D dendrite in your browser: turn it with the mouse, play the growth, zoom.   Press Run in VS Code, or: python see_the_3d_dendrite.py
To grow a new one first (about 10 minutes), give a current in mA/cm2 and a grain structure number:   python see_the_3d_dendrite.py 0.4 1
To grow a crack that may cut through grains (about 5 minutes), give the word cut, boundary energy in J/m2, voltage in mV, structure number:   python see_the_3d_dendrite.py cut 2.65 80 1
"""
import os, sys, json, webbrowser; H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, os.path.join(H, 'step5_3d')]
page = os.path.join(H, 'results', 'dendrite_3d.html')
if __name__ == '__main__':
    if len(sys.argv) > 4 and sys.argv[1] == 'cut':
        import subprocess, export_view as E
        G, v, s = sys.argv[2:5]; name = 'cut_%s_%s_s%s' % (G, v, s); d = os.path.join(H, 'results', 'my_runs'); os.makedirs(d, exist_ok=True); f = os.path.join(d, name + '.npz')
        if not os.path.exists(f): subprocess.run([sys.executable, os.path.join(H, 'step5_3d', 'through_grains.py'), G, v, s, f], check=True, env=dict(os.environ, WALL=os.environ.get('WALL', '300')))
        page = os.path.join(d, name + '.html'); E.write(os.path.join(H, 'step5_3d', 'view_template.html'), page, [E.pack_way('%s J/m², %s mV' % (G, v), 'Your own run: boundary energy %s J/m², %s mV, grain structure %s. The crack may cut through grains.' % (G, v, s), f)])
    elif len(sys.argv) > 2:
        import numpy as np, channel_growth as C, export_view as E
        i, s = float(sys.argv[1]), int(sys.argv[2]); f = os.path.join(H, 'results', 'net_runs', 'net_%.1f_s%d.npz' % (i, s)); os.makedirs(os.path.dirname(f), exist_ok=True)
        if not os.path.exists(f): m = C.structure(s); np.savez(f, seed=s, open_=.7, miss=.25, w0=120e-9, **C.run(m, i * 10, log=print))
        page = os.path.join(H, 'results', 'my_runs', 'dendrite_3d_%.1f_structure%d.html' % (i, s)); os.makedirs(os.path.dirname(page), exist_ok=True); E.write(os.path.join(H, 'step5_3d', 'view_template.html'), page, [E.pack_net('%.1f mA/cm²' % i, 'Your own run: %.1f mA/cm², grain structure %d.' % (i, s), f)])
    print('Opening', page); webbrowser.open('file://' + page)
