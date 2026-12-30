"""All constants of the model. Source: Barai et al., J. Electrochem. Soc. 167, 100537 (2020) [B20], Monismith et al., J. Mech. Phys. Solids 160, 104791 (2022) [M22]. SI units."""
F, R, T = 96485., 8.314, 300.                    # [B20] Table I
ALPHA_A = ALPHA_C = .5                           # [B20] Table I
K_LI, K_BULK, K_RATIO = 1.1e7, 1.1e-5, .45       # S/m  Li metal, grain interior; boundary/grain conductivity 0.45 (caption Fig. 7; the label inside that figure says 0.41)
C_BULK, C_GB = 18012., 32422.                    # mol/m3  Li+ concentration in grain and boundary, [B20] text
I0_BULK = 1.52; I0_GB = I0_BULK * (C_GB / C_BULK)**.5      # A/m2  exchange current density, [B20] Table II and text
V_LI = 1.3e-5                                    # m3/mol  [B20] Table I
E_LLZO, NU_LLZO, E_RATIO = 141e9, .2, .85        # Pa  [B20] Table I; boundary/grain stiffness 0.85 (also 0.5 and 0.1 studied)
G_LI, NU_LI = 3.4e9, .42; E_LI = 2 * G_LI * (1 + NU_LI)    # [B20] Table I
H_LI, M_LI = 1.93e6, .4                          # Pa  hardening modulus and exponent of Li, [B20] Table I
YIELD_LI = .7e6                                  # Pa  0.4 to 100 MPa studied; 0.7 MPa at 1 A/m2 and 1 MPa at 10 A/m2
PSI_T, PSI_GB_RATIO, PSI_SPREAD = 5.3, .5, .1    # J/m2  fracture threshold; boundary half of grain; drawn between 0.9 and 1.1 of the mean
I_APP = 1.                                       # A/m2
DOMAIN, GB_THICK = 500e-9, 10e-9                 # m  [B20] Generalized Model and Fig. 4
GRAIN_SIZES = (88e-9, 197e-9)                    # m  [B20] Figs. 10 and 6
# [M22]: Sigma5(310) boundary, decohesion law sigma = s0 (e z)(l/l0) exp(-z l/l0), z = 16 e/9, Table 2 (left tip / right tip)
COHESIVE = {300: ((9.09, 9.65), (12.03, 11.78)), 700: ((8.58, 8.68), (12.64, 10.75)), 900: ((7.55, 7.98), (11.52, 12.16)), 1100: ((7.19, 6.98), (11.62, 12.15)), 1500: ((6.13, 5.79), (10.74, 11.46))}   # GPa, angstrom
W_SEP_300 = 5.9                                  # J/m2  work of separation at 300 K, [M22] text
KI_MAX_300 = 1.03e6                              # Pa m^.5, [M22]
def cohesive(lam, T=300):
    """traction (Pa) at opening lam (m), mean of both crack tips"""
    import numpy as np
    s, l = [sum(v) / 2 for v in COHESIVE[T]]; z = 16 * np.e / 9; x = np.asarray(lam) / (l * 1e-10); return s * 1e9 * np.e * z * x * np.exp(-z * x)
if __name__ == '__main__':
    import numpy as np
    x = np.linspace(0, 80e-10, 20001)
    for T_ in COHESIVE: t = cohesive(x, T_); print('%4d K: peak stress %.2f GPa, work of separation %.2f J/m2' % (T_, t.max() / 1e9, np.trapezoid(t, x)))
    K = 1.03e6; print('300 K: K_max^2 (1 - nu^2)/E = %.2f J/m2 for K = 1.03 MPa m^.5' % (K**2 * (1 - NU_LLZO**2) / E_LLZO))
