# Step 3: soft Li in a starting flaw, and the boundary fracture energy

Steps 1 and 2 are unchanged, so the two versions can be compared.

| file | what it does |
|---|---|
| `flaw_pressure.py` | pressure that Li can hold in a flaw before it squeezes back out, and the flaw depth that starts a crack |
| `voltage_limit.py` | when that formula holds: critical flaw depth against the overvoltage at the flaw, `results/step3_voltage_limit.png` |
| `crack_from_flaw.py 88 1 2.65 out.npz` | grows a crack from a 50 nm Li-filled flaw (grain size nm, structure, boundary energy J/m2, output) |
| `figures_step3.py` | draws `results/step3_flaw_and_boundary_energy.png` |

## What replaces the fixed share of step 2
Li sticks to both walls of a crack with opening w. To push it out, the pressure must rise inwards: w dp/dx = 2 sy/sqrt(3). The opening comes from the pressure by elasticity.
This balance is added here; it is not in either paper. It gives p ~ sqrt(sy E') and

**flaw depth that starts a crack = 0.94 x (boundary fracture energy) / (Li yield strength)**

The stiffness of LLZO drops out, **but only above about 43 mV of overvoltage at the flaw** (0.7 MPa, 141 GPa). Below that the voltage limits the pressure, and stiffer LLZO tolerates deeper flaws: at 10 mV the critical depth is 21 um at 2.65 J/m2, 38 um with LLZO twice as stiff (`voltage_limit.py`). The formula also takes full sticking at both walls, one fixed Li strength and a straight edge crack. Li hardens to about 2.6 MPa at a strain of 1 (Table I of the 2020 paper), so 0.7 and 2.6 MPa bracket soft Li.

## Results
| boundary energy (J/m2) | 2.65 | 3.0 | 3.5 | 4.0 | 4.5 | 5.3 | 5.9 |
|---|---|---|---|---|---|---|---|
| crack elements in boundaries, mean of 6 structures | 74 % | 61 % | 56 % | 50 % | 30 % | 26 % | 26 % |
| same grains, lattice turned by 90 degrees | 77 % | | 74 % | | 36 % | | 28 % |
| critical flaw, Li yield 0.7 MPa (um) | 3.6 | 4.0 | 4.7 | 5.4 | 6.0 | 7.1 | 7.9 |

Boundaries make up about 20 % of the elements, so 26 % is close to chance. The flaw itself starts on a boundary.

## Checks
- Edge crack under uniform pressure: K within 0.8 %, opening within 2.5 % of handbook values; results do not change between 100 and 400 cells.
- A 5 nm lattice is far tougher than its elements: a straight crack needed 6 to 11 times the theoretical Li strength. This is divided out with one factor, 7.5 (`LATTICE`), so strengths from the lattice are good to about 30 %. The factor does not change the crack path. The step 2 crack times do not have this correction.
- In tough boundaries the crack runs along lattice directions, so the exact angle in panel d is not physical. The turned lattice shows the same drop between 3.5 and 4.5 J/m2.

## Assumed
Li sticks fully to the walls and has time and overpotential to fill the crack (upper limit of pressure; about 43 mV is needed to hold the tip pressure at 0.7 MPa yield). Two dimensions. Flaw at the Li surface.
Grain fracture energy stays 5.3 J/m2. The 5.9 J/m2 is for one special boundary, Sigma5(310).
Runs that ended early ("side", "pinched shut") are counted up to that point.
