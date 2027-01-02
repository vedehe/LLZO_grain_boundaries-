# Step 7: does the place of the weak boundaries matter?

The same set of grain-boundary fracture energies is dealt out in different ways over the same grains. Every run is compared with the same grains and the same flaw when all boundaries are alike (same mean energy).

| file | what it does |
|---|---|
| `layouts.py` | deals the energies out: random, clusters, columns, layers, upright, flat, connected weak path, no weak path through; measures each layout |
| `grow.py` | one crack at a fixed cell current with lithium, or `mech=1`: the control without lithium (one pressure in the whole crack, filled at a constant rate) |
| `limit.py` | lowest current at which the crack grows 4 um, bracket 3 % wide |
| `field.py`, `fast.py` | the same equations solved faster; checked against the older solver |
| `effects.py`, `vary.py` | tables of the effects with 95 % ranges, main set and variations |
| `why.py` | splits the time into lithium volume and uptake |
| `refill.py`, `cause.py` | why lithium makes the effect smaller: uptake, flow, and the check of the control |
| `robust.py`, `damping.py` | how sure it is that lithium makes the effect smaller |
| `spread_law.py` | how the effect grows with the spread of the energies |
| `figure.py` | the figure |

Example: `python grow.py out.jsonl 0 path 0.5 mA=9 far=6`, then `python vary.py ../results/layout`.

Settings: 15 ohm cm2 at a lithium/grain face, 0.03 S/m, 9 mA/cm2 (about 1.9 times the lowest current that grows), strong thin lithium, boundary energy 2.65 J/m2 on average (grain 5.3), spread 50 %, patches 0.7 um, grains 4.4 um, flaw about 4.5 um deep, box 40 um. Boundaries within 1 um of the flaw keep the mean energy unless `near=0`.

Limits: cracks are followed over 6 to 10 um, that is two grains or so; a run that reached the limit of computer time counts with its last time as a lower limit (marked `*` in `vary.py`); the layouts are made by rule, not measured on a real pellet.

## Results (1218 result lines, all in `results/layout`)

Time to grow 6 um past the flaw, all boundaries alike = 1, mean over structures (95 % range):

| layout | with lithium | without lithium |
|---|---|---|
| connected weak path | 0.67 (0.61-0.73) | 0.49 (0.36-0.66) |
| upright weak ones | 0.86 (0.82-0.89) | 0.87 (0.70-1.08) |
| random | 0.91 (0.89-0.94) | 0.94 (0.80-1.11) |
| weak ones lying across | 1.15 (1.09-1.22) | 1.15 (0.89-1.48) |

1. The place of the weak boundaries matters, at the same set of energies. This holds for soft lithium, mean 1.06 J/m2, 14 mA/cm2, a contact of 5 ohm cm2 (at 27 mA/cm2; at 9 nothing grows), patches of 0.5 um, cracks to 10 um and grains of 7.5 um (`vary.txt`).
2. The effect with lithium is smaller than in pure mechanics: over nine layouts together 0.53 of it in the main set (0.37 to 0.71), 0.34 to 0.76 over seven sets (`damping.txt`). Layout by layout, at 6 um only the weak path and the weak columns show it on their own. Scatter in the control pulls this number down a little.
3. Why (`cause.py`, `refill.py`, `cause.txt`): mainly because lithium flows slowly in the thin crack. Weak path and weak columns, same structures, size of the effect against the control without lithium:

   | model | to 4 um (8 structures) | to 6 um (7 structures) |
   |---|---|---|
   | lithium as it is | 0.46 (0.32-0.73) | 0.43 (0.29-0.68) |
   | the same uptake in every layout | 0.47 (0.32-0.75) | 0.49 (0.35-0.76) |
   | the same, and lithium that flows very easily | 0.89 (0.72-1.28) | 0.68 (0.43-0.99) |
   | control, filled faster the larger the crack | 0.81 (0.79-0.85) | 0.76 (0.73-0.81) |

   Easy flow gives back 0.43 (0.28 to 0.65) of the mechanical effect at 4 um. At 6 um it points the same way but is not certain: 0.19 (-0.11 to 0.45). Lithium 20 or 400 times softer is not enough, only 10,000 times softer lithium has one pressure in the whole crack. In that limit the lithium model needs the volume of the control (median ratio 1.00, half of the runs within 0.90 to 1.08), so the control is sound.

   Our first explanation, that a wider crack takes up lithium faster, is true but small: a control filled at the measured rate (crack area to the power 0.53) keeps about 0.8 of the effect, and lithium runs with the same uptake in every layout hardly change.
4. With the spread of the energies the effect grows in proportion for a connected weak path (exponent 0.95, 0.85 to 1.10) and with about the square for random boundaries (1.85, 1.45 to 2.45).
5. The lowest current that grows: 0.90 (0.84-0.96) for a weak path that starts 1 um away from the flaw, 0.68 (0.59-0.77) when it starts at the flaw. Near this current most cracks stop within 0.3 um or run on.

Known before: that the arrangement of weak boundaries changes cracking, also at the same mix (Arafin and Szpunar 2009); that the effect of random toughness grows with the square of its spread and weakens cracks that are small against the patches (Lebihain, Vasoya and Lazarus 2023, arXiv 2302.12083); that a viscous fluid in a crack hides an uneven toughness (Peck and others 2024, arXiv 2410.20139). Point 3 is the same idea for solid lithium. That lithium goes fastest along upright boundaries is in Tantratian 2021, explained there by the electric field. Here upright beats lying across without any field too (1.55 times at 4 um, 1.18 to 2.04), so in this model the cause is mechanical.

Arafin and Szpunar 2009, read in full: a network of Voronoi boundaries that each crack or hold, by type and by angle to the stress (Markov chain and Monte Carlo). For the same overall share of boundary types, clustering changed the crack length and how often a crack gets through, and the place of the clusters mattered too. So "the average is not enough, the arrangement counts" is theirs. Not in their model: a fracture energy for each boundary, lithium, current and time. Point 5 compares cases with other energies right at the flaw, so its second number is not at an equal average there. Our clusters differ from theirs: one set of energies is only moved to other places, while they set the boundary types inside and outside the clusters.
