# Steps 4 and 5: the dendrite growing

## Step 4: growth in a cross-section (`../step4_growth/`)
| file | what it does |
|---|---|
| `dendrite_growth.py 2.65 100 1 out.npz` | boundary energy (J/m2), voltage (mV), grain structure, output. Plating, Li flow, crack opening and breaking solved together in time |
| `checks.py` | crack opening and strength of the lattice against handbook values |
| `figures_step4.py` | table and `results/step4_growth.png` from the saved runs |

`python see_the_dendrite.py` in the main folder shows it.

**Correction to steps 2 and 3.** Their lattice has shear springs that also resist plain rotation. Cracks opened only about half as far as they should (0.43 to 0.53 of the handbook value). Step 4 uses central springs with the exact stiffness of LLZO (1.03 to 1.18). The flaw formula of step 3 does not use the lattice and is unchanged.

**Correction to the first version of step 4 (29 Dec 2026).** The side walls, 25 um apart, were held. That acts like a clamped piece with a crack every 25 um: the force on a 5 um crack was 40 % too low, and more for longer cracks. The voltages were therefore too high (50 and 65 mV instead of 30 and 50 mV). Now the LLZO goes on for 100 um on both sides (`surroundings` in `dendrite_growth.py`). `HELD_SIDES=1` gives the old walls. Old runs: `results/old_held_walls/`, not to be used.

## Step 5: growth in 3D (this folder)
Reference: Wang et al., *J. Power Sources* 487, 229421 (2021) [W21]. Their LLZO is Li6.4La3Zr1.4Ta0.6O12.

| file | what it does |
|---|---|
| `channel_growth.py 0.4 0 out.npz` | current (mA/cm2), grain structure, output. Li grows through the open channels of real boundary planes: branched and net-like |
| `net_dendrite.py 2.65 0.4 125 0 out.npz` | the other case: closed boundaries that must crack. Gives Li sheets. `net_dendrite.py check` compares a round crack with theory |
| `match_2d.py strip 2.65 30 0 out.npz` | 3D cracking with the settings of step 4: `strip` (long flat flaw), `disc` (short flat flaw) or `grains`. `match_2d.py check` compares with exact solutions |
| `through_grains.py 2.65 65 1 out.npz` | boundary energy, voltage (mV), grain structure, output. 3D crack that may cut through grains: each piece of the front goes straight on, turns inside the grain, or follows a boundary. `FLAWS=3` starts from three flaws, `WALL=600` limits the run to 600 s, `WIDTH=40` sets the width in um. `through_grains.py check` compares with exact solutions |
| `compare_through_grains.py` | table and `results/step5_through_grains.png` from the runs in `results/through_runs/` |
| `compare_2d_3d.py` | crossing voltages of 2D and 3D side by side: `results/step5_2d_vs_3d.png` |
| `compare_with_paper.py` | growth speed against Fig. 4 of [W21] |
| `export_view.py` | packs runs into the web page that can be turned and played |

`python see_the_3d_dendrite.py` in the main folder opens the 3D view.

### Taken from [W21]
Grains 5 to 10 um, conductivity 0.028 S/m, 30 ohm cm2 for two interfaces, currents 0.1 to 0.4 mA/cm2, and the look of the net in Fig. 2 (cells about 1 um, channels about 0.1 to 0.2 um thick, read by eye).
### Assumed
70 % of boundaries hold channels; 25 % of the links are missing; channel thickness 120 nm on average. The net pattern itself is therefore an input. Where Li goes in it, and how fast, is calculated.
### Seams between boundary faces
In `net_dendrite.py` on its own (the run `sheet_2.65_125mV_s0.npz`), small gaps where faces meet hold the crack together, so its 125 mV shows the shape of the Li, not the voltage needed. `match_2d.py` corrects this (`tiles`) and lets faces slide.
### Correction of the crack rule (29 Dec 2026)
`BETA` in `net_dendrite.py` was 5.0, fitted to a smooth crack front. A growing front is rough, and with 5.0 a short crack broke at about 0.72 of the pressure of theory. It is now 2.4 to 3.1, depending on the patch size, fitted to a growing half disc. The old runs of `match_2d.py disc` and `grains` gave voltages that were too low (`results/old_3d_crack_rule/`, not to be used). A short flat crack now starts at 40 to 45 mV (2.65 J/m2) and 60 to 65 mV (5.3 J/m2). `match_2d.py strip` had its own fitted value and is unchanged. The sheet run in `results/net_runs` still has the old value.
### Cracks through grains (`through_grains.py`)
The crack is made of small patches added at its front as it grows (0.7 um). Inside a grain the front turns to the direction of largest opening stress ahead of it and breaks when the energy release reaches 5.3 J/m2. It moves onto a boundary when that needs less, allowing for the sharp turn and twist. Checks: pressure of a round crack within 4 % of theory on average, its opening within 3 %; a crack tilted 45 degrees turns by about 50 degrees (theory 53) and ends within 3 degrees of flat; boundaries met at 60 and 90 degrees catch the crack at the energy theory gives, at 30 degrees somewhat too low.
The electrode is treated as a mirror plane, and the piece is 40 um wide and 22 um thick.

| result (5 um flaw, three grain structures) | 2.65 J/m2 | 5.3 J/m2 |
|---|---|---|
| voltage at which it starts to grow (mV) | 57 to 80 | 72 to 90 |
| share of the new crack along boundaries | 84 to 91 % | 2 to 7 % |

In between (90 mV): 59 to 66 % at 3.3, 26 to 41 % at 4.0, 11 to 17 % at 4.6 J/m2. At 90 mV the crack reaches 9 um only about 15 % later at 5.3 than at 2.65 J/m2. Three flaws (`FLAWS=3`, 2.65 J/m2, 80 mV) join into one sheet after 98 s. No run crossed 22 um within its time limit (deepest 19.8 um). Runs: `results/through_runs.zip`.
### Not included
In `net_dendrite.py` and `match_2d.py`: cracks through grains. In all: Li strengthened by its small size, electronic conduction in LLZO, the free surface of the electrode (3D).
