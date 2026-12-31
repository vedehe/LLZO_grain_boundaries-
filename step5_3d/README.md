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
| `weak_or_tough.py` | weak against tough boundaries in ten grain structures: starting voltage, speed, and what makes the speeds differ |
| `patch_size.py` | starting voltages with 0.7, 0.5 and 0.35 um patches from the same flaw; `patch_size.py find 1 0.5` finds them for one structure |
| `flaw_and_conductivity.py` | starting voltage against flaw depth and conductivity: `results/step5_flaw_and_conductivity.png` |
| `cut_through_count.py` | share of grains cut through, counted as in the experiment of [Z26]: `results/step5_cut_through.png` |
| `channels_across.py` | how many boundaries must hold channels before one leads across |
| `compare_through_grains.py` | table and `results/step5_through_grains.png` from the runs in `results/through_runs/` |
| `compare_2d_3d.py` | crossing voltages of 2D and 3D side by side: `results/step5_2d_vs_3d.png` |
| `compare_with_paper.py` | growth speed against Fig. 4 of [W21] |
| `export_view.py` | packs runs into the web page that can be turned and played |

`python see_the_3d_dendrite.py` in the main folder opens the 3D view.

### Taken from [W21]
Grains 5 to 10 um, conductivity 0.028 S/m, 30 ohm cm2 for two interfaces, currents 0.1 to 0.4 mA/cm2, and the look of the net in Fig. 2 (cells about 1 um, channels about 0.1 to 0.2 um thick, read by eye).
### Assumed
70 % of boundaries hold channels; 25 % of the links are missing; channel thickness 120 nm on average. `ENTER=through` (used so far) starts the Li in a channel that leads across, `ENTER=dead` in one that ends inside the LLZO. The net pattern itself is therefore an input. Where Li goes in it, and how fast, is calculated.
### Seams between boundary faces
In `net_dendrite.py` on its own (the run `sheet_2.65_125mV_s0.npz`), small gaps where faces meet hold the crack together, so its 125 mV shows the shape of the Li, not the voltage needed. `match_2d.py` corrects this (`tiles`) and lets faces slide.
### Correction of the crack rule (29 Dec 2026)
`BETA` in `net_dendrite.py` was 5.0, fitted to a smooth crack front. A growing front is rough, and with 5.0 a short crack broke at about 0.72 of the pressure of theory. It is now 2.4 to 3.1, depending on the patch size, fitted to a growing half disc. The old runs of `match_2d.py disc` and `grains` gave voltages that were too low (`results/old_3d_crack_rule/`, not to be used). A short flat crack now starts at 40 to 45 mV (2.65 J/m2) and 60 to 65 mV (5.3 J/m2). `match_2d.py strip` had its own fitted value and is unchanged. The sheet run in `results/net_runs` still has the old value.
### Cracks through grains (`through_grains.py`)
The crack is made of small patches added at its front as it grows (0.7 um). Inside a grain the front turns to the direction of largest opening stress ahead of it and breaks when the energy release reaches 5.3 J/m2. It moves onto a boundary when that needs less, allowing for the sharp turn and twist. Checks: pressure of a round crack within 4 % of theory on average, its opening within 3 %; a crack tilted 45 degrees turns by about 50 degrees (theory 53) and ends within 3 degrees of flat; boundaries met at 60 and 90 degrees catch the crack at the energy theory gives, at 30 degrees somewhat too low.
The electrode is treated as a mirror plane, and the piece is 40 um wide and 22 um thick.

**Reaction rate and conductivity (30 Dec 2026).** Crack faces on a boundary now react 1.34 times as fast as faces inside a grain, and boundaries conduct 0.45 times as well over 10 nm, as in step 4. Before, one reaction rate and one conductivity were used everywhere; `REACTION=same CONDUCT=same` gives that back exactly.

| result (5 um flaw, ten grain structures, own properties) | 2.65 J/m2 | 5.3 J/m2 |
|---|---|---|
| voltage at which it starts to grow (mV), 0.7 um patches | 55 to 75, mean 63 | 65 to 95, mean 81 |
| the same with 0.5 um patches | 55 to 75, mean 64 | 55 to 85, mean 73 |
| share of the new crack along boundaries, 90 mV | 86 to 92 % | 2 to 10 % |
| crack at 6 um, 90 mV (s) | 54 | 81 |
| lithium speed from 6 to 9 um, 90 mV (nm/s) | 53 | 42 |

`weak_or_tough.py` makes this table and `results/step5_weak_or_tough.png` from `results/own_property_runs.zip` (226 runs). The conductivity of the boundaries changes the speed by less than 1 % on average; the reaction rate makes cracks through grains 21 % slower.

**How much boundary toughness raises the starting voltage (31 Dec 2026).** The first comparison of patch sizes gave 28 % with 0.7 um patches and 14 % with 0.5 um (`results/starting_voltages.txt`, also the table above). Two things were wrong in it. The crack rule had one factor, fitted at 0.7 um, so cracks of finer patches broke at too little pressure (4 % at 0.5 um, 7 % at 0.35 um). And in several structures the starting flaw had another shape or place when the patches changed. Now the factor is set for each patch size (`beta0` in `through_grains.py`; 0.7 um is unchanged) and every patch size starts from the same flaw. `patch_size.py` makes this table and `results/step5_patch_size.png` from `results/starting_voltages_same_flaw.txt`; the runs are in `results/same_flaw_runs.zip`.

| patches | 2.65 J/m2 (mV) | 5.3 J/m2 (mV) | tough / weak (95 % range) |
|---|---|---|---|
| 0.7 um | 67 | 80 | 1.20 (1.13 to 1.27) |
| 0.5 um | 70 | 79 | 1.13 (1.04 to 1.23) |
| 0.35 um | 66 | 77 | 1.16 (1.07 to 1.25) |
| mean of the three, structure by structure | | | 1.16 (1.10 to 1.22) |

There is no steady trend with the patch size, so the size is now about 16 %, for one 5 um flaw in ten grain structures. A flat crack inside one boundary would give 41 %. In a single structure the voltage still moves by up to 10 mV, once 15 mV, between patch sizes. Speeds with 0.7 um patches are unchanged; those with 0.5 um were run with the old factor and are probably a little too high.

**Flaw depth and conductivity (31 Dec 2026).** Both were fixed by hand before (5 um, 0.03 S/m). `flaw_and_conductivity.py` makes this table.

| flaw depth | 2.65 J/m2 (mV) | 5.3 J/m2 (mV) | tough / weak (95 % range) | patches, structures |
|---|---|---|---|---|
| 3 um | 86 | 152 | 1.74 (1.18 to 2.55) | 0.35 um, 4 |
| 4 um | 68 | 94 | 1.39 (1.31 to 1.47) | 0.35 um, 4 |
| 5 um | 66 | 78 | 1.17 (0.99 to 1.38) | 0.35 um, 4 |
| 6.5 um | 58 | 68 | 1.17 (1.09 to 1.26) | 0.7 um, 5 |
| 8 um | 56 | 66 | 1.18 (1.08 to 1.29) | 0.7 um, 5 |

With 0.7 um patches the 3 and 4 um flaws are only about five patches deep, and the voltages come out up to twice too high (138 mV, and none up to 250 mV, for 3 um). Those values are in the same file, but are not used.
The voltage falls with the conductivity: about 60 and 76 mV at 0.03 to 0.1 S/m, 126 and 164 mV at 0.001 S/m, about 510 and 760 mV at 1.1e-5 S/m. That last value, from [B20], is for undoped tetragonal LLZO, as the paper itself says. Doped LLZO conducts about a thousand times better.

**Grains cut through, against an experiment.** Zhang et al., *Nature* 652, 912 (2026) [Z26] found 20 +- 1 % of about 100 grains cut through in Li6.6La3Zr1.6Ta0.4O12. `cut_through_count.py` counts the model in the same way. It reaches 20 % when a boundary holds 3.05 J/m2 (0.7 um patches) or 3.14 J/m2 (0.5 um), 57 to 59 % of the grain. At 2.65 J/m2 it cuts through 8 %, at 5.3 J/m2 98 %. They estimate 20 to 33 % from their own simulations and the measured crack angles. The model has only 40 x 40 x 22 um and one flaw, so this is a rough comparison.

**Dead ends in the net (`channel_growth.py`).** Li started in eight channels that end inside the LLZO, 3 to 13 um deep, at 0.4 mA/cm2. It stopped in all of them, at 46 to 57 MPa, several times below what would crack the LLZO. The net-like dendrite therefore needs channels that already lead across. With 30 % of boundaries open 4 of 8 structures have such a way, with 70 % all have (`channels_across.py`).

First runs, three grain structures, one reaction rate everywhere (90 mV): 59 to 66 % along boundaries at 3.3, 26 to 41 % at 4.0, 11 to 17 % at 4.6 J/m2. Three flaws (`FLAWS=3`, 2.65 J/m2, 80 mV) join into one sheet after 98 s. No run crossed 22 um within its time limit (deepest 19.8 um). Runs: `results/through_runs.zip`.
### Not included
In `net_dendrite.py` and `match_2d.py`: cracks through grains. In all: Li strengthened by its small size, electronic conduction in LLZO, the free surface of the electrode (3D).
