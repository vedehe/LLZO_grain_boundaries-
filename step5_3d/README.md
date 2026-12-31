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
| `own_toughness.py` | every boundary with its own fracture energy: `results/step5_own_toughness.png` |
| `crack_rule.py` | checks of the crack rule: another fracture model, the sliding drag, refused patches: `results/step5_crack_rule.png` |
| `phase_field.py` | that other fracture model (needs `pip install numba`) |
| `lithium_strength.py` | Li that is stronger when it is thin, and Li that diffuses: `results/step5_lithium_strength.png` |
| `cut_through_count.py` | share of grains cut through, counted as in the experiment of [Z26]: `results/step5_cut_through.png` |
| `channels_across.py` | how many boundaries must hold channels before one leads across |
| `compare_through_grains.py` | table and `results/step5_through_grains.png` from the runs in `results/through_runs/` |
| `compare_2d_3d.py` | crossing voltages of 2D and 3D side by side: `results/step5_2d_vs_3d.png` |
| `compare_with_paper.py` | growth speed against Fig. 4 of [W21], 20 um pieces |
| `front_at_depth.py` | the same net with its front already deep inside a thick pellet |
| `speed_in_thick_pellet.py` | estimate of the speed in pellets of 0.8 to 2 mm: `results/step5_speed_thick.png` |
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

**Why the net grows 20 to 25 times too slowly (31 Dec 2026).** (Bulk Li. Thin Li is stronger and makes the net slower again, see below.) The speed depends on the driving voltage at the Li front: 0.2 nm/s at 0.9 mV, 6 at 6.7 mV, 37 at 22 mV, 190 at 67 mV. In the 20 um piece this voltage is at most 7 mV at 0.4 mA/cm2. Deep inside a pellet of [W21] (0.8 to 2 mm) it is ten times higher or more. `speed_in_thick_pellet.py` carries this over, with nothing fitted to [W21]:

| speed (nm/s) at 0.1 / 0.2 / 0.3 / 0.4 mA/cm2 | |
|---|---|
| model, 20 um piece | 0.7 / 2.2 / 4.2 / 6.5 |
| estimate, 1.4 mm, net across the whole pellet | 6.5 / 16 / 26 / 37 |
| estimate, 1.4 mm, separate dendrites 20 um wide | 12 / 35 / 65 / 99 |
| measured [W21] | 15 / 56 / 82 / 131 |

A net across the whole pellet cannot reach the measured speed at any thickness: with all the current it would grow at 69 nm/s at 0.4 mA/cm2. Separate dendrites also draw current from the LLZO around them. Direct 3D runs with the front at 300 um (`front_at_depth.py`): 22 to 49 nm/s for the full net, 77 to 102 nm/s for separate dendrites.
Weak points: the estimate gives faster growth in thicker pellets (about twice from 0.8 to 2 mm), while [W21] find the same speed; above 67 mV the speed law is extended, not calculated; and the pressure deep inside (100 to 280 MPa at 300 um) may crack boundaries, which is left out.

**Dead ends in the net (`channel_growth.py`).** Li started in eight channels that end inside the LLZO, 3 to 13 um deep, at 0.4 mA/cm2. It stopped in all of them, at 46 to 57 MPa, several times below what would crack the LLZO. The net-like dendrite therefore needs channels that already lead across. With 30 % of boundaries open 4 of 8 structures have such a way, with 70 % all have (`channels_across.py`).

**Every boundary with its own fracture energy (31 Dec 2026, review section 2.4).** Before, all boundaries had the same mean, with +-10 % from place to place. `Grains(..., between=.5, order='upright')` gives each boundary its own value; `own_toughness.py` makes this table (ten grain structures, 5 um flaw, mean over all boundary area 2.65 J/m2, "spread" = standard deviation / mean, log-normal).

| boundaries | starts at (mV) | against all alike (95 % range) | speed 6 to 8.5 um at 90 mV | energy of the boundaries broken (J/m2) | new patches at 8.5 um |
|---|---|---|---|---|---|
| all alike | 66 | | | 2.65 | 213 |
| spread 25 %, random | 66 | x 0.99 (0.93 to 1.06) | x 0.88 (0.75 to 1.03) | 2.40 | 232 |
| spread 50 %, random | 64 | x 0.96 (0.89 to 1.04) | x 0.91 (0.66 to 1.24) | 1.86 | 306 |
| spread 50 %, weak ones upright | 58 | x 0.87 (0.80 to 0.94) | x 1.10 (0.96 to 1.26) | 1.86 | 237 |
| spread 50 %, weak ones flat (9 structures) | 66 | x 1.01 (0.91 to 1.11) | x 0.79 (0.64 to 0.98) | 1.97 | 399 |
| all alike at 1.8 J/m2 | 54 | x 0.82 (0.80 to 0.84) | x 1.27 (1.19 to 1.36) | 1.80 | 266 |

The crack does pick the weak boundaries, but a random spread does not lower the starting voltage measurably, although boundaries that are all that weak would lower it by 18 %. Where the weak ones lie matters: upright they lower the voltage by 13 %, flat they make the crack spread sideways and slow it down.
Weak points: the spread is an assumption, nobody has measured it for LLZO. The flaw stands in upright boundaries, so its own boundaries are weak in the upright case (2.0 J/m2 on average) and tough in the flat case (3.2); part of the difference comes from there. One flaw per structure, one draw of values per structure.

**Is the crack rule right? (31 Dec 2026, review section 2.7)** `crack_rule.py` makes the numbers below.
- *Another fracture model.* `phase_field.py` breaks the same round flaw in the same grains with the same even pressure, but has no list of directions, no fitted factor, no drag and no refused patches. Share of the new crack in boundaries, six grain structures, measured the same way in both (the measure misses corners, so it does not reach 100 %):

| boundary (J/m2) | 1.59 | 2.65 | 3.3 | 4.0 | 5.3 |
|---|---|---|---|---|---|
| crack rule of this model | 81 % | 79 % | 66 % | 19 % | 13 % |
| phase field | 76 % | 76 % | 63 % | 39 % | 19 % |

  At 4 J/m2 this model leaves the boundaries too early; a finer phase-field grid (three structures) keeps that gap, 40 against 22 %. Results between about 3.5 and 5 J/m2 are therefore uncertain.
- *One flat boundary.* It turns the crack below 0.72 / 0.57 / 0.53 / 0.23 of the grain energy at 30 / 45 / 60 / 90 degrees. Phase field, finest grid: 0.62 / 0.51 / 0.40 / 0.29. Its values still fall by 0.03 to 0.09 when the grid is made twice as fine, so they are good to about 0.1.
- *Sliding drag* (`DRAG`, .04). From .02 to .16 the starting voltage rises from 63 to 69 mV (2.65 J/m2) and from 79 to 82 mV (5.3 J/m2), six structures. Tough / weak stays at 1.18 to 1.25.
- *Refused patches.* 25 of 123188 in the 391 earlier runs with all properties. In 249 newer runs 15 of 59494, 13 of them inside grains. They do not steer the cracks.

**Li is stronger when it is thin (1 Jan 2027, review table row 8).** The creep law of these models was measured on foil 0.75 mm thick, at up to 0.02 /s (LePage 2019). The Li in the cracks is 20 to 50 nm thick, and with that law it would flow back at about 5 /s. Measured strength of small Li: 1 MPa at 600 um and 2 MPa at 15 um between plates (Stallard et al.); hardness 7.5 MPa at 10 um and 43 MPa at 0.25 um (Fincher et al., Acta Mater. 2020); pillars 15 MPa at 9.45 um and 105 MPa at 1.39 um (Xu et al., PNAS 2017); coated particles about 50 MPa at 0.6 um (Ding et al., Scripta Mater. 2026); whiskers 12 to 244 MPa (Zhang et al., Nature Nanotech. 2020).
Two settings, for `through_grains.py`, `net_dendrite.py` and `channel_growth.py`: `LI=layers`, `LI=indent` or `LI=10` (times bulk), and `DIFF=1` (Li also diffuses along the crack, D = 1e-14 m2/s). Without them everything is as before. `LI=indent DIFF=1` is the most complete case. Example: `LI=indent DIFF=1 python through_grains.py 2.65 80 1 out.npz`.

| Li in the crack | structures | 2.65 J/m2 (mV) | 5.3 J/m2 (mV) | tough / weak (95 % range) |
|---|---|---|---|---|
| half of bulk | 6 | 70 | 112 | 1.52 (1.04 to 2.21) |
| bulk (used so far) | 10 | 66 | 80 | 1.20 (1.13 to 1.27) |
| 4 times bulk | 6 | 63 | 75 | 1.18 (1.09 to 1.29) |
| 100 times bulk | 6 | 61 | 72 | 1.19 (1.11 to 1.27) |
| size law from layers | 9 | 62 | 74 | 1.19 (1.11 to 1.27) |
| size law from indentation | 9 | 62 | 72 | 1.15 (1.08 to 1.22) |
| layers law + diffusion | 6 | 64 | 76 | 1.18 (1.11 to 1.25) |
| indentation law + diffusion | 10 | 65 | 74 | 1.14 (1.10 to 1.19) |

- *5 um flaw:* the starting voltage falls by at most 10 %, and which size law is used hardly matters. Once Li no longer flows back, the voltage alone sets its pressure.
- *3 um flaw, four structures, indentation law + diffusion:* 80 and 102 mV, tough / weak 1.28 (1.21 to 1.36); without diffusion 75 and 94 mV, 1.25. With bulk Li it was 86 and 152 mV, 1.74. Most of that large gain came from soft Li flowing back out.
- *Flaw depth formula of step 3:* no longer holds for such Li. The critical depth at 2.65 J/m2 is 1.6 um at 43 mV, 1.0 at 60 mV and 0.6 at 100 mV, instead of 3.6 um, and twice as stiff LLZO tolerates 2.5 um at 43 mV.
- *Net in open channels:* 2.7 nm/s instead of 6.5 in the 20 um piece at 0.4 mA/cm2. With the front at 300 um, separate dendrites 45 um apart grow at 19 to 27 nm/s instead of 77 to 102 (three structures); 32 to 40 with 4.5 times faster diffusion (one structure). Strong Li is hard to push forward through a channel. The estimate for thick pellets above therefore holds only for bulk Li. The pressure reaches about 340 MPa, enough to expect cracks, which are left out there.
Weak points: both size laws are carried on from 0.25 um or 15 um to 20 to 50 nm. The speed of diffusion along the Li/LLZO interface is not known. Li is taken to stick to LLZO; if it slides, it acts softer. The 2D model (step 4) still uses bulk Li.

First runs, three grain structures, one reaction rate everywhere (90 mV): 59 to 66 % along boundaries at 3.3, 26 to 41 % at 4.0, 11 to 17 % at 4.6 J/m2. Three flaws (`FLAWS=3`, 2.65 J/m2, 80 mV) join into one sheet after 98 s. No run crossed 22 um within its time limit (deepest 19.8 um). Runs: `results/through_runs.zip`.
### Not included
In `net_dendrite.py` and `match_2d.py`: cracks through grains. In all: electronic conduction in LLZO, the free surface of the electrode (3D).
