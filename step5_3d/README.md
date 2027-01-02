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
| `thresholds.py` | the voltage search for everything below since 1 Jan 2027: first break and growth by 1, 2 and 4 um, with a record of every run |
| `threshold_tables.py` | all tables and two figures from those searches: `results/step5_thresholds.png`, `results/step5_surroundings.png` |
| `pressed_phase_field.py` | the other fracture model under the real Li pressure of a run |
| `large_flaw.py out.jsonl 100 rct=5` | the current at which a flaw of 5 to 400 um starts to grow, with a measured contact resistance; `at=.4` for single currents (time of the first crack, growth speed) |
| `compare_measurements.py`, `figure_measurements.py` | those runs next to Kazyak, Flatscher, Wang, Swamy, Gopal: `results/step5_measurements.png` |
| `surface_crack.py out.jsonl 5 h=6`, `figure_surface_crack.py` | the crack of Kazyak with its real shape, a sheet almost flat below the surface, in their cell (needs `pip install cutde`): `results/step5_surface_crack.png` |
| `channels_and_cracks.py 300 45 .4 1 900` | Li in open channels that also cracks the closed boundary between them, in one model |
| `channels_crack.py` | would Li in open channels crack the closed boundary beside them? |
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

"Starting voltage" here and below means the voltage at which a crack keeps growing. The first small break comes earlier, see the last section.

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
The voltage falls with the conductivity: about 60 and 76 mV at 0.03 to 0.1 S/m, 126 and 164 mV at 0.001 S/m, about 510 and 760 mV at 1.1e-5 S/m (corrected to 480 and 720 mV on 1 Jan 2027, see the last section). That last value, from [B20], is for undoped tetragonal LLZO, as the paper itself says. Doped LLZO conducts about a thousand times better.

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
Weak points: the spread is an assumption, nobody has measured it for LLZO. The flaw stands in upright boundaries, so its own boundaries are weak in the upright case (2.0 J/m2 on average) and tough in the flat case (3.2); part of the difference comes from there: with the flaw unchanged it is 7 %, see the last section. One flaw per structure, one draw of values per structure.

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

## Second outside review (1 Jan 2027): one rule for every voltage, and what the choices do
`thresholds.py` finds the voltages, `threshold_tables.py` makes every number below and `results/step5_thresholds.png` and `results/step5_surroundings.png`. Every single run, with the way it ended, is in `results/thresholds/*.jsonl`.

**What was wrong**
- *Unclear runs.* A run that hit its computer time, or was ended while Li was still building up, could count as "not grown". Now a run grew, stopped or stays open (`run_end.outcome`), and an open run sets no voltage, in every script. No saved voltage at 0.03 S/m was affected: one run (patch size 0.35 um, structure 4, 5.3 J/m2, 95 mV) did hit its computer time, but the run at 90 mV had grown, so its bracket of 85 to 90 mV was already right.
- *Electric field.* It was solved with two rounds per update. That is enough at 0.03 S/m (the same crack, times and pressures), but not at 1.1e-5 S/m: at 510 mV the current that reacted and the current that came in did not match at all. Now it is repeated until they agree within 1 part in 10^4, and a run that cannot do so counts as failed.
- *One word for two things.* "Starting voltage" was the voltage at which a crack keeps growing. The first break comes much earlier.
- *Different demands for growth at different flaw depths.* Now the first break and growth by 1, 2 and 4 um beyond the real depth of the flaw are found for all.

**First break and growth, 5 um flaw, ten grain structures, 0.7 um patches, brackets 2.5 mV wide**

| | 2.65 J/m2 (mV) | 5.3 J/m2 (mV) | tough / weak (95 % range) |
|---|---|---|---|
| bulk Li, first break | 33 (19 to 59) | 41 (29 to 66) | 1.26 (1.10 to 1.44) |
| bulk Li, grows 1 um | 64 | 80 | 1.24 (1.17 to 1.31) |
| bulk Li, grows 4 um | 66 (59 to 74) | 80 (71 to 94) | 1.22 (1.17 to 1.28) |
| strong thin Li (`indent`, `DIFF=1`), first break | 34 | 41 | 1.22 (1.09 to 1.36) |
| strong thin Li, grows 1 um | 63 | 75 | 1.19 (1.12 to 1.27) |
| strong thin Li, grows 4 um | 64 | 75 | 1.16 (1.12 to 1.21) |

The ranges cover the difference between grain structures. The width of the brackets alone moves the ratio 1.22 between 1.18 and 1.26. With the earlier 5 mV brackets the mean of 1.16 over three patch sizes could lie between 1.08 and 1.24 for that reason alone.

Breaks far below the growth voltage are small: they fill the ragged edge of the flaw and stop. The first-break voltage therefore depends on that edge, which is drawn by the patches, and should not be quoted as a material value. Once a crack gets 1 um deeper it nearly always goes on.

**Same flaw, other surroundings** (boundaries within 1 um of the flaw keep the mean energy; spread 50 %; bulk Li; relative to the same flaw with all boundaries alike)

| surroundings | voltage for 4 um | time to grow 4 um at 90 mV | new crack patches |
|---|---|---|---|
| random | x 0.97 (0.93 to 1.01) | x 0.99 (0.92 to 1.07) | x 1.11 |
| weak ones upright | x 0.93 (0.88 to 0.98) | x 0.87 (0.83 to 0.92) | x 1.00 |
| weak ones flat (9 structures) | x 0.99 (0.95 to 1.02) | x 1.21 (1.08 to 1.36) | x 1.71 |
| weak ones on one connected path | x 0.95 (0.89 to 1.01) | x 0.78 (0.69 to 0.87) | x 0.76 |
| reverse: only the flaw weaker, 2.0 J/m2 | x 0.96 (0.92 to 1.01) | x 0.94 (0.90 to 0.99) | x 1.00 |
| reverse: only the flaw tougher, 3.2 J/m2 | x 1.05 (1.00 to 1.10) | x 1.05 (1.02 to 1.09) | x 0.94 |

This corrects the earlier table "every boundary with its own fracture energy", where the flaw's own boundaries changed too. Upright weak boundaries lowered the voltage by 13 % there; with the flaw unchanged it is 7 %. What lies further on decides how fast the crack goes, more than whether it goes. Structure 4 with weak flat boundaries was stopped after more than an hour and is left out.

**Reaction rate of boundary faces / grain faces** (90 mV, bulk Li, the five of six structures in which both grow)

| ratio of reaction rates | 0.5 | 0.75 | 1 | 1.15 | 1.5 | 2 |
|---|---|---|---|---|---|---|
| crack speed, weak / tough boundaries | 0.67 | 0.90 | 1.00 | 1.09 | 1.30 | 1.51 |
| Li speed, weak / tough boundaries | 0.72 | 0.92 | 1.05 | 1.15 | 1.40 | 1.67 |

The 95 % ranges are wide, for example 0.82 to 1.21 at equal rates.

The faster growth along weak boundaries at 90 mV therefore comes from the faster reaction there (1.34 is used, from [B20]), not from the lower fracture energy. Below about 1 the order reverses.

**LLZO of 1.1e-5 S/m, field solved properly, three structures**

| structure | 2.65 J/m2 (mV) | 5.3 J/m2 (mV) |
|---|---|---|
| 1 | 460 to 480 | 780 to 800 |
| 2 | 440 to 460 | 520 to 540 |
| 3 | 520 to 540 | 820 to 840 |
| mean | 483 | 717 |

These replace the 510 and 760 mV above. Near these voltages the crack needs from one hour to four days. At 3e-4 and 1e-3 S/m the corrected field gives the earlier voltages within 15 mV (`thresholds/midk.jsonl`).

**Flaw depth, 0.5 um patches for all, growth by 2 um beyond the real depth, bulk Li, four structures**

| asked | real depth (um) | 2.65 J/m2 (mV) | 5.3 J/m2 (mV) | tough / weak (95 % range) |
|---|---|---|---|---|
| 3 um | 2.7 to 2.9 | 99 | 268 | 2.59 (1.57 to 4.27) |
| 4 um | 3.3 to 3.9 | 72 | 109 | 1.50 (1.34 to 1.68) |
| 5 um | 3.9 to 4.8 | 69 | 76 | 1.11 (0.92 to 1.34) |
| 8 um (2 um of growth only) | 6.3 to 7.9 | 62 | 63 | 1.03 (0.80 to 1.33) |

Tough boundaries help against shallow flaws and hardly at all against deep ones. The 3 um flaw is only six patches deep, so its voltages are too high: with 0.35 um patches it was 86 and 152 mV, ratio 1.74, and with strong thin Li 1.28. The trend holds, the size of it does not.

**Numerical choices, one at a time** (structures 1, 2 and 4, both energies, 5 um flaw, bulk Li)

None moves the voltage for 4 um by more than 5 mV, or its mean by more than 2 mV; tough / weak stays at 1.23 to 1.29 (1.27 with the usual values in these structures). Only the wetted share matters for the speed.

| choice (usual value) | tried | mean change of the voltage | time to grow 4 um at 90 mV |
|---|---|---|---|
| wetted share of an empty crack next to Li (0.001) | 1e-5 / 1e-4 / 0.01 / 0.1 | 0 / 0 / 0 / +0.8 mV | x 1.18 / 1.09 / 0.92 / 0.83 |
| neighbours joined up to (1.35 patches) | 1.15 / 1.25 / 1.5 | -0.4 / -0.4 / 0 mV | x 1.01 / 1.02 / 0.98 |
| breaks at this share of the energy (0.97) | 0.99 / 0.999 | +0.8 / +1.7 mV | x 1.02 / 1.02 |
| breaks per step (5) | 1 | 0 mV | x 1.00 |
| steps between field updates (5) | 1 | -0.4 mV | x 1.00 |
| electric grid (1.25 um) | 0.625 um | -0.4 mV | x 1.00 |
| smallest opening for flow (0.3 nm) | 0.1 / 1 nm | 0 / 0 mV | x 1.00 / 1.00 |

With a wetted share of 0.1 the distance between crack tip and Li shrinks by a third, so that distance is not a prediction. To try a value: `SET="wet=1e-4" python thresholds.py out.jsonl 1 2.65` (names in `SET` at the top of `through_grains.py`), `WMIN=1` for the opening in nm.


- *Limit on how fast Li flows* (`top`, 20): never reached in any of these runs, so changing it changes nothing.
- *Which patches count as neighbours* (1.35 patches): in the saved runs 12 of 255470 links join places that are not on one sheet and have no common neighbour.
- *How full a gap must be to count as Li:* 25, 50, 75 or 90 % moves the Li front by less than 0.1 um.
- *Refused patches:* 3 of 1793 in nine new runs; too few to say where they lie.
- *Counting grains cut through:* the real patch size gives the same table. With other section directions or distances the energy that gives 20 % stays at 3.03 to 3.18 J/m2; if pieces down to 0.5 um are counted it is 2.70 (0.7 um patches) and 3.05 (0.5 um).
  That energy is fitted to the 20 % of [Z26]. It is not a test of the model.

**The other fracture model under real pressure** (`pressed_phase_field.py`). A crack with its Li pressure is taken from a run and frozen, and both models break 25 um2 more. Share of the new crack within 0.4 um of a boundary, four structures (chance: 0.47): this model 0.95 / 0.82 / 0.77, phase field 0.74 / 0.62 / 0.54 at 2.65 / 4 / 5.3 J/m2. Both leave the boundaries as they get tougher, and the phase field holds to them less. Its grid is coarse here (0.25 um, band 0.5 um) and the crack moves on by only about 0.6 um, so this shows the direction, not the size. Neither model is the truth.

**Would Li in open channels crack the boundary between them?** (`channels_crack.py`) One-way check with the front at 300 um depth, 0.4 mA/cm2, dendrites 45 um apart, three structures. Energy released by the next piece of closed boundary / energy it costs (2.65 J/m2): bulk Li 0.6 to 1.1 at 240 to 250 MPa, strong thin Li 2.1 to 2.6 at about 350 MPa, where even the grain is at its limit (1.0 to 1.4). So with strong Li the open-channel dendrite should turn into a cracking one. The channels do not widen here, so this is not yet a coupled model.

## Measured contact resistance, large flaws and the critical current (1 Jan 2027)

All runs before this section use the reaction rate of [B20], which is a contact resistance of 170 ohm cm2. Measured values are 15 (Wang 2021), below 5 (Kazyak 2020) and below 0.08 ohm cm2 (Krauskopf 2020, an upper limit on a clean microelectrode, an ideal case; the real value could not be resolved). `rct=` sets it.

- **With a good contact the voltage of the cell is not a threshold any more.** Most of it is lost in the LLZO. What counts is the current. All growth voltages above (66 and 80 mV for a 5 um flaw and so on) belong to 170 ohm cm2. At 15 ohm cm2 the same flaws need 87 mV (weak) and 108 mV (tough, means of structures 1 to 3), about 4.4 and 5.7 mA/cm2. Tough boundaries still need more.
- **Critical current** (`large_flaw.py`, uniform LLZO, 2.65 J/m2): 7.7, 2.6, 1.0, 0.44, 0.18, 0.076 mA/cm2 for flaws of 5, 20, 50, 100, 200, 400 um at 5 ohm cm2 and 0.03 S/m. With 5.3 J/m2 1.4 times more (1.5 to 1.6 at 5 um). Strong thin Li gives the same within 7 %. Patch size, grid, box: 15 % or less at 5 and 15 ohm cm2. At 0.08 ohm cm2 the grid is too coarse for deep flaws (0.59 against 0.35 mA/cm2 at 400 um with a finer grid): do not use those.
- **Against measurements** (`results/measurements.txt`, `results/step5_measurements.png`), nothing fitted, flaw depth not known from the papers: Kazyak 2020, 13 cells with annealed Li, highest safe current 2 to 37 mA/cm2 (Fig. S6, read off the plot): flaws of about 25 um at 2 mA/cm2, 9 um at 5, below 5 um above 7.7. (The 0.2 to 0.3 mA/cm2 in that paper is where the filaments start to branch, not where they start.) Flatscher (contact resistance 13 to 2335 ohm cm2): no single flaw fits; the model falls about as 1/resistance, the measurement more slowly.
- **Growth speed of one crack**, 15 ohm cm2: from a 100 um flaw 62 and 129 nm/s at 0.3 and 0.4 mA/cm2 (Wang: 82, 131) but no growth at 0.1 and 0.2 (Wang: 15, 56). From 200 um 178 to 413 nm/s at 0.2 to 0.4, from 400 um 182 to 994 at 0.1 to 0.4: 3 to 12 times too fast. A finer grid or finer patches move these speeds by about 25 %, and the time of the first crack near the critical current by up to three times.
- **Growth speed of one crack at high current, Kazyak 2020 Fig. 8**: 0.09 to 0.36, 1.95, 4.6 to 6.8 and 12.5 to 16.9 um/s at 0.5, 1, 2 and 5 mA/cm2. With half discs (5 ohm cm2, 0.03 S/m, 2.65 J/m2): 53 um deep none, 0.19, 0.87 and 2.7 um/s, 5 to 10 times too slow; 175 to 250 um deep 0.7 to 1.1, 1.5 to 2.3, 3.8 to 5.7 and 13 to 19 um/s. The real crack is no half disc, see the next section.
- **Porz 2017**, LLZTO single crystals, 0.02 S/m, all 13 cells shorted in the steps of 1 or 5 mA/cm2: ground surface, flaws estimated at 30 to 50 um: the model needs 0.7 to 1.3 mA/cm2 (5 ohm cm2; 0.8 for 30 um at 15), which agrees. Polished surface, flaws estimated at 0.4 to 1 um: the model needs 11 to 30 mA/cm2, which does not. Porz et al. conclude that both surfaces hold defects severe enough.
- **Short-circuit time**, Swamy 2018, 2 mm single crystals: about 12 to 80 s at 10 mA/cm2 (measured 37 to 68 s); 30 to 115 s at 5 mA/cm2 (measured about 300 s, none by 240 s): too fast there. The wide range comes from the last part, where the crack is deeper than any run.
- **Time of the first crack**: 1 to 19 minutes at 0.1 to 0.4 mA/cm2 for flaws of 100 to 400 um, and never below the critical current. This replaces the times of step 2.
- **Channels and cracks in one model** (`channels_and_cracks.py`; front 300 um deep, 0.4 mA/cm2, dendrites 45 um apart, 15 ohm cm2, `results/channels_and_cracks.txt`, `channels_*.npz`). With strong thin Li the boundaries beside the channels crack after 1 to 8 minutes, but the front does not get faster: 18 to 28 nm/s with cracks in three structures, 19 to 29 without in two. The cracks are about 20 nm wide, hold 2 to 4 % of the Li and run just below the front. With bulk Li almost nothing cracks (85 to 142 nm/s). Wang measured 131 nm/s, which lies between this net (too slow with strong Li) and a single crack from a large flaw. With cracks the runs follow only 9 to 14 um of growth. What happens once a crack overtakes the front is not known.

## The crack of Kazyak et al. with its real shape (1 Jan 2027, `surface_crack.py`)

**Correction.** This file said that their crack was "53 um deep and about 0.6 mm long", as if it stood upright. Their sections (Figs S7, 8D) show a sheet that leaves the surface at about 45 degrees and then runs almost flat below it: 53 um deep at 0.46 mm from the line where it meets the surface. 0.6 mm is the length of the scratch it starts from. The crack had grown about 60 um past the scratch.

The model has that shape (taken from their section, not calculated), exact elasticity of a half space with a free surface, and their cell: two electrodes of 0.5 x 1.06 mm side by side on a 1.09 mm pellet, total current fixed. Conductivity 0.055 S/m from their impedance (16 kohm, Fig. 2F), 5 ohm cm2. Nothing is fitted. Results in `results/surface_crack.jsonl`, figure `results/step5_surface_crack.png`.

| growth along the surface (um/s), 6 um elements | 0.5 mA/cm2 | 1 | 2 | 5 |
|---|---|---|---|---|
| real shape, 2.65 J/m2 | 0.54 | 1.1 | 3.1 | 13 |
| real shape, 5.3 J/m2 | 0.30 | 0.79 | 1.9 | 8.2 |
| the same with other inputs or elements, 5.3 J/m2 | 0.27 to 0.37 | 0.56 to 1.3 | 1.9 to 2.3 | 5.4 to 10 |
| half disc 53 um deep, 2.65 J/m2 | none | 0.19 | 0.87 | 2.7 |
| measured | 0.09 to 0.36 | 1.95 | 4.6 to 6.8 | 12.5 to 16.9 |

- At the same fracture energy it is 4 to 6 times faster than the half disc of the same depth. The main reason is size: the sheet is 53 um deep but about 110 um wide measured along itself (a half disc of 100 um gives 6.8 um/s at 5 mA/cm2). The thin LLZO above it adds little: a flat sheet of the same outline (`flat=`, 8 um elements, 2.65 J/m2, 5 mA/cm2) gives 11.7, 10.6 and 9.2 um/s at 30, 53 and 300 um depth (`results/surface_crack_flat.jsonl`).
- With 2.65 J/m2 it is right at 5 mA/cm2, 1.5 to 2.2 times too slow at 1 and 2, and 1.5 to 6 times too fast at 0.5. With 5.3 J/m2: 1.5 to 3.6 times too slow at 1 to 5, right at 0.5. The fracture energy of their LLZO is not known. The model rises by 25 to 27 times from 0.5 to 5 mA/cm2, the measurement by 35 to 190.
- Changed one at a time (5.3 J/m2, 1 and 5 mA/cm2): conductivity 0.03 or 0.08 S/m, contact 1 ohm cm2, strong and diffusing Li, width 60 or 200 um, length 100 or 250 um, distance between the electrodes 1 or 2.5 mm, no Li in the scratch, 0.5 um of old Li in the crack, factor of the crack rule 0.8 or 1.25. Largest changes: 1.6 times (contact 1 ohm cm2, and conductivity 0.03 S/m, both faster; width 60 um and conductivity 0.08 S/m 1.3 to 1.5 times slower).
- Elements of 8, 6, 5 and 4 um: 9.0, 8.2, 6.3, 7.7 um/s at 5 mA/cm2 and 0.81, 0.79, 0.75 at 1 (5.3 J/m2); 13.3, 13.3, 11.6 and 1.38, 1.11, 1.15 (2.65 J/m2). The scatter is a quarter or less, without a clear trend. The 4 um run was made at 5 mA/cm2 only. Growth over 60 um instead of 30 um gives 0.78 of the speed at 5 mA/cm2 and 0.94 at 1.
- The crack runs ahead: the Li front was still 15 to 30 um behind when the crack had grown 30 um. Which of the two their video shows is not certain.
- Checks (`surface_crack.py check`, `cell`): opening and compliance of round cracks within 3 % of theory deep in the LLZO. The energy release read from the last open element scatters by 12 %, and a factor for the depth below the surface corrects it (0.45 to 1.03). Cell resistance changes by 0.6 % on a finer grid.
- Limits: the direction of the sheet is put in; uniform LLZO without grains; start from an empty crack; the front is only a few elements below the surface near the mouth.

**How to read the results**
- `front_at_depth.py` is a local 3D model of the front with one resistance for the rest of the pellet. It does not grow a dendrite through the pellet.
- Bulk Li, strong thin Li and diffusion are alternative cases. Which one is right is not known.
- Still missing: wetting and the Li/LLZO interface, Li sliding along LLZO, stack pressure, crystal direction, residual stress, electronic conduction, and a dendrite followed through a whole pellet.
