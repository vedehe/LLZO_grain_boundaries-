# Step 6: active learning, sensitivity and Bayesian inference (review sections 7.1 and 7.4)

A surrogate (Gaussian process) learns from runs of the 3D model `step5_3d/through_grains.py` and then answers in a fraction of a second what a run needs minutes for. It is used to pick runs, to rank the uncertain inputs, and to compare the model with measurements. The model files are not changed.

120 new settings (524 runs, about 5 hours of computer time) plus the saved runs of step 5 that still count. Eleven inputs are varied together:

| input | range | | input | range |
|---|---|---|---|---|
| boundary / grain fracture energy | 0.2 to 1.2 | | exchange current / value of [B20] | 0.1 to 10 |
| grain fracture energy | 2.3 to 8 J/m2 | | grain size | 3 to 7 um |
| flaw depth | 4.5 to 8 um | | spread between boundaries | 0 to 50 % |
| strength of thin Li / bulk Li | 1 to 100 | | sliding drag (numerical) | 0.02 to 0.16 |
| diffusion of Li / 1e-14 m2/s | 0 to 4.5 | | wetted share of an empty patch (numerical) | 1e-5 to 0.1 |
| conductivity of LLZO | 0.01 to 0.1 S/m | | | |

The ranges are choices, and every result below depends on them. Every new setting has its own grain structure.

## Results
**1. The surrogate works, within the scatter of the grains.** 30 settings were kept aside for the test (`fig_surrogate.png`).

| | typical error of the surrogate | without a surrogate | scatter from one grain structure to the next | inside the 95 % range |
|---|---|---|---|---|
| starting voltage | 18 % | 35 % | 11 % | 25 of 27 |
| lithium speed, 1 to 3 um past the flaw | factor 1.5 | factor 3.2 | factor 1.4 | 15 of 16 |
| time to the first um | factor 1.4 | factor 3.7 | factor 1.4 | 26 of 27 |
| grains cut through (logit) | 0.62 | 2.22 | 0.31 | 25 of 27 |

**2. Letting the surrogate pick the runs has not clearly paid off yet.** After 24 runs each, the error with picked runs was 0.91 (starting voltage), 0.91 (speed), 1.03 (time to the first um) and 0.93 (path) times that with random runs, and the 95 % ranges all include 1 (for example 0.73 to 1.14). The large gain came from spreading 40 runs over all inputs at once. A grid as in the review (843,750 runs) is not needed.

**3. What matters** (Sobol indices with interactions, `fig_sensitivity.png`)
- *Starting voltage:* grain fracture energy 40 %, boundary / grain 36 %, everything else 8 % or less.
- *Speed, and time to the first um* (at the same voltage relative to the starting voltage): exchange current 93 % and 89 %. The boundary energy explains 1 % of the speed or less. If the exchange current were known to a factor of 2, it would still be the largest input (55 %) and the grain structure would matter nearly as much as all inputs together.
- *Path:* boundary / grain 96 %.
- *The two numerical settings* explain 3 % or less in the surrogate. That is small only next to the exchange current. In the same grains (`pairs.txt`, 2.65 J/m2, 90 mV) a wetted share of 0.1 instead of 0.001 makes the lithium 33 to 34 % faster (two structures) and the first um 27 to 41 % sooner (three). With 1e-5 the speed changes by 4 % or less and the first um comes 17 to 48 % later. The surrogate misses most of this effect on the speed, so the wetted share does need a physical basis.
- *Exchange current, same check:* ten times more current (0.3 to 3) makes the lithium 6.1 to 6.4 times faster.

**4. Does a tougher boundary slow the lithium?** (`slopes.txt`, S_G = d ln speed / d ln boundary energy, exchange current within a factor of 2, 1.4 to 1.6 times the starting voltage)

| boundary / grain | at the same cell voltage | at the same voltage relative to the starting voltage |
|---|---|---|
| 0.25 to 0.5 | -0.5 to -0.7 | +0.1 to +0.2 |
| 0.5 to 0.75 | -0.7 to -0.8 | +0.1 |
| 0.75 to 1.1 | -0.1 to -0.2, may be 0 | about 0 |

So a tougher boundary slows the lithium mainly because it raises the starting voltage. Once that is taken out, little or nothing is left, and above about 0.75 of the grain energy the benefit fades. The 95 % ranges are in `slopes.txt`.

Paired runs of the study on start and sustained growth (2.65 against 5.3 J/m2, five or six structures, 1.5 times the starting voltage; `start_vs_growth/relative_voltage.txt` in the project files) agree within the error: lithium speed from 7.5 to 9 um -0.39 (-0.74 to -0.04) at the same cell voltage and 0.00 (-0.39 to 0.38) at the same relative voltage. From 5.5 to 7.5 um the relative value is -0.20 (-0.42 to 0.02), slightly below the surrogate.

**5. Bayesian fit to independent measurements** (`fig_bayes.png`)
- Zhang et al. (Nature 652, 912, 2026) [Z26]: 20 % of about 100 grains cut through, in a dendrite grown at about 50 mV.
- Conductivity of the same composition, 1.03 mS/cm, quoted by Fincher et al. (Joule 6, 2794, 2022).
- Toughness 0.6 MPa m^.5, single crystal (Swamy et al., J. Electrochem. Soc. 165, A3648, 2018), or about 1.0 (literature value used by Athanasiou et al., Matter 7, 95, 2024).

| | before | fitted | 95 % range |
|---|---|---|---|
| boundary / grain | 0.70 | 0.60 | 0.33 to 0.86 |
| boundary energy (J/m2), toughness 0.6 | 2.8 | 1.8 | 1.0 to 3.3 |
| boundary energy (J/m2), toughness 1.0 | 2.8 | 2.7 | 1.4 to 4.8 |

[Z26] estimate 0.2 to 0.33 from their crack angles and simulations. That is at or below the lower end of this range. The flaw depth and the strength of Li are not determined by these data at all.

**6. The questions of the review**
- *Can the fracture energy be inferred from the speed?* Hardly: a speed measurement removes 18 % of the variance of the boundary energy, the starting voltage 60 %, the share of grains cut 50 % (invented experiments, five cells each).
- *Which measurement helps most?* Grains cut plus starting voltage of the same cells: 75 %; with the toughness of the grains 83 %. For the speed: an independent value of the exchange current at the Li/LLZO faces of a crack.
- *Can flaw size and fracture energy be exchanged for each other?* Between 4.5 and 8 um only a little (correlation 0.1 to 0.2 after the fit). Shallower flaws need finer patches and are not covered.
- *How sure are starting voltages?* After the fit, a factor of 1.5 up or down (95 %) for one cell.

## Do these results hold for a measured contact? (1 Jan 2027, `contact.py`, `contact.txt`)
The exchange current was varied from 0.1 to 10 times the value of [B20]. That is a contact resistance of 1700 down to 17 ohm cm2. The 15 ohm cm2 of Wang et al. (2021) lies just outside, 5 or less (Kazyak et al. 2020) far outside. No run of this step was made there.
- *Starting voltage at 17 ohm cm2, predicted:* 75 mV (57 to 99 for one structure) with boundary / grain 0.5, 100 mV (76 to 131) with 1.0. Later runs of the 3D model at 15 ohm cm2, which the surrogate has not seen: 87 and 108 mV (means of three structures). Inside the range, 8 to 14 % low.
- *Bayesian fit with 17 to 34 ohm cm2 only:* boundary / grain 0.58 (0.29 to 0.85) and boundary energy 1.7 (0.8 to 3.1) J/m2 with toughness 0.6, 0.57 (0.26 to 0.84) and 2.5 (1.2 to 4.5) with 1.0. Nearly the same as above.
- *Ranking for the speed:* the 93 % of the exchange current belongs to the full range of 0.1 to 10. With a contact as good as Kazyak's most of the voltage is lost in the LLZO, and the ranking has to be made again with the current as the input instead of the voltage.

## Checks against the review of 31 December
- *Timed-out runs counted as "no growth" (2.1):* of 98 saved runs with files that did not reach 9 um, 97 had physically stopped and 1 had timed out (5.3 J/m2, 95 mV, structure 4, 0.35 um patches). The tables for flaw depth, conductivity, own toughness and Li strength have no run files, so they could not be checked and are not used here. In the new runs only a physical stop counts as a stop.
- *Growth distance (2.3):* here always 1.6 um past the real depth of the flaw. Some saved runs stopped 2 to 4 um past the flaw, so the distance does matter.
- *Electric field (2.4):* here repeated until it changes by less than 1e-5 V. For normal inputs nothing changes (65 and 90 mV, one structure). With ten times the exchange current and 0.01 S/m the current balance was off by 15 % before, 0.005 % after.
- *Wetted share (3.2):* see 3 above and `pairs.txt`.

## Weak points
- The surrogate can only be as right as the 3D model. The crack rule leaves the boundaries too early between about 3.5 and 5 J/m2; an error of 0.5 (logit) on the share of grains cut is allowed for that, by judgement.
- Only one experiment gives the path, and its flaw is not known. "Grew at 50 mV" is taken as an upper limit for the starting voltage, although the cell had a needle electrode.
- Dendrites under polarised light gave 1.5 to 1.8 MPa m^.5 while growing (Athanasiou et al.), which is 14 to 20 J/m2. That is far above every value allowed here. It is not used, and not explained. Those dendrites were millimetres long, the ones here are about 10 um.
- 43 of the 524 runs ended at the time limit. They leave a wider voltage bracket or no speed, more often for wide cracks (speed for 16 of the 30 test settings only).
- Speeds are for the first 3 um past the flaw, not for a whole pellet.

## Files
| file | what it does |
|---|---|
| `run_point.py design.jsonl out.jsonl 4` | runs the 3D model for given inputs: brackets the starting voltage, then one run above it |
| `solver.py` | the 3D model with a variable wetted share and a converged field |
| `gp.py`, `data.py` | the surrogate, and how runs are read |
| `pick.py 12 b 5000 next.jsonl past first_out a_out r_out` | the next 12 most useful settings; also for other studies |
| `campaign.py`, `design.py` | picked against random runs |
| `past_runs.py` | which saved runs still count, and why |
| `contact.py` | checks the results at a measured contact resistance |
| `analyse.py`, `sensitivity.py`, `slopes.py`, `infer.py`, `pairs.py`, `figures.py` | results above |
| `*.jsonl`, `*.txt`, `*.json` | all runs and the printed tables |

Needs numpy, scipy, matplotlib. Order: `analyse.py`, `slopes.py past i_out a_out r_out t_out`, `infer.py past i_out a_out r_out t_out`, `figures.py`.
