# LLZO grain-boundary model

Material: undoped Li7La3Zr2O12 (LLZO), as in both papers. (The earlier Ta-doped LLZTO values are not used here.)

- **[B20]** Barai et al., *J. Electrochem. Soc.* 167, 100537 (2020): grain structure, equations 1 to 6, constants
- **[M22]** Monismith, Qu, Dingreville, *J. Mech. Phys. Solids* 160, 104791 (2022): atomic boundary, atomic potential, cohesive law

## See the dendrite in 3D
`python see_the_3d_dendrite.py` (or press Run in VS Code) opens it in your browser: turn it, play the growth, zoom. Add a current and a structure number to grow a new one: `python see_the_3d_dendrite.py 0.4 1` (about 10 minutes).
To grow a crack that may cut through grains, give the word cut, boundary energy, voltage and structure number: `python see_the_3d_dendrite.py cut 2.65 80 1` (about 5 minutes).
`python see_the_dendrite.py` shows the growth in a cross-section, with cracking.
What these steps calculate, and a correction to the lattice of steps 2 and 3: `step5_3d/README.md`.
Machine learning on top of the 3D runs (which inputs matter, and what published data say about the boundary energy): `step6_uncertainty/README.md`. `cd step6_uncertainty` and `python figures.py` redraws its figures.

Does the place of the weak boundaries matter, at the same set of energies? `step7_layout/README.md`, figure `results/step7_layout.png`, runs in `results/layout`.

## See the first models
Open `see_the_model.py` in VS Code and press Run, or in a terminal in this folder: `python see_the_model.py`
It grows one crack through the grains, opens a window with the animation, and saves it in `results/my_runs/`. Change the three numbers at the top to try other cases.
If a package is missing: `pip install numpy scipy matplotlib`

`parameters.py` holds every constant with its source. `run_end.py` holds the words for how a run ended and the one definition of the lithium front, used by the 2D and the 3D models. A run that could not be solved, or that ran out of computer time, is never counted as a result.

## Step 1: structure (`step1_structure/`)
| file | what it does |
|---|---|
| `llzo_crystal.py` | cubic LLZO crystal and the Buckingham-Coulomb potential of [M22] Table 1 (LAMMPS) |
| `elastic_check.py 0 1 2` | lattice constant and stiffness of the crystal, to compare with [M22] |
| `atomic_grain_boundary.py` | the Sigma5(310) boundary: `relax first last`, then `anneal files`, `settle files`, `bulk` |
| `best_boundary.xyz`, `best_boundary.data` | the lowest-energy boundary found (open the .xyz in OVITO or VESTA; .data is for LAMMPS) |
| `microstructure.py` | 500 x 437 nm grain structure of [B20] with 10 nm boundaries |

## Step 2: physics (`step2_physics/`)
| equation | where |
|---|---|
| [1] charge balance, div(k grad phi) = 0 | both models |
| [2] Butler-Volmer with stress | both models |
| [3] i0 proportional to (Li concentration)^0.5 | both models |
| [4] stress-induced electrochemical potential | `localized_model.py` |
| [5] force balance, Li elastic-plastic with yield s0 + H ep^m | `localized_model.py` (finite elements), `generalized_model.py` (spring lattice) |
| [6] element breaks when psi = f.du/2 exceeds its threshold (grain 5.3 J/m2, boundary half, +-10 %) | `generalized_model.py` |
| Faraday's law, Li filling of cracks joined to the electrode | `generalized_model.py` |
| [M22] cohesive law of the boundary | `parameters.py`; used for comparison only |

**Why the first crack came at 1.1 h.** `generalized_model.py` pushes the LLZO up as a sharp step at boundary edges, so one lattice element takes the whole step and the time depends on the mesh (0.57, 1.08, 1.86 h for 2.5, 5, 10 nm). `why_first_crack_is_early.py` (about 2 minutes) repeats it with the smooth bump of `localized_model.py`: 3.19 and 3.29 h for 2.5 and 5 nm. `figure_first_crack.py` draws `results/first_crack_time.png`. The dendrite runs in `results/dendrite_runs` still use the sharp step.

**These times are not predictions.** They depend on the breaking energy of a 5 nm element, which was chosen. `crack_without_flaw.py` (3 minutes) shows why: Li plating faster at a boundary pulls the LLZO with 2.4 MPa at most (Li yield 0.7 MPa), about 3900 times less than the 9.4 GPa the boundary holds. Even Li of 100 MPa yield gives 277 MPa. A crack needs a flaw to start from, as in steps 3 to 5. Times that do start from a flaw: 1 to 19 minutes at 0.1 to 0.4 mA/cm2 for flaws of 100 to 400 um, never below the critical current (`step5_3d/large_flaw.py`, 1 Jan 2027).

Run: `python step2_physics/localized_model.py`, then `python step2_physics/generalized_model.py 88 0 0.7` (grain size in nm, structure number, Li yield strength in MPa).

## What had to be chosen, because the papers do not say
- Octahedral Li occupancy: [M22] prints 0.37, which gives 6.1 Li per formula. 0.448 from [B20] gives 7, and matches the atom count of [M22].
- Whole ZrO6 units are kept at the boundary and the slabs are made non-polar. Cutting at a flat plane gave a false energy near 10 J/m2.
- Oxygen and octahedral-Li coordinates are typical garnet LLZO values entered by hand; they are relaxed by the potential, and the bond lengths were checked (Zr-O 2.10, La-O 2.51 and 2.59, Li-O 1.90 A).
- A weak extra repulsion acts below 1.6 A only, to stop the potential from collapsing atoms during the search.
- Li layer and LLZO layer of 50 nm each in the Localized Model, side walls sliding, top and bottom held.
- At the interface the lattice is displaced by the height profile of the deposit times the share that deforms LLZO; the counter side is free.
- The share inside cracks (0.25 at 0.7 MPa, 0.41 at 100 MPa) is read by eye from [B20] Fig. 9e.
- The energy of an element per unit length is compared with psi_t times the lattice spacing, 5 nm.
- The stress effect of Eq. 4 is NOT passed to the dendrite runs: the size in [B20] could not be reproduced (see below).

## Needs
numpy, scipy, matplotlib. For the atomic part also `pip install lammps ase`, for `step5_3d/surface_crack.py` also `pip install cutde`. FEniCSx is not needed.

## Results so far
| check | this model | paper |
|---|---|---|
| stiffness C11 / C12 / C44 of the crystal (GPa) | 196 / 92 / 71 | 187 / 93 / 76 [M22] |
| boundary energy (J/m2) | 1.30 | about 1.15 to 1.35 [M22, Fig. 1c, cubic] |
| work to open the boundary at 300 K from Eq. 3 and Table 2 (J/m2) | 6.3 | 5.9 [M22] |
| current at boundary from Li concentration | 1.23 | about 1.24 [B20, Fig. 4c] |
| the same from stress alone | 1.01 to 1.02 | about 1.38 [B20]: NOT reproduced |
| first crack, Li yield 0.7 MPa, 88 nm grains (h) | 1.1 with a sharp step at the boundary; 3.2 to 3.3 with the smooth bump of the Localized Model | 3.7 to 3.9 [B20, Fig. 7b] |
| first crack, Li yield 100 MPa (h) | 0.12 (88 nm grains) | about 0.4 [B20, Fig. 8, 197 nm grains]: NOT reproduced, depends on the mesh |
| broken elements that lie in boundaries, 0.7 MPa | 50 to 73 % | about 90 to 100 % [B20, Fig. 10c]: lower here |

Individual runs: `results/dendrite_runs.txt`. Runs with `False` and 900 events hit an old limit on steps before crossing; they are not finished results.
These boundary energies are different quantities, so they do not contradict each other. None is a measured fracture energy of an ordinary boundary.

| J/m2 | what it is | from |
|---|---|---|
| 1.30 | extra energy of the relaxed Sigma5(310) boundary against the crystal; not an energy to break it | step 1; about 1.15 to 1.35 in [M22] |
| 2.65 | fracture threshold of a boundary, **assumed** to be half the grain | [B20] |
| 5.3 | fracture threshold of the grain, area under a calculated stress-strain curve | [B20] |
| 5.9 | energy spent while the Sigma5(310) boundary is pulled apart at 300 K, average of the simulations | [M22] |
| 6.3 | area under the traction law fitted in [M22] | step 1, checks the formula only |

[M22] quote 4.9 to 17.7 J/m2 from toughness tests. The runs use 2.65 for boundaries unless said otherwise.
