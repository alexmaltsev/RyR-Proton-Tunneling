# Verification of the package

[Current quick check](quick-check.md) · [Reproduction guide](Reproducibility.md)

## Release 5.1.0 and V21_FINAL

| Check | Result |
|---|---|
| [Quick check](quick-check.md) using archived calculations | All 484 computed decimal entries reproduced at printed precision. All 24 additional checks passed. The dataset and four tables matched, and the four figures were pixel-identical. |
| Comparison with the manuscript | All four figures matched the embedded images pixel for pixel. The CSVs retain the displayed precision of the supplementary tables. Table 1 gives full citations in place of reference numbers. |
| [Eight notebooks](../notebooks/README.md) | Each ran in a separate kernel with the calculation driver in preview mode. All 60 mmCIF files matched their checksums. Measurements from the downloaded files reproduced the archived survey. |
| [Full GPU repeat](Reproducibility.md#full-recomputation) | All 1,216 derived quantities were within tolerance. The repeat passed default verification. In strict mode, one of 459 result files exceeded the original thresholds. |

### Full repeat on 21–23 December 2026

The 15 stages ran in 27 h 12 min on the reference machine (Windows 10 Pro, i9-12900K, RTX A6000, driver 527.41, eight CPU threads). The run used the pinned environments, the 60 cached and checksum-verified structure files, and the supplied model inputs and relaxed coordinates. It recomputed the energies, forces and proton profiles. Model rebuilding and geometry optimisation from scratch are separate options.

We tested 5.1.0 on these saved calculations after regenerating the paper outputs with the Table 3 precision used in V21_FINAL. All 1,216 quantities were unchanged by regeneration. All 484 manuscript entries and 24 additional checks agreed at the recorded precision. The dataset and four tables matched. Figure 2 was pixel-identical. Fewer than 0.021% of pixels differed in each of Figures 1, 3 and 4.

### Comparison of the closed 7UA3 energy profiles

The original verifier returned exit code 1. At 17 of the 31 positions in the closed 7UA3 scan, 17 orbital gaps, seven electronic energies and one relative energy exceeded the original thresholds. The largest change in relative energy was 0.03292 kcal/mol. The barrier changed from 96.04458 to 96.05740 kcal/mol. At 310 K the closed-channel transmission changed by 0.52%, within the 2% tolerance. The below-barrier fraction for open 7UA4 remained 93.7%.

The [additional 7UA3 criterion](Reproducibility.md#reading-the-7ua3-verification-result) was developed after this repeat and tested on the same data. Its 0.05 kcal/mol pointwise bound is provisional and has been evaluated on one machine. All 31 positions passed the pointwise checks. Default verification returned exit code 0. With `--strict`, the 25 differences gave exit code 1.

In separate test copies, verification failed when a checkpoint was missing, when the energy at q22 was shifted by 0.10 kcal/mol or when a 0.015 kcal/mol increase at q14 raised the barrier beyond its 0.02 kcal/mol tolerance. Removing the figures or changing an image dimension also failed verification.

## Earlier validation

The experiments below document the environment builds and independent checks of individual stages. Counts for earlier versions refer to those calculations.

### Environments

| Mode | Result |
|---|---|
| analysis, md | created in 1–5 min each; installed packages equal the pins |
| gpu | PySCF 2.14.0 (MinGW-w64) and GPU4PySCF 1.7.6 (MSVC + CUDA 12.0) compiled in 9 min. The build tools download OpenBLAS with retries and check the archives against their pinned SHA-256 |

### Full recomputation (release 4.0.0)

Every calculation of release 4.0.0 was recomputed with `run_full.ps1` from a fresh copy of the package on 3–4 December 2026 (release 3.4.0,
which runs these calculations with the same code and the same inputs): 22 h for the calculations of that release, of which 13 min for the
environments; no stage failed. The stages `render`, `paper` and `verify` of release 4.0.0 were then run on the results of that
recomputation, and `repro.py verify` ended with exit code 0.

| What | Result |
|---|---|
| Printed numbers | 483 of 483 computed numbers reproduced to the printed digit |
| Supplementary Data 1 and Supplementary Tables 1–4 | identical |
| Figures 1–4 of that release and the two renders | pixel-identical |
| Figure 5 of that release (the force figure, now Figure 4A,C) | 1,393 of 16.6 million pixels differ, by at most 4 of 255 levels; its arrows are drawn from forces that agree with the reference within 0.004 kcal/mol/Å |
| Result files | 440 files, 90,598 numbers; none beyond tolerance |
| Energies and the quantities derived from them, the relaxed scan included | within 10⁻⁶ (relative) |
| Forces | within 0.004 kcal/mol/Å |
| Relaxed structures (`qm-relax-water`, `qm-relaxed-scan`) | the 23 structures of the paper, no atom moved; largest forces 0.042–0.060 eV/Å (threshold 0.06 eV/Å) |

### Relaxations from scratch

The relaxations of the stage `qm-relaxations` were made from scratch in two earlier full recomputations (30 November – 1 December and
1–3 December 2026; 31 h each, with the relaxations inside `run all`).

| What | Result |
|---|---|
| Relaxed structures | within 0.03 Å of those of the paper; the two recomputations within 0.0003 Å of each other (one state of the hydrated model 0.006 Å) |
| Hydrated model of 7U9Z | lowest state with the proton on E3848 by 8.5 kcal/mol, within 0.02 kcal/mol of the reference |
| Relaxed scan | every quantity within tolerance; the largest differences are 0.10 kcal/mol in an energy and 9% in a gain (at 3.00 Å) |
| Printed numbers | 475 and 476 of 483 reproduced to the printed digit; 8 and 7 numbers of the relaxed scan agree within tolerance and differ in the last printed digit; none not reproduced |
| Everything else | as in the full recomputation above |

### Stages recomputed and their agreement with the reference

These stages were also recomputed one by one from the package between 22 and 29 November 2026.

| What | Result |
|---|---|
| `survey` (60 downloads from the RCSB, site measurements) | 60 of 60 files identical to the files used for the paper (SHA-256); `site_survey.json` identical (largest deviation 0) |
| `render` (PyMOL) | `survey_render_human.json` identical; the two renders pixel-identical |
| `qm-models` (models rebuilt from the mmCIF files) | heavy atoms and charges identical; hydrogen positions differ slightly between builds (multithreaded OpenMM minimisation). Effect on 7UA4: ΔE −26.1252 against −26.1255 kcal/mol, force changes within 0.002 kcal/mol/Å, every printed number unchanged |
| `spot-check` on the GPU from the frozen inputs: 7UA4 33-point profile, forces, Ca²⁺ removal (CPU backend) | profile energies within 2.3 × 10⁻¹² hartree; ΔE, barrier, tunneling fraction, gain and temperature dependence within 4 × 10⁻⁹ (relative); Ca²⁺ removal within 6 × 10⁻¹⁰ kcal/mol; forces within 0.004 kcal/mol/Å |
| `qm-charges` for 7UA4 (inputs built by `prepare_charges.py` from the frozen model inputs; energies with `run_snapshots.py` in the gpu environment on the CPU backend, 8 threads) | energies within 3.6 × 10⁻¹² hartree and ΔE within 2 × 10⁻⁹ kcal/mol of the reference in both schemes |
