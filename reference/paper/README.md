# Figures and source data

[Notebooks](../../notebooks/README.md) · [Structure citations](../../docs/structures.md)

[Overview](../../README.md) · [Video 1](../../media/README.md) · [Reproduce the figures](../../docs/Reproducibility.md) · [Numerical results](quantities.json)

The same pair of human RyR2 structures appears throughout the paper. In [7UA3](https://www.rcsb.org/structure/7UA3) the channel is closed and the activation site is free of Ca²⁺. In [7UA4](https://www.rcsb.org/structure/7UA4) the channel is open and Ca²⁺ is bound. Residue numbers follow human RyR2.

## Figure 1 · The Ca²⁺ activation site

[![RyR2 and its activation site in the closed and open structures, survey of distances and four stages of proton transfer](figures/Figure1.png)](figures/Figure1.png)

The [initial survey](datasets/SupplementaryData1_site_survey_60_structures.csv) covers 60 deposited structures. [Supplementary Table 1](tables/SupplementaryTable1_survey.csv) lists the 21 structures retained for comparison. A residue holds Ca²⁺ when its nearest coordinating oxygen is within 3.0 Å of the ion.

## Figure 2 · Ca²⁺ reverses the proton preference

[![Comparison of proton energies in the presence and absence of Ca²⁺](figures/Figure2.png)](figures/Figure2.png)

ΔE is the energy with the proton on E3848 minus the energy with the proton on E3922. Negative values favor E3848. In the Ca²⁺-bound models the proton is placed 1.0 Å from each oxygen in turn. The removal calculation changes only the presence of the ion. For the closed Ca²⁺-free structures, the lowest of four positions on each glutamate is used. [Supplementary Table 2](tables/SupplementaryTable2_models.csv) reports these differences.

**Reading the raw coordinates.** Side A is E3848 and side B is E3922 in human RyR2. The [input manifest](../pdb_survey/qm/7UA4/manifest.json) calls A `donor` and B `acceptor` in the order used to generate the scan. The transfer studied in open 7UA4 runs from E3922 (positive q) to E3848 (negative q). The porcine labels E3849 and E3923 correspond to human E3848 and E3922. In mouse the same residues are E3847 and E3921.

## Figure 3 · Proton transfer between the glutamates

[![Closed and open energy profiles, mean waiting times and thermally weighted proton flux at 310 K](figures/Figure3.png)](figures/Figure3.png)

The four Ca²⁺-bound profiles have 33 positions each. In closed 7UA3, two positions 1.0 Å from the oxygens replace nearly coincident grid points, leaving 31. The 96 kcal/mol barrier in panel A is measured from the E3922 well to the top of the barrier. The +35.7 kcal/mol in Table 2 compares proton positions on the two glutamates.

Panel C gives the **mean waiting time** for transfer, calculated as the inverse rate. In panel D the fraction of the transmitted flux below the barrier is 93.7% for deposited 7UA4 at 310 K. The [Figure 3 notebook](../../notebooks/Figure3/Figure3.ipynb) repeats the integration with 400 spatial segments and two energy grids.

| Energy samples | Below the barrier | Gain |
|---:|---:|---:|
| 1,601 (paper) | 93.74% | 10.76 |
| 25,601 | 93.89% | 10.91 |

**Drive in [Supplementary Table 3](tables/SupplementaryTable3_tunneling.csv).** For deposited 7UA4 the two well minima differ by 25.1 kcal/mol. The fixed positions in Table 2 give ΔE = −26.1 kcal/mol. The rigid distance scan also uses well minima while both wells exist. At 2.70 Å only one well remains, so the 15.3 kcal/mol compares the two fixed positions. For relaxed 7U9Z, drive compares the two separately relaxed states. The barrier calculation uses the level-matched geometry from 2.70 to 3.00 Å and the geometry relaxed with the proton on E3922 at 2.65 and 2.60 Å.

[7UA4 energy profile](../pdb_survey/qm/7UA4/profile.json) · [Scattering calculation](../../src/ryr_repro/scattering.py) · [Waiting time calculation](../../paper/values.py)

## Figure 4 · Forces and rearrangement of the site

[![Forces on the activation site and changes in Ca²⁺ coordination after proton transfer](figures/Figure4.png)](figures/Figure4.png)

Panel A shows force changes projected onto the indicated directions. [Supplementary Table 4](tables/SupplementaryTable4_forces.csv) also gives the magnitudes of the force changes. For example, the magnitude on Ca²⁺ in 7UA4 is 52.9 kcal/mol/Å and its component toward E3922 is 43.5 kcal/mol/Å. The relaxed structures in panel B show how the site responds.

The [Figure 4 notebook](../../notebooks/Figure4/Figure4.ipynb) gives the endpoints of the projections across the nine models in kcal/mol/Å. The whole-number ranges in the paper can be recovered by displaying the magnitudes to one decimal place and then rounding halves up.

| Direction | Endpoints to three decimals | Rounded directly to integers | From one decimal to integers |
|---|---:|---:|---:|
| Ca²⁺ toward E3922 | 25.474–77.870 | 25–78 | 25.5–77.9 → 26–78 |
| E3922 toward Ca²⁺ | 49.046–83.124 | 49–83 | 49.0–83.1 → 49–83 |
| E3848 away from Ca²⁺ | 21.690–62.482 | 22–62 | 21.7–62.5 → 22–63 |

[7UA4 force data](../pdb_survey/qm/7UA4/forces/forces.json) · [Relaxed structures](../pdb_survey/qm/7UA4/closing/) · [Figure code](../../paper/figures.py)
