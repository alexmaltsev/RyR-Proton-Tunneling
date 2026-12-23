# RyR-Proton-Tunneling

**Proton tunneling at the origin of regenerative calcium release**

[![Python 3.11](https://img.shields.io/badge/Python-3.11-276798)](requirements/analysis.txt)
[![Windows 10 and 11](https://img.shields.io/badge/Windows-10%20%7C%2011-235480)](docs/Reproducibility.md)
[![Version 5.1.0](https://img.shields.io/badge/version-5.1.0-087F73)](CITATION.cff)
[![CC0 1.0](https://img.shields.io/badge/license-CC0%201.0-55586B)](LICENSE)

Binding of a few Ca²⁺ ions activates a cardiac ryanodine receptor (RyR2) that releases about a thousand Ca²⁺ ions per millisecond. The released Ca²⁺ can activate neighboring channels, giving rise to a Ca²⁺ spark. How does binding of Ca²⁺ at a site distant from the pore initiate this regenerative response?

[![From one proton to a calcium spark. Animation of calcium binding, proton transfer from E3922 to E3848 and calcium release through RyR2.](media/GraphicalAbstract.webp)](media/Video1.mp4)

**[Video 1 · From one proton to a Ca²⁺ spark](media/Video1.mp4)** · 1 min 21 s · Full resolution (39.35 MB) · [Viewing guide](media/README.md)

We examined 21 RyR2 structures and computed how binding of Ca²⁺ changes the relative affinity of two glutamates for a proton. In the absence of Ca²⁺, the proton favors E3922. Binding of Ca²⁺ reverses this preference. As E3848 approaches E3922, the proton can tunnel between the two oxygens. The resulting redistribution of charge draws Ca²⁺ and E3922 toward each other.

[Jupyter notebooks](notebooks/README.md) · [Figures and tables](reference/paper/README.md) · [Quick check](#quick-check) · [Full calculation](docs/Reproducibility.md) · [Verification](docs/verification.md) · [Citation](#citation)

## Results

| Question | Finding | Data |
|---|---|---|
| [Which residues hold Ca²⁺?](reference/paper/figures/Figure1.png) | E3922 held Ca²⁺ in all nine Ca²⁺-bound structures, E3848 in seven and T4931 in eight. | [Table 1](reference/paper/tables/SupplementaryTable1_survey.csv) |
| [What directs the proton to E3848?](reference/paper/figures/Figure2.png) | In the open human structure 7UA4, the energy difference between the two proton positions was −26.1 kcal/mol. Removing Ca²⁺ while keeping the other atoms fixed reduced the difference to −7.7 kcal/mol. | [Table 2](reference/paper/tables/SupplementaryTable2_models.csv) |
| [How much of the proton flux is due to tunneling?](reference/paper/figures/Figure3.png) | At 310 K, **93.7% of the calculated proton flux to E3848** in 7UA4 crossed below the 4.2 kcal/mol barrier. | [Table 3](reference/paper/tables/SupplementaryTable3_tunneling.csv) |
| [How does the site respond?](reference/paper/figures/Figure4.png) | In all nine Ca²⁺-bound models, proton transfer changed the forces in the same direction, drawing Ca²⁺ and E3922 together and pushing E3848 away from Ca²⁺. | [Table 4](reference/paper/tables/SupplementaryTable4_forces.csv) |

[Supplementary Data 1](reference/paper/datasets/SupplementaryData1_site_survey_60_structures.csv) lists the 60 structures in the initial survey. The [results guide](reference/paper/README.md) explains how the survey, calculations and figures are related.

## Explore the paper in JupyterLab

[Start here](notebooks/README.md) · [Structure survey](notebooks/01_Structures/01_Structures.ipynb) · [Figure 1](notebooks/Figure1/Figure1.ipynb) · [Figure 2](notebooks/Figure2/Figure2.ipynb) · [Figure 3](notebooks/Figure3/Figure3.ipynb) · [Figure 4](notebooks/Figure4/Figure4.ipynb)

Read the notebooks with their plots and tables in place, or run this command in PowerShell from the repository folder on Windows.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File Start-Notebooks.ps1
```

The launcher installs Python and the analysis environment and opens JupyterLab. The survey notebook downloads the 60 cryo-EM coordinate files from the Protein Data Bank and checks their SHA-256 hashes. The four figure notebooks run independently from the supplied calculations without a GPU.

## Quick check

On **64-bit Windows 10 or 11**, open PowerShell with Git installed. The analysis setup installs the pinned Python environment. Allow 2 GB of disk space and internet access for installation. No GPU is required.

```powershell
git clone --branch v5.1.0 --single-branch https://github.com/alexmaltsev/RyR-Proton-Tunneling.git
cd RyR-Proton-Tunneling
powershell -NoProfile -ExecutionPolicy Bypass -File setup.ps1 analysis
.\.venv-analysis\Scripts\python.exe repro.py quick
```

Open `results\paper-from-reference\verify_report.md` to see the comparisons. The same folder contains the regenerated figures in PNG and PDF, the tables and dataset in CSV, and the numerical results in JSON.

Starting from the archived calculations, the quick check reproduces **484 numerical entries** in the [manuscript catalogue](docs/printed_numbers.csv) at their printed precision. It also checks the four figures, four supplementary tables and survey dataset. The [24 additional calculations](docs/additional_checks.csv) are reported separately. [View the recorded check](docs/quick-check.md).

## Recompute the calculations

| Run | Starting point | Approximate time |
|---|---|---|
| [Quick check](#quick-check) | Reference calculations included here | Minutes on a CPU |
| [Spot check](docs/Reproducibility.md#spot-check) | Recompute the open human model 7UA4, including the energy profile, forces and Ca²⁺ removal | 1.5 hours on one GPU |
| [Full recomputation](docs/Reproducibility.md#full-recomputation) | Survey the structures and run the calculation stages from the supplied model inputs and relaxed geometries | About 27 hours on one GPU |

GPU times refer to the reference workstation with an NVIDIA RTX A6000. The [reproduction guide](docs/Reproducibility.md) covers hardware, individual stages, rebuilding models from PDB coordinates and repeating structural relaxations.

The [27-hour repeat](docs/verification.md) reproduced all 484 manuscript entries. All 1,216 derived quantities were within tolerance. See the [verification criteria](docs/Reproducibility.md#reading-the-7ua3-verification-result) and the [archived coordinate files](docs/Reproducibility.md#structure-files).

## Repository map

| Path | Contents |
|---|---|
| [`notebooks/`](notebooks/README.md) | Interactive analysis, figure generation and verification |
| [`reference/paper/`](reference/paper/README.md) | Figures, supplementary tables, survey dataset and computed quantities |
| [`media/`](media/README.md) | Video 1 and the activation-site diagram |
| [`inputs/`](inputs/) | PDB entries, file checksums and model parameters |
| [`pipeline/`](pipeline/) | Structural survey, molecular rendering and quantum chemistry |
| [`src/ryr_repro/`](src/ryr_repro/) | Electronic structure, geometry optimization and proton transmission |
| [`paper/`](paper/) | Calculation of reported quantities, figure and table generation, verification |
| [`reference/pdb_survey/`](reference/pdb_survey/) | Model inputs, relaxed structures and calculation outputs |
| [`docs/`](docs/README.md) | Reproduction instructions, provenance and verification records |
| [`tools/`](tools/) · [`requirements/`](requirements/) | Build scripts and pinned software environments |
| [`tests/`](tests/) | Checks on the regenerated outputs |

## Citation

Alexander V. Maltsev, Edward G. Lakatta and Victor A. Maltsev. *Proton tunneling at the origin of regenerative calcium release.*

Please cite the study and the original cryo-EM structures used in your analysis. [Software citation](CITATION.cff) · [Structure citations](docs/structures.md)

## License

This U.S. Government work is in the public domain in the United States under [17 U.S.C. ` 105](https://www.law.cornell.edu/uscode/text/17/105). The original code and calculation data are dedicated under [CC0 1.0 Universal](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md) for structure data and software dependencies.
