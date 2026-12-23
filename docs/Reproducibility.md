# Reproduce the RyR2 calculations

[Notebooks](../notebooks/README.md) · [Structure citations](../docs/structures.md)

[Overview](../README.md) · [Results](../reference/paper/README.md) · [Verification](verification.md)

Run commands from the repository root in Windows PowerShell. The quick check rebuilds the paper outputs from the reference results. The GPU workflows recompute selected or complete calculation stages.

## Requirements

| | Quick check | Full recomputation |
|---|---|---|
| Operating system | Windows 10 or 11, 64-bit | Windows 10 or 11, 64-bit |
| Python | installed automatically (pinned `uv` downloads Python 3.10.19 / 3.11.15 / 3.11.16 into `.bootstrap\`) | same |
| GPU | none | NVIDIA GPU with at least 24 GB memory and a driver for CUDA 12.0 or later (reference: RTX A6000, driver 527.41) |
| Compilers | none | CUDA 12.0 toolkit (`CUDA_PATH`), Visual Studio 2019 Build Tools (C++), 64-bit MinGW-w64 with gcc, g++, cmake and ninja (`C:\mingw64\mingw64\bin` or `RYR_MINGW`), git |
| Disk | 2 GB | about 6 GB (environments 1.6 GB, Python and build trees 1.8 GB, results 2.6 GB) |
| RAM | 8 GB | 64 GB (reference: 128 GB) |
| Internet | to install packages | to install packages and download 60 mmCIF files (180 MB) from the RCSB |

PySCF and GPU4PySCF publish no Windows packages; `setup.ps1 gpu` compiles PySCF 2.14.0 with MinGW-w64 and GPU4PySCF 1.7.6 with MSVC and
CUDA 12 (`tools/`). Exchange-correlation is then evaluated with the CPU libxc through GPU4PySCF's fallback, as in the original runs.

## Quick check

```powershell
git clone --branch v5.1.0 --single-branch https://github.com/alexmaltsev/RyR-Proton-Tunneling.git
cd RyR-Proton-Tunneling
powershell -ExecutionPolicy Bypass -File setup.ps1 analysis
.venv-analysis\Scripts\python.exe repro.py quick
```

`quick` writes `results\paper-from-reference\` (quantities, dataset, tables, figures) and a report, `verify_report.md`, which states how
many of the computed numbers printed in the paper are reproduced to the printed digit, whether the dataset and the tables are identical,
and whether the figures are pixel-identical to the reference figures.

## Spot check

After `setup.ps1 analysis`, `setup.ps1 md` and `setup.ps1 gpu`:

```powershell
.venv-analysis\Scripts\python.exe repro.py run spot-check
.venv-analysis\Scripts\python.exe repro.py verify --fill-from-reference
```

The spot check recomputes the 33-point profile, forces and Ca²⁺ removal for open 7UA4 from the supplied model inputs. `--fill-from-reference` requires all three fresh result files and temporarily combines them with the other archived models. The derived values go to `results/spot-check/quantities.json`. The report labels this **partial verification**. Its numerical counts include the archived models.

## Structure files

The survey downloads the 60 mmCIF files and checks their SHA-256 values against [the input list](../inputs/pdb_files.json). Both the command line and the structures notebook reuse matching files. A changed download stops the survey and is listed in `pdb_survey/download_report.json`.

To use the exact files from the study, download [RyR2-v5.1.0-mmCIF.zip](https://github.com/alexmaltsev/RyR-Proton-Tunneling/releases/download/v5.1.0/RyR2-v5.1.0-mmCIF.zip) and extract it into the results folder. For example, from the repository root with the default output path and the ZIP in Downloads, run

```powershell
$archive = Join-Path $HOME 'Downloads/RyR2-v5.1.0-mmCIF.zip'
if ((Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash -ne '5b28aeae49d1fef4123336ea986d1799be5bb6ac8572090d4d2a64d97b611f69') { throw 'Unexpected structure archive checksum' }
Expand-Archive -LiteralPath $archive -DestinationPath .\results
.\.venv-analysis\Scripts\python.exe repro.py run survey
```

The ZIP contains only the 60 files under `pdb_survey/files/`. Use an empty destination to avoid overwriting an existing input. For a separate results folder, pass its path to each command with `--results`. See [structure sources](structures.md) for the original depositors.

## Full recomputation

```powershell
powershell -ExecutionPolicy Bypass -File setup.ps1 all          # analysis, md, gpu (about 20 min; the gpu mode compiles PySCF and GPU4PySCF)
.venv-analysis\Scripts\python.exe repro.py list                  # stages, environments, outputs, runtimes
.venv-analysis\Scripts\python.exe repro.py run all               # or stage by stage, e.g.  run survey render qm-inputs
.venv-analysis\Scripts\python.exe repro.py verify                # compare the results folder with the reference
```

`run_full.ps1` does all of this in one command (`powershell -ExecutionPolicy Bypass -File run_full.ps1 -Results E:\ryr2-full`).
Results go to `results\` (set `"results"` in `config.json`, or pass `--results E:\somewhere`). Each stage writes a log in
`results\logs\`, a marker in `results\done\`, and one line per command in `results\run_record.jsonl`. Every calculation is checkpointed and
can be restarted by running the same stage again. `--dry` prints the commands without running them; `--threads` sets the CPU threads of
the quantum-mechanical steps (default 8).

The quantum-mechanical stages start from the model inputs that were used for the paper (stage `qm-inputs`, which copies them from
`reference/`). The stage `qm-models` rebuilds these models from the mmCIF files instead; it is not part of `run all`, because the
hydrogen-only energy minimisation of the model builder runs on OpenMM's multithreaded CPU platform, so that two builds give identical heavy
atoms and charges and hydrogen positions that differ slightly. With the 7UA4 model rebuilt in a fresh environment, ΔE with
the proton on either glutamate was −26.1252 kcal/mol against −26.1255 kcal/mol, and the force changes differed by at most 0.002 kcal/mol/Å.

The stages `qm-relax-water`, `qm-relaxed-scan` and `qm-relaxed-7UA4` likewise start from the relaxed structures that were used for the paper (copied from
`reference/`): the forces and the energies of these structures are computed without moving an atom, and the energies along the proton
paths are computed at them. The stage `qm-relaxations` relaxes the structures again from scratch; it is not part of `run all`, because a
geometry optimisation does not repeat its path exactly. In two recomputations from scratch (30 November – 3 December 2026) the relaxed
structures ended within 0.03 Å of those of the paper and within 0.0003 Å of each other, the energies of the relaxed scan within
0.1 kcal/mol, and seven and eight of its printed numbers differed in the last digit.

### Stages

| Stage | What it computes | Paper items | Environment | Runtime (reference machine) |
|---|---|---|---|---|
| `survey` | downloads the 60 entries of the PDB search of 12 Nov 2026 (checked against `inputs/pdb_files.json`) and measures the Ca²⁺ activation site | Fig. 1D,E; Supplementary Table 1; Supplementary Data 1; survey numbers | analysis | 3 min |
| `render` | PyMOL renders of the whole channel (7UA4) and of the site in 7UA3 and 7UA4 | Fig. 1A–C | analysis | 1.5 min |
| `qm-inputs` | copies the models of the 9 Ca²⁺-bound and 6 Ca²⁺-free sites that were used for the paper | inputs of every QM stage | analysis | 1 min |
| (`qm-models`) | rebuilds these models from the mmCIF files (not in `run all`; see above) | — | md | 10 min |
| `qm-free` | closed sites without Ca²⁺ | Fig. 2B; Supplementary Table 2 | gpu | 1.5 h |
| `qm-free-line` | the closed site of 7UA3 without Ca²⁺: energy of the proton at 31 positions on the line between the two nearest carboxylate oxygens | Fig. 3A,C | gpu | 3.6 h |
| `qm-profiles` | 33-point proton profiles at deposited geometry | Figs. 2C, 3B–D; Supplementary Tables 2, 3 | gpu | 4.2 h |
| `qm-wall` | the wall of the E3922 well in 7UA4 and 7UA3: the proton 0.85, 0.80 and 0.75 Å from the E3922 oxygen | Fig. 3C; the lowest level of the bound proton | gpu | 0.2 h |
| `qm-forces` | energies and forces with the proton on either glutamate, in the 9 Ca²⁺-bound models | Fig. 4A,C; Supplementary Tables 2, 4 | gpu | 0.7 h |
| `qm-ca-removal` | Ca²⁺ deleted from 7UA4, 26IW, 26IT | Fig. 2C; Supplementary Table 2 | gpu (CPU backend) | 0.5 h |
| `qm-approach` | E3848 moved along the O···O line in 7UA4 | Supplementary Table 3; Supplementary Methods | gpu | 2.6 h |
| `qm-relax-water` | the open human model 7U9Z with water molecules at Ca²⁺, in its three relaxed states (one per starting position of the proton): energies of the relaxed structures used for the paper | main text; Supplementary Methods | md, gpu | 1.0 h |
| `qm-relaxed-scan` | relaxed-site scan of the O···O distance in 7U9Z: energies of the relaxed states used for the paper, proton paths, level matching and transmission | Supplementary Table 3; Supplementary Methods; the relaxed 7U9Z site of Fig. 4D | gpu | 9.1 h |
| `qm-relaxed-7UA4` | the relaxed site of the open human model 7UA4 with two water molecules at Ca²⁺, proton on E3922 and on E3848 at O···O 2.50–3.00 Å: energies and forces of the relaxed states used for the paper | Fig. 4B,D | md, gpu | 1.5 h |
| (`qm-relaxations`) | relaxes the hydrated model and the relaxed states again from scratch, then the proton paths (not in `run all`; see above) | — | md, gpu | 17 h |
| `qm-charges` | point-charge boundary test: the atoms of the four residues of the quantum region added as point charges in two boundary schemes, ΔE of the 9 Ca²⁺-bound models | Supplementary Methods | gpu (CPU backend) | 2.4 h |
| `paper` | every number, Supplementary Data 1, Supplementary Tables 1–4 (CSV), Figures 1–4 | all | analysis | 1 min |

The full run on 21–23 December 2026 took 27 h 12 min on the reference machine (RTX A6000, eight CPU threads).
The environments were already installed and all 60 cached structure files were checked against their published checksums.
The survey time above allows for downloading the structures. Earlier downloads took 2–23 min. See the [verification history](verification.md).

## What the verifier compares

`repro.py verify` writes `verify_report.md` and `verify_report.json` in the results folder. The first line of the result identifies the scope. An empty run fails. A survey alone is a partial check and reports how many files and paper quantities were compared. A full check requires the 15 stage records and all 459 result files.

1. **Result files.** Distances in the survey must agree within 0.001 Å, model geometries within 0.002 Å, single-point energies within 2 × 10⁻⁶ hartree, forces within 0.005 kcal/mol/Å and transmission from a profile within 0.1%. The closed 7UA3 scan has an additional check described below.
2. **Derived quantities.** The report groups 1,216 values from [quantities.py](../paper/quantities.py) by calculation. The optional geometry optimisations can follow slightly different paths. Their tolerances and last-digit differences are tracked separately.
3. **Printed results.** Each computed decimal in [V21_FINAL](printed_numbers.csv) is checked at the displayed precision. The catalogue preserves printed negative signs and allows magnitudes where the text gives the direction in words. Method settings and literature values are listed separately. The [24 additional checks](additional_checks.csv) have their own count. The [Figure 4 notebook](../notebooks/Figure4/Figure4.ipynb) shows how the whole-number force ranges are obtained.
4. **Tables and figures.** The dataset and four tables must match. The quick check requires the four figure PNGs to match pixel for pixel. The full run requires readable images of the correct dimensions for the four figures and three structure renders. It reports differing pixel counts for inspection. A difference in pixel values alone does not fail a full GPU run.

If you are checking a calculation saved with the previous table formatting, first run `repro.py paper --results PATH` to regenerate the paper outputs. This step updates the generated files under `PATH/paper` without repeating the electronic calculations. Then run `repro.py verify --results PATH`.

### Reading the 7UA3 verification result

The 31 positions of the closed-channel proton scan are solved independently. At fixed nuclear positions, the electronic solver can converge to different densities with similar energies. The report lists each 7UA3 value outside the original thresholds, including the gap between the highest occupied and lowest unoccupied orbitals. The solver uses the gap to check orbital ordering. The transmission calculation uses the energy profile.

The default verifier applies the 7UA3 pointwise check only when all 15 stages have completed and only this scan exceeds the original fixed-geometry thresholds. All 31 records must pass the electronic checks, agree with the individual checkpoints and give consistent absolute and relative energies. Each energy must be within 0.05 kcal/mol of the reference, for both the total and the relative value. The barrier must still agree within 0.02 kcal/mol. The original checks of transmission, time, printed values and the other paper quantities still apply. All required result files must be present and the dataset and table CSVs must agree with the reference. A complete run that meets these criteria passes. The report lists the strict comparison separately. This criterion does not apply to partial runs or to comparisons supplemented with archived data.

The 0.05 kcal/mol limit is a **provisional** pointwise criterion proposed after the first full repeat. It has been tested on one machine. A repeat on a second system is needed to evaluate its portability.

Use `repro.py verify --strict` to require the original fixed-geometry thresholds, including 2 × 10⁻⁶ hartree for both the electronic energies and orbital gaps. This can return exit code 1 even when every printed result agrees. The [verification history](verification.md) gives the measured differences.
