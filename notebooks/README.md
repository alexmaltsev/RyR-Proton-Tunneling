# Following a proton through the RyR2 activation site

[Repository](../README.md) · [Video 1](../media/Video1.mp4) · [Reproduction guide](../docs/Reproducibility.md)

![Calcium binding and proton transfer at the activation site](../media/mechanism.png)

Start with the two structures in Figure 1 and follow the proton through Figures 2–4. The notebooks include saved outputs. Each figure can be read independently or regenerated from its first cell.

| Notebook | Follow the evidence |
|---|---|
| [00 · Setup](00_Setup/00_Setup.ipynb) | Inspect the environment, download size and calculation stages. |
| [01 · Structures](01_Structures/01_Structures.ipynb) | Download the 60 cryo-EM models, remeasure the site, render the channel and trace the selection of 21 structures. |
| [Figure 1](Figure1/Figure1.ipynb) | Compare the contacts of one ion with three residues across nine structures. |
| [Figure 2](Figure2/Figure2.ipynb) | Remove Ca²⁺ at fixed geometry to separate its effect from a change in structure. |
| [Figure 3](Figure3/Figure3.ipynb) | Inspect the two wells, calculate waiting times and compare the below-barrier flux on two energy grids. |
| [Figure 4](Figure4/Figure4.ipynb) | Project the force changes toward each glutamate and follow the nine models through to the reported ranges. |
| [02 · Calculations](02_Calculations/02_Calculations.ipynb) | Preview the workflow, recompute 7UA4, run an individual stage or start the full calculation. |
| [03 · Verification](03_Verification/03_Verification.ipynb) | Regenerate the numerical results, tables, dataset and figures and check them against the archive. |

## Run locally

Open PowerShell in the repository folder on Windows.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File Start-Notebooks.ps1
```

The launcher prepares Python, installs the [pinned environment](../requirements/notebooks.txt), checks dependencies, registers a local **RyR2 (analysis)** kernel and opens JupyterLab. Choose **Run → Run All Cells** in any notebook. Use a fresh kernel for each notebook.

**Structures** retrieves about 189 MB of compressed mmCIF coordinates from the Protein Data Bank. It caches files under `results/pdb_survey/files` and compares SHA-256 hashes with the [manifest](../inputs/pdb_files.json). A revised entry stops the notebook for review. Set `refresh = False` to work offline after installation. The analysis uses deposited coordinates and does not require cryo-EM density maps.

**Figure notebooks** use the archived calculations by default. The final cell redraws the full figure in PNG and PDF under `results/notebook-figures`. To use a complete new run, set `$env:RYR_RESULTS = 'results'` before launching JupyterLab. Keep the default for partial runs.

## Recompute the quantum calculations

Install the [GPU and compiler prerequisites](../docs/Reproducibility.md#requirements) first. Add `-Full` to the launcher command to build the analysis, model preparation and GPU environments. Open **02 · Calculations** and change `mode` from `'preview'` to `'spot-check'` or `'all'`. The preview is the default so running every notebook does not start a day-long calculation.

## Run without a browser

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File Start-Notebooks.ps1 -NoLaunch
.\.venv-analysis\Scripts\python.exe tools/run_notebooks.py
```

Executed copies go to `results/notebooks`. Append one or more names such as `Figure2 Figure3` to run only those notebooks. Use `--in-place` to update the saved outputs in the sources.
