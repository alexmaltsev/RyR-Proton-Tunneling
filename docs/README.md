# Reproducing the study

[Notebooks](../notebooks/README.md) · [Structure citations](../docs/structures.md)

| Goal | Start here |
|---|---|
| Browse figures, tables and the dataset | [Results guide](../reference/paper/README.md) |
| Install the analysis environment or repeat a calculation | [Reproduction guide](Reproducibility.md) |
| Check the figures and numerical results | [Quick check report](quick-check.md) |
| Find the script, input and computing environment for a result | [Provenance](provenance.md) |
| Trace a value to its key in the [results](../reference/paper/quantities.json) | [Numerical catalogue](printed_numbers.csv) |
| Review prior GPU runs and tolerances | [Verification history](verification.md) |

The [manuscript catalogue](printed_numbers.csv) includes 484 computed decimal entries in V21_FINAL. Each appearance counts once, including the 93.7% in the abstract and Video 1 caption. It also identifies 90 method settings and 22 values from the literature. The [24 additional checks](additional_checks.csv) are reported separately. See the [structure archive](Reproducibility.md#structure-files) for the exact coordinate files.

## Run the checks

After the [quick check](../README.md#quick-check), run the following from the repository root.

```powershell
.\.venv-analysis\Scripts\python.exe -m unittest discover -s tests -v
```

The tests cover file downloads, incomplete calculations, figure and table comparisons, the closed 7UA3 scan and the tunneling fraction for 7UA4. Generated files stay under `results/`.
