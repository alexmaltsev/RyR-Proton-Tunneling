# Licensing and attribution

The study's original code and calculation data in this package are dedicated under CC0 1.0 Universal; see `LICENSE`.

The wwPDB makes the structure files available under CC0 1.0 Universal. See the [RCSB usage policy](https://www.rcsb.org/pages/usage-policy). The `survey` stage downloads 60 mmCIF files from the RCSB and checks their SHA-256 values against [the input list](inputs/pdb_files.json). A separate [release archive](https://github.com/alexmaltsev/RyR-Proton-Tunneling/releases/download/v5.1.0/RyR2-v5.1.0-mmCIF.zip) preserves the same files. Please cite the original depositors listed in [Structure sources](docs/structures.md).

Dependencies are installed from their own distributions and retain their respective licences. These include PySCF, GPU4PySCF, CuPy,
OpenMM, PDBFixer, ASE, PyMOL (open-source build), NumPy, SciPy, Matplotlib and Biopython. Their implementations are not
relicensed by this package's CC0 dedication.

`src/ryr_repro/` and `tools/build_*_windows.py` are taken from release 1.0.0 of the study's
reproduction package (changes: version string; a fallback to the curl.exe of Windows for the checksum-pinned source downloads); the numerical primitives in `src/ryr_repro/_electronic_primitives.py` are extracted without algorithmic edits
from the study's own worker.

Scientific papers are cited through their identifiers; article PDFs and illustrations are not redistributed.
