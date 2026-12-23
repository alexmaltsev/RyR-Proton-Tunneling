"""Execute the walkthrough in separate kernels. Default destination: results/notebooks."""
import argparse
import os
from pathlib import Path
import sys
import nbformat
from nbclient import NotebookClient

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("names", nargs="*", help="Folder names, for example Figure3")
parser.add_argument("--in-place", action="store_true", help="Update the displayed outputs in the source notebooks")
args = parser.parse_args()
os.environ["PYTHONUTF8"] = "1"
os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]
books = sorted((root / "notebooks").glob("*/*.ipynb"))
by_name = {p.stem: p for p in books}
if not books or set(args.names) - by_name.keys():
    parser.error("Available notebooks: " + ", ".join(by_name))
for name in args.names or by_name:
    path = by_name[name]
    print("Running", name, flush=True)
    nb = nbformat.read(path, as_version=4)
    NotebookClient(nb, kernel_name="ryr2", timeout=None, record_timing=False,
                   resources={"metadata": {"path": str(path.parent)}}).execute()
    nbformat.validate(nb)
    target = path if args.in_place else root / "results/notebooks" / path.name
    target.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, target)
    print("Saved", target.relative_to(root), flush=True)
