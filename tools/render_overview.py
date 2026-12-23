"""Render the four states of Fig. 1F for the repository overview."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "paper"))
import figures

if __name__ == "__main__":
    fig = figures.plt.figure(figsize=(7.2, 2.75), dpi=240, facecolor="white")
    figures.mechanism(fig, (0.01, 0.02, 0.98, 2.62 / 2.75))
    for artist in list(fig.axes[0].texts):
        if artist.get_text().endswith("proton tunneling mechanism"):
            artist.remove()
    fig.savefig(ROOT / "media" / "mechanism.png", facecolor="white")
