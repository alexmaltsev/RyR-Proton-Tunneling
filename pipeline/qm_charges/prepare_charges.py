"""Point-charge boundary test.

For each Ca2+-bound deposited model, rebuild the quantum model with the validated builder (qm_model.py, which reproduces the paper's 7UA4 inputs
and dE) and write two variants whose point charges also contain the atoms of the four residues that contribute atoms to the quantum region
(E3848, E3922, T4931, E4932), which the paper's models leave out:
  z2: all those atoms except the six bonded to the link hydrogens (M1: CA of E3848 and E3922, N and CB of T4931, C and CB of E4932) and the
      left-out atoms bonded to them (M2), so that no added charge comes closer to the quantum atoms than the paper's charges;
  rc: the same, with the charge of each M1 atom spread evenly over its bonded atoms outside the quantum region (M2, including the C of residue
      4930 and the N of residue 4933), so that the added charge equals that of all left-out atoms.
Checks against the paper's inputs: number and net charge of the paper's point charges (manifest.json), coordinates of the quantum heavy atoms
(native_cluster.xyz), and the two proton positions (nearest transferable proton among inputs/q*.xyz).
Usage: python -I prepare_charges.py QM_ROOT OUT_ROOT PDB [PDB ...]
"""
import copy
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import frames
import qm_model

QM_NAMES = {"site48": set(qm_model.SIDE), "site22": set(qm_model.SIDE), "t31": {"CA", "HA", "C", "O"}, "e32": {"N", "H", "CA", "HA"}}
M1 = {"site48": {"CA"}, "site22": {"CA"}, "t31": {"N", "CB"}, "e32": {"C", "CB"}}
LABEL = {"site48": "E3848", "site22": "E3922", "t31": "T4931", "e32": "E4932"}


def bonded(a, b, el_a, el_b):
    d = float(np.linalg.norm(np.asarray(a) - np.asarray(b)))
    return d < (1.25 if "H" in (el_a, el_b) else 1.75)


def row(r, name, el, xyz, q):
    return dict(chain=r["chain"], resnum=r["resnum"], resname=r["resname"], atom_name=name, element=el, source_id="",
                x_A=float(xyz[0]), y_A=float(xyz[1]), z_A=float(xyz[2]), charge_e=float(q))


def main():
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    summary = {}
    for pdb in sys.argv[3:]:
        folder = root / pdb
        manifest = json.loads((folder / "manifest.json").read_text())
        frame = frames.from_prepared(folder)
        model = qm_model.build(frame)
        # --- checks against the paper's inputs
        n_paper, q_paper = manifest["n_embedding_charges"], manifest["embedding_net_charge_e"]
        n_mine, q_mine = len(model["embedding"]), sum(e["charge_e"] for e in model["embedding"])
        assert n_mine == n_paper and abs(q_mine - q_paper) < 1e-6, (pdb, n_mine, n_paper, q_mine, q_paper)
        native = np.loadtxt(folder / "native_cluster.xyz", skiprows=2, usecols=(1, 2, 3))
        heavy_mine = np.array([x for el, x, _ in model["qm"] if el != "H"])
        heavy_paper = np.array([x for x, el in zip(native, open(folder / "native_cluster.xyz").read().split("\n")[2:]) if el.split()[0] != "H"])
        assert heavy_mine.shape == heavy_paper.shape and np.abs(np.sort(heavy_mine, axis=0) - np.sort(heavy_paper, axis=0)).max() < 1e-6, pdb
        protons = []
        for path in sorted((folder / "inputs").glob("q*.xyz")):
            lines = path.read_text().split("\n")
            protons.append(np.array([float(v) for v in lines[2 + manifest["proton_local"]].split()[1:4]]))
        protons = np.array(protons)
        proton_error = {s: float(np.min(np.linalg.norm(protons - model["state_xyz"][s], axis=1))) for s in ("E3922", "E3848")}
        assert max(proton_error.values()) < 1e-4, (pdb, proton_error)
        # --- left-out atoms of the four parent residues
        parents = {r["kind"]: r for r in frame["residues"] if r["kind"] in QM_NAMES}
        left_out = [(kind, name, el, xyz, q) for kind, r in parents.items() for name, (el, xyz, q) in r["atoms"].items()
                    if name not in QM_NAMES[kind] and not (kind == "site22" and name.startswith("HE"))]
        qm_xyz = [x for _, x, _ in model["qm"]] + [model["state_xyz"]["E3848"]]
        base = model["embedding"]
        variants = {}
        # z2: left-out atoms except M1 and the left-out atoms bonded to M1 (the paper's point charges unchanged)
        m1_atoms = [(el, x) for k, n, el, x, q in left_out if n in M1[k]]
        m2 = {(k, n) for k, n, el, x, q in left_out if n not in M1[k] and any(bonded(x, y, el, e) for e, y in m1_atoms)}
        variants["z2"] = list(base) + [row(parents[k], n, el, x, q) for k, n, el, x, q in left_out if n not in M1[k] and (k, n) not in m2]
        # rc: M1 charge onto bonded non-quantum atoms (left-out atoms other than M1, or rows already in the point charges)
        rc = copy.deepcopy(list(base)) + [row(parents[k], n, el, x, q) for k, n, el, x, q in left_out if n not in M1[k]]
        moved = {}
        for k, n, el, x, q in left_out:
            if n not in M1[k]:
                continue
            partners = [i for i, e in enumerate(rc) if bonded(x, (e["x_A"], e["y_A"], e["z_A"]), el, e["element"])]
            assert partners, (pdb, k, n)
            for i in partners:
                rc[i]["charge_e"] += q / len(partners)
            moved[f"{LABEL[k]}:{n}"] = [f"{rc[i]['resnum']}:{rc[i]['atom_name']}" for i in partners]
        variants["rc"] = rc
        info_out = {}
        for tag, embedding in variants.items():
            emb = np.array([[e["x_A"], e["y_A"], e["z_A"]] for e in embedding])
            sep = float(np.min(np.linalg.norm(emb[:, None, :] - np.array(qm_xyz)[None, :, :], axis=2)))
            target = out / tag / pdb / "deposited"
            target.mkdir(parents=True, exist_ok=True)
            for state in ("E3922", "E3848"):
                qm_model.write_xyz(target / f"state_{state}.xyz", model["qm"], model["proton_index"], model["state_xyz"][state],
                                   f"{pdb} deposited, proton 1.0 A from the {state} oxygen, point charges {tag}")
            qm_model.write_embedding(target / "embedding.csv", embedding)
            added = sum(e["charge_e"] for e in embedding) - q_paper
            info = dict(snapshot=f"{pdb}_{tag}", OO_A=model["info"]["OO_A"], wet=False, scheme=tag, n_embedding=len(embedding),
                        added_charge_e=added, min_qm_embedding_A=sep, moved=moved if tag == "rc" else None)
            (target / "info.json").write_text(json.dumps(info, indent=1), encoding="utf-8", newline="\n")
            info_out[tag] = dict(n=len(embedding), added=round(added, 4), min_sep=round(sep, 3))
            info_out['paper_min_sep'] = round(manifest['minimum_qm_embedding_separation_A'], 3)
        summary[pdb] = dict(pair=f"{model['info']['receiving_O']}(3848)-{model['info']['facing_E3922_O']}(3922)", R=round(model["info"]["OO_A"], 3),
                            proton_error_A=max(proton_error.values()), left_out_charge=round(sum(q for *_, q in left_out), 4), **info_out)
        print(pdb, summary[pdb], flush=True)
    (out / "prepare_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
