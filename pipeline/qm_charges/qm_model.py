"""Quantum model of the Ca2+ site from an MD frame or from the paper's prepared deposited environment, as in prepare_native.py.

Quantum atoms (34, the paper's order): E3848 and E3922 side chains from CB (+ link H along CB-CA, 1.09 A), T4931 CA/HA/C/O and E4932 N/H/CA/HA
(+ link H along T4931 CA-N, T4931 CA-CB, E4932 CA-C, E4932 CA-CB), Ca2+, the transferable proton; then the first-shell water molecules
(O within 2.6 A of Ca2+, or O within 3.2 A of any carboxylate oxygen of E3848/E3922; at most MAX_WATERS, priority: on the ion, then on the
receiving oxygen, then nearest to a carboxylate oxygen).  Charge +1, singlet.
Point charges: every residue (protein, cap, water, K+, Cl-) with a heavy atom within 12 A of Ca2+, force-field charges, except the four parent
residues E3848, E3922, T4931, E4932 (neither quantum atoms nor charges, as in the paper), the quantum water molecules and the ion.
Proton: on the line between the closest E3848/E3922 oxygen pair, 1.0 A from the E3922 oxygen of the pair (state E3922) or 1.0 A from the E3848
oxygen of the pair (state E3848, the receiving oxygen).  Any hydrogen the frame had on an E3922 oxygen is not part of the model.
"""
import numpy as np

MAX_WATERS = 6
CA_WATER, HB_WATER, R_EMBED, LINK = 2.6, 3.2, 12.0, 1.09
SIDE = ("CB", "HB2", "HB3", "CG", "HG2", "HG3", "CD", "OE1", "OE2")


def unit(v):
    return v / np.linalg.norm(v)


def angle(a, b, c):
    u, v = a - b, c - b
    return float(np.degrees(np.arccos(np.clip(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)), -1.0, 1.0))))


def build(frame):
    """frame: dict with
         residues: list of dicts {key, chain, resnum, resname, kind ('site48','site22','t31','e32','ion','water','other'), atoms: {name: (element, xyz, charge)}}
       Returns dict(qm=[(element, xyz, label)], proton_index, state_xyz={'E3922': xyz, 'E3848': xyz}, embedding=[row], info)."""
    by_kind = {}
    for r in frame["residues"]:
        if r["kind"] in ("site48", "site22", "t31", "e32", "ion"):
            by_kind[r["kind"]] = r
    a48, a22, t31, e32 = (by_kind[k]["atoms"] for k in ("site48", "site22", "t31", "e32"))
    ca = np.array(next(iter(by_kind["ion"]["atoms"].values()))[1])
    pos = lambda atoms, n: np.array(atoms[n][1])
    pairs = [(o48, o22, float(np.linalg.norm(pos(a48, o48) - pos(a22, o22)))) for o48 in ("OE1", "OE2") for o22 in ("OE1", "OE2")]
    o48, o22, R = min(pairs, key=lambda p: p[2])
    rec, fac = pos(a48, o48), pos(a22, o22)
    u = (fac - rec) / R
    qm = []
    for atoms, label in ((a48, "E3848"), (a22, "E3922")):
        for n in SIDE:
            qm.append((atoms[n][0], pos(atoms, n), f"{label}:{n}"))
        qm.append(("H", pos(atoms, "CB") + LINK * unit(pos(atoms, "CA") - pos(atoms, "CB")), f"{label}:HCAP"))
    for atoms, label, names in ((t31, "T4931", ("CA", "HA", "C", "O")), (e32, "E4932", ("N", "H", "CA", "HA"))):
        for n in names:
            qm.append((atoms[n][0], pos(atoms, n), f"{label}:{n}"))
    for atoms, label, parent, removed, name in ((t31, "T4931", "CA", "N", "HN_CAP"), (t31, "T4931", "CA", "CB", "HB_CAP"),
                                                (e32, "E4932", "CA", "C", "HC_CAP"), (e32, "E4932", "CA", "CB", "HB_CAP")):
        qm.append(("H", pos(atoms, parent) + LINK * unit(pos(atoms, removed) - pos(atoms, parent)), f"{label}:{name}"))
    qm.append(("Ca", ca, "Ca"))
    proton_index = len(qm)
    state = {"E3922": fac - 1.0 * u, "E3848": rec + 1.0 * u}
    qm.append(("H", state["E3922"], "HTRANS"))

    # first-shell water molecules
    carboxyl = [pos(a48, "OE1"), pos(a48, "OE2"), pos(a22, "OE1"), pos(a22, "OE2")]
    waters = [r for r in frame["residues"] if r["kind"] == "water"]
    candidates = []
    for r in waters:
        o = pos(r["atoms"], "O")
        d_ca = float(np.linalg.norm(o - ca))
        d_carb = min(float(np.linalg.norm(o - c)) for c in carboxyl)
        d_rec = float(np.linalg.norm(o - rec))
        if d_ca <= CA_WATER or d_carb <= HB_WATER:
            hb_rec = d_rec <= HB_WATER and any(angle(o, pos(r["atoms"], h), rec) >= 130.0 for h in ("H1", "H2"))
            priority = (0, d_ca) if d_ca <= CA_WATER else ((1, d_rec) if d_rec <= HB_WATER else (2, d_carb))
            candidates.append((priority, r, d_ca, d_rec, hb_rec))
    candidates.sort(key=lambda c: c[0])
    chosen = candidates[:MAX_WATERS]
    for _, r, _, _, _ in chosen:
        for n in ("O", "H1", "H2"):
            qm.append((r["atoms"][n][0], pos(r["atoms"], n), f"HOH{r['key']}:{n}"))
    chosen_keys = {c[1]["key"] for c in chosen}
    wet_hb = any(c[4] for c in candidates)                     # a water H-bonded to the receiving O (step-1 criterion), whether or not in the model
    wet_dist = any(c[3] <= HB_WATER for c in candidates)

    embedding = []
    for r in frame["residues"]:
        if r["kind"] in ("site48", "site22", "t31", "e32", "ion") or r["key"] in chosen_keys:
            continue
        heavy = [np.array(xyz) for el, xyz, _ in r["atoms"].values() if el != "H"]
        if not heavy or min(float(np.linalg.norm(x - ca)) for x in heavy) > R_EMBED:
            continue
        for name, (el, xyz, q) in r["atoms"].items():
            embedding.append(dict(chain=r["chain"], resnum=r["resnum"], resname=r["resname"], atom_name=name, element=el, source_id="",
                                  x_A=float(xyz[0]), y_A=float(xyz[1]), z_A=float(xyz[2]), charge_e=float(q)))
    emb_xyz = np.array([[e["x_A"], e["y_A"], e["z_A"]] for e in embedding])
    qm_xyz = np.array([x for _, x, _ in qm] + [state["E3848"]])
    min_sep = float(np.min(np.linalg.norm(emb_xyz[:, None, :] - qm_xyz[None, :, :], axis=2)))
    h22 = [pos(a22, n) for n in ("HE2", "HE1") if n in a22]
    info = dict(OO_A=R, receiving_O=o48, facing_E3922_O=o22, Ca_receiving_O_A=float(np.linalg.norm(rec - ca)), Ca_facing_O_A=float(np.linalg.norm(fac - ca)),
                OO_all_pairs_A={f"{p[0]}-{p[1]}": p[2] for p in pairs}, wet_hb=bool(wet_hb), wet_distance=bool(wet_dist),
                n_candidate_waters=len(candidates), n_qm_waters=len(chosen), qm_waters_on_ion=sum(1 for c in chosen if c[2] <= CA_WATER),
                qm_water_on_receiving_O=sum(1 for c in chosen if c[3] <= HB_WATER), n_qm_atoms=len(qm), n_embedding=len(embedding),
                embedding_net_charge=float(sum(e["charge_e"] for e in embedding)), min_qm_embedding_A=min_sep,
                md_H_on_facing_O=(bool(h22) and float(np.linalg.norm(h22[0] - fac)) < 1.2) if h22 else None,
                md_H_to_receiving_O_A=float(np.linalg.norm(h22[0] - rec)) if h22 else None)
    return dict(qm=qm, proton_index=proton_index, state_xyz=state, embedding=embedding, info=info)


def write_xyz(path, qm, proton_index, proton_xyz, comment):
    rows = []
    for i, (el, xyz, _) in enumerate(qm):
        x = proton_xyz if i == proton_index else xyz
        rows.append(f"{el} {x[0]:.10f} {x[1]:.10f} {x[2]:.10f}")
    path.write_text(f"{len(rows)}\n{comment}\n" + "\n".join(rows) + "\n", encoding="utf-8", newline="\n")


def write_embedding(path, embedding):
    import csv
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["chain", "resnum", "resname", "atom_name", "element", "source_id", "x_A", "y_A", "z_A", "charge_e"])
        writer.writeheader()
        for row in embedding:
            writer.writerow(row)


def read_dcd(path):
    """Coordinates (frames, atoms, 3) in A from a CHARMM/OpenMM DCD file."""
    data = open(path, "rb").read()
    off = 0

    def record():
        nonlocal off
        n = int(np.frombuffer(data, "<i4", 1, off)[0])
        body = data[off + 4: off + 4 + n]
        end = int(np.frombuffer(data, "<i4", 1, off + 4 + n)[0])
        if end != n:
            raise ValueError("DCD record markers do not match")
        off += 8 + n
        return body
    header = record()
    has_cell = bool(np.frombuffer(header, "<i4", 20)[10])
    record()                                                       # title
    natoms = int(np.frombuffer(record(), "<i4", 1)[0])
    frames = []
    while off < len(data):
        if has_cell:
            record()
        x, y, z = (np.frombuffer(record(), "<f4") for _ in range(3))
        frames.append(np.stack([x, y, z], axis=1))
    out = np.array(frames)
    if out.shape[1] != natoms:
        raise ValueError("DCD atom count mismatch")
    return out
