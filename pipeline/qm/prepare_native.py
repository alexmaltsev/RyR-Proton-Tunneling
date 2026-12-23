#!/usr/bin/env python3
"""Native-heavy-atom proton-transfer cluster for any RyR2 entry (generalised from ryr_repro/_native_preparation.py).

Usage: python prepare_native.py PDB_ID CHAIN A_RESNUM B_RESNUM T_RESNUM
Same recipe as the package: deposited heavy atoms untouched, AMBER hydrogens (hydrogen-only minimisation),
link-H caps, point charges for every residue within 12 A of the site Ca2+. The donor/acceptor oxygens are the
closest carboxylate pair; the proton is always started on the A (E3849-equivalent) side.
"""
from __future__ import annotations

from collections import defaultdict
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import sys

import numpy as np
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
import openmm as mm
from openmm import unit
from openmm.app import ForceField, Modeller, NoCutoff, PDBFile, Topology, element

HERE = Path(os.environ.get("RYR_QM") or Path(__file__).resolve().parent).resolve()
PDB, CHAIN, RA, RB, RT = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
OUT = HERE / PDB
RAW = HERE.parent / 'files' / PDB / f'{PDB}.cif.gz'
NATIVE_THREADS = 16
QM_PARENTS = {(CHAIN, n) for n in (RA, RB, RT, RT + 1)}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', newline='\n')


def load_raw():
    with gzip.open(RAW, 'rt') as handle:
        data = MMCIF2Dict(handle)
    fields = ['id', 'auth_asym_id', 'auth_seq_id', 'auth_comp_id', 'auth_atom_id',
              'type_symbol', 'Cartn_x', 'Cartn_y', 'Cartn_z', 'label_alt_id',
              'occupancy', 'B_iso_or_equiv', 'pdbx_PDB_model_num']
    atoms = []
    for values in zip(*(data['_atom_site.' + field] for field in fields)):
        row = dict(zip(fields, values))
        if row['pdbx_PDB_model_num'] != '1' or row['label_alt_id'] not in ('.', '?', 'A'):
            continue
        if not row['auth_seq_id'].lstrip('-').isdigit() or row['type_symbol'].upper() in ('H', 'D'):
            continue          # deposited hydrogens are rebuilt, as for 6JIY
        atoms.append(dict(source_id=row['id'], chain=row['auth_asym_id'],
                          resnum=int(row['auth_seq_id']), resname=row['auth_comp_id'],
                          name=row['auth_atom_id'].strip('"'), element=row['type_symbol'].title(),
                          xyz=[float(row[k]) for k in ('Cartn_x', 'Cartn_y', 'Cartn_z')],
                          occupancy=float(row['occupancy']), bfactor=float(row['B_iso_or_equiv'])))
    return atoms


def key(atom):
    return atom['chain'], atom['resnum'], atom['name']


def unit_vector(vec):
    return vec / np.linalg.norm(vec)


def write_xyz(path, atoms, comment):
    lines = [str(len(atoms)), comment]
    lines += [f"{a['element']} {a['xyz'][0]:.10f} {a['xyz'][1]:.10f} {a['xyz'][2]:.10f}" for a in atoms]
    Path(path).write_text('\n'.join(lines) + '\n', newline='\n')


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    os.environ['OPENMM_CPU_THREADS'] = str(NATIVE_THREADS)
    random.seed(20260919)
    raw = load_raw()
    lookup = {key(a): a for a in raw}
    donor, acceptor = min(((lookup[CHAIN, RA, m], lookup[CHAIN, RB, n]) for m in ('OE1', 'OE2') for n in ('OE1', 'OE2')),
                          key=lambda pair: np.linalg.norm(np.array(pair[0]['xyz']) - np.array(pair[1]['xyz'])))
    d, a = np.array(donor['xyz']), np.array(acceptor['xyz'])
    calcium = min((x for x in raw if x['element'] == 'Ca'),
                  key=lambda x: np.linalg.norm(np.array(x['xyz']) - (d + a) / 2))
    ca = np.array(calcium['xyz'])
    R = float(np.linalg.norm(a - d))
    if np.linalg.norm(ca - (d + a) / 2) > 5.0:
        raise RuntimeError('No Ca2+ at the activation site of this chain')
    residues = defaultdict(list)
    for atom in raw:
        residues[atom['chain'], atom['resnum']].append(atom)
    ff = ForceField('amber14-all.xml', 'amber14/tip3p.xml')
    selected = {k: rows for k, rows in residues.items()
                if min(np.linalg.norm(np.array(x['xyz']) - ca) for x in rows) <= 12.0}
    selected.update({k: residues[k] for k in QM_PARENTS})
    skipped = []
    topology = Topology()
    positions, source_by_key, templates, variants = [], {}, {}, []
    atom_maps, charge_maps = {}, {}
    chains = {}
    for rkey, rows in sorted(selected.items()):
        name = rows[0]['resname']
        if name == 'CA' and key(rows[0]) != key(calcium):
            raise RuntimeError('Unexpected additional local calcium; declare it explicitly.')
        if name not in ff._templates and name != 'HIS':
            skipped.append([list(rkey), name])
            continue
        template_name = 'HIE' if name == 'HIS' else name
        if template_name not in ff._templates:
            raise RuntimeError(f'Unparameterized native residue {rkey}: {name}')
        template = ff._templates[template_name]
        expected = {x.name for x in template.atoms if x.element.symbol != 'H'}
        actual = {x['name'] for x in rows if x['element'] != 'H'}
        if actual != expected:
            raise RuntimeError(f'Incomplete or nonstandard heavy atoms at {rkey}: {actual ^ expected}')
        chain = chains.setdefault(rkey[0], topology.addChain(rkey[0])) if rkey[0] not in chains else chains[rkey[0]]
        residue = topology.addResidue(name, chain, str(rkey[1]))
        by_name = {}
        for row in rows:
            atom = topology.addAtom(row['name'], element.get_by_symbol(row['element']), residue)
            by_name[row['name']] = atom
            positions.append(mm.Vec3(*np.array(row['xyz']) / 10))
            source_by_key[key(row)] = row
        hydrogen_specs = []
        for i, j in template.bonds:
            left, right = template.atoms[i], template.atoms[j]
            if left.element.symbol != 'H' and right.element.symbol != 'H':
                topology.addBond(by_name[left.name], by_name[right.name])
            elif left.element.symbol == 'H':
                hydrogen_specs.append((left.name, right.name))
            else:
                hydrogen_specs.append((right.name, left.name))
        variants.append(hydrogen_specs)
        templates[rkey] = template_name
        charge_maps[rkey] = {x.name: float(x.parameters['charge']) for x in template.atoms}
        atom_maps[rkey] = by_name
    for (chain, number), by_name in atom_maps.items():
        following = atom_maps.get((chain, number + 1), {})
        if 'C' in by_name and 'N' in following:
            p1 = np.array(source_by_key[chain, number, 'C']['xyz'])
            p2 = np.array(source_by_key[chain, number + 1, 'N']['xyz'])
            if np.linalg.norm(p1 - p2) < 2.0:
                topology.addBond(by_name['C'], following['N'])
    modeller = Modeller(topology, positions * unit.nanometer)
    platform = mm.Platform.getPlatformByName('CPU')
    modeller.addHydrogens(variants=variants, platform=platform)
    residue_templates = {r: templates[r.chain.id, int(r.id)] for r in modeller.topology.residues()}
    system = ff.createSystem(modeller.topology, nonbondedMethod=NoCutoff, constraints=None,
                             rigidWater=False, ignoreExternalBonds=True, residueTemplates=residue_templates)
    for atom in modeller.topology.atoms():
        if atom.element.symbol != 'H':
            system.setParticleMass(atom.index, 0)
    integrator = mm.VerletIntegrator(.001)
    context = mm.Context(system, integrator, platform, {'Threads': str(NATIVE_THREADS)})
    context.setPositions(modeller.positions)
    initial_energy = context.getState(energy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    mm.LocalEnergyMinimizer.minimize(context, 1.0, 1000)
    state = context.getState(positions=True, energy=True, forces=True)
    xyz = state.getPositions(asNumpy=True).value_in_unit(unit.angstrom)
    final_energy = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    if not np.isfinite(xyz).all() or not np.isfinite(final_energy):
        raise RuntimeError('Nonfinite hydrogen preparation')
    forces = state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer)
    del context, integrator
    with (OUT / 'local_environment_hydrogenated.pdb').open('w', newline='\n') as handle:
        PDBFile.writeFile(modeller.topology, xyz * unit.angstrom, handle, keepIds=True)
    prepared = {}
    max_heavy_error = 0.
    for atom in modeller.topology.atoms():
        k = atom.residue.chain.id, int(atom.residue.id), atom.name
        row = dict(chain=k[0], resnum=k[1], name=k[2], resname=atom.residue.name,
                   element=atom.element.symbol, xyz=xyz[atom.index].tolist(),
                   charge_e=charge_maps[k[:2]][atom.name], source_id=None,
                   provenance='modeled hydrogen, AMBER hydrogen-only minimization')
        if atom.element.symbol != 'H':
            source = source_by_key[k]
            max_heavy_error = max(max_heavy_error, float(np.linalg.norm(xyz[atom.index] - source['xyz'])))
            row.update(source_id=source['source_id'], xyz=source['xyz'],
                       provenance='deposited heavy atom, no relaxation')
        prepared[k] = row
    if max_heavy_error > 1e-8:
        raise RuntimeError(f'Preparation moved experimental heavy atoms: {max_heavy_error}')

    qm = []
    def add(resnum, name):
        qm.append(dict(prepared[CHAIN, resnum, name]))
    def cap(resnum, parent, removed, name):
        pos = np.array(prepared[CHAIN, resnum, parent]['xyz'])
        toward = np.array(prepared[CHAIN, resnum, removed]['xyz'])
        qm.append(dict(chain=CHAIN, resnum=resnum, name=name, resname='CAP', element='H',
                       xyz=(pos + 1.09 * unit_vector(toward - pos)).tolist(), source_id=None,
                       provenance=f'link H along native {parent}-{removed} bond, 1.09 A'))
    for resnum in (RA, RB):
        for name in ('CB', 'HB2', 'HB3', 'CG', 'HG2', 'HG3', 'CD', 'OE1', 'OE2'):
            add(resnum, name)
        cap(resnum, 'CB', 'CA', 'HCAP')
    # Native Thr4932 carbonyl and the following amide are represented as N-methylacetamide.
    for resnum, names in ((RT, ('CA', 'HA', 'C', 'O')), (RT + 1, ('N', 'H', 'CA', 'HA'))):
        for name in names:
            add(resnum, name)
    cap(RT, 'CA', 'N', 'HN_CAP')
    cap(RT, 'CA', 'CB', 'HB_CAP')
    cap(RT + 1, 'CA', 'C', 'HC_CAP')
    cap(RT + 1, 'CA', 'CB', 'HB_CAP')
    qm.append(dict(prepared[key(calcium)]))
    donor_index = next(i for i, x in enumerate(qm) if key(x) == key(donor))
    acceptor_index = next(i for i, x in enumerate(qm) if key(x) == key(acceptor))
    proton_index = len(qm)
    qm.append(dict(chain=CHAIN, resnum=RA, name='HTRANS', resname='GLH', element='H',
                   xyz=((d + a) / 2).tolist(), source_id=None,
                   provenance='one explicitly assumed transferring proton; not experimentally located'))
    if len(qm) != 34:
        raise RuntimeError(f'Unexpected QM atom count {len(qm)}')
    for row in qm:
        row.pop('charge_e', None)
    embedding = [row for k, row in prepared.items() if k[:2] not in QM_PARENTS and k != key(calcium)]
    embed_path = OUT / 'embedding.csv'
    with embed_path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['chain', 'resnum', 'resname', 'atom_name', 'element',
                                                   'source_id', 'x_A', 'y_A', 'z_A', 'charge_e'])
        writer.writeheader()
        for row in embedding:
            writer.writerow(dict(chain=row['chain'], resnum=row['resnum'], resname=row['resname'],
                                 atom_name=row['name'], element=row['element'], source_id=row['source_id'],
                                 x_A=row['xyz'][0], y_A=row['xyz'][1], z_A=row['xyz'][2], charge_e=row['charge_e']))
    distances = np.linalg.norm(np.array([x['xyz'] for x in embedding])[:, None, :] -
                               np.array([x['xyz'] for x in qm])[None, :, :], axis=2)
    if distances.min() < .8:
        raise RuntimeError(f'QM/embedding overlap: {distances.min()} A')
    save(OUT / 'atom_map.json', qm)
    save(OUT / 'prepared_environment.json', list(prepared.values()))
    write_xyz(OUT / 'native_cluster.xyz', qm, f'{PDB} {CHAIN} native {donor["name"]}({RA})-{acceptor["name"]}({RB}); modeled H and caps')
    q_values = sorted(set(round(float(x), 8) for x in [*np.linspace(-(R - 1.8), R - 1.8, 31),
                                                     -(R - 2.0), R - 2.0]))
    (OUT / 'inputs').mkdir(exist_ok=True)
    points = []
    for i, q in enumerate(q_values):
        atoms = [dict(x) for x in qm]
        atoms[proton_index]['xyz'] = (d + (a - d) / R * ((R + q) / 2)).tolist()
        path = OUT / 'inputs' / f'q{i:02d}.xyz'
        write_xyz(path, atoms, f'{PDB} native heavy atoms; q={q:.8f} A; R={R:.10f} A')
        points.append(dict(point_id=f'q{i:02d}', q_A=q, R_A=R, xyz=str(path), xyz_sha256=sha(path)))
    all_pairs = []
    for o1 in ('OE1', 'OE2'):
        for o2 in ('OE1', 'OE2'):
            x, y = np.array(lookup[CHAIN, RA, o1]['xyz']), np.array(lookup[CHAIN, RB, o2]['xyz'])
            all_pairs.append(dict(donor=o1, acceptor=o2, R_A=float(np.linalg.norm(x-y))))
    source_files = [RAW, OUT/'embedding.csv', OUT/'atom_map.json', OUT/'native_cluster.xyz']
    grip = {f'Ca_{label}_{name}_A': float(np.linalg.norm(np.array(lookup[CHAIN, res, name]['xyz']) - ca))
            for label, res, names in (('A', RA, ('OE1', 'OE2')), ('B', RB, ('OE1', 'OE2')), ('T', RT, ('O',))) for name in names}
    manifest = dict(structure=PDB, chain=CHAIN, site_residues=[RA, RB, RT], grip=grip, skipped_unparameterized_residues=skipped, raw_mmcif=str(RAW), R_A=R,
                    donor=dict(donor, local_index=donor_index), acceptor=dict(acceptor, local_index=acceptor_index),
                    proton_local=proton_index, calcium=calcium, oxygen_pairs=all_pairs,
                    ca_donor_A=float(np.linalg.norm(d-ca)), ca_acceptor_A=float(np.linalg.norm(a-ca)),
                    ca_thr_carbonyl_A=float(np.linalg.norm(np.array(lookup[CHAIN,RT,'O']['xyz'])-ca)),
                    n_qm_atoms=len(qm), qm_charge=1, multiplicity=1, points=points,
                    method=dict(xc='pbe0', basis='def2-tzvp', density_fit=True, grid_level=3,
                                conv_tol=1e-8, max_cycle=120, level_shift=0.),
                    n_embedding_charges=len(embedding), embedding_net_charge_e=sum(x['charge_e'] for x in embedding),
                    embedding=str(embed_path), embedding_residue_selection_radius_A=12.,
                    excluded_embedding_parent_residues=sorted([list(x) for x in QM_PARENTS]),
                    minimum_qm_embedding_separation_A=float(distances.min()),
                    max_native_heavy_coordinate_error_A=max_heavy_error,
                    hydrogen_preparation=dict(seed=20260919, platform='CPU', forcefield='amber14-all.xml + amber14/tip3p.xml ions',
                        max_iterations=1000, initial_energy_kJ_mol=initial_energy,
                        final_energy_kJ_mol=final_energy,
                        maximum_H_force_kJ_mol_nm=float(max(np.linalg.norm(forces[x.index])
                            for x in modeller.topology.atoms() if x.element.symbol == 'H')),
                        histidine_variant='HIE', active_glutamates_before_transfer_H='GLU',
                        peptide_fragment_termini='internal AMBER templates; external bonds ignored'),
                    temperatures_K=[280.,310.,340.], q_mass_factor=.25, cpu_threads=NATIVE_THREADS,
                    max_memory_MB=90000, gpu_pool_bytes=6442450944,
                    source_hashes={str(p):sha(p) for p in source_files},
                    claim_scope='Fixed-heavy-atom proton-transfer profile at the deposited geometry of this entry.')
    save(OUT / 'manifest.json', manifest)
    print(json.dumps({k:manifest[k] for k in ('structure','grip','skipped_unparameterized_residues','R_A','n_qm_atoms','n_embedding_charges',
                     'embedding_net_charge_e','max_native_heavy_coordinate_error_A',
                     'ca_donor_A','ca_acceptor_A','ca_thr_carbonyl_A')}), flush=True)


if __name__ == '__main__':
    prepare()
