"""Run the reproduction of 'Proton tunneling at the origin of regenerative calcium release', stage by stage, on Windows.

    .venv-analysis\\Scripts\\python.exe repro.py list                     stages, environments, outputs, runtimes
    .venv-analysis\\Scripts\\python.exe repro.py quick                    paper numbers, tables, datasets and figures from the shipped reference results
    .venv-analysis\\Scripts\\python.exe repro.py run STAGE [STAGE ...]    run stages ('all' = every stage in order) into the results folder
    .venv-analysis\\Scripts\\python.exe repro.py paper                    paper numbers, tables, datasets and figures from the results folder
    .venv-analysis\\Scripts\\python.exe repro.py verify                   compare the results folder with the reference, quantity by quantity
    .venv-analysis\\Scripts\\python.exe repro.py restore-inputs           copy the frozen quantum-mechanical model inputs into the results folder

Options: --results FOLDER (default from config.json: .\\results), --threads N (CPU threads of the quantum-mechanical steps), --dry (print
the commands only).  Every command, its environment, start, end and exit code are appended to RESULTS\\run_record.jsonl.
"""
import argparse
import datetime
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent
CONFIG = json.loads((REPO / "config.json").read_text(encoding="utf-8"))
MODELS = json.loads((REPO / "inputs" / "models.json").read_text(encoding="utf-8"))
ENVIRONMENTS = {"analysis": ".venv-analysis", "md": ".venv-md", "gpu": ".venv-gpu", "cpu": ".venv-cpu"}

BOUND = [m["id"] for m in MODELS["bound"]]
PROFILES = ["26IT", "26IW", "7UA4", "7U9Z"]                                         # 33-point energy profiles (run_profile.py)
FORCES = ["26IW", "7UA4", "26IT", "7U9Z", "8UXI", "8RRS", "26IV", "7VMO", "7VMP"]
RELAX_MODELS = ["7U9Z"]                                                              # the hydrated model of the relaxed-site scan
RELAX_JOBS = [("7U9Z", ["E3922_OE2_anti", "pair_E3848", "pair_E3922"])]
DISTANCES = "3.00 2.90 2.80 2.70 2.60 2.55 2.50 2.45 2.40 2.35".split()
RELAXED_7UA4 = "2.50 2.55 2.60 2.70 2.80 2.90 3.00".split()                         # O...O distances of the relaxed 7UA4 site (Fig. 4B,D)


def step(env, script, *args, isolated=False, cwd=None, stdout=None, note=""):
    return {"env": env, "script": script, "args": [str(a) for a in args], "isolated": isolated, "cwd": cwd, "stdout": stdout, "note": note}


def internal(function, *args, note=""):
    return {"internal": function, "args": args, "note": note}


def stages(R, T):
    """Stage name -> (description, outputs, runtime on the reference machine, steps).  R: results folder, T: CPU threads."""
    S, Q = R / "pdb_survey", R / "pdb_survey" / "qm"
    out = {}
    out["survey"] = ("Download the 60 mmCIF files of the PDB search of 12 Nov 2026 (checked against inputs/pdb_files.json) and measure the "
                     "activation site in every entry", "pdb_survey/files, site_survey.json (Fig. 1D,E, Supplementary Table 1, Supplementary Data 1)", "3 min", [
        internal("freeze_search", note="copy inputs/entries_2026-11-12.json to pdb_survey/entries.json (the frozen search result)"),
        step("analysis", "pipeline/survey/download.py", S, REPO / "inputs" / "pdb_files.json", "--strict", isolated=True),
        step("analysis", "pipeline/survey/site_survey.py", isolated=True)])
    out["render"] = ("PyMOL renders of the whole channel (7UA4) and of the site in 7UA3 and 7UA4", "render/overview_7UA4.png, render/survey_*.png "
                     "and their records (Fig. 1A-C)", "1.5 min", [
        step("analysis", "-m", "pymol", "-cq", REPO / "pipeline" / "render" / "render_overview_human.py", cwd=R / "render"),
        step("analysis", "-m", "pymol", "-cq", REPO / "pipeline" / "render" / "render_series_human.py", cwd=R / "render")])
    models = [step("md", "pipeline/qm/prepare_native.py", m["id"], m["chain"], *m["residues"], isolated=True) for m in MODELS["bound"]]
    models += [step("md", "pipeline/qm/prepare_free.py", m["id"], m["chain"], *m["residues"], isolated=True) for m in MODELS["free"]]
    out["qm-models"] = ("Rebuild the quantum-mechanical models of the 9 Ca2+-bound and 6 Ca2+-free sites from the mmCIF files (AMBER hydrogens, "
                        "link atoms, point charges). The hydrogen-only minimisation runs on OpenMM's multithreaded CPU platform and is not "
                        "bit-reproducible: heavy atoms and charges are identical, hydrogen positions differ between builds (see README)",
                        "qm/<pdb>/manifest.json, embedding.csv, inputs/*.xyz", "15 min", models)
    out["qm-inputs"] = ("Copy the model inputs that were used for the paper (frozen output of qm-models) into the results folder, so that the "
                        "quantum-mechanical stages start from identical geometries", "qm/<pdb>/manifest.json, embedding.csv, inputs/*.xyz", "1 min",
                        [internal("restore_inputs")])
    out["qm-free"] = ("Closed sites without Ca2+: proton on each of four oxygens, syn and anti", "qm/free/<pdb>/free.json (Fig. 2B, Supplementary Table 2)", "1.5 h", [
        step("gpu", "pipeline/qm/run_free.py", "gpu", T, *[m["id"] for m in MODELS["free"]])])
    out["qm-free-line"] = ("The closed site of 7UA3 without Ca2+: energy of the proton at 31 positions on the line between the two nearest "
                           "carboxylate oxygens", "qm/free_line/7UA3/line_profile.json (Fig. 3A,C)", "3.6 h", [
        step("gpu", "pipeline/qm/line_points.py", "7UA3", "write", Q / "free_line"),
        step("gpu", "pipeline/qm/run_free_line.py", "gpu", T, Q / "free_line", "7UA3")])
    out["qm-profiles"] = ("33-point energy profiles of the proton at deposited geometry", "qm/<pdb>/profile.json (Figs. 2C, 3B,D; Supplementary Tables 2, 3)", "4.2 h", [
        step("gpu", "pipeline/qm/run_profile.py", *PROFILES)])
    out["qm-wall"] = ("The wall of the E3922 well in 7UA4 and in 7UA3: the proton 0.85, 0.80 and 0.75 A from the E3922 oxygen (after "
                      "qm-profiles and qm-free-line)", "qm/free_line/wall/<pdb>/wall.json (Fig. 3C; levels of the bound proton)", "0.2 h", [
        step("gpu", "pipeline/qm/wall_points.py", "gpu", T, Q / "free_line" / "wall")])
    out["qm-forces"] = ("Energies and forces with the proton 1.0 A from either oxygen", "qm/<pdb>/forces/forces.json (Figs. 2C, 4A,C; Supplementary Tables 2, 4)", "0.7 h", [
        step("gpu", "pipeline/qm/run_forces.py", "gpu", T, *FORCES)])
    out["qm-ca-removal"] = ("Ca2+ deleted from three models", "qm/<pdb>/ca_free.json (Fig. 2C, Supplementary Table 2)", "0.5 h (CPU)", [
        step("gpu", "pipeline/qm/run_ca_free.py", T, "26IW", "26IT", "7UA4")])
    out["qm-approach"] = ("E3848 moved along the O...O line (2.7-3.1 A) in 7UA4", "qm/7UA4/approach/results.json (Supplementary Table 3)",
                          "2.6 h", [step("gpu", "pipeline/qm/run_approach.py", "7UA4")])
    closing = Q / "7U9Z" / "closing"

    def hydrated(*flag):
        """The three states of the hydrated model: relaxed=1 evaluates the relaxed structures of the paper, no flag relaxes from scratch."""
        return ([step("gpu", "pipeline/qm/run_relax_water.py", "gpu", T, pdb, *labels, *flag) for pdb, labels in RELAX_JOBS]
                + [step("gpu", "pipeline/qm/collect_relax_water.py")])

    def relaxed_states(*flag):
        """The two relaxed states of every O...O distance, in the chains of the paper."""
        return [step("gpu", "pipeline/qm/run_closing.py", "gpu", T, "7U9Z", "E3922", *DISTANCES, *flag),
                step("gpu", "pipeline/qm/run_closing.py", "gpu", T, "7U9Z", "E3848", "2.60", "2.70", "2.80", "2.90", "3.00", *flag),
                step("gpu", "pipeline/qm/run_closing.py", "gpu", T, "7U9Z", "E3848", "2.55", "2.50", "2.45", "2.40", "2.35", *flag),
                step("gpu", "pipeline/qm/run_closing.py", "gpu", T, "7U9Z", "E3848", "2.75", "2.65", f"start={closing / 'E3848_R2.80' / 'last.xyz'}", *flag),
                step("gpu", "pipeline/qm/run_closing.py", "gpu", T, "7U9Z", "E3922", "2.75", "2.65", f"start={closing / 'E3922_R2.80' / 'last.xyz'}", *flag)]

    paths = [step("gpu", "pipeline/qm/run_proton_scan.py", "gpu", T, "7U9Z", *DISTANCES),
             step("gpu", "pipeline/qm/run_proton_scan.py", "gpu", T, "7U9Z", "2.75", "2.65"),
             step("gpu", "pipeline/qm/run_proton_scan.py", "gpu", T, "7U9Z", "2.80", "2.70", "2.60", "frames=0", "basis=tzvp", "every=2"),
             step("gpu", "pipeline/qm/run_proton_scan.py", "gpu", T, "7U9Z", "2.80", "2.70", "2.60", "frames=0.5", "basis=tzvp", "every=2"),
             step("gpu", "pipeline/qm/run_proton_ring.py", "gpu", T, "7U9Z", "2.80", "0", "2.70", "0", "2.60", "0"),
             step("gpu", "pipeline/qm/run_proton_xc.py", "gpu", T, "7U9Z", "wb97x", "2.70", "0", "2.80", "0", "2.60", "0", "2.90", "0"),
             *relaxed_conversion(Q)]
    positions = [step("gpu", "pipeline/qm/run_positions.py", T, *RELAX_MODELS), step("md", "pipeline/qm/prepare_relax.py", *RELAX_MODELS)]

    def relaxed_7ua4(*flag):
        """The relaxed 7UA4 site: the hydrated model with the proton on E3848 (start of both chains), then the two relaxed states of every
        O...O distance.  relaxed=1 evaluates the relaxed structures of the paper, no flag relaxes from scratch."""
        return [step("gpu", "pipeline/qm/run_positions.py", T, "7UA4"), step("md", "pipeline/qm/prepare_relax.py", "7UA4"),
                *([internal("restore_relaxed", "relax_water", "7UA4"), internal("restore_relaxed", "closing", "7UA4")] if flag else []),
                step("gpu", "pipeline/qm/run_relax_water.py", "gpu", T, "7UA4", "pair_E3848", *flag),
                step("gpu", "pipeline/qm/run_closing.py", "gpu", T, "7UA4", "E3848", *RELAXED_7UA4, *flag),
                step("gpu", "pipeline/qm/run_closing.py", "gpu", T, "7UA4", "E3922", *reversed(RELAXED_7UA4), *flag)]
    out["qm-relax-water"] = ("The open human model 7U9Z with water molecules at Ca2+, in its three relaxed states (one per starting position of the "
                             "proton): the relaxed structures that were used for the paper are copied from the reference and their energies are "
                             "computed", "qm/7U9Z/relax_water, qm/relax_water_summary.json (main text, Supplementary Methods)", "1.0 h",
                             positions + [internal("restore_relaxed", "relax_water")] + hydrated("relaxed=1"))
    out["qm-relaxed-scan"] = ("Relaxed-site scan of the O...O distance in 7U9Z: energies of the relaxed states that were used for the paper (copied "
                              "from the reference), proton paths, def2-TZVP and wB97X corrections, across-path check, level matching and transmission",
                              "qm/7U9Z/closing/relaxed_transfer*.json, levels_auto_b.json (Fig. 4D-F, Supplementary Table 3)", "9.1 h",
                              [internal("restore_relaxed", "closing")] + relaxed_states("relaxed=1") + paths)
    out["qm-relaxed-7UA4"] = ("The relaxed site of the open human model 7UA4 with two water molecules at Ca2+, proton on E3922 and on E3848 at "
                              "O...O 2.50-3.00 A: the relaxed structures that were used for the paper are copied from the reference and their "
                              "energies and forces are computed without moving an atom", "qm/7UA4/relax_water, qm/7UA4/closing/<state>/relax.json "
                              "(Fig. 4B,D)", "1.5 h", relaxed_7ua4("relaxed=1"))
    out["qm-relaxations"] = ("The relaxations made again from scratch instead of taken from the paper: the hydrated model of 7U9Z and the two relaxed "
                             "states of every O...O distance, then the proton paths and the conversion; then the relaxed site of 7UA4. A geometry "
                             "optimisation does not repeat its path exactly: the relaxed structures end within about 0.03 A of those of the paper "
                             "and numbers of the relaxed scan can differ in the last printed digit (see README). Not part of 'run all'; use a "
                             "results folder of its own, after qm-inputs", "qm/7U9Z/relax_water, qm/7U9Z/closing, qm/7UA4/relax_water, "
                             "qm/7UA4/closing", "17 h for 7U9Z; 7UA4 not yet measured",
                             positions + hydrated() + relaxed_states() + paths + relaxed_7ua4())
    charges = S / "qm_charges"
    out["qm-charges"] = ("Point-charge boundary test: the atoms of the four residues that contribute atoms to the quantum region added back as "
                         "point charges in two boundary schemes (rc: charge of each boundary atom spread onto its bonded atoms; z2: charges of the "
                         "boundary atoms and their bonded atoms deleted), dE with the proton 1.0 A from either oxygen in the 9 Ca2+-bound models",
                         "qm_charges/<rc|z2>/<pdb>/deposited/energy_cpu.json (Supplementary Methods)", "2.4 h (CPU)", [
        step("gpu", "pipeline/qm_charges/prepare_charges.py", Q, charges, *BOUND, isolated=True),
        step("gpu", "pipeline/qm_charges/run_snapshots.py", charges / "rc", "cpu", T),
        step("gpu", "pipeline/qm_charges/run_snapshots.py", charges / "z2", "cpu", T),
        step("gpu", "pipeline/qm_charges/compare_charges.py", Q, charges)])
    out["spot-check"] = ("A representative recomputation in about 1.5 h on one GPU: the 7UA4 model from the frozen inputs (33-point profile with "
                         "its tunneling numbers, forces, Ca2+ removal); then 'repro.py verify --fill-from-reference'", "the corresponding result files", "1.5 h", [
        internal("restore_inputs"),
        step("gpu", "pipeline/qm/run_profile.py", "7UA4"),
        step("gpu", "pipeline/qm/run_forces.py", "gpu", T, "7UA4"),
        step("gpu", "pipeline/qm/run_ca_free.py", T, "7UA4")])
    out["paper"] = ("Every number of the paper, Supplementary Data 1, the CSV versions of Supplementary Tables 1-4 and Figures 1-4, from the results folder",
                    "paper/quantities.json, paper/datasets, paper/tables, paper/figures", "1 min", [internal("paper")])
    return out


def relaxed_conversion(Q):
    return [step("gpu", "pipeline/qm/proton_levels.py", Q, "7U9Z", "basis=auto", "out=levels_auto_b.json"),
            step("gpu", "pipeline/qm/relaxed_transfer.py", Q, "7U9Z", REPO / "src"),
            step("gpu", "pipeline/qm/relaxed_transfer.py", Q, "7U9Z", REPO / "src", "basis=svp", "out=relaxed_transfer_svp.json"),
            step("gpu", "pipeline/qm/relaxed_transfer.py", Q, "7U9Z", REPO / "src", "xc=wb97x", "out=relaxed_transfer_wb97x.json")]


ORDER = ["survey", "render", "qm-inputs", "qm-free", "qm-free-line", "qm-profiles", "qm-wall", "qm-forces", "qm-ca-removal", "qm-approach",
         "qm-relax-water", "qm-relaxed-scan", "qm-relaxed-7UA4", "qm-charges", "paper"]


def environment_variables(R):
    env = dict(os.environ)
    env.update(RYR_RESULTS=str(R), RYR_SURVEY=str(R / "pdb_survey"), RYR_QM=str(R / "pdb_survey" / "qm"),
               RYR_RENDER=str(R / "render"),
               PYTHONUTF8="1")
    return env


def python_of(name):
    path = REPO / ENVIRONMENTS[name] / "Scripts" / "python.exe"
    if not path.exists():
        raise SystemExit(f"Environment {ENVIRONMENTS[name]} is missing: run  powershell -ExecutionPolicy Bypass -File setup.ps1 {name}")
    return path


def record(R, entry):
    R.mkdir(parents=True, exist_ok=True)
    with open(R / "run_record.jsonl", "a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry) + "\n")


def run_step(item, R, stage, dry):
    if "internal" in item:
        print(f"  [{stage}] internal: {item['internal']} {' '.join(map(str, item['args']))}")
        if not dry:
            INTERNAL[item["internal"]](R, *item["args"])
        return
    python = python_of(item["env"]) if not dry else REPO / ENVIRONMENTS[item["env"]] / "Scripts" / "python.exe"
    script = item["script"]
    command = [str(python)] + (["-I"] if item["isolated"] else []) + (["-X", "utf8"])
    command += ([script] if script.startswith("-") else [str(REPO / script)]) + item["args"]
    cwd = Path(item["cwd"]) if item["cwd"] else R
    print(f"  [{stage}] {' '.join(command)}" + (f"  > {item['stdout']}" if item["stdout"] else ""))
    if dry:
        return
    cwd.mkdir(parents=True, exist_ok=True)
    logs = R / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    start = datetime.datetime.now().isoformat(timespec="seconds")
    with open(logs / f"{stage}.log", "a", encoding="utf-8") as log:
        log.write(f"== {start} {' '.join(command)}\n")
        log.flush()
        if item["stdout"]:
            Path(item["stdout"]).parent.mkdir(parents=True, exist_ok=True)
            with open(item["stdout"], "w", encoding="utf-8") as out:
                code = subprocess.call(command, cwd=cwd, env=environment_variables(R), stdout=out, stderr=log)
        else:
            code = subprocess.call(command, cwd=cwd, env=environment_variables(R), stdout=log, stderr=subprocess.STDOUT)
    end = datetime.datetime.now().isoformat(timespec="seconds")
    record(R, {"stage": stage, "command": command, "cwd": str(cwd), "start": start, "end": end, "exit": code})
    if code != 0:
        raise SystemExit(f"[{stage}] command failed with exit code {code}; see {logs / (stage + '.log')}")


# ------------------------------------------------------------------------------------------------ internal steps
def freeze_search(R):
    target = R / "pdb_survey" / "entries.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(REPO / "inputs" / "entries_2026-11-12.json", target)


def copy_reference(R, relative):
    target = R / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(REPO / "reference" / relative, target)


def paper(R, out=None, reference_mode=False):
    out = Path(out) if out else R / "paper"
    analysis = python_of("analysis")
    env = environment_variables(R)
    for script, args in (("paper/quantities.py", [R, out / "quantities.json"]), ("paper/datasets.py", [R, out]),
                         ("paper/figures.py", [R, out / "figures"])):
        if not (REPO / script).exists():
            print(f"  (skipped: {script} not present)")
            continue
        command = [str(analysis), "-X", "utf8", str(REPO / script)] + [str(a) for a in args]
        print("  [paper]", " ".join(command))
        code = subprocess.call(command, cwd=REPO, env=env)
        if code != 0:
            raise SystemExit(f"{script} failed with exit code {code}")


def make_folder(R, relative):
    (R / relative).mkdir(parents=True, exist_ok=True)


def restore_relaxed(R, part, pdb="7U9Z"):
    """Copy the relaxed structures that were used for the paper (relax_water or closing of 7U9Z or 7UA4) from the reference into the results
    folder.  A structure that this folder has already evaluated or relaxed (relax.json present) is left alone."""
    source = REPO / "reference" / "pdb_survey" / "qm" / pdb / part
    count = 0
    for path in sorted(source.glob("*/last.xyz")):
        target = R / "pdb_survey" / "qm" / pdb / part / path.parent.name / "last.xyz"
        if (target.parent / "relax.json").exists():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        count += 1
    print(f"restored {count} relaxed structures into {R / 'pdb_survey' / 'qm' / pdb / part}")


INTERNAL = {"freeze_search": freeze_search, "copy_reference": copy_reference, "paper": paper, "restore_inputs": lambda R: restore_inputs(R),
            "make_folder": make_folder, "restore_relaxed": restore_relaxed}

INPUT_FILES = ("manifest.json", "atom_map.json", "embedding.csv", "native_cluster.xyz", "prepared_environment.json", "relax_lj.json")


def restore_inputs(R):
    """Copy the frozen model inputs (as used for the paper) into the results folder, with this folder's absolute path in the manifests."""
    source = REPO / "reference" / "pdb_survey" / "qm"
    target_root = R / "pdb_survey" / "qm"
    escaped = json.dumps(str(R))[1:-1]
    count = 0
    for folder in [source / m["id"] for m in MODELS["bound"]] + [source / "free" / m["id"] for m in MODELS["free"]]:
        for path in [folder / name for name in INPUT_FILES] + sorted((folder / "inputs").glob("*.xyz")):
            if path.exists():
                target = target_root / path.relative_to(source)
                target.parent.mkdir(parents=True, exist_ok=True)
                text = path.read_text(encoding="utf-8").replace("<results>", escaped if path.suffix == ".json" else str(R))
                target.write_text(text, encoding="utf-8", newline="\n")
                count += 1
    print(f"restored {count} input files into {target_root}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["list", "quick", "run", "paper", "verify", "restore-inputs"])
    parser.add_argument("stages", nargs="*")
    parser.add_argument("--results", default=CONFIG["results"])
    parser.add_argument("--threads", type=int, default=CONFIG["threads"])
    parser.add_argument("--dry", action="store_true")
    parser.add_argument("--out", default=None)
    parser.add_argument("--fill-from-reference", action="store_true",
                        help="verify the 7UA4 spot check with the other models supplied by the archive")
    parser.add_argument("--strict", action="store_true", help="verify with all original fixed-geometry thresholds")
    arguments = parser.parse_args()
    R = Path(arguments.results)
    R = (R if R.is_absolute() else REPO / R).resolve()
    table = stages(R, arguments.threads)
    if arguments.command == "list":
        for name in ORDER + ["qm-models", "qm-relaxations", "spot-check"]:
            description, outputs, runtime, steps = table[name]
            envs = sorted({s["env"] for s in steps if "env" in s})
            print(f"{name:20s} {runtime:>10s}  [{', '.join(envs)}]\n    {description}\n    -> {outputs}")
        return
    if arguments.command == "quick":
        out = Path(arguments.out) if arguments.out else R / "paper-from-reference"
        paper(REPO / "reference", out)
        import verify
        sys.exit(verify.main([str(REPO / "reference"), "--quantities", str(out / "quantities.json"), "--outputs", str(out)], stages=ORDER))
        return
    if arguments.command == "paper":
        paper(R, arguments.out)
        return
    if arguments.command == "verify":
        import verify
        sys.exit(verify.main([str(R)] + (["--fill-from-reference"] if arguments.fill_from_reference else [])
                             + (["--strict"] if arguments.strict else []), stages=ORDER))
        return
    if arguments.command == "restore-inputs":
        restore_inputs(R)
        return
    names = ORDER if arguments.stages == ["all"] else arguments.stages
    unknown = [n for n in names if n not in table]
    if unknown:
        raise SystemExit(f"unknown stage(s): {unknown}; see 'repro.py list'")
    for name in names:
        print(f"== stage {name}: {table[name][0]}")
        for item in table[name][3]:
            run_step(item, R, name, arguments.dry)
        if not arguments.dry:
            (R / "done").mkdir(parents=True, exist_ok=True)
            (R / "done" / f"{name}.txt").write_text(datetime.datetime.now().isoformat(timespec="seconds") + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.path.insert(0, str(REPO / "paper"))
    main()
