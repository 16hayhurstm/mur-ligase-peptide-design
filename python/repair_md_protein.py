"""Repair protein heavy atoms for an MD preparation pilot.

Converts MSE to MET and retains the resolved protein segment with free
termini. Does not add hydrogens, assign protonation, or parameterise MD.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import openmm
from openmm import Platform, unit
from openmm.app import PDBFile
from pdbfixer import PDBFixer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--chain", required=True,
                        help="Chain identifier as loaded by OpenMM")
    parser.add_argument("--seed", type=int, default=20261207)
    args = parser.parse_args()

    if args.out_dir.exists():
        raise FileExistsError("Choose a new output directory.")

    source_hash = hashlib.sha256(args.source.read_bytes()).hexdigest()
    fixer = PDBFixer(
        filename=str(args.source),
        platform=Platform.getPlatformByName("CPU"),
    )
    chains = list(fixer.topology.chains())
    if sum(c.id == args.chain for c in chains) != 1:
        raise ValueError("Protein chain must identify exactly one chain.")
    fixer.removeChains([
        i for i, chain in enumerate(chains) if chain.id != args.chain
    ])
    fixer.missingResidues = {}

    def coordinates():
        xyz = np.asarray(
            fixer.positions.value_in_unit(unit.angstrom)
        )
        return {
            (a.residue.id, a.residue.insertionCode, a.name):
                xyz[a.index].copy()
            for a in fixer.topology.atoms()
            if a.element.symbol != "Se"
        }

    before = coordinates()
    residue_count = fixer.topology.getNumResidues()
    fixer.findNonstandardResidues()
    replacements = [
        (r.id, r.name, target)
        for r, target in fixer.nonstandardResidues
    ]
    if any(old != "MSE" or new != "MET"
           for _, old, new in replacements):
        raise ValueError(f"Unsupported replacements: {replacements}")

    fixer.replaceNonstandardResidues()
    fixer.findMissingAtoms()
    added = [
        (r.id, atom.name)
        for r, atoms in fixer.missingAtoms.items() for atom in atoms
    ] + [
        (r.id, name)
        for r, names in fixer.missingTerminals.items() for name in names
    ]

    print("Repairing on CPU...", flush=True)
    fixer.addMissingAtoms(seed=args.seed)
    after = coordinates()
    displacement = max(
        float(np.linalg.norm(after[key] - xyz))
        for key, xyz in before.items()
    )
    if displacement > 0.001:
        raise RuntimeError("Retained atoms moved by more than 0.001 Å.")
    if fixer.topology.getNumResidues() != residue_count:
        raise RuntimeError("Protein residue count changed.")

    fixer.findMissingAtoms()
    if fixer.missingAtoms or fixer.missingTerminals:
        raise RuntimeError("Missing heavy atoms remain.")

    args.out_dir.mkdir(parents=True, exist_ok=False)
    output = args.out_dir / "protein_heavy_repaired.pdb"
    with output.open("x") as handle:
        PDBFile.writeFile(
            fixer.topology, fixer.positions, handle, keepIds=True
        )

    report = {
        "source": str(args.source),
        "source_sha256": source_hash,
        "script_sha256": hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest(),
        "openmm_version": openmm.__version__,
        "protein_chain": args.chain,
        "protein_residues": residue_count,
        "protein_atoms": fixer.topology.getNumAtoms(),
        "replacements": replacements,
        "added_atoms": added,
        "terminal_model": "Free termini on resolved segment",
        "missing_residues_rebuilt": False,
        "hydrogens_added": False,
        "repair_seed": args.seed,
        "max_existing_atom_displacement_angstrom": displacement,
    }
    with (args.out_dir / "protein_repair.json").open("x") as handle:
        json.dump(report, handle, indent=2)

    print("Saved:", output)
    print("Protein residues:", report["protein_residues"])
    print("Protein atoms:", report["protein_atoms"])
    print("MSE→MET replacements:", len(replacements))
    print("Atoms added:", added)
    print("Maximum retained-atom displacement (Å):", displacement)
    print("Missing-heavy-atom check: PASS")


if __name__ == "__main__":
    main()
