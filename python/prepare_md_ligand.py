"""Build a named protonation state from CCD chemistry and crystal coordinates.

Requires OpenMM and RDKit, with no project-specific helper modules. Protonation
is an explicit input, not a pKa prediction. No force-field parameters or partial
charges are assigned. Crystal heavy atoms stay fixed; hydrogen positions are
initial guesses requiring subsequent relaxation in the assembled complex.
"""
import argparse
import hashlib
import json
import math
import platform
from pathlib import Path

import numpy as np
import openmm
from openmm import unit
from openmm.app import PDBxFile
from openmm.app.internal.pdbx.reader.PdbxReader import PdbxReader
from rdkit import Chem, rdBase
from rdkit.Chem import rdCIPLabeler, rdMolDescriptors


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(block, category):
    table = block.getObj(category)
    if table is None:
        raise ValueError(f"Missing CCD category: {category}")
    return [dict(zip(table.getAttributeList(), row)) for row in table.getRowList()]


def atom_name(atom):
    return atom.GetProp("pdb_atom_name")


def carbon_codes(mol, infer_from_coordinates=False):
    """Use a copy so coordinate checks cannot overwrite the reference tags."""
    probe = Chem.Mol(mol)
    for atom in probe.GetAtoms():
        if atom.HasProp("_CIPCode"):
            atom.ClearProp("_CIPCode")
    if infer_from_coordinates:
        Chem.RemoveStereochemistry(probe)
        Chem.AssignStereochemistryFrom3D(probe)
    rdCIPLabeler.AssignCIPLabels(probe)
    return {
        atom_name(atom): atom.GetProp("_CIPCode")
        for atom in probe.GetAtoms()
        if atom.GetAtomicNum() == 6 and atom.HasProp("_CIPCode")
    }


def require_stereo(expected, observed, label):
    mismatch = {name: {"expected": code, "observed": observed.get(name)}
                for name, code in expected.items() if observed.get(name) != code}
    if mismatch:
        raise ValueError(f"{label} carbon stereochemistry mismatch: {mismatch}")


def build(args):
    if args.out_dir.exists():
        raise FileExistsError("Output directory exists; choose a new one.")
    if not math.isfinite(args.ph) or not args.justification.strip():
        raise ValueError("Provide a finite pH and a protonation justification.")
    source_hash, ccd_hash = digest(args.structure), digest(args.ccd)
    if source_hash != args.expected_source_sha256:
        raise ValueError("Source structure checksum does not match.")
    if ccd_hash != args.expected_ccd_sha256:
        raise ValueError("CCD checksum does not match.")

    blocks = []
    with args.ccd.open() as handle:
        PdbxReader(handle).read(blocks)
    if len(blocks) != 1:
        raise ValueError("Expected exactly one CCD data block.")
    block = blocks[0]
    component = rows(block, "chem_comp")[0]
    if component["id"] != args.component:
        raise ValueError("CCD component does not match the requested ligand.")
    atom_rows = rows(block, "chem_comp_atom")
    bond_rows = rows(block, "chem_comp_bond")
    molecule, indices = Chem.RWMol(), {}
    ideal = Chem.Conformer(len(atom_rows))
    ideal.Set3D(True)
    for row in atom_rows:
        name = row["atom_id"]
        if name in indices:
            raise ValueError(f"Duplicate CCD atom name: {name}")
        atom = Chem.Atom(row["type_symbol"].capitalize())
        atom.SetFormalCharge(int(row["charge"]))
        atom.SetNoImplicit(True)
        atom.SetProp("pdb_atom_name", name)
        index = molecule.AddAtom(atom)
        indices[name] = index
        xyz = tuple(float(row[f"pdbx_model_Cartn_{axis}_ideal"])
                    for axis in "xyz")
        if not all(math.isfinite(value) for value in xyz):
            raise ValueError("CCD ideal coordinates are not finite.")
        ideal.SetAtomPosition(index, xyz)
    bond_types = {"SING": Chem.BondType.SINGLE, "DOUB": Chem.BondType.DOUBLE,
                  "TRIP": Chem.BondType.TRIPLE, "AROM": Chem.BondType.AROMATIC}
    for row in bond_rows:
        molecule.AddBond(indices[row["atom_id_1"]], indices[row["atom_id_2"]],
                         bond_types[row["value_order"]])
    mol = molecule.GetMol()
    mol.AddConformer(ideal)
    Chem.SanitizeMol(mol)
    if len(Chem.GetMolFrags(mol)) != 1:
        raise ValueError("CCD graph contains disconnected components.")
    if Chem.GetFormalCharge(mol) != int(component["pdbx_formal_charge"]):
        raise ValueError("CCD atomic and component formal charges disagree.")
    Chem.AssignStereochemistryFrom3D(mol)
    declared = {row["atom_id"]: row["pdbx_stereo_config"] for row in atom_rows
                if row["type_symbol"] == "C" and row["pdbx_stereo_config"] in ("R", "S")}
    require_stereo(declared, carbon_codes(mol), "CCD ideal-coordinate")

    selected = args.deprotonate
    if len(selected) != len(set(selected)):
        raise ValueError("Repeated deprotonation atom names.")
    edited, removed = Chem.RWMol(mol), []
    for name in selected:
        if name not in indices:
            raise ValueError(f"Unknown deprotonation atom: {name}")
        atom = edited.GetAtomWithIdx(indices[name])
        hydrogens = [n for n in atom.GetNeighbors() if n.GetAtomicNum() == 1]
        heavy = [n for n in atom.GetNeighbors() if n.GetAtomicNum() > 1]
        if (atom.GetSymbol() != "O" or atom.GetFormalCharge() != 0
                or len(hydrogens) != 1 or len(heavy) != 1):
            raise ValueError(f"{name} is not a neutral, singly protonated OH group.")
        parent = heavy[0]
        acid = parent.GetSymbol() == "P" or (
            parent.GetSymbol() == "C" and any(
                bond.GetBondType() == Chem.BondType.DOUBLE
                and bond.GetOtherAtom(parent).GetSymbol() == "O"
                for bond in parent.GetBonds()))
        if not acid:
            raise ValueError(f"{name} is not a phosphate or carboxyl acid OH.")
        atom.SetFormalCharge(-1)
        removed.append((hydrogens[0].GetIdx(), atom_name(hydrogens[0])))
    for index, _ in sorted(removed, reverse=True):
        edited.RemoveAtom(index)
    mol = edited.GetMol()
    Chem.SanitizeMol(mol)
    charge = Chem.GetFormalCharge(mol)
    if charge != args.expected_charge:
        raise ValueError(f"Derived charge {charge} differs from expected {args.expected_charge}.")
    if any(atom.GetNumRadicalElectrons() for atom in mol.GetAtoms()):
        raise ValueError("Unexpected radical electrons in ligand graph.")
    mol = Chem.RemoveHs(mol)
    expected_stereo = carbon_codes(mol)
    if not set(declared).issubset(expected_stereo):
        raise ValueError("Carbon stereochemical tags were lost during protonation.")

    crystal = PDBxFile(str(args.structure))
    matches = [r for c in crystal.topology.chains() if c.id == args.chain
               for r in c.residues() if r.name == args.component]
    if len(matches) != 1:
        raise ValueError("Chain/component selection must match exactly one residue.")
    crystal_xyz = np.asarray(crystal.positions.value_in_unit(unit.angstrom))
    coordinates, elements = {}, {}
    for atom in matches[0].atoms():
        if atom.element.atomic_number <= 1:
            continue
        if atom.name in coordinates:
            raise ValueError("Duplicate crystal heavy-atom name.")
        coordinates[atom.name] = crystal_xyz[atom.index]
        elements[atom.name] = atom.element.symbol
    if set(coordinates) != {atom_name(atom) for atom in mol.GetAtoms()}:
        raise ValueError("Crystal and CCD heavy-atom names differ.")
    conf = mol.GetConformer()
    for atom in mol.GetAtoms():
        name = atom_name(atom)
        if atom.GetSymbol() != elements[name]:
            raise ValueError(f"Element mismatch for {name}.")
        conf.SetAtomPosition(atom.GetIdx(), tuple(coordinates[name]))
    require_stereo(expected_stereo, carbon_codes(mol, True), "Crystal-coordinate")

    mol = Chem.AddHs(mol, addCoords=True)
    count_h = 0
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 1:
            count_h += 1
            atom.SetProp("pdb_atom_name", f"H{count_h}")
        name = atom_name(atom)
        atom.SetProp("_TriposAtomName", name)
        info = Chem.AtomPDBResidueInfo()
        info.SetName(f"{name:>4}")
        info.SetResidueName(args.component)
        info.SetResidueNumber(1)
        info.SetChainId("L")
        info.SetIsHeteroAtom(True)
        atom.SetMonomerInfo(info)
    require_stereo(expected_stereo, carbon_codes(mol, True), "Hydrogenated-coordinate")
    formula = rdMolDescriptors.CalcMolFormula(mol)
    mol.SetProp("_Name", f"{args.component} formal charge {charge:+d}")
    Chem.CreateAtomStringPropertyList(mol, "pdb_atom_name")
    args.out_dir.mkdir(parents=True, exist_ok=False)
    sdf_path, pdb_path = args.out_dir / "ligand.sdf", args.out_dir / "ligand.pdb"
    with Chem.SDWriter(str(sdf_path)) as writer:
        writer.write(mol)
    Chem.MolToPDBFile(mol, str(pdb_path))
    saved = Chem.SDMolSupplier(str(sdf_path), removeHs=False)[0]
    if saved is None or Chem.GetFormalCharge(saved) != charge:
        raise RuntimeError("Saved SDF failed its chemical round-trip check.")
    require_stereo(expected_stereo, carbon_codes(saved, True), "Saved-SDF")
    saved_atoms = list(saved.GetAtoms())
    original_atoms = list(mol.GetAtoms())
    if len(saved_atoms) != len(original_atoms) or any(
        not b.HasProp("pdb_atom_name") or atom_name(a) != atom_name(b)
        for a, b in zip(original_atoms, saved_atoms)
    ):
        raise RuntimeError("Saved SDF lost the atom-name mapping.")
    positions = saved.GetConformer().GetPositions()
    error = max(float(np.linalg.norm(positions[a.GetIdx()] - coordinates[atom_name(a)]))
                for a in saved_atoms if a.GetAtomicNum() > 1)
    if error > 0.001:
        raise RuntimeError("Saved heavy atoms differ from the crystal by over 0.001 Å.")
    report = {
        "schema": "murc-md-ligand/1", "component": args.component,
        "source": str(args.structure), "source_sha256": source_hash,
        "canonical_chain": args.chain, "source_residue_id": matches[0].id,
        "ccd": str(args.ccd), "ccd_sha256": ccd_hash,
        "script_sha256": digest(Path(__file__)),
        "python_version": platform.python_version(), "numpy_version": np.__version__,
        "openmm_version": openmm.__version__, "rdkit_version": rdBase.rdkitVersion,
        "modelled_ph": args.ph, "protonation_justification": args.justification,
        "deprotonated_atoms": selected, "removed_ccd_hydrogens": [n for _, n in removed],
        "formal_charge": charge, "formula": formula,
        "heavy_atoms": len(coordinates), "hydrogens": count_h,
        "ccd_carbon_stereo": declared, "model_carbon_stereo": expected_stereo,
        "carbon_stereocentres_checked": len(expected_stereo),
        "heavy_atom_coordinate_error_angstrom": error,
        "atom_map": [{"index_0based": a.GetIdx(), "name": atom_name(a),
                      "element": a.GetSymbol(), "formal_charge": a.GetFormalCharge()}
                     for a in mol.GetAtoms()],
        "outputs": {p.name: digest(p) for p in (sdf_path, pdb_path)},
        "status": "Chemical model only; MD parameters and partial charges are not assigned",
        "limitations": ["pH is an annotation, not a prediction of bound-state protonation",
                        "Only carbon stereocentres are checked against CCD R/S labels",
                        "Hydrogen positions require relaxation in the full complex"],
    }
    report_path = args.out_dir / "ligand_preparation.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print("Component:", args.component)
    print("Formal charge:", charge)
    print("Formula:", formula)
    print("Heavy atoms:", len(coordinates))
    print("Hydrogens:", count_h)
    print("Carbon stereocentres checked:", len(expected_stereo))
    print("Heavy-atom coordinate error (angstrom):", error)
    print("Saved:", sdf_path, pdb_path, report_path, sep="\n  ")
    print("Chemical model checks: PASS")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--structure", type=Path, required=True)
    parser.add_argument("--ccd", type=Path, required=True)
    parser.add_argument("--expected-source-sha256", required=True)
    parser.add_argument("--expected-ccd-sha256", required=True)
    parser.add_argument("--component", required=True)
    parser.add_argument("--chain", required=True)
    parser.add_argument("--deprotonate", nargs="+", required=True)
    parser.add_argument("--expected-charge", type=int, required=True)
    parser.add_argument("--ph", type=float, required=True)
    parser.add_argument("--justification", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    build(parser.parse_args())


if __name__ == "__main__":
    main()
