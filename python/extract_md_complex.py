"""Extract explicitly selected crystal components for an MD pilot."""
import argparse
import hashlib
import json
from pathlib import Path
from collections import Counter

import numpy as np
import openmm
from openmm import unit
from openmm.app import PDBxFile, Modeller


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--chains", nargs="+", required=True)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    if args.out_dir.exists():
        raise FileExistsError("Choose a new output directory.")

    digest = hashlib.sha256(args.source.read_bytes()).hexdigest()
    if digest != args.expected_sha256:
        raise ValueError("Source checksum does not match.")

    structure = PDBxFile(str(args.source))
    model = Modeller(structure.topology, structure.positions)
    keep = set(args.chains)
    available = [c.id for c in model.topology.chains()]
    if len(available) != len(set(available)):
        raise ValueError("Duplicate chain identifiers require inspection.")
    if not keep.issubset(available):
        raise ValueError(f"Missing chains: {keep - set(available)}")

    model.delete([
        chain for chain in model.topology.chains()
        if chain.id not in keep
    ])
    inventory = {
        chain.id: dict(Counter(r.name for r in chain.residues()))
        for chain in model.topology.chains()
    }

    args.out_dir.mkdir(parents=True, exist_ok=False)
    output = args.out_dir / "crystal_complex_unprepared.cif"
    with output.open("x") as handle:
        PDBxFile.writeFile(
            model.topology, model.positions, handle, keepIds=True
        )

    check = PDBxFile(str(output))
    check_inventory = {
        chain.id: dict(Counter(r.name for r in chain.residues()))
        for chain in check.topology.chains()
    }
    original_xyz = np.asarray(
        model.positions.value_in_unit(unit.angstrom)
    )
    saved_xyz = np.asarray(
        check.positions.value_in_unit(unit.angstrom)
    )
    if check_inventory != inventory or saved_xyz.shape != original_xyz.shape:
        raise RuntimeError("Saved structure inventory changed.")
    error = float(np.max(np.linalg.norm(
        saved_xyz - original_xyz, axis=1
    )))
    if error > 0.001:
        raise RuntimeError("Coordinate round-trip error exceeds 0.001 Å.")

    report = {
        "source": str(args.source.resolve()),
        "source_sha256": digest,
        "script_sha256": hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest(),
        "openmm_version": openmm.__version__,
        "retained_chains": sorted(keep),
        "inventory": inventory,
        "atoms": model.topology.getNumAtoms(),
        "output_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "coordinate_roundtrip_error_angstrom": error,
        "status": "Extracted crystal coordinates; not parameterised",
    }
    with (args.out_dir / "source_manifest.json").open("x") as handle:
        json.dump(report, handle, indent=2)

    print("Saved:", output)
    print("Atoms:", report["atoms"])
    for chain, counts in inventory.items():
        print("Chain", chain, counts)
    print("Coordinate round-trip error (Å):", error)
    print("Extraction checks: PASS")


if __name__ == "__main__":
    main()
