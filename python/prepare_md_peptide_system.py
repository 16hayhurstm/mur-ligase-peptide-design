"""Prepare one solvated MurC-peptide system for an OpenMM throughput benchmark.

Stage one of the throughput benchmark. It takes an explicitly specified,
already validated MurC protein chain and placed peptide, checks that they
describe one simulatable complex, assigns hydrogens at a modelled pH, applies
ff14SB and TIP3P, solvates in a periodic box with counter-ions, and writes a
serialised OpenMM system with a preparation manifest.

    python python/prepare_md_peptide_system.py \
        --protein-structure md/.../prep/protein_heavy_repaired.pdb \
        --protein-record    md/.../prep/protein_repair.json \
        --peptide-structure ligands/spec_0574/spec_0574_with_oxt.pdb \
        --peptide-pose-record   poses/spec_0574/spec_0574_pose.json \
        --peptide-ligand-record ligands/spec_0574/spec_0574_ligand.json \
        --designed-sequence SRGSGTSF --design-id spec_0574 \
        --frame-reference receptors/murc_anp_nomn_try1_prepared.pdb \
        --out-dir runs/md_benchmark_system_YYYYMMDD

Nothing is selected for the caller. The protein, the peptide, the sequence and
the alignment reference are all named on the command line, and a candidate is
never retrieved from a cohort: the benchmark measures the cost of one system
that someone chose deliberately.

What this benchmark system is, and is not
-----------------------------------------
It is MurC protein chain A and one standard linear peptide, in water, with
counter-ions. UMA, ANP, manganese and the crystallographic waters are excluded
**for this benchmark only**. That exclusion is not a finding that they are
unimportant; it is what makes the system parameterisable by ff14SB alone, with
no non-standard residue needing parameters chosen. A system that excludes the
nucleotide and the catalytic metals is not a model of the catalytic complex,
and no energetic quantity should be read from it.

Why the frame is checked and not assumed
----------------------------------------
The peptide's coordinates are expressed in the frame of the prepared receptor
it was aligned to. The protein simulated here was repaired independently from
the deposited coordinates. The two coincide only if neither route moved
anything, which is a fact about the files rather than a consequence of their
provenance, so `--frame-reference` must be the very structure the pose record
names, and corresponding CA atoms are compared under the identity transform.
See `md_complex_checks.frame_agreement`.

Protonation
-----------
Hydrogens are assigned by `Modeller.addHydrogens` at the pH given by `--ph`,
default 7.4. The variant chosen for every residue that has one is recorded
individually, histidines separately, together with the terminal state of each
chain. The modelled pH is an assumption, not a prediction: no pKa calculation
is performed, and OpenMM's histidine choice comes from its own hydrogen-bond
analysis at that pH, not from the bound-state environment.

Force field and water
---------------------
ff14SB (`amber14/protein.ff14SB.xml`) for protein and peptide alike, with TIP3P
(`amber14/tip3p.xml`). The peptide is an ordinary polypeptide to ff14SB; it is
not treated as a ligand and carries no docking atom types or docking charges.
The PDBQT files and Gasteiger charges from the scoring pilot play no part in
this stage and must not: AutoDock atom types are not force-field atom types.

Outputs
-------
`complex_heavy_atoms.pdb`   the merged protein and peptide, heavy atoms only
`complex_hydrogens.pdb`     the complex after hydrogen assignment, unsolvated
`system_solvated.pdb`       the solvated system's topology and coordinates
`system.xml`                the serialised OpenMM `System`
`preparation_manifest.json` provenance, decisions, checks and output digests

An existing output directory is refused rather than replaced.
"""

from __future__ import annotations

import argparse
import json
import platform as platform_module
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import openmm
from openmm import Platform, XmlSerializer, unit
from openmm import app

sys.path.insert(0, str(Path(__file__).resolve().parent))

import md_complex_checks  # noqa: E402
import peptide_geometry  # noqa: E402

SCHEMA = "mur-ligase-md-benchmark-system/1"

PROTEIN_FORCE_FIELD = "amber14/protein.ff14SB.xml"
WATER_FORCE_FIELD = "amber14/tip3p.xml"
WATER_MODEL = "tip3p"
WATER_RESIDUE_NAMES = frozenset({"HOH", "WAT"})
ION_RESIDUE_NAMES = frozenset({"NA", "CL", "K", "MG", "ZN", "LI", "RB", "CS"})

# Residue variants OpenMM may choose. Listed so that a variant outside this set
# is reported as unexpected rather than passing unnoticed into the record.
KNOWN_VARIANTS = frozenset({
    "HID", "HIE", "HIP", "ASH", "ASP", "GLH", "GLU", "LYN", "LYS",
    "CYS", "CYX", "CYM", "HIS",
})

# The nonbonded cutoff the benchmark will run at. PME needs every periodic box
# vector to exceed twice the cutoff, so the box is checked against it here,
# where a too-small box can still be fixed by more padding, rather than on the
# GPU where it becomes a runtime error.
BENCHMARK_CUTOFF_NANOMETRES = 1.0

# Tolerance on the system's total charge. The charges are a sum of force-field
# parameters in single or double precision; anything above this is a real
# imbalance, not rounding.
CHARGE_TOLERANCE = 1.0e-5

# Tolerance on the coordinate round trip through the written PDB. PDB carries
# three decimals in Angstroms, so 0.001 A is the format's own resolution.
COORDINATE_TOLERANCE_ANGSTROM = 0.0015


class SystemPreparationError(ValueError):
    """The benchmark system could not be prepared as specified."""


def read_json(path: Path, role: str) -> Dict[str, object]:
    """Read a provenance record, failing loudly on an unreadable one."""
    if not path.is_file():
        raise SystemPreparationError(f"{role} not found: {path}")
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError as error:
        raise SystemPreparationError(f"{role} is not valid JSON: {error}") from error


def coordinate_round_trip(
    written_pdb: Path, expected_positions: np.ndarray
) -> Dict[str, object]:
    """Check that a written PDB holds the coordinates it was given.

    Existence and parseability are not enough: a silently truncated or
    reordered file parses. Atoms are compared in order against the positions
    actually written, and the maximum deviation is reported rather than a mean.
    """
    reread = app.PDBFile(str(written_pdb))
    actual = np.asarray(
        reread.positions.value_in_unit(unit.angstrom), dtype=float
    )
    if actual.shape != expected_positions.shape:
        raise SystemPreparationError(
            f"{written_pdb.name} holds {actual.shape[0]} atoms, not "
            f"{expected_positions.shape[0]}."
        )
    deviation = float(np.max(np.linalg.norm(actual - expected_positions, axis=1)))
    if deviation > COORDINATE_TOLERANCE_ANGSTROM:
        raise SystemPreparationError(
            f"{written_pdb.name} coordinates differ from those written by up "
            f"to {deviation} A."
        )
    return {
        "atoms": int(actual.shape[0]),
        "maximum_deviation_angstrom": round(deviation, 6),
        "tolerance_angstrom": COORDINATE_TOLERANCE_ANGSTROM,
    }


def hydrogen_record(
    topology: app.Topology, variants: Sequence[Optional[str]], ph: float
) -> Dict[str, object]:
    """Record every protonation decision hydrogen assignment made.

    `Modeller.addHydrogens` returns the variant it chose for each residue, in
    residue order, with `None` where the residue has no variants. Those are
    recorded individually rather than counted, because a count cannot be
    checked against the list of protonation-sensitive residues the structural
    checks produced.
    """
    residues = list(topology.residues())
    if len(variants) != len(residues):
        raise SystemPreparationError(
            f"Hydrogen assignment returned {len(variants)} variants for "
            f"{len(residues)} residues; the record could not be keyed."
        )
    chosen: List[Dict[str, str]] = []
    histidines: List[Dict[str, str]] = []
    unexpected: List[str] = []
    for residue, variant in zip(residues, variants):
        if variant is None:
            continue
        entry = {
            "chain": residue.chain.id,
            "residue": f"{residue.name}{residue.id}",
            "variant": str(variant),
        }
        chosen.append(entry)
        if residue.name in ("HIS", "HID", "HIE", "HIP"):
            histidines.append(entry)
        if str(variant) not in KNOWN_VARIANTS:
            unexpected.append(f"{entry['residue']} -> {variant}")
    if unexpected:
        raise SystemPreparationError(
            f"Hydrogen assignment chose unrecognised variant(s) {unexpected}. "
            "An unrecognised variant must be understood before it is recorded "
            "as a modelling decision."
        )

    terminal: List[Dict[str, object]] = []
    for chain in topology.chains():
        chain_residues = list(chain.residues())
        if not chain_residues:
            continue
        first, last = chain_residues[0], chain_residues[-1]
        first_atoms = sorted(atom.name for atom in first.atoms())
        last_atoms = sorted(atom.name for atom in last.atoms())
        terminal.append({
            "chain": chain.id,
            "n_terminal_residue": f"{first.name}{first.id}",
            "n_terminal_hydrogens": [n for n in first_atoms if n in ("H1", "H2", "H3")],
            "c_terminal_residue": f"{last.name}{last.id}",
            "c_terminal_has_oxt": "OXT" in last_atoms,
        })

    return {
        "modelled_ph": ph,
        "assigned_by": "openmm.app.Modeller.addHydrogens",
        "variants_chosen": chosen,
        "histidine_variants": histidines,
        "histidine_variant_counts": {
            name: sum(1 for h in histidines if h["variant"] == name)
            for name in sorted({h["variant"] for h in histidines})
        },
        "termini": terminal,
        "terminal_model": (
            "standard charged termini on both chains: protonated N-terminal "
            "amine and deprotonated C-terminal carboxylate. No capping group "
            "was applied, and the protein's termini are those of the resolved "
            "crystallographic segment, not of the full-length protein."
        ),
        "assumptions": [
            f"pH {ph} is a modelling assumption. No pKa calculation was "
            "performed and no bound-state shift was considered.",
            "Histidine tautomers come from OpenMM's hydrogen-bond analysis at "
            "this pH, not from the catalytic environment, which this system "
            "does not contain: the nucleotide and the manganese ions are "
            "excluded.",
            "Cysteine state follows OpenMM's disulfide perception from SG-SG "
            "distance; the pairs it should have found are recorded by the "
            "structural checks for comparison.",
        ],
    }


def solvent_census(topology: app.Topology) -> Dict[str, object]:
    """Count waters and ions in a solvated topology, by residue name."""
    waters = 0
    ions: Dict[str, int] = {}
    solute_atoms = 0
    solvent_atoms = 0
    for residue in topology.residues():
        name = residue.name.strip().upper()
        atoms = sum(1 for _ in residue.atoms())
        if name in WATER_RESIDUE_NAMES:
            waters += 1
            solvent_atoms += atoms
        elif name.rstrip("+-") in ION_RESIDUE_NAMES:
            ions[name] = ions.get(name, 0) + 1
            solvent_atoms += atoms
        else:
            solute_atoms += atoms
    return {
        "water_molecules": waters,
        "ions": dict(sorted(ions.items())),
        "ion_total": sum(ions.values()),
        "solute_atoms": solute_atoms,
        "solvent_atoms": solvent_atoms,
        "total_atoms": topology.getNumAtoms(),
    }


def total_charge(system: openmm.System) -> Tuple[float, str]:
    """Sum the nonbonded particle charges of a system.

    The charge is read from the force the simulation will actually use, rather
    than from residue templates, so a charge introduced by solvation or by a
    variant is included.
    """
    for force in system.getForces():
        if isinstance(force, openmm.NonbondedForce):
            charge = sum(
                force.getParticleParameters(i)[0].value_in_unit(
                    unit.elementary_charge
                )
                for i in range(force.getNumParticles())
            )
            return float(charge), "openmm.NonbondedForce particle charges"
    raise SystemPreparationError(
        "System has no NonbondedForce; its total charge cannot be read."
    )


def box_record(system: openmm.System) -> Dict[str, object]:
    """Record the periodic box and check it against the benchmark's cutoff."""
    vectors = system.getDefaultPeriodicBoxVectors()
    lengths = [
        float(np.linalg.norm(np.asarray(v.value_in_unit(unit.nanometer))))
        for v in vectors
    ]
    minimum_required = 2.0 * BENCHMARK_CUTOFF_NANOMETRES
    volume_nm3 = float(
        np.abs(np.linalg.det(np.asarray([
            v.value_in_unit(unit.nanometer) for v in vectors
        ], dtype=float)))
    )
    if min(lengths) <= minimum_required:
        raise SystemPreparationError(
            f"Smallest periodic box vector is {min(lengths):.3f} nm, which is "
            f"not greater than twice the {BENCHMARK_CUTOFF_NANOMETRES} nm "
            "cutoff the benchmark uses. Increase the solvent padding."
        )
    return {
        "vectors_nanometres": [
            [round(float(x), 6) for x in v.value_in_unit(unit.nanometer)]
            for v in vectors
        ],
        "edge_lengths_nanometres": [round(length, 6) for length in lengths],
        "volume_cubic_nanometres": round(volume_nm3, 4),
        "minimum_required_nanometres": minimum_required,
        "benchmark_cutoff_nanometres": BENCHMARK_CUTOFF_NANOMETRES,
    }


def mmgbsa_partition(
    topology: app.Topology, protein_chain_id: str, peptide_chain_id: str
) -> Dict[str, object]:
    """Record the receptor/peptide atom partition a later MM/GBSA stage needs.

    The indices are read from the topology rather than inferred from the input
    atom counts, so a reordering by any earlier step would show up as a
    non-contiguous range instead of silently mislabelling atoms. Contiguity is
    required: `MMPBSA.py` partitions by a receptor mask and a ligand mask, and
    a non-contiguous solute cannot be expressed as one.

    This records what a partition would be. It performs no energy calculation
    and is not a binding-affinity estimate of any kind.
    """
    indices: Dict[str, List[int]] = {protein_chain_id: [], peptide_chain_id: []}
    residue_counts: Dict[str, int] = {protein_chain_id: 0, peptide_chain_id: 0}
    for chain in topology.chains():
        if chain.id not in indices:
            continue
        for residue in chain.residues():
            residue_counts[chain.id] += 1
            indices[chain.id].extend(atom.index for atom in residue.atoms())

    report: Dict[str, object] = {}
    for role, chain_id in (
        ("receptor", protein_chain_id),
        ("peptide", peptide_chain_id),
    ):
        selected = indices[chain_id]
        if not selected:
            raise SystemPreparationError(
                f"No atoms found for the {role} chain {chain_id!r} in the "
                "solvated topology."
            )
        contiguous = selected == list(range(selected[0], selected[-1] + 1))
        if not contiguous:
            raise SystemPreparationError(
                f"The {role} chain {chain_id!r} does not occupy a contiguous "
                "atom range; an MM/GBSA mask could not be written for it."
            )
        report[role] = {
            "chain": chain_id,
            "residues": residue_counts[chain_id],
            "atoms": len(selected),
            "first_atom_index": selected[0],
            "last_atom_index": selected[-1],
            "zero_based_indices": True,
        }
    report["note"] = (
        "Atom indices in the solvated topology, zero-based and contiguous. "
        "AMBER masks are one-based, so a mask written from these must add one. "
        "Recorded for a later, separate post-processing stage; nothing here "
        "calculates an energy."
    )
    return report


def prepare(args: argparse.Namespace) -> Dict[str, object]:
    """Run every preparation step and return the manifest."""
    started = time.perf_counter()
    out_dir: Path = args.out_dir
    if out_dir.exists():
        raise SystemPreparationError(
            f"Refusing to write into the existing directory {out_dir}. Choose "
            "a new output directory: an existing one may hold a prepared "
            "system that another record already refers to."
        )

    # ---- provenance records -------------------------------------------------
    protein_record = read_json(args.protein_record, "Protein provenance record")
    pose_record = read_json(args.peptide_pose_record, "Peptide pose record")
    ligand_record = read_json(
        args.peptide_ligand_record, "Peptide ligand record"
    )
    digests = {
        "protein_structure": md_complex_checks.file_sha256(args.protein_structure),
        "protein_record": md_complex_checks.file_sha256(args.protein_record),
        "peptide_structure": md_complex_checks.file_sha256(args.peptide_structure),
        "peptide_pose_record": md_complex_checks.file_sha256(
            args.peptide_pose_record
        ),
        "peptide_ligand_record": md_complex_checks.file_sha256(
            args.peptide_ligand_record
        ),
        "frame_reference": md_complex_checks.file_sha256(args.frame_reference),
    }

    # ---- structural checks, before any force field ---------------------------
    protein_structure = peptide_geometry.read_structure(args.protein_structure)
    peptide_structure = peptide_geometry.read_structure(args.peptide_structure)
    reference_structure = peptide_geometry.read_structure(args.frame_reference)

    protein_components = md_complex_checks.component_census(protein_structure[0])
    peptide_components = md_complex_checks.component_census(peptide_structure[0])
    for role, census in (
        ("protein", protein_components),
        ("peptide", peptide_components),
    ):
        if census["unexplained_components"]:
            raise SystemPreparationError(
                f"The {role} structure carries component(s) this benchmark "
                f"cannot account for: {census['unexplained_components']}. Each "
                "must be either parameterised as a recorded decision or "
                "excluded explicitly; it will not be dropped silently."
            )

    protein_chain, protein_residues, protein_checks = (
        md_complex_checks.check_protein_chain(
            protein_structure[0], args.protein_chain
        )
    )
    peptide_chain, peptide_residues, peptide_checks = (
        md_complex_checks.check_peptide_chain(
            peptide_structure[0], args.designed_sequence
        )
    )
    reference_chain = md_complex_checks.select_chain(
        reference_structure[0], args.frame_reference_chain, "Frame reference"
    )

    provenance = {
        "protein": md_complex_checks.check_protein_provenance(
            protein_record, protein_checks["composition"], args.protein_chain
        ),
        "peptide_pose": md_complex_checks.check_peptide_provenance(
            pose_record,
            args.designed_sequence,
            args.design_id,
            digests["frame_reference"],
        ),
        "peptide_c_terminal_oxt": md_complex_checks.check_oxt_provenance(
            ligand_record,
            str(pose_record.get("outputs", {}).get("aligned_peptide_pdb_sha256"))
            if pose_record.get("outputs", {}).get("aligned_peptide_pdb_sha256")
            else None,
        ),
    }
    frame = md_complex_checks.frame_agreement(protein_chain, reference_chain)
    # The interface is measured between the protein and the peptide alone. The
    # chains are rebuilt from their amino-acid residues so that an excluded
    # component sharing an author chain with the protein -- ANP does, in the
    # prepared receptor -- cannot be pooled into the protein selection.
    interface = md_complex_checks.interface_report(
        md_complex_checks.chain_from_residues(
            args.protein_chain, protein_residues
        ),
        md_complex_checks.chain_from_residues(
            args.peptide_chain, peptide_residues
        ),
    )

    # ---- merge, and write the heavy-atom complex -----------------------------
    out_dir.mkdir(parents=True, exist_ok=False)
    complex_structure = md_complex_checks.merged_complex_structure(
        protein_residues,
        peptide_residues,
        args.protein_chain,
        args.peptide_chain,
    )
    heavy_atom_pdb = out_dir / "complex_heavy_atoms.pdb"
    complex_structure.write_pdb(str(heavy_atom_pdb))

    expected_heavy_atoms = (
        protein_checks["composition"]["heavy_atoms"]
        + peptide_checks["composition"]["heavy_atoms"]
    )
    merged = app.PDBFile(str(heavy_atom_pdb))
    if merged.topology.getNumAtoms() != expected_heavy_atoms:
        raise SystemPreparationError(
            f"The merged complex holds {merged.topology.getNumAtoms()} atoms "
            f"but the two inputs supplied {expected_heavy_atoms} heavy atoms."
        )
    if merged.topology.getNumChains() != 2:
        raise SystemPreparationError(
            f"The merged complex has {merged.topology.getNumChains()} chains, "
            "not the expected two. A chain break would have split one."
        )

    # ---- force field, hydrogens, solvation -----------------------------------
    force_field = app.ForceField(PROTEIN_FORCE_FIELD, WATER_FORCE_FIELD)
    modeller = app.Modeller(merged.topology, merged.positions)
    perceived_disulfides = sum(
        1
        for bond in modeller.topology.bonds()
        if bond[0].name == "SG" and bond[1].name == "SG"
    )
    variants = modeller.addHydrogens(
        force_field,
        pH=args.ph,
        platform=Platform.getPlatformByName("CPU"),
    )
    hydrogens = hydrogen_record(modeller.topology, variants, args.ph)
    hydrogens["disulfide_bonds_perceived"] = perceived_disulfides
    expected_disulfides = len(
        protein_checks["disulfides"]["disulfide_pairs"]
    ) + len(peptide_checks["disulfides"]["disulfide_pairs"])
    if perceived_disulfides != expected_disulfides:
        raise SystemPreparationError(
            f"OpenMM perceived {perceived_disulfides} disulfide bond(s) but "
            f"the SG-SG distances give {expected_disulfides}. The cysteine "
            "states would not be the ones recorded."
        )

    complex_pdb = out_dir / "complex_hydrogens.pdb"
    complex_positions = np.asarray(
        modeller.positions.value_in_unit(unit.angstrom), dtype=float
    )
    with complex_pdb.open("x") as handle:
        app.PDBFile.writeFile(
            modeller.topology, modeller.positions, handle, keepIds=True
        )
    complex_atoms = modeller.topology.getNumAtoms()

    # The solute's formal charge is read before solvation, from a system built
    # with no cutoff, because it is what determines how many counter-ions the
    # solvation step had to add. Reading it afterwards would give zero by
    # construction and say nothing.
    solute_system = force_field.createSystem(
        modeller.topology, nonbondedMethod=app.NoCutoff
    )
    solute_charge, _ = total_charge(solute_system)

    # Ion placement in Modeller.addSolvent replaces randomly chosen water
    # molecules, so Python's global random state is seeded and recorded. This
    # is a precaution rather than a verified guarantee: identical output across
    # runs should be confirmed by repeating the preparation, not assumed from
    # the seed alone.
    random.seed(args.seed)
    modeller.addSolvent(
        force_field,
        model=WATER_MODEL,
        padding=args.padding_nanometres * unit.nanometer,
        ionicStrength=args.ionic_strength_molar * unit.molar,
        neutralize=True,
        positiveIon="Na+",
        negativeIon="Cl-",
    )
    census = solvent_census(modeller.topology)

    system = force_field.createSystem(
        modeller.topology,
        nonbondedMethod=app.PME,
        nonbondedCutoff=BENCHMARK_CUTOFF_NANOMETRES * unit.nanometer,
        constraints=app.HBonds,
        rigidWater=True,
    )

    # ---- checks on the parameterised system ----------------------------------
    if system.getNumParticles() != modeller.topology.getNumAtoms():
        raise SystemPreparationError(
            f"System has {system.getNumParticles()} particles but the topology "
            f"has {modeller.topology.getNumAtoms()} atoms."
        )
    charge, charge_source = total_charge(system)
    if abs(charge) > CHARGE_TOLERANCE:
        raise SystemPreparationError(
            f"Total system charge is {charge:+.6f} e, outside the "
            f"{CHARGE_TOLERANCE} e tolerance, so neutralisation did not "
            "succeed."
        )
    box = box_record(system)

    # ---- write outputs --------------------------------------------------------
    solvated_pdb = out_dir / "system_solvated.pdb"
    solvated_positions = np.asarray(
        modeller.positions.value_in_unit(unit.angstrom), dtype=float
    )
    with solvated_pdb.open("x") as handle:
        app.PDBFile.writeFile(
            modeller.topology, modeller.positions, handle, keepIds=True
        )
    system_xml = out_dir / "system.xml"
    system_xml.write_text(XmlSerializer.serialize(system))

    deserialised = XmlSerializer.deserialize(system_xml.read_text())
    if deserialised.getNumParticles() != system.getNumParticles():
        raise SystemPreparationError(
            "The serialised system does not deserialise to the same particle "
            "count; it would not reproduce this benchmark."
        )
    round_trips = {
        "complex_hydrogens_pdb": coordinate_round_trip(
            complex_pdb, complex_positions
        ),
        "system_solvated_pdb": coordinate_round_trip(
            solvated_pdb, solvated_positions
        ),
        "system_xml": {
            "particles": deserialised.getNumParticles(),
            "constraints": deserialised.getNumConstraints(),
            "forces": [f.__class__.__name__ for f in deserialised.getForces()],
        },
    }

    partition = mmgbsa_partition(
        modeller.topology, args.protein_chain, args.peptide_chain
    )
    elapsed = time.perf_counter() - started

    repository_root = Path(__file__).resolve().parent.parent
    manifest: Dict[str, object] = {
        "schema": SCHEMA,
        "prepared_utc": datetime.now(timezone.utc).isoformat(),
        "git": md_complex_checks.git_revision(repository_root),
        "design_id": args.design_id,
        "designed_sequence": args.designed_sequence.strip().upper(),
        "inputs": {
            "protein_structure": str(args.protein_structure),
            "protein_record": str(args.protein_record),
            "peptide_structure": str(args.peptide_structure),
            "peptide_pose_record": str(args.peptide_pose_record),
            "peptide_ligand_record": str(args.peptide_ligand_record),
            "frame_reference": str(args.frame_reference),
            "sha256": digests,
            "selection": (
                "Every input is named on the command line. No candidate was "
                "selected from a cohort and no file was discovered by pattern."
            ),
        },
        "code": {
            "script_sha256": md_complex_checks.file_sha256(Path(__file__)),
            "md_complex_checks_sha256": md_complex_checks.file_sha256(
                Path(md_complex_checks.__file__)
            ),
        },
        "software": {
            "openmm": openmm.version.version,
            "pdbfixer": _pdbfixer_version(),
            "platform_machine": platform_module.platform(),
            **md_complex_checks.software_versions(),
        },
        "excluded_components": {
            "requested": md_complex_checks.EXCLUDED_COMPONENTS,
            "found_in_protein_input": protein_components["excluded_components"],
            "found_in_peptide_input": peptide_components["excluded_components"],
            "scope": (
                "Excluded for this throughput benchmark only. The exclusion is "
                "what makes the system parameterisable by ff14SB alone. It is "
                "not a finding that the nucleotide, the metals or the ordered "
                "waters are unimportant, and this system is not a model of the "
                "catalytic complex."
            ),
        },
        "protein_checks": protein_checks,
        "peptide_checks": peptide_checks,
        "provenance_checks": provenance,
        "frame_agreement": frame,
        "interface": interface,
        "hydrogens": hydrogens,
        "force_field": {
            "protein_and_peptide": PROTEIN_FORCE_FIELD,
            "water": WATER_FORCE_FIELD,
            "water_model": WATER_MODEL,
            "coverage_check": (
                "createSystem completed for every atom. A residue or atom the "
                "force field does not cover raises there, so completion is the "
                "coverage check."
            ),
            "docking_parameters_used": False,
            "note": (
                "The peptide is parameterised as an ordinary polypeptide. No "
                "PDBQT atom type and no docking partial charge from the "
                "scoring pilot is used anywhere in this stage."
            ),
        },
        "solvation": {
            "padding_nanometres": args.padding_nanometres,
            "requested_ionic_strength_molar": args.ionic_strength_molar,
            "neutralised": True,
            "positive_ion": "Na+",
            "negative_ion": "Cl-",
            "random_seed": args.seed,
            "seed_note": (
                "Python's global random state is seeded because ion placement "
                "replaces randomly chosen waters. Reproducibility should be "
                "confirmed by repeating the preparation rather than inferred "
                "from the seed."
            ),
            "ionic_strength_note": (
                "The requested concentration is what was asked of "
                "Modeller.addSolvent. The realised concentration follows from "
                "the integer ion counts and the box volume and is reported "
                "separately below."
            ),
            **census,
        },
        "system": {
            "total_atoms": modeller.topology.getNumAtoms(),
            "solute_atoms_with_hydrogen": complex_atoms,
            "protein_heavy_atoms": protein_checks["composition"]["heavy_atoms"],
            "peptide_heavy_atoms": peptide_checks["composition"]["heavy_atoms"],
            "particles": system.getNumParticles(),
            "constraints": system.getNumConstraints(),
            "forces": [f.__class__.__name__ for f in system.getForces()],
            "total_charge_elementary": round(charge, 8),
            "total_charge_source": charge_source,
            "charge_tolerance_elementary": CHARGE_TOLERANCE,
            "solute_formal_charge_elementary": round(solute_charge, 6),
            "realised_ionic_strength_molar": _realised_ionic_strength(
                census, box["volume_cubic_nanometres"]
            ),
            "periodic_box": box,
        },
        "outputs": {
            "complex_heavy_atoms_pdb": str(heavy_atom_pdb),
            "complex_heavy_atoms_pdb_sha256": md_complex_checks.file_sha256(
                heavy_atom_pdb
            ),
            "complex_hydrogens_pdb": str(complex_pdb),
            "complex_hydrogens_pdb_sha256": md_complex_checks.file_sha256(
                complex_pdb
            ),
            "system_solvated_pdb": str(solvated_pdb),
            "system_solvated_pdb_sha256": md_complex_checks.file_sha256(
                solvated_pdb
            ),
            "system_xml": str(system_xml),
            "system_xml_sha256": md_complex_checks.file_sha256(system_xml),
            "round_trip_checks": round_trips,
        },
        "mmgbsa_partition": partition,
        "preparation_seconds": round(elapsed, 3),
        "interpretation": (
            "A prepared, parameterised and checked benchmark system. It "
            "establishes that this complex can be simulated, not that the pose "
            "is correct, that the peptide binds, or that any energy computed "
            "from it would mean anything."
        ),
    }
    manifest_path = out_dir / "preparation_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    manifest["outputs"]["preparation_manifest"] = str(manifest_path)
    return manifest


def _pdbfixer_version() -> Optional[str]:
    """Return PDBFixer's version if it is installed, else None.

    PDBFixer is not used by this stage: the protein was repaired beforehand by
    `repair_md_protein.py`, and nothing here reconstructs anything. Its version
    is recorded because the input came from it.
    """
    try:
        import pdbfixer

        return getattr(pdbfixer, "__version__", "unknown")
    except ImportError:
        return None


def _realised_ionic_strength(
    census: Dict[str, object], volume_cubic_nanometres: float
) -> Optional[float]:
    """Estimate the realised salt concentration from the ion counts and box volume.

    Reported alongside the requested concentration because the two differ: ion
    counts are integers, a share of them neutralises the solute rather than
    contributing to the salt, and the box volume at preparation is the
    minimised-free starting volume, which an NPT run will change. Taken as the
    smaller of the Na+ and Cl- counts, which is the salt proper.
    """
    ions = census.get("ions", {})
    sodium = sum(count for name, count in ions.items() if name.startswith("NA"))
    chloride = sum(count for name, count in ions.items() if name.startswith("CL"))
    salt_pairs = min(sodium, chloride)
    if volume_cubic_nanometres <= 0:
        return None
    litres = volume_cubic_nanometres * 1.0e-24
    moles = salt_pairs / 6.02214076e23
    return round(moles / litres, 5)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--protein-structure", type=Path, required=True,
        help="Repaired MurC protein, heavy atoms, from repair_md_protein.py",
    )
    parser.add_argument(
        "--protein-record", type=Path, required=True,
        help="protein_repair.json written alongside that structure",
    )
    parser.add_argument("--protein-chain", default="A")
    parser.add_argument(
        "--peptide-structure", type=Path, required=True,
        help="Placed peptide with a complete C-terminal carboxyl, in the "
             "receptor frame, from prepare_peptide_ligand.py",
    )
    parser.add_argument(
        "--peptide-pose-record", type=Path, required=True,
        help="<design>_pose.json from prepare_peptide_pose.py",
    )
    parser.add_argument(
        "--peptide-ligand-record", type=Path, required=True,
        help="<design>_ligand.json from prepare_peptide_ligand.py",
    )
    parser.add_argument("--peptide-chain", default="P")
    parser.add_argument("--designed-sequence", required=True)
    parser.add_argument("--design-id", required=True)
    parser.add_argument(
        "--frame-reference", type=Path, required=True,
        help="The receptor structure the peptide was aligned to. Its checksum "
             "must match the one the pose record names.",
    )
    parser.add_argument("--frame-reference-chain", default="A")
    parser.add_argument(
        "--ph", type=float, default=7.4,
        help="Modelled pH for hydrogen assignment (default 7.4)",
    )
    parser.add_argument(
        "--padding-nanometres", type=float, default=1.0,
        help="Solvent padding around the solute (default 1.0 nm)",
    )
    parser.add_argument(
        "--ionic-strength-molar", type=float, default=0.15,
        help="Requested NaCl concentration (default 0.15 M)",
    )
    parser.add_argument("--seed", type=int, default=20261218)
    parser.add_argument("--out-dir", type=Path, required=True)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        manifest = prepare(args)
    except (SystemPreparationError, md_complex_checks.MdSystemError,
            peptide_geometry.GeometryError) as error:
        print(f"system preparation failed: {error}", file=sys.stderr)
        return 2

    system = manifest["system"]
    print("Prepared:", manifest["outputs"]["system_xml"])
    print("Total atoms:", system["total_atoms"])
    print("Water molecules:", manifest["solvation"]["water_molecules"])
    print("Ions:", manifest["solvation"]["ions"])
    print("Solute formal charge (e):", system["solute_formal_charge_elementary"])
    print("Total charge (e):", system["total_charge_elementary"])
    print("Box edges (nm):", system["periodic_box"]["edge_lengths_nanometres"])
    print("Histidine variants:", manifest["hydrogens"]["histidine_variant_counts"])
    print(
        "Protein-peptide minimum distance (A):",
        manifest["interface"]["contacts"]["minimum_distance_angstrom"],
    )
    print("Residual clashes:", manifest["interface"]["clash_summary"]["total_clashes"])
    print("Preparation seconds:", manifest["preparation_seconds"])
    print("Manifest:", manifest["outputs"]["preparation_manifest"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
