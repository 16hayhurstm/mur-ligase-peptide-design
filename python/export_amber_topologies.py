"""Export mutually consistent AMBER topologies from the prepared OpenMM system.

Stage three-a of the MurC-peptide benchmark. It takes the directory written by
`prepare_md_peptide_system.py` and writes the four AMBER topologies an MM/GBSA
calculation needs, keeping the force-field assignment that OpenMM already made
rather than making a second one.

    python python/export_amber_topologies.py \
        --system-dir runs/md_benchmark_system_spec_0106_20261218_retry1 \
        --out-dir    runs/mmgbsa_topologies_20261219

Why the parameters are re-derived rather than read from system.xml
------------------------------------------------------------------
The benchmark system was built with `constraints=HBonds` and
`rigidWater=True`. OpenMM implements a constrained bond as a constraint, not
as a `HarmonicBondForce` term, so the bonds involving hydrogen carry **no
force constant or equilibrium length at all** in `system.xml`. A prmtop
written from it would be missing every X-H bond parameter, and MM/GBSA would
then evaluate a molecule whose hydrogens are attached by nothing. Water is
worse: rigid water has no internal bonded terms whatever.

This stage therefore does not read `system.xml`. It re-runs `createSystem` on
the same topology with the same force-field files and
`constraints=None, rigidWater=False`, which yields the same parameters with
the X-H bonds present as bonded terms. The two systems are required to agree
on particle count and total charge, and the constraint count of the benchmark
system is recorded beside the bond count of the export system so the
substitution is visible rather than asserted. This is the force-field
assignment OpenMM made, re-expressed; it is not a second parameterisation.

The four topologies
-------------------
`complex_solvated.prmtop`  the solvated system, **for cpptraj only**
`complex_dry.prmtop`       receptor and peptide, no solvent
`receptor_dry.prmtop`      the protein chain alone
`peptide_dry.prmtop`       the peptide chain alone

The dry complex's atom order is the receptor followed by the peptide, which
the preparation stage guaranteed by writing the protein first, and the two
subsets are taken from the dry complex itself so they cannot drift from it.
The solvated prmtop exists because cpptraj needs a topology to read the DCD
and to image it; no energy is ever evaluated from it.

Generalised Born radii
----------------------
The radii are set explicitly to the set that belongs to the chosen GB model
(`mbondi2` for igb=2 by default; see `mmgbsa_cost.gb_model_record`). A prmtop
carries whatever radii it was written with, and the GB model was parameterised
against a particular set, so leaving them at a converter's default is a silent
mismatch rather than a neutral choice.

If validation fails
-------------------
The script stops, records the discrepancy, and writes `tleap_alternative.txt`:
a proposed `tleap` route to the same topologies, to be decided on rather than
run automatically. It does **not** fall back to it, and it does not adjust the
force field to make a check pass. A ParmEd conversion that cannot be validated
is a finding, not a configuration problem.

Nothing here calculates an energy, and nothing here is evidence about binding.
"""

from __future__ import annotations

import argparse
import json
import math
import platform as platform_module
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import openmm
from openmm import XmlSerializer, unit
from openmm import app

import parmed
from parmed.amber import AmberParm
from parmed.tools import changeRadii

sys.path.insert(0, str(Path(__file__).resolve().parent))

import md_complex_checks  # noqa: E402
import mmgbsa_cost  # noqa: E402

SCHEMA = "mur-ligase-md-amber-topologies/1"

PROTEIN_FORCE_FIELD = "amber14/protein.ff14SB.xml"
WATER_FORCE_FIELD = "amber14/tip3p.xml"

# Tolerance on a per-atom partial charge compared between the OpenMM system and
# the prmtop. AMBER stores charges pre-multiplied by 18.2223 and the conversion
# back is not exact in single precision; 1e-5 e is well below any real
# difference in assignment and well above that rounding.
CHARGE_TOLERANCE = 1.0e-5

# Tolerances on Lennard-Jones and 1-4 exception parameters, in OpenMM's own
# units (nm and kJ/mol). Loose enough for the unit round trip, tight enough
# that a different combining rule or a different 1-4 scale factor fails.
SIGMA_TOLERANCE_NANOMETRES = 1.0e-6
EPSILON_TOLERANCE_KJ_PER_MOL = 1.0e-6
CHARGE_PRODUCT_TOLERANCE = 1.0e-6

# ff14SB's 1-4 scale factors. AMBER stores the electrostatic factor as SCEE and
# the van der Waals factor as SCNB, both as divisors. These are the values
# ff14SB was parameterised with; a prmtop carrying anything else was not
# written from ff14SB, whatever its atom types say.
FF14SB_SCEE = 1.2
FF14SB_SCNB = 2.0
SCALE_FACTOR_TOLERANCE = 1.0e-6


class TopologyExportError(ValueError):
    """The AMBER topologies could not be exported or could not be validated."""


def load_preparation(system_dir: Path) -> Dict[str, object]:
    """Load the prepared system, checking every input against its manifest.

    The same digest check the throughput stage makes, for the same reason: a
    topology exported from a file that was replaced after preparation would
    describe a system no record names, and nothing downstream could tell.
    """
    manifest_path = system_dir / "preparation_manifest.json"
    if not manifest_path.is_file():
        raise TopologyExportError(
            f"No preparation_manifest.json in {system_dir}. Run "
            "prepare_md_peptide_system.py first."
        )
    manifest = json.loads(manifest_path.read_text())
    outputs = manifest["outputs"]

    paths = {
        "complex_hydrogens_pdb": (
            system_dir / "complex_hydrogens.pdb", "complex_hydrogens_pdb_sha256"
        ),
        "system_solvated_pdb": (
            system_dir / "system_solvated.pdb", "system_solvated_pdb_sha256"
        ),
        "system_xml": (system_dir / "system.xml", "system_xml_sha256"),
    }
    digests: Dict[str, str] = {}
    for role, (path, key) in paths.items():
        if not path.is_file():
            raise TopologyExportError(f"Prepared system file missing: {path}")
        digest = md_complex_checks.file_sha256(path)
        if digest != outputs[key]:
            raise TopologyExportError(
                f"{path.name} does not match the preparation manifest "
                f"({digest} vs {outputs[key]}); it is not the prepared system."
            )
        digests[role] = digest

    return {
        "manifest": manifest,
        "manifest_path": manifest_path,
        "manifest_sha256": md_complex_checks.file_sha256(manifest_path),
        "complex_hydrogens_pdb": paths["complex_hydrogens_pdb"][0],
        "system_solvated_pdb": paths["system_solvated_pdb"][0],
        "system_xml": paths["system_xml"][0],
        "input_sha256": digests,
    }


def total_charge(system: openmm.System) -> float:
    """Sum the per-particle charges of the system's NonbondedForce."""
    for force in system.getForces():
        if isinstance(force, openmm.NonbondedForce):
            return sum(
                force.getParticleParameters(index)[0].value_in_unit(
                    unit.elementary_charge
                )
                for index in range(force.getNumParticles())
            )
    raise TopologyExportError(
        "System has no NonbondedForce; its total charge cannot be read."
    )


def nonbonded_force(system: openmm.System) -> openmm.NonbondedForce:
    """Return the system's NonbondedForce, checked against the system itself.

    **The caller must keep the `System` alive for as long as it uses the
    returned force.** `System.addForce` transfers ownership of the force to the
    C++ `System`, which deletes it in its destructor, so a force extracted from
    a `System` that is then garbage-collected is a dangling pointer. Reading it
    does not raise: it returns whatever now occupies that memory, which in
    practice is often the next force allocated, so two comparisons of
    "different" forces can silently agree.

    The particle count is therefore checked against the system's. A complete
    system has one nonbonded particle per system particle, so a disagreement
    means the force does not belong to this system -- which is what a freed
    force looks like, and the cheapest place to catch it.
    """
    for force in system.getForces():
        if isinstance(force, openmm.NonbondedForce):
            if force.getNumParticles() != system.getNumParticles():
                raise TopologyExportError(
                    f"The NonbondedForce reports {force.getNumParticles()} "
                    f"particles but its System has "
                    f"{system.getNumParticles()}. The force does not describe "
                    "this system. The usual cause is a force read from a "
                    "System that has since been garbage-collected: the System "
                    "owns the force and deletes it, leaving the Python object "
                    "pointing at freed memory."
                )
            return force
    raise TopologyExportError("System has no NonbondedForce.")


def force_term_counts(system: openmm.System) -> Dict[str, object]:
    """Count the bonded and nonbonded terms a system actually carries.

    Reported for the constrained benchmark system and the unconstrained export
    system alike, which is how the substitution of constraints for X-H bond
    terms is made visible instead of merely described.
    """
    counts: Dict[str, object] = {
        "particles": system.getNumParticles(),
        "constraints": system.getNumConstraints(),
    }
    for force in system.getForces():
        name = force.__class__.__name__
        if isinstance(force, openmm.HarmonicBondForce):
            counts["harmonic_bonds"] = force.getNumBonds()
        elif isinstance(force, openmm.HarmonicAngleForce):
            counts["harmonic_angles"] = force.getNumAngles()
        elif isinstance(force, openmm.PeriodicTorsionForce):
            counts["periodic_torsions"] = force.getNumTorsions()
        elif isinstance(force, openmm.NonbondedForce):
            counts["nonbonded_particles"] = force.getNumParticles()
            counts["nonbonded_exceptions"] = force.getNumExceptions()
        counts.setdefault("forces", [])
        if name not in counts["forces"]:
            counts["forces"].append(name)
    return counts


def hydrogen_bond_terms(
    system: openmm.System, topology: app.Topology
) -> Dict[str, object]:
    """Count how many bonds involving hydrogen carry bonded parameters.

    This is the check that the constrained-bond omission was actually
    addressed. In the benchmark system these bonds are constraints and the
    count is zero; in the export system every one of them must be present as a
    `HarmonicBondForce` term, because MM/GBSA evaluates the bonded energy that
    the constrained system does not contain.
    """
    hydrogens = {
        atom.index for atom in topology.atoms()
        if atom.element is not None and atom.element.symbol == "H"
    }
    counted = 0
    for force in system.getForces():
        if isinstance(force, openmm.HarmonicBondForce):
            for index in range(force.getNumBonds()):
                first, second = force.getBondParameters(index)[:2]
                if first in hydrogens or second in hydrogens:
                    counted += 1
    constrained = 0
    for index in range(system.getNumConstraints()):
        first, second = system.getConstraintParameters(index)[:2]
        if first in hydrogens or second in hydrogens:
            constrained += 1
    return {
        "hydrogen_atoms": len(hydrogens),
        "bonds_to_hydrogen_as_bonded_terms": counted,
        "bonds_to_hydrogen_as_constraints": constrained,
    }


def chain_atom_indices(
    topology: app.Topology, chain_id: str, role: str
) -> List[int]:
    """Return the zero-based atom indices of one chain, requiring contiguity.

    Contiguity is required for the same reason the preparation stage requires
    it: a subset taken from a non-contiguous range cannot be expressed as one
    AMBER mask, and the receptor-plus-peptide ordering of the dry complex
    would not hold.
    """
    indices: List[int] = []
    for chain in topology.chains():
        if chain.id == chain_id:
            indices.extend(atom.index for atom in chain.atoms())
    if not indices:
        raise TopologyExportError(
            f"No atoms found for the {role} chain {chain_id!r} in the topology."
        )
    if indices != list(range(indices[0], indices[-1] + 1)):
        raise TopologyExportError(
            f"The {role} chain {chain_id!r} does not occupy a contiguous atom "
            "range; an AMBER mask could not be written for it."
        )
    return indices


def atom_signature(topology: app.Topology) -> List[Dict[str, object]]:
    """Describe each atom by name, element and residue, in topology order."""
    signature: List[Dict[str, object]] = []
    for atom in topology.atoms():
        signature.append({
            "name": atom.name,
            "element": atom.element.symbol if atom.element is not None else None,
            "residue_name": atom.residue.name,
            "residue_number": atom.residue.id,
        })
    return signature


def parm_atom_signature(parm: parmed.Structure) -> List[Dict[str, object]]:
    """Describe each prmtop atom by name, element and residue, in file order."""
    return [
        {
            "name": atom.name,
            "element": atom.element_name,
            "residue_name": atom.residue.name,
            "residue_number": str(atom.residue.number),
        }
        for atom in parm.atoms
    ]


def compare_signatures(
    expected: Sequence[Dict[str, object]],
    actual: Sequence[Dict[str, object]],
    maximum_reported: int = 10,
) -> Dict[str, object]:
    """Compare two atom descriptions position by position.

    Residue *numbers* are deliberately not compared: a subset renumbers its
    residues from one, which is correct and not a discrepancy. Atom name,
    element and residue name are compared, and together they carry the
    protonation state, because the hydrogen names are what distinguish HID
    from HIE and a protonated carboxylate from a bare one.
    """
    mismatches: List[Dict[str, object]] = []
    for index, (left, right) in enumerate(zip(expected, actual)):
        if (
            left["name"] != right["name"]
            or left["residue_name"] != right["residue_name"]
            or (left["element"] or "") != (right["element"] or "")
        ):
            if len(mismatches) < maximum_reported:
                mismatches.append({
                    "index": index,
                    "expected": (
                        f"{left['residue_name']} {left['name']} "
                        f"[{left['element']}]"
                    ),
                    "actual": (
                        f"{right['residue_name']} {right['name']} "
                        f"[{right['element']}]"
                    ),
                })
    return {
        "expected_atoms": len(expected),
        "actual_atoms": len(actual),
        "counts_agree": len(expected) == len(actual),
        "mismatched_positions": len(mismatches),
        "first_mismatches": mismatches,
        "agree": len(expected) == len(actual) and not mismatches,
        "compared_on": (
            "atom name, element and residue name in file order; residue "
            "numbers are excluded because a subset renumbers from one"
        ),
    }


def compare_particle_parameters(
    reference: openmm.NonbondedForce,
    candidate: openmm.NonbondedForce,
    offset: int = 0,
    maximum_reported: int = 10,
) -> Dict[str, object]:
    """Compare per-atom charge, sigma and epsilon between two nonbonded forces.

    `offset` maps a subset's atom indices onto the complex's: the peptide's
    atom 0 is the complex's atom `offset`. Charges are compared atom by atom
    rather than only in total, because two compensating errors sum to zero.

    The index range is validated before anything is read. Without that, an
    offset that runs past the end of the reference raises OpenMM's own
    out-of-range assertion from inside the loop, which names a line of
    NonbondedForce.cpp and not the mismatch that caused it. An empty force is
    refused outright: a comparison of nothing against nothing would report
    agreement, which is the most misleading answer available.

    Both forces must outlive this call; see `nonbonded_force`.
    """
    if offset < 0:
        raise TopologyExportError(
            f"A negative atom offset ({offset}) cannot map a subset onto the "
            "complex."
        )
    reference_particles = reference.getNumParticles()
    candidate_particles = candidate.getNumParticles()
    if reference_particles == 0 or candidate_particles == 0:
        raise TopologyExportError(
            f"Cannot compare a force with no particles (reference "
            f"{reference_particles}, candidate {candidate_particles}). An "
            "empty comparison would report agreement."
        )
    if offset + candidate_particles > reference_particles:
        raise TopologyExportError(
            f"A {candidate_particles}-particle subset at offset {offset} runs "
            f"past the end of the {reference_particles}-particle reference "
            f"(it would need {offset + candidate_particles}). The subset does "
            "not sit where the offset says it does."
        )
    worst = {"charge": 0.0, "sigma": 0.0, "epsilon": 0.0}
    mismatches: List[Dict[str, object]] = []
    for index in range(candidate.getNumParticles()):
        q_c, s_c, e_c = candidate.getParticleParameters(index)
        q_r, s_r, e_r = reference.getParticleParameters(index + offset)
        deltas = {
            "charge": abs(
                q_c.value_in_unit(unit.elementary_charge)
                - q_r.value_in_unit(unit.elementary_charge)
            ),
            "sigma": abs(
                s_c.value_in_unit(unit.nanometer)
                - s_r.value_in_unit(unit.nanometer)
            ),
            "epsilon": abs(
                e_c.value_in_unit(unit.kilojoule_per_mole)
                - e_r.value_in_unit(unit.kilojoule_per_mole)
            ),
        }
        for key, value in deltas.items():
            worst[key] = max(worst[key], value)
        if (
            deltas["charge"] > CHARGE_TOLERANCE
            or deltas["sigma"] > SIGMA_TOLERANCE_NANOMETRES
            or deltas["epsilon"] > EPSILON_TOLERANCE_KJ_PER_MOL
        ):
            if len(mismatches) < maximum_reported:
                mismatches.append({"index": index, **deltas})
    return {
        "atoms_compared": candidate.getNumParticles(),
        "index_offset": offset,
        "maximum_charge_difference_elementary": worst["charge"],
        "maximum_sigma_difference_nanometres": worst["sigma"],
        "maximum_epsilon_difference_kj_per_mol": worst["epsilon"],
        "mismatched_atoms": len(mismatches),
        "first_mismatches": mismatches,
        "agree": not mismatches,
        "tolerances": {
            "charge_elementary": CHARGE_TOLERANCE,
            "sigma_nanometres": SIGMA_TOLERANCE_NANOMETRES,
            "epsilon_kj_per_mol": EPSILON_TOLERANCE_KJ_PER_MOL,
        },
    }


def exception_map(
    force: openmm.NonbondedForce,
) -> Dict[Tuple[int, int], Tuple[float, float, float]]:
    """Index a nonbonded force's exceptions by its ordered atom pair."""
    mapping: Dict[Tuple[int, int], Tuple[float, float, float]] = {}
    for index in range(force.getNumExceptions()):
        first, second, charge_product, sigma, epsilon = (
            force.getExceptionParameters(index)
        )
        key = (min(first, second), max(first, second))
        mapping[key] = (
            charge_product.value_in_unit(unit.elementary_charge ** 2),
            sigma.value_in_unit(unit.nanometer),
            epsilon.value_in_unit(unit.kilojoule_per_mole),
        )
    return mapping


def compare_exceptions(
    reference: openmm.NonbondedForce,
    candidate: openmm.NonbondedForce,
    maximum_reported: int = 10,
) -> Dict[str, object]:
    """Compare the 1-4 and excluded pairs of two nonbonded forces, pair by pair.

    This is the check the project record flagged as unresolved: writing a
    prmtop from an OpenMM `System` goes through ParmEd's reconstruction of the
    nonbonded exceptions, and whether that reproduces ff14SB's 1-4 scaling for
    this system is something to be checked rather than assumed.

    The comparison is made by reloading the written prmtop, building an OpenMM
    system from it, and comparing that system's exceptions against the
    original's for the same atom pair. Scaled 1-4 pairs, which carry a nonzero
    charge product or epsilon, are counted separately from pure exclusions,
    which carry zeros: the two are both exceptions but only the first encodes a
    scale factor, and a comparison that lumped them together could pass while
    every 1-4 interaction was wrong.

    A pair of forces that between them hold no exceptions at all is refused.
    Every molecule in this system has 1-2, 1-3 and 1-4 pairs, so two empty
    exception lists are not an agreement about the 1-4 terms but an absence of
    anything to compare, and they would otherwise be reported as full
    agreement.

    Both forces must outlive this call; see `nonbonded_force`.
    """
    if reference.getNumExceptions() == 0 and candidate.getNumExceptions() == 0:
        raise TopologyExportError(
            "Neither force holds any nonbonded exception, so there is no 1-4 "
            "reconstruction to compare. Every molecule in this system has 1-4 "
            "pairs; two empty exception lists mean these are not the forces "
            "intended, not that they agree."
        )
    left = exception_map(reference)
    right = exception_map(candidate)
    only_reference = sorted(set(left) - set(right))
    only_candidate = sorted(set(right) - set(left))
    shared = sorted(set(left) & set(right))

    mismatches: List[Dict[str, object]] = []
    scaled_pairs = 0
    pure_exclusions = 0
    worst = {"charge_product": 0.0, "sigma": 0.0, "epsilon": 0.0}
    for key in shared:
        q_l, s_l, e_l = left[key]
        q_r, s_r, e_r = right[key]
        if q_l != 0.0 or e_l != 0.0:
            scaled_pairs += 1
        else:
            pure_exclusions += 1
        deltas = {
            "charge_product": abs(q_l - q_r),
            "sigma": abs(s_l - s_r),
            "epsilon": abs(e_l - e_r),
        }
        for name, value in deltas.items():
            worst[name] = max(worst[name], value)
        if (
            deltas["charge_product"] > CHARGE_PRODUCT_TOLERANCE
            or deltas["sigma"] > SIGMA_TOLERANCE_NANOMETRES
            or deltas["epsilon"] > EPSILON_TOLERANCE_KJ_PER_MOL
        ):
            if len(mismatches) < maximum_reported:
                mismatches.append({"pair": list(key), **deltas})

    return {
        "reference_exceptions": reference.getNumExceptions(),
        "candidate_exceptions": candidate.getNumExceptions(),
        "shared_pairs": len(shared),
        "scaled_one_four_pairs": scaled_pairs,
        "pure_exclusion_pairs": pure_exclusions,
        "pairs_only_in_openmm_system": len(only_reference),
        "pairs_only_in_prmtop": len(only_candidate),
        "first_pairs_only_in_openmm_system": [
            list(pair) for pair in only_reference[:maximum_reported]
        ],
        "first_pairs_only_in_prmtop": [
            list(pair) for pair in only_candidate[:maximum_reported]
        ],
        "maximum_charge_product_difference": worst["charge_product"],
        "maximum_sigma_difference_nanometres": worst["sigma"],
        "maximum_epsilon_difference_kj_per_mol": worst["epsilon"],
        "mismatched_pairs": len(mismatches),
        "first_mismatches": mismatches,
        "agree": (
            not mismatches and not only_reference and not only_candidate
        ),
        "note": (
            "Compared against the prmtop reloaded and turned back into an "
            "OpenMM system, so this tests ParmEd's reconstruction of the 1-4 "
            "exceptions and not merely its bookkeeping."
        ),
    }


def scale_factor_check(parm: AmberParm) -> Dict[str, object]:
    """Check the prmtop's 1-4 scale factors are the ones ff14SB was built with.

    AMBER stores a scale factor per dihedral type, so a single wrong entry
    affects only the dihedrals that use it and would not change any count. The
    distinct values are therefore collected and compared against ff14SB's
    1.2 and 2.0, both of which are divisors in AMBER's convention.
    """
    scee = parm.parm_data.get("SCEE_SCALE_FACTOR", [])
    scnb = parm.parm_data.get("SCNB_SCALE_FACTOR", [])
    distinct_scee = sorted({round(float(value), 8) for value in scee})
    distinct_scnb = sorted({round(float(value), 8) for value in scnb})
    # A zero entry marks a dihedral whose 1-4 pair is handled elsewhere, which
    # AMBER writes for multi-term and ring dihedrals; it is not a scale factor
    # and is excluded from the comparison rather than treated as a failure.
    nonzero_scee = [value for value in distinct_scee if value != 0.0]
    nonzero_scnb = [value for value in distinct_scnb if value != 0.0]
    scee_ok = all(
        abs(value - FF14SB_SCEE) <= SCALE_FACTOR_TOLERANCE
        for value in nonzero_scee
    )
    scnb_ok = all(
        abs(value - FF14SB_SCNB) <= SCALE_FACTOR_TOLERANCE
        for value in nonzero_scnb
    )
    return {
        "distinct_scee": distinct_scee,
        "distinct_scnb": distinct_scnb,
        "expected_scee": FF14SB_SCEE,
        "expected_scnb": FF14SB_SCNB,
        "agree": bool(scee_ok and scnb_ok),
        "note": (
            "AMBER stores SCEE and SCNB as divisors, per dihedral type. Zero "
            "entries mark dihedrals whose 1-4 pair is counted on another term "
            "and are excluded from the comparison."
        ),
    }


def _vectors_nanometres(vectors) -> List[List[float]]:
    """Turn OpenMM periodic box vectors into plain nanometre floats.

    Both shapes OpenMM uses are accepted. `Topology.getPeriodicBoxVectors`
    returns one `Quantity` holding three vectors, while
    `System.getDefaultPeriodicBoxVectors` returns a list of three `Quantity`
    objects, one per vector. Handling both here is what lets the two records be
    compared in the same representation rather than one of them being read with
    the wrong assumption about its container.
    """
    try:
        rows = vectors.value_in_unit(unit.nanometer)
    except AttributeError:
        rows = [vector.value_in_unit(unit.nanometer) for vector in vectors]
    converted = [[float(component) for component in row] for row in rows]
    if len(converted) != 3:
        raise TopologyExportError(
            f"Expected three periodic box vectors, got {len(converted)}."
        )
    return converted


def _six_to_vectors_nanometres(six: Sequence[float]) -> List[List[float]]:
    """Turn ParmEd's six box parameters back into three nanometre vectors.

    Used only to read back what was assigned, so that the check is made in the
    same representation the sources were compared in. Lengths come back along
    the diagonal and the angles are carried as the off-diagonal directions; for
    the orthogonal box this system has, that is exact.
    """
    a, b, c = (float(value) / 10.0 for value in six[:3])
    alpha, beta, gamma = (math.radians(float(value)) for value in six[3:6])
    # Standard crystallographic construction, which reduces to a diagonal
    # matrix when every angle is a right angle.
    v1 = [a, 0.0, 0.0]
    v2 = [b * math.cos(gamma), b * math.sin(gamma), 0.0]
    cx = c * math.cos(beta)
    cy = c * (math.cos(alpha) - math.cos(beta) * math.cos(gamma)) / math.sin(
        gamma
    )
    cz_squared = c * c - cx * cx - cy * cy
    v3 = [cx, cy, math.sqrt(cz_squared) if cz_squared > 0 else 0.0]
    return [v1, v2, v3]


def periodic_box_record(
    solvated_pdb_topology: app.Topology,
    benchmark_system: openmm.System,
    export_system: openmm.System,
) -> Dict[str, object]:
    """Read the periodic box from three records of it and require agreement.

    The box is carried by the solvated PDB's `CRYST1` record, by the serialised
    benchmark `System`, and by the system re-derived here. All three are read
    and compared, because a box is the one quantity in this export that cannot
    be checked against the atoms: a wrong box produces no mismatch anywhere
    else, and cpptraj would image the trajectory against it without complaint.

    The benchmark system is taken as authoritative. It carries the box at full
    double precision, it is the box the simulation actually started from, and
    its file's digest was verified against the preparation manifest. The PDB's
    box is the same box rounded to three decimals by the format, so it is
    required to agree only within that rounding.

    This box is a *starting* box. The timed blocks ran under NPT, so the
    barostat changed the volume, and the per-frame boxes in the trajectory are
    what imaging must actually use; see `mmgbsa_cost.dcd_frame_count`, which
    verifies the trajectory carries them.
    """
    sources: Dict[str, object] = {}
    raw = {
        "solvated_pdb_topology": solvated_pdb_topology.getPeriodicBoxVectors(),
        "benchmark_system_xml": (
            benchmark_system.getDefaultPeriodicBoxVectors()
        ),
        "re_derived_export_system": (
            export_system.getDefaultPeriodicBoxVectors()
        ),
    }
    missing = [name for name, vectors in raw.items() if not vectors]
    if missing:
        raise TopologyExportError(
            f"No periodic box in: {', '.join(sorted(missing))}. The solvated "
            "system must carry a box; cpptraj needs one to image the "
            "trajectory, and without it the peptide could be left in a "
            "neighbouring periodic image of the receptor."
        )
    for name, vectors in raw.items():
        sources[name] = mmgbsa_cost.box_lengths_and_angles(
            _vectors_nanometres(vectors)
        )

    authoritative_name = "benchmark_system_xml"
    authoritative = sources[authoritative_name]
    comparisons = {
        name: mmgbsa_cost.boxes_agree(authoritative, box)
        for name, box in sources.items()
        if name != authoritative_name
    }
    disagreeing = [
        name for name, result in comparisons.items() if not result["agree"]
    ]
    if disagreeing:
        raise TopologyExportError(
            "The periodic box does not agree between the records of this "
            f"system: {', '.join(sorted(disagreeing))} differ from "
            f"{authoritative_name}. Details: "
            f"{ {name: comparisons[name] for name in disagreeing} }. The box "
            "cannot be chosen between them here; resolve which record "
            "describes the prepared system."
        )
    return {
        "sources": sources,
        "authoritative_source": authoritative_name,
        "authoritative": authoritative,
        "comparisons": comparisons,
        "authority_note": (
            "The serialised benchmark system is authoritative: it carries the "
            "box at full double precision, it is the box the simulation "
            "started from, and its digest was verified against the "
            "preparation manifest. The PDB's CRYST1 box is the same box "
            "rounded to three decimals and is required to agree only within "
            "that rounding."
        ),
        "npt_note": (
            "A starting box. The timed blocks ran under NPT, so the barostat "
            "changed the volume and no single box describes the whole "
            "trajectory. Imaging uses the per-frame boxes the trajectory "
            "carries; this one is what the topology records."
        ),
    }


def write_parm(
    structure: parmed.Structure,
    path: Path,
    radius_set: str,
    expected_box: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    """Write one prmtop with explicit GB radii and record what was written.

    The radii are set after conversion and read back from the written file,
    because `RADIUS_SET` is a free-text field: a converter that ignored the
    request would leave a prmtop that looks right and screens wrongly.
    """
    parm = AmberParm.from_structure(structure, copy=True)
    changeRadii(parm, radius_set).execute()
    if path.exists():
        raise TopologyExportError(f"Refusing to overwrite {path}.")
    parm.save(str(path), overwrite=False)

    reloaded = parmed.load_file(str(path))
    written_set = str(reloaded.parm_data.get("RADIUS_SET", ["absent"])[0])
    if radius_set not in written_set:
        raise TopologyExportError(
            f"{path.name} records the radius set {written_set!r}, which is not "
            f"the requested {radius_set!r}. The GB model's radii would not "
            "match the model."
        )
    radii = [float(value) for value in reloaded.parm_data["RADII"]]
    if any(value <= 0 for value in radii):
        raise TopologyExportError(
            f"{path.name} carries a non-positive Born radius; the GB "
            "calculation would be undefined."
        )

    # The box is checked on the file as written and reloaded, not on the
    # structure in memory. Whether a box survives AmberParm.from_structure, the
    # prmtop writer's IFBOX flag and the reader is the question, and only a
    # round trip answers it.
    reloaded_box = (
        None if reloaded.box is None
        else [float(value) for value in reloaded.box]
    )
    box_check: Dict[str, object] = {
        "expected_periodic": expected_box is not None,
        "reloaded_box": reloaded_box,
    }
    if expected_box is None:
        if reloaded_box is not None:
            raise TopologyExportError(
                f"{path.name} was written with a periodic box "
                f"({reloaded_box}) but must have none. MMPBSA.py refuses a "
                "periodic prmtop for a Generalised Born calculation, and GB "
                "is a continuum model with no box."
            )
        box_check["agree"] = True
        box_check["note"] = "non-periodic, as a GB topology must be"
    else:
        if reloaded_box is None:
            raise TopologyExportError(
                f"{path.name} was written without a periodic box. cpptraj "
                "needs the box to image the trajectory, and without it the "
                "peptide could be left in a neighbouring periodic image of "
                "the receptor."
            )
        written_box = mmgbsa_cost.box_lengths_and_angles(
            _six_to_vectors_nanometres(reloaded_box)
        )
        agreement = mmgbsa_cost.boxes_agree(expected_box, written_box)
        if not agreement["agree"]:
            raise TopologyExportError(
                f"{path.name} records a periodic box that is not the verified "
                f"box of this system: {agreement}."
            )
        box_check["agree"] = True
        box_check["round_trip"] = agreement
        box_check["note"] = (
            "periodic, and the box survived the write and reload unchanged"
        )

    return {
        "path": str(path),
        "sha256": md_complex_checks.file_sha256(path),
        "atoms": len(reloaded.atoms),
        "residues": len(reloaded.residues),
        "radius_set_recorded": written_set,
        "minimum_radius_angstrom": min(radii),
        "maximum_radius_angstrom": max(radii),
        "scale_factors": scale_factor_check(reloaded),
        "periodic_box": box_check,
    }


def round_trip_system(path: Path) -> Tuple[openmm.System, AmberParm]:
    """Reload a prmtop and build an OpenMM system from it.

    `NoCutoff` with no constraints matches how the export system was built, so
    the two are comparable term for term. This is the route by which the
    reconstruction of the nonbonded exceptions is checked.
    """
    parm = parmed.load_file(str(path))
    system = parm.createSystem(
        nonbondedMethod=app.NoCutoff, constraints=None, rigidWater=False,
    )
    return system, parm


def export(args: argparse.Namespace) -> Dict[str, object]:
    """Export and validate the four topologies, returning the manifest."""
    started = time.perf_counter()
    out_dir: Path = args.out_dir
    if out_dir.exists():
        raise TopologyExportError(
            f"Refusing to write into the existing directory {out_dir}. Choose "
            "a new output directory: an existing one may hold topologies that "
            "another record already refers to."
        )

    gb_model = mmgbsa_cost.gb_model_record(
        igb=args.igb,
        radius_set=args.radius_set,
        salt_concentration_molar=args.salt_concentration_molar,
    )

    prepared = load_preparation(args.system_dir)
    manifest = prepared["manifest"]
    out_dir.mkdir(parents=True, exist_ok=False)

    force_field = app.ForceField(PROTEIN_FORCE_FIELD, WATER_FORCE_FIELD)

    # ---- the dry complex ----------------------------------------------------
    dry_pdb = app.PDBFile(str(prepared["complex_hydrogens_pdb"]))
    dry_topology = dry_pdb.topology
    dry_started = time.perf_counter()
    dry_system = force_field.createSystem(
        dry_topology,
        nonbondedMethod=app.NoCutoff,
        constraints=None,
        rigidWater=False,
    )
    dry_system_seconds = time.perf_counter() - dry_started

    # ---- the solvated system, for cpptraj only ------------------------------
    solvated_pdb = app.PDBFile(str(prepared["system_solvated_pdb"]))
    solvated_topology = solvated_pdb.topology
    solvated_started = time.perf_counter()
    solvated_system = force_field.createSystem(
        solvated_topology,
        nonbondedMethod=app.NoCutoff,
        constraints=None,
        rigidWater=False,
    )
    solvated_system_seconds = time.perf_counter() - solvated_started

    # ---- agreement with the benchmark system the measurement was made on ----
    benchmark_system = XmlSerializer.deserialize(
        Path(prepared["system_xml"]).read_text()
    )
    benchmark_counts = force_term_counts(benchmark_system)
    export_counts = force_term_counts(solvated_system)
    if benchmark_system.getNumParticles() != solvated_system.getNumParticles():
        raise TopologyExportError(
            f"The benchmark system has {benchmark_system.getNumParticles()} "
            f"particles but the re-derived system has "
            f"{solvated_system.getNumParticles()}; they are not the same system."
        )
    benchmark_charge = total_charge(benchmark_system)
    export_charge = total_charge(solvated_system)
    if abs(benchmark_charge - export_charge) > CHARGE_TOLERANCE:
        raise TopologyExportError(
            f"The benchmark system's total charge ({benchmark_charge:.8f} e) "
            f"and the re-derived system's ({export_charge:.8f} e) differ by "
            "more than the tolerance; the re-derivation did not reproduce the "
            "force-field assignment."
        )
    constrained_hydrogens = hydrogen_bond_terms(
        benchmark_system, solvated_topology
    )
    exported_hydrogens = hydrogen_bond_terms(solvated_system, solvated_topology)
    if exported_hydrogens["bonds_to_hydrogen_as_bonded_terms"] <= 0:
        raise TopologyExportError(
            "The re-derived system carries no bonded terms for bonds to "
            "hydrogen. The constrained-bond omission was not addressed and "
            "the prmtop would be missing every X-H bond parameter."
        )

    # ---- the solute partition -----------------------------------------------
    receptor_indices = chain_atom_indices(
        dry_topology, args.protein_chain, "receptor"
    )
    peptide_indices = chain_atom_indices(
        dry_topology, args.peptide_chain, "peptide"
    )
    if receptor_indices[-1] + 1 != peptide_indices[0]:
        raise TopologyExportError(
            "The peptide does not immediately follow the receptor in the dry "
            f"complex (receptor ends at {receptor_indices[-1]}, peptide starts "
            f"at {peptide_indices[0]}). The dry complex's atom order must be "
            "the receptor followed by the peptide."
        )
    dry_atoms = dry_topology.getNumAtoms()
    if len(receptor_indices) + len(peptide_indices) != dry_atoms:
        raise TopologyExportError(
            f"The receptor and peptide chains hold "
            f"{len(receptor_indices) + len(peptide_indices)} atoms but the dry "
            f"complex holds {dry_atoms}; the dry complex carries something "
            "that is neither."
        )

    # The solvated system's first atoms must be the dry complex's, in order:
    # the trajectory is indexed by the solvated topology and the energies by
    # the dry one, so a disagreement would silently evaluate the wrong atoms.
    solute_correspondence = compare_signatures(
        atom_signature(dry_topology),
        atom_signature(solvated_topology)[:dry_atoms],
    )
    if not solute_correspondence["agree"]:
        raise TopologyExportError(
            "The first atoms of the solvated topology are not the dry "
            "complex's atoms in the same order: "
            f"{solute_correspondence['first_mismatches']}"
        )

    # ---- the periodic box, read from three records and required to agree ----
    # The box is established here, from the inputs, before any conversion. It
    # is not taken from whatever ParmEd infers: ParmEd did not carry a box
    # through `load_topology` for this system at all, and a box recovered after
    # the fact could not be checked against anything.
    box_record = periodic_box_record(
        solvated_pdb_topology=solvated_topology,
        benchmark_system=benchmark_system,
        export_system=solvated_system,
    )
    authoritative_box = box_record["authoritative"]

    # ---- ParmEd conversion ---------------------------------------------------
    conversion_started = time.perf_counter()
    solvated_structure = parmed.openmm.load_topology(
        solvated_topology, system=solvated_system, xyz=solvated_pdb.positions
    )
    # Set explicitly, and then read back. `load_topology` returned a structure
    # with `box` as None even though all three records above carry a valid box,
    # so the box is assigned from the verified value rather than relied upon to
    # survive the conversion. See `periodic_box_record`.
    box_before_assignment = (
        None if solvated_structure.box is None
        else [float(value) for value in solvated_structure.box]
    )
    solvated_structure.box = list(authoritative_box["six"])
    if solvated_structure.box is None:
        raise TopologyExportError(
            "The solvated structure still carries no periodic box after the "
            "box was assigned explicitly. cpptraj needs the box to image the "
            "trajectory, and without it the peptide could be left in a "
            "neighbouring periodic image of the receptor."
        )
    assigned_box = mmgbsa_cost.box_lengths_and_angles(
        _six_to_vectors_nanometres(solvated_structure.box)
    )
    assignment_check = mmgbsa_cost.boxes_agree(authoritative_box, assigned_box)
    if not assignment_check["agree"]:
        raise TopologyExportError(
            "The box read back from the solvated structure is not the box that "
            f"was assigned to it: {assignment_check}."
        )
    box_record["assignment"] = {
        "box_from_load_topology": box_before_assignment,
        "assigned_six": list(solvated_structure.box),
        "read_back_agrees": assignment_check,
        "why": (
            "parmed.openmm.load_topology returned no box for this system, so "
            "the verified box is assigned explicitly and read back. The "
            "assignment is in Angstroms and degrees, which is what "
            "Structure.box carries; the sources are in nanometres."
        ),
    }

    dry_structure = parmed.openmm.load_topology(
        dry_topology, system=dry_system, xyz=dry_pdb.positions
    )
    receptor_structure = dry_structure[receptor_indices]
    peptide_structure = dry_structure[peptide_indices]

    # The three dry topologies must carry no periodic box. `complex_hydrogens.pdb`
    # may have been written with a CRYST1 record, and a prmtop flagged periodic
    # is refused by MMPBSA.py for a Generalised Born calculation: GB is a
    # continuum model with no box, and a box would also reintroduce the minimum
    # image convention into a calculation that has no cutoff. The solvated
    # topology keeps its box, because cpptraj needs it to image the trajectory.
    dropped_boxes = {}
    for role, structure in (
        ("complex_dry", dry_structure),
        ("receptor_dry", receptor_structure),
        ("peptide_dry", peptide_structure),
    ):
        dropped_boxes[role] = (
            None if structure.box is None
            else [round(float(value), 4) for value in structure.box]
        )
        structure.box = None
    conversion_seconds = time.perf_counter() - conversion_started

    for role, structure, expected in (
        ("receptor", receptor_structure, len(receptor_indices)),
        ("peptide", peptide_structure, len(peptide_indices)),
    ):
        if len(structure.atoms) != expected:
            raise TopologyExportError(
                f"The {role} subset holds {len(structure.atoms)} atoms, not "
                f"the {expected} its chain has. ParmEd's selection did not "
                "return the atoms it was given."
            )

    # No covalent bond may cross the receptor-peptide boundary: if one did, the
    # subsets would each be missing a bonded term and the complex would not be
    # the sum of its parts.
    crossing = [
        (bond.atom1.idx, bond.atom2.idx)
        for bond in dry_structure.bonds
        if (bond.atom1.idx in set(receptor_indices))
        != (bond.atom2.idx in set(receptor_indices))
    ]
    if crossing:
        raise TopologyExportError(
            f"{len(crossing)} covalent bonds cross the receptor-peptide "
            f"boundary, the first being {crossing[0]}. The complex cannot be "
            "partitioned into two independent molecules."
        )

    written = {
        "complex_solvated": write_parm(
            solvated_structure, out_dir / "complex_solvated.prmtop",
            args.radius_set, expected_box=authoritative_box,
        ),
        "complex_dry": write_parm(
            dry_structure, out_dir / "complex_dry.prmtop", args.radius_set
        ),
        "receptor_dry": write_parm(
            receptor_structure, out_dir / "receptor_dry.prmtop", args.radius_set
        ),
        "peptide_dry": write_parm(
            peptide_structure, out_dir / "peptide_dry.prmtop", args.radius_set
        ),
    }
    inpcrd_path = out_dir / "complex_dry.inpcrd"
    dry_structure.save(str(inpcrd_path), format="rst7", overwrite=False)
    written["complex_dry_coordinates"] = {
        "path": str(inpcrd_path),
        "sha256": md_complex_checks.file_sha256(inpcrd_path),
        "purpose": (
            "A reference coordinate set for the dry complex. MM/GBSA reads "
            "coordinates from the trajectory, not from here; this exists so "
            "the topology can be inspected and visualised on its own."
        ),
    }
    # The dry complex as a PDB, written from the same ParmEd structure the
    # prmtop was written from. The cost stage compares the processed
    # trajectory's first frame against this, atom name by atom name, which is
    # how it establishes that the stripped trajectory holds the atoms the
    # energies will be evaluated with. A trajectory reader is not needed for
    # that comparison, so it can be checked with the standard library alone.
    reference_pdb_path = out_dir / "complex_dry.pdb"
    dry_structure.save(str(reference_pdb_path), format="pdb", overwrite=False)
    written["complex_dry_reference_pdb"] = {
        "path": str(reference_pdb_path),
        "sha256": md_complex_checks.file_sha256(reference_pdb_path),
        "atoms": len(mmgbsa_cost.count_pdb_atom_records(reference_pdb_path)),
        "purpose": (
            "The atom identity and ordering of complex_dry.prmtop, in a form "
            "the cost stage can compare the processed trajectory against "
            "without a trajectory reader."
        ),
    }

    # ---- validation ----------------------------------------------------------
    validation_started = time.perf_counter()
    dry_round_trip_system, dry_parm = round_trip_system(
        out_dir / "complex_dry.prmtop"
    )
    receptor_system, receptor_parm = round_trip_system(
        out_dir / "receptor_dry.prmtop"
    )
    peptide_system, peptide_parm = round_trip_system(
        out_dir / "peptide_dry.prmtop"
    )

    dry_nonbonded = nonbonded_force(dry_system)
    validation: Dict[str, object] = {
        "dry_complex_atom_identity": compare_signatures(
            atom_signature(dry_topology), parm_atom_signature(dry_parm)
        ),
        "dry_complex_particle_parameters": compare_particle_parameters(
            dry_nonbonded, nonbonded_force(dry_round_trip_system)
        ),
        "dry_complex_exceptions": compare_exceptions(
            dry_nonbonded, nonbonded_force(dry_round_trip_system)
        ),
        "receptor_matches_complex_atoms": compare_signatures(
            atom_signature(dry_topology)[: len(receptor_indices)],
            parm_atom_signature(receptor_parm),
        ),
        "receptor_matches_complex_parameters": compare_particle_parameters(
            dry_nonbonded, nonbonded_force(receptor_system), offset=0
        ),
        "peptide_matches_complex_atoms": compare_signatures(
            atom_signature(dry_topology)[len(receptor_indices):],
            parm_atom_signature(peptide_parm),
        ),
        "peptide_matches_complex_parameters": compare_particle_parameters(
            dry_nonbonded, nonbonded_force(peptide_system),
            offset=len(receptor_indices),
        ),
        "bonded_term_counts": {
            "openmm_export_system": force_term_counts(dry_system),
            "prmtop_round_trip": force_term_counts(dry_round_trip_system),
        },
        "charges": {
            "openmm_dry_complex_elementary": total_charge(dry_system),
            "prmtop_dry_complex_elementary": total_charge(
                dry_round_trip_system
            ),
            "prmtop_receptor_elementary": total_charge(receptor_system),
            "prmtop_peptide_elementary": total_charge(peptide_system),
            "tolerance_elementary": CHARGE_TOLERANCE,
        },
    }
    charges = validation["charges"]
    charges["receptor_plus_peptide_elementary"] = (
        charges["prmtop_receptor_elementary"]
        + charges["prmtop_peptide_elementary"]
    )
    charges["complex_minus_parts_elementary"] = (
        charges["prmtop_dry_complex_elementary"]
        - charges["receptor_plus_peptide_elementary"]
    )
    charges["agree"] = (
        abs(charges["openmm_dry_complex_elementary"]
            - charges["prmtop_dry_complex_elementary"]) <= CHARGE_TOLERANCE
        and abs(charges["complex_minus_parts_elementary"]) <= CHARGE_TOLERANCE
    )

    counts = validation["bonded_term_counts"]
    counts["agree"] = all(
        counts["openmm_export_system"].get(key)
        == counts["prmtop_round_trip"].get(key)
        for key in ("particles", "harmonic_bonds", "harmonic_angles")
    )
    counts["torsion_note"] = (
        "Proper and improper torsions are counted together by OpenMM's "
        "PeriodicTorsionForce and separately by AMBER, and AMBER splits a "
        "multi-term dihedral across entries, so the torsion counts are "
        "recorded for inspection and are not required to be equal. The "
        "exception comparison is what tests the torsions' 1-4 consequences."
    )

    failures: List[str] = []
    for name in (
        "dry_complex_atom_identity",
        "dry_complex_particle_parameters",
        "dry_complex_exceptions",
        "receptor_matches_complex_atoms",
        "receptor_matches_complex_parameters",
        "peptide_matches_complex_atoms",
        "peptide_matches_complex_parameters",
    ):
        if not validation[name]["agree"]:
            failures.append(f"{name} did not agree: {validation[name]}")
    if not charges["agree"]:
        failures.append(f"charges did not agree: {charges}")
    if not counts["agree"]:
        failures.append(f"bonded term counts did not agree: {counts}")
    for role, record in written.items():
        scale = record.get("scale_factors")
        if scale is not None and not scale["agree"]:
            failures.append(
                f"{role} prmtop carries 1-4 scale factors that are not "
                f"ff14SB's: {scale}"
            )
    validation_seconds = time.perf_counter() - validation_started

    partition = manifest.get("mmgbsa_partition", {})
    receptor_residues = sum(
        1 for chain in dry_topology.chains() if chain.id == args.protein_chain
        for residue in chain.residues()
    )
    peptide_residues = sum(
        1 for chain in dry_topology.chains() if chain.id == args.peptide_chain
        for residue in chain.residues()
    )
    # One-based residue masks over the *dry* complex, whose residues are the
    # receptor's followed by the peptide's. The preparation stage recorded a
    # zero-based atom partition over the solvated topology; these masks are
    # derived from the exported topology itself so the two cannot drift.
    masks = {
        "receptor": mmgbsa_cost.residue_range_mask(1, receptor_residues),
        "peptide": mmgbsa_cost.residue_range_mask(
            receptor_residues + 1, receptor_residues + peptide_residues
        ),
        "solvent_strip": mmgbsa_cost.solvent_strip_mask(),
        "note": (
            "One-based and inclusive, as cpptraj and AMBER masks are. The "
            "receptor and peptide masks index the dry complex; the strip mask "
            "is applied to the solvated topology."
        ),
    }

    elapsed = time.perf_counter() - started
    repository_root = Path(__file__).resolve().parent.parent
    record: Dict[str, object] = {
        "schema": SCHEMA,
        "exported_utc": datetime.now(timezone.utc).isoformat(),
        "git": md_complex_checks.git_revision(repository_root),
        "design_id": manifest.get("design_id"),
        "designed_sequence": manifest.get("designed_sequence"),
        "inputs": {
            "system_dir": str(args.system_dir),
            "preparation_manifest_sha256": prepared["manifest_sha256"],
            "sha256": prepared["input_sha256"],
        },
        "code": {
            "script_sha256": md_complex_checks.file_sha256(Path(__file__)),
            "mmgbsa_cost_sha256": md_complex_checks.file_sha256(
                Path(mmgbsa_cost.__file__)
            ),
        },
        "software": {
            "openmm": openmm.version.version,
            "parmed": parmed.__version__,
            "platform_machine": platform_module.platform(),
            **md_complex_checks.software_versions(),
        },
        "force_field": {
            "protein_and_peptide": PROTEIN_FORCE_FIELD,
            "water": WATER_FORCE_FIELD,
            "route": (
                "The OpenMM force-field assignment, re-derived on the same "
                "topology with constraints=None and rigidWater=False and "
                "exported through ParmEd. No second parameterisation was made "
                "and tleap was not used."
            ),
            "constraint_substitution": {
                "benchmark_system": benchmark_counts,
                "export_system": export_counts,
                "benchmark_hydrogen_terms": constrained_hydrogens,
                "export_hydrogen_terms": exported_hydrogens,
                "why": (
                    "The benchmark system holds the bonds to hydrogen as "
                    "constraints and therefore carries no force constant or "
                    "equilibrium length for them. A prmtop written from it "
                    "would be missing every X-H bond parameter, so the "
                    "parameters were re-derived unconstrained instead."
                ),
            },
            "total_charge_elementary": {
                "benchmark_system": benchmark_charge,
                "export_system": export_charge,
                "tolerance": CHARGE_TOLERANCE,
            },
        },
        "gb_model": gb_model,
        "partition": {
            "receptor_chain": args.protein_chain,
            "peptide_chain": args.peptide_chain,
            "receptor_atoms": len(receptor_indices),
            "peptide_atoms": len(peptide_indices),
            "receptor_residues": receptor_residues,
            "peptide_residues": peptide_residues,
            "dry_complex_atoms": dry_atoms,
            "solvated_atoms": solvated_topology.getNumAtoms(),
            "preparation_stage_partition": partition,
            "masks": masks,
            "solute_correspondence": solute_correspondence,
            "bonds_crossing_the_boundary": len(crossing),
            "periodic_box_dropped_from_dry_topologies": dropped_boxes,
            "periodic_box": box_record,
            "periodic_box_note": (
                "The dry topologies are written without a periodic box. "
                "MMPBSA.py refuses a periodic prmtop for a Generalised Born "
                "calculation, and GB is a continuum model with no box. Any "
                "box these structures inherited from the input PDB is "
                "recorded above and was removed. The solvated topology keeps "
                "its box, which cpptraj needs to image the trajectory."
            ),
        },
        "outputs": written,
        "validation": validation,
        "stage_seconds": {
            "dry_system_creation": dry_system_seconds,
            "solvated_system_creation": solvated_system_seconds,
            "parmed_conversion": conversion_seconds,
            "validation": validation_seconds,
            "topology_preparation_total": elapsed,
        },
        "failures": failures,
        "validated": not failures,
        "interpretation": (
            "AMBER topologies carrying the force-field assignment OpenMM made, "
            "checked atom for atom against it. They establish that the system "
            "can be expressed in AMBER's format, not that any energy computed "
            "from them would mean anything."
        ),
    }

    record_path = out_dir / "topology_manifest.json"
    record_path.write_text(json.dumps(record, indent=2, default=str) + "\n")
    record["outputs"]["topology_manifest"] = str(record_path)

    if failures:
        alternative = out_dir / "tleap_alternative.txt"
        alternative.write_text(tleap_alternative_text(
            prepared["complex_hydrogens_pdb"], failures
        ))
        record["outputs"]["tleap_alternative"] = str(alternative)
    return record


def tleap_alternative_text(complex_pdb: Path, failures: Sequence[str]) -> str:
    """Propose, without running, a tleap route to the same topologies.

    Written only when the ParmEd conversion failed validation. It is a
    proposal for the project record, not a fallback: tleap is a second
    parameterisation, and a second parameterisation that has not been shown to
    agree with the first atom for atom is a different force-field assignment,
    whatever its atom types are called.
    """
    lines = [
        "PROPOSED tleap ALTERNATIVE -- NOT RUN, NOT AGREED",
        "=" * 52,
        "",
        "The ParmEd export of the OpenMM force-field assignment failed "
        "validation:",
        "",
    ]
    lines.extend(f"  - {failure}" for failure in failures)
    lines.extend([
        "",
        "The alternative is to build the AMBER topologies directly with tleap",
        "and then require them to agree with the OpenMM system atom for atom.",
        "That route avoids ParmEd's reconstruction of the nonbonded exceptions",
        "entirely, but it introduces a second parameterisation of the same",
        "complex, and the agreement it needs is exactly what failed above.",
        "It is therefore a decision for the project record and not a fallback.",
        "",
        "Proposed input, to be reviewed before anyone runs it:",
        "",
        "    source leaprc.protein.ff14SB",
        "    source leaprc.water.tip3p",
        f"    complex = loadpdb {complex_pdb}",
        "    # tleap assigns protonation from residue names, so every HID,",
        "    # HIE, HIP, CYX and terminal variant OpenMM chose must already be",
        "    # named in the PDB, or tleap will choose differently and silently.",
        "    set default PBRadii mbondi2",
        "    saveamberparm complex complex_dry.prmtop complex_dry.inpcrd",
        "    receptor = combine { complex.1 }   # replace with the real range",
        "    saveamberparm receptor receptor_dry.prmtop receptor_dry.inpcrd",
        "    quit",
        "",
        "Before this route could be used, the following must hold and must be",
        "checked, not assumed:",
        "",
        "  - every residue's protonation state in the written PDB is the state",
        "    OpenMM chose, by name, including both termini of both chains;",
        "  - the atom order tleap produces matches the OpenMM topology, which",
        "    it generally does not without reordering;",
        "  - the per-atom charges agree with the OpenMM system to the same",
        "    tolerance this stage applies;",
        "  - the disulfide perception agrees with OpenMM's.",
        "",
        "Until then the force-field assignment stands as OpenMM made it, and",
        "no MM/GBSA calculation should be run on either set of topologies.",
    ])
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--system-dir", type=Path, required=True,
        help="Directory written by prepare_md_peptide_system.py",
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--protein-chain", default="A")
    parser.add_argument("--peptide-chain", default="P")
    parser.add_argument(
        "--igb", type=int, default=mmgbsa_cost.DEFAULT_IGB,
        help="AMBER Generalised Born model (default 2, GB-OBC I)",
    )
    parser.add_argument(
        "--radius-set", default=mmgbsa_cost.DEFAULT_RADIUS_SET,
        help="Born radius set; must be the one the GB model was built with",
    )
    parser.add_argument(
        "--salt-concentration-molar", type=float, default=0.15,
        help="Analytic salt screening, matching the preparation stage",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        record = export(args)
    except TopologyExportError as error:
        print(f"topology export failed: {error}", file=sys.stderr)
        return 2

    print(json.dumps({
        "validated": record["validated"],
        "outputs": {
            key: value["path"] if isinstance(value, dict) else value
            for key, value in record["outputs"].items()
        },
        "topology_preparation_seconds": record["stage_seconds"][
            "topology_preparation_total"
        ],
        "failures": record["failures"],
    }, indent=2))
    return 1 if record["failures"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
