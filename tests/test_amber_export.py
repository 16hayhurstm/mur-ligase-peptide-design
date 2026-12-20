"""Tests for the AMBER topology export stage.

**These tests require the Epicac `murc-md` environment (OpenMM and ParmEd) and
skip without it.** `export_amber_topologies` imports both at module level, so
none of this can run on a machine with no MD environment; what can be tested
without one lives in `test_mmgbsa_cost.py`, which runs anywhere.

Nothing here parameterises the real complex, writes a real prmtop or runs
MM/GBSA. The tests cover the checks that would otherwise only be exercised by
the real run: the digest check binding an export to its prepared system, the
contiguity requirement on each chain, the detection of a 1-4 exception that
ParmEd reconstructed differently, the scale-factor check, and the refusal to
overwrite. Exporting the real topologies is an integration check on Epicac,
where the prepared system actually is, and is not attempted here.

Run on Epicac with:

    conda activate murc-md
    python -m unittest discover -s tests -t tests -p test_amber_export.py
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPOSITORY_ROOT / "python"))

try:
    import openmm
    from openmm import unit
    from openmm import app

    import export_amber_topologies as export
    import mmgbsa_cost

    MD_ENVIRONMENT = True
except ImportError:  # pragma: no cover - exercised wherever OpenMM is absent
    MD_ENVIRONMENT = False

SKIP_REASON = (
    "requires the Epicac murc-md environment (OpenMM and ParmEd); not "
    "available here"
)


def two_chain_topology(peptide_first: bool = False) -> "app.Topology":
    """Build a two-chain topology of three and two atoms.

    Small enough that the expected atom indices are countable by hand:
    chain A holds atoms 0, 1, 2 and chain P holds atoms 3, 4, unless the order
    is reversed.
    """
    topology = app.Topology()
    hydrogen = app.element.hydrogen
    carbon = app.element.carbon

    def add(chain_id: str, atoms: int):
        chain = topology.addChain(id=chain_id)
        residue = topology.addResidue("ALA", chain)
        for index in range(atoms):
            topology.addAtom(
                f"C{index}" if index == 0 else f"H{index}",
                carbon if index == 0 else hydrogen,
                residue,
            )

    if peptide_first:
        add("P", 2)
        add("A", 3)
    else:
        add("A", 3)
        add("P", 2)
    return topology


def _box_vector(components):
    """One periodic box vector as OpenMM carries it: a Vec3 with a unit."""
    return openmm.Vec3(*components) * unit.nanometer


def split_chain_topology() -> "app.Topology":
    """Build a topology whose chain A is interrupted by chain P.

    Atom order A, P, A: chain A then occupies indices 0 and 2, which is not a
    contiguous range and cannot be written as one AMBER mask.
    """
    topology = app.Topology()
    carbon = app.element.carbon
    for chain_id in ("A", "P", "A"):
        chain = topology.addChain(id=chain_id)
        residue = topology.addResidue("ALA", chain)
        topology.addAtom("CA", carbon, residue)
    return topology


def nonbonded_system(
    charges, exceptions=(), constraints=(), bonds=(),
    sigmas=None, epsilons=None,
) -> "openmm.System":
    """Build a minimal system with a NonbondedForce and optional bonded terms.

    `charges` gives one charge per particle, in elementary charge; sigma and
    epsilon are fixed, so any difference a test sees in those comes from what
    the test changed. `exceptions` are (i, j, chargeProd, sigma, epsilon).

    **The returned System must be kept alive for as long as any force taken
    out of it is used.** `System.addForce` hands ownership of the force to the
    C++ System, which deletes it when the System is collected; a force held
    past that point is a dangling pointer that reads as whatever now occupies
    the memory. Use `nonbonded_pair`, which returns both, rather than calling
    `export.nonbonded_force` on a System this function returned into a
    temporary.
    """
    system = openmm.System()
    force = openmm.NonbondedForce()
    for index, charge in enumerate(charges):
        system.addParticle(1.0 * unit.dalton)
        force.addParticle(
            charge,
            0.3 if sigmas is None else sigmas[index],
            0.5 if epsilons is None else epsilons[index],
        )
    for first, second, charge_product, sigma, epsilon in exceptions:
        force.addException(first, second, charge_product, sigma, epsilon)
    system.addForce(force)
    if bonds:
        bond_force = openmm.HarmonicBondForce()
        for first, second in bonds:
            bond_force.addBond(first, second, 0.1, 1000.0)
        system.addForce(bond_force)
    for first, second in constraints:
        system.addConstraint(first, second, 0.1)
    return system


def nonbonded_pair(
    charges, exceptions=(), constraints=(), bonds=(),
    sigmas=None, epsilons=None,
):
    """Return (system, its NonbondedForce), so the caller holds both.

    Binding the System to a name in the test body is what keeps the force
    valid. This helper exists so that cannot be forgotten: a test that holds
    only the force compares freed memory, and freed memory tends to be
    reoccupied by the next force allocated -- so two deliberately different
    forces read as identical and a negative control silently passes.
    """
    system = nonbonded_system(
        charges, exceptions, constraints, bonds, sigmas, epsilons
    )
    return system, export.nonbonded_force(system)


@unittest.skipUnless(MD_ENVIRONMENT, SKIP_REASON)
class ChainPartitionTests(unittest.TestCase):
    """The receptor and the peptide must each be one contiguous atom range."""

    def test_each_chain_reports_its_own_atom_indices(self):
        topology = two_chain_topology()
        self.assertEqual(
            export.chain_atom_indices(topology, "A", "receptor"), [0, 1, 2]
        )
        self.assertEqual(
            export.chain_atom_indices(topology, "P", "peptide"), [3, 4]
        )

    def test_a_non_contiguous_chain_is_refused(self):
        # A non-contiguous solute cannot be expressed as a single AMBER mask,
        # so the partition the whole stage depends on would not exist.
        with self.assertRaises(export.TopologyExportError) as caught:
            export.chain_atom_indices(split_chain_topology(), "A", "receptor")
        self.assertIn("contiguous", str(caught.exception))

    def test_an_absent_chain_is_refused(self):
        with self.assertRaises(export.TopologyExportError) as caught:
            export.chain_atom_indices(two_chain_topology(), "Q", "peptide")
        self.assertIn("No atoms found", str(caught.exception))


@unittest.skipUnless(MD_ENVIRONMENT, SKIP_REASON)
class ConstrainedHydrogenTests(unittest.TestCase):
    """The omission this stage exists to address must be visible, not assumed."""

    def test_a_constrained_system_carries_no_bonded_term_for_its_x_h_bonds(self):
        # Atom 0 is carbon, atoms 1 and 2 are hydrogen. With both X-H bonds
        # held as constraints there is no HarmonicBondForce term for either,
        # which is exactly why a prmtop written from such a system would be
        # missing every X-H bond parameter.
        topology = two_chain_topology()
        system = nonbonded_system(
            charges=[0.0] * 5, constraints=[(0, 1), (0, 2)]
        )
        counted = export.hydrogen_bond_terms(system, topology)
        self.assertEqual(counted["bonds_to_hydrogen_as_bonded_terms"], 0)
        self.assertEqual(counted["bonds_to_hydrogen_as_constraints"], 2)

    def test_an_unconstrained_system_carries_them_as_bonded_terms(self):
        topology = two_chain_topology()
        system = nonbonded_system(charges=[0.0] * 5, bonds=[(0, 1), (0, 2)])
        counted = export.hydrogen_bond_terms(system, topology)
        self.assertEqual(counted["bonds_to_hydrogen_as_bonded_terms"], 2)
        self.assertEqual(counted["bonds_to_hydrogen_as_constraints"], 0)

    def test_hydrogens_are_counted_by_element_not_by_name(self):
        topology = two_chain_topology()
        counted = export.hydrogen_bond_terms(
            nonbonded_system(charges=[0.0] * 5), topology
        )
        # Three of the five atoms are hydrogen: index 0 of each chain is
        # carbon, so chain A contributes two and chain P one.
        self.assertEqual(counted["hydrogen_atoms"], 3)


@unittest.skipUnless(MD_ENVIRONMENT, SKIP_REASON)
class ParticleParameterTests(unittest.TestCase):
    """Per-atom charges and Lennard-Jones parameters, compared atom by atom.

    Each test binds both Systems to names that live until the comparison has
    been made; see `nonbonded_pair`.
    """

    def test_identical_forces_agree(self):
        reference_system, reference = nonbonded_pair([0.1, -0.2, 0.3])
        candidate_system, candidate = nonbonded_pair([0.1, -0.2, 0.3])
        comparison = export.compare_particle_parameters(reference, candidate)
        self.assertTrue(comparison["agree"])
        self.assertEqual(comparison["atoms_compared"], 3)
        self.assertEqual(reference_system.getNumParticles(), 3)
        self.assertEqual(candidate_system.getNumParticles(), 3)

    def test_compensating_charge_errors_are_still_caught(self):
        # The two systems have the same total charge, so a comparison made on
        # the total alone would pass. Atom 0 is 0.1 too high and atom 1 is 0.1
        # too low.
        reference_system, reference = nonbonded_pair([0.1, -0.2, 0.3])
        candidate_system, candidate = nonbonded_pair([0.2, -0.3, 0.3])
        comparison = export.compare_particle_parameters(reference, candidate)
        self.assertFalse(comparison["agree"])
        self.assertEqual(comparison["mismatched_atoms"], 2)
        self.assertAlmostEqual(
            comparison["maximum_charge_difference_elementary"], 0.1, places=7
        )
        # The two forces must still be distinct objects reading distinct data:
        # if the reference had been freed and reoccupied by the candidate, the
        # charges above would read identically and this negative control would
        # pass by agreeing with itself.
        self.assertNotEqual(
            reference.getParticleParameters(0)[0],
            candidate.getParticleParameters(0)[0],
        )
        self.assertEqual(reference_system.getNumParticles(), 3)
        self.assertEqual(candidate_system.getNumParticles(), 3)

    def test_a_subset_is_compared_at_its_offset_in_the_complex(self):
        # The peptide's atom 0 is the complex's atom 1, so the subset agrees
        # only when the offset is applied.
        reference_system, reference = nonbonded_pair([0.1, -0.2, 0.3])
        subset_system, subset = nonbonded_pair([-0.2, 0.3])
        self.assertEqual(reference.getNumParticles(), 3)
        self.assertEqual(subset.getNumParticles(), 2)
        self.assertTrue(
            export.compare_particle_parameters(reference, subset, offset=1)[
                "agree"
            ]
        )
        self.assertFalse(
            export.compare_particle_parameters(reference, subset, offset=0)[
                "agree"
            ]
        )
        self.assertEqual(reference_system.getNumParticles(), 3)
        self.assertEqual(subset_system.getNumParticles(), 2)


@unittest.skipUnless(MD_ENVIRONMENT, SKIP_REASON)
class ParticleParameterBoundsTests(unittest.TestCase):
    """The index arithmetic is validated before any parameter is read.

    Without this, an offset past the end of the reference surfaces as OpenMM's
    own out-of-range assertion from inside the comparison loop, naming a line
    of NonbondedForce.cpp rather than the mismatch that caused it.
    """

    def test_a_subset_running_past_the_reference_is_refused(self):
        # Two particles at offset 1 need three; the reference has two.
        reference_system, reference = nonbonded_pair([0.1, 0.2])
        subset_system, subset = nonbonded_pair([0.1, 0.2])
        with self.assertRaises(export.TopologyExportError) as caught:
            export.compare_particle_parameters(reference, subset, offset=1)
        self.assertIn("runs past the end", str(caught.exception))
        self.assertIn("would need 3", str(caught.exception))

    def test_the_largest_offset_that_still_fits_is_accepted(self):
        # Boundary: a 2-particle subset at offset 1 of a 3-particle reference
        # needs exactly 3, which fits.
        reference_system, reference = nonbonded_pair([0.1, 0.2, 0.3])
        subset_system, subset = nonbonded_pair([0.2, 0.3])
        comparison = export.compare_particle_parameters(
            reference, subset, offset=1
        )
        self.assertTrue(comparison["agree"])

    def test_a_negative_offset_is_refused(self):
        reference_system, reference = nonbonded_pair([0.1, 0.2])
        subset_system, subset = nonbonded_pair([0.1])
        with self.assertRaises(export.TopologyExportError) as caught:
            export.compare_particle_parameters(reference, subset, offset=-1)
        self.assertIn("negative atom offset", str(caught.exception))

    def test_an_empty_force_is_refused_rather_than_reported_as_agreeing(self):
        # A comparison of nothing against nothing would report agreement,
        # which is the most misleading answer available.
        reference_system, reference = nonbonded_pair([0.1, 0.2])
        empty_system = openmm.System()
        empty_force = openmm.NonbondedForce()
        empty_system.addForce(empty_force)
        with self.assertRaises(export.TopologyExportError) as caught:
            export.compare_particle_parameters(reference, empty_force)
        self.assertIn("no particles", str(caught.exception))


@unittest.skipUnless(MD_ENVIRONMENT, SKIP_REASON)
class ForceOwnershipTests(unittest.TestCase):
    """A force must describe the system it was taken from.

    `System.addForce` transfers ownership to the C++ System, so a force
    outliving its System points at freed memory and reads as whatever now
    occupies it. That cannot be provoked deterministically -- it is undefined
    behaviour -- so what is tested here is the guard that catches its
    signature: a particle count that disagrees with the system's.
    """

    def test_a_force_describing_a_different_number_of_particles_is_refused(self):
        system = openmm.System()
        force = openmm.NonbondedForce()
        for _ in range(3):
            system.addParticle(1.0 * unit.dalton)
        force.addParticle(0.1, 0.3, 0.5)  # one particle, not three
        system.addForce(force)
        with self.assertRaises(export.TopologyExportError) as caught:
            export.nonbonded_force(system)
        message = str(caught.exception)
        self.assertIn("1 particles but its System has 3", message)
        self.assertIn("garbage-collected", message)

    def test_a_consistent_force_is_returned(self):
        system, force = nonbonded_pair([0.1, 0.2, 0.3])
        self.assertEqual(force.getNumParticles(), system.getNumParticles())

    def test_a_system_with_no_nonbonded_force_is_refused(self):
        system = openmm.System()
        system.addParticle(1.0 * unit.dalton)
        with self.assertRaises(export.TopologyExportError) as caught:
            export.nonbonded_force(system)
        self.assertIn("no NonbondedForce", str(caught.exception))


@unittest.skipUnless(MD_ENVIRONMENT, SKIP_REASON)
class ExceptionComparisonTests(unittest.TestCase):
    """The 1-4 reconstruction that the project record flagged as unresolved.

    Each test binds both Systems to names that live until the comparison has
    been made; see `nonbonded_pair`.
    """

    def scaled(self, charge_product=0.1):
        # One scaled 1-4 pair, carrying a nonzero charge product and epsilon,
        # and one pure exclusion carrying zeros. Returns (system, force): the
        # caller must hold the system.
        return nonbonded_pair(
            [0.1, -0.2, 0.3, 0.4],
            exceptions=[
                (0, 3, charge_product, 0.3, 0.25),
                (0, 1, 0.0, 0.3, 0.0),
            ],
        )

    def test_an_identical_reconstruction_agrees(self):
        reference_system, reference = self.scaled()
        candidate_system, candidate = self.scaled()
        comparison = export.compare_exceptions(reference, candidate)
        self.assertTrue(comparison["agree"])
        self.assertEqual(comparison["scaled_one_four_pairs"], 1)
        self.assertEqual(comparison["pure_exclusion_pairs"], 1)

    def test_a_different_one_four_scale_factor_is_caught(self):
        # 0.1 against 0.0833: the difference a 1.2 divisor applied twice, or
        # not at all, would produce. The counts are identical, so only a
        # parameter comparison catches it.
        reference_system, reference = self.scaled(0.1)
        candidate_system, candidate = self.scaled(0.0833)
        # Both forces must read their own data: if one had been freed and its
        # memory reoccupied by the other, the two charge products below would
        # be equal and this negative control would pass vacuously.
        self.assertNotEqual(
            reference.getExceptionParameters(0)[2],
            candidate.getExceptionParameters(0)[2],
        )
        comparison = export.compare_exceptions(reference, candidate)
        self.assertFalse(comparison["agree"])
        self.assertEqual(comparison["mismatched_pairs"], 1)
        self.assertEqual(comparison["candidate_exceptions"], 2)
        self.assertEqual(comparison["reference_exceptions"], 2)

    def test_scaled_pairs_are_counted_apart_from_pure_exclusions(self):
        # Lumping the two together could let a comparison pass while every
        # scaled 1-4 interaction was wrong, because the exclusions, which
        # carry zeros, always agree.
        reference_system, reference = self.scaled()
        candidate_system, candidate = self.scaled()
        comparison = export.compare_exceptions(reference, candidate)
        self.assertEqual(
            comparison["scaled_one_four_pairs"]
            + comparison["pure_exclusion_pairs"],
            comparison["shared_pairs"],
        )

    def test_a_missing_pair_is_reported_on_the_side_it_is_missing_from(self):
        reference_system, reference = self.scaled()
        candidate_system, candidate = nonbonded_pair(
            [0.1, -0.2, 0.3, 0.4],
            exceptions=[(0, 3, 0.1, 0.3, 0.25)],
        )
        self.assertEqual(reference.getNumExceptions(), 2)
        self.assertEqual(candidate.getNumExceptions(), 1)
        comparison = export.compare_exceptions(reference, candidate)
        self.assertFalse(comparison["agree"])
        self.assertEqual(comparison["pairs_only_in_openmm_system"], 1)
        self.assertEqual(comparison["pairs_only_in_prmtop"], 0)
        self.assertEqual(
            comparison["first_pairs_only_in_openmm_system"], [[0, 1]]
        )

    def test_the_pair_order_does_not_decide_whether_pairs_match(self):
        # OpenMM may store an exception as (i, j) or (j, i); the comparison is
        # by unordered pair, or identical exceptions would appear to differ.
        reference_system, reference = nonbonded_pair(
            [0.1, 0.2], exceptions=[(0, 1, 0.1, 0.3, 0.25)]
        )
        candidate_system, candidate = nonbonded_pair(
            [0.1, 0.2], exceptions=[(1, 0, 0.1, 0.3, 0.25)]
        )
        self.assertTrue(export.compare_exceptions(reference, candidate)["agree"])

    def test_two_empty_exception_lists_are_refused_not_called_agreement(self):
        # Every molecule in this system has 1-4 pairs. Two empty lists mean
        # there is nothing to compare, and reporting that as agreement is how
        # a broken fixture passes a 1-4 check.
        reference_system, reference = nonbonded_pair([0.1, 0.2])
        candidate_system, candidate = nonbonded_pair([0.1, 0.2])
        with self.assertRaises(export.TopologyExportError) as caught:
            export.compare_exceptions(reference, candidate)
        self.assertIn("any nonbonded exception", str(caught.exception))


@unittest.skipUnless(MD_ENVIRONMENT, SKIP_REASON)
class PeriodicBoxRecordTests(unittest.TestCase):
    """The periodic box, read from three records and required to agree.

    The box is the one quantity in this export that cannot be checked against
    the atoms: a wrong box produces no mismatch anywhere else, and cpptraj
    would image the trajectory against it without complaint. So it is read from
    the solvated PDB's CRYST1 record, the serialised benchmark system and the
    system re-derived here, and all three must agree.

    The real system's box is 8.675072919400069 nm per axis in the serialised
    system and 86.751 A in CRYST1 -- the same box at the PDB format's three
    decimals -- and both appear here.
    """

    FULL_PRECISION_NM = 8.675072919400069
    CRYST1_NM = 8.6751

    def vectors(self, edge_nanometres):
        return [
            _box_vector([edge_nanometres, 0.0, 0.0]),
            _box_vector([0.0, edge_nanometres, 0.0]),
            _box_vector([0.0, 0.0, edge_nanometres]),
        ]

    def topology_with_box(self, edge_nanometres):
        topology = two_chain_topology()
        topology.setPeriodicBoxVectors(self.vectors(edge_nanometres))
        return topology

    def system_with_box(self, edge_nanometres):
        system = nonbonded_system([0.1, -0.2, 0.3, 0.1, 0.2])
        system.setDefaultPeriodicBoxVectors(*self.vectors(edge_nanometres))
        return system

    def test_three_agreeing_records_give_the_full_precision_box(self):
        record = export.periodic_box_record(
            solvated_pdb_topology=self.topology_with_box(self.CRYST1_NM),
            benchmark_system=self.system_with_box(self.FULL_PRECISION_NM),
            export_system=self.system_with_box(self.FULL_PRECISION_NM),
        )
        self.assertEqual(record["authoritative_source"], "benchmark_system_xml")
        for length in record["authoritative"]["lengths_angstrom"]:
            self.assertAlmostEqual(length, 86.75072919400069, places=9)
        self.assertEqual(len(record["sources"]), 3)

    def test_the_rounded_cryst1_box_is_accepted_as_the_same_box(self):
        # 86.751 against 86.75072919400069: PDB's three-decimal rounding, not a
        # different box. Requiring an exact match here would fail every export.
        record = export.periodic_box_record(
            solvated_pdb_topology=self.topology_with_box(self.CRYST1_NM),
            benchmark_system=self.system_with_box(self.FULL_PRECISION_NM),
            export_system=self.system_with_box(self.FULL_PRECISION_NM),
        )
        comparison = record["comparisons"]["solvated_pdb_topology"]
        self.assertTrue(comparison["agree"])
        self.assertGreater(comparison["maximum_length_difference_angstrom"], 0)
        self.assertLess(
            comparison["maximum_length_difference_angstrom"], 0.001
        )

    def test_a_missing_box_on_the_topology_is_refused_by_name(self):
        topology = two_chain_topology()  # no box set
        with self.assertRaises(export.TopologyExportError) as caught:
            export.periodic_box_record(
                solvated_pdb_topology=topology,
                benchmark_system=self.system_with_box(self.FULL_PRECISION_NM),
                export_system=self.system_with_box(self.FULL_PRECISION_NM),
            )
        message = str(caught.exception)
        self.assertIn("No periodic box in", message)
        self.assertIn("solvated_pdb_topology", message)

    def test_a_missing_box_on_the_benchmark_system_is_refused(self):
        with self.assertRaises(export.TopologyExportError) as caught:
            export.periodic_box_record(
                solvated_pdb_topology=self.topology_with_box(self.CRYST1_NM),
                benchmark_system=nonbonded_system([0.1] * 5),
                export_system=self.system_with_box(self.FULL_PRECISION_NM),
            )
        self.assertIn("benchmark_system_xml", str(caught.exception))

    def test_a_missing_box_on_the_re_derived_system_is_refused(self):
        # This is the case that actually occurred: the system rebuilt with
        # nonbondedMethod=NoCutoff carrying no box.
        with self.assertRaises(export.TopologyExportError) as caught:
            export.periodic_box_record(
                solvated_pdb_topology=self.topology_with_box(self.CRYST1_NM),
                benchmark_system=self.system_with_box(self.FULL_PRECISION_NM),
                export_system=nonbonded_system([0.1] * 5),
            )
        self.assertIn("re_derived_export_system", str(caught.exception))

    def test_an_inconsistent_box_is_refused_rather_than_chosen_between(self):
        # 0.01 A apart is ten times PDB's resolution: two different boxes, and
        # nothing here can decide which describes the prepared system.
        with self.assertRaises(export.TopologyExportError) as caught:
            export.periodic_box_record(
                solvated_pdb_topology=self.topology_with_box(8.6761),
                benchmark_system=self.system_with_box(self.FULL_PRECISION_NM),
                export_system=self.system_with_box(self.FULL_PRECISION_NM),
            )
        message = str(caught.exception)
        self.assertIn("does not agree", message)
        self.assertIn("solvated_pdb_topology", message)

    def test_a_box_of_a_different_shape_is_refused(self):
        import math
        edge = self.FULL_PRECISION_NM
        skewed = [
            _box_vector([edge, 0.0, 0.0]),
            _box_vector([edge * math.cos(math.radians(70.0)),
                         edge * math.sin(math.radians(70.0)), 0.0]),
            _box_vector([0.0, 0.0, edge]),
        ]
        topology = two_chain_topology()
        topology.setPeriodicBoxVectors(skewed)
        with self.assertRaises(export.TopologyExportError) as caught:
            export.periodic_box_record(
                solvated_pdb_topology=topology,
                benchmark_system=self.system_with_box(edge),
                export_system=self.system_with_box(edge),
            )
        self.assertIn("does not agree", str(caught.exception))

    def test_the_record_says_the_box_is_a_starting_box(self):
        # The timed blocks ran under NPT, so no single box describes the whole
        # trajectory; the record must not imply otherwise.
        record = export.periodic_box_record(
            solvated_pdb_topology=self.topology_with_box(self.CRYST1_NM),
            benchmark_system=self.system_with_box(self.FULL_PRECISION_NM),
            export_system=self.system_with_box(self.FULL_PRECISION_NM),
        )
        self.assertIn("NPT", record["npt_note"])
        self.assertIn("per-frame", record["npt_note"])


@unittest.skipUnless(MD_ENVIRONMENT, SKIP_REASON)
class BoxRepresentationRoundTripTests(unittest.TestCase):
    """ParmEd's six box parameters back to vectors, for the read-back check."""

    def test_a_cubic_box_round_trips_through_the_six_parameters(self):
        original = mmgbsa_cost.box_lengths_and_angles([
            [8.675072919400069, 0.0, 0.0],
            [0.0, 8.675072919400069, 0.0],
            [0.0, 0.0, 8.675072919400069],
        ])
        recovered = mmgbsa_cost.box_lengths_and_angles(
            export._six_to_vectors_nanometres(original["six"])
        )
        self.assertTrue(mmgbsa_cost.boxes_agree(original, recovered)["agree"])
        self.assertAlmostEqual(
            mmgbsa_cost.boxes_agree(original, recovered)[
                "maximum_length_difference_angstrom"
            ],
            0.0, places=9,
        )

    def test_a_triclinic_box_round_trips_through_the_six_parameters(self):
        # The conversion must not assume right angles: a box that came back
        # orthogonal would image a triclinic trajectory wrongly. Starting from
        # the six parameters is the direct test, since that is the form ParmEd
        # stores and the form read back from a written prmtop.
        six = [80.0, 80.0, 80.0, 60.0, 70.0, 80.0]
        rebuilt = mmgbsa_cost.box_lengths_and_angles(
            export._six_to_vectors_nanometres(six)
        )
        for index, expected in enumerate(six[:3]):
            self.assertAlmostEqual(
                rebuilt["lengths_angstrom"][index], expected, places=6
            )
        for index, expected in enumerate(six[3:]):
            self.assertAlmostEqual(
                rebuilt["angles_degrees"][index], expected, places=6
            )

    def test_the_round_trip_does_not_quietly_orthogonalise_a_box(self):
        # A 60-degree box that came back at 90 degrees would still have the
        # right edge lengths, so only the angles catch it.
        rebuilt = mmgbsa_cost.box_lengths_and_angles(
            export._six_to_vectors_nanometres([80.0, 80.0, 80.0, 60.0, 60.0, 60.0])
        )
        for angle in rebuilt["angles_degrees"]:
            self.assertNotAlmostEqual(angle, 90.0, places=3)
            self.assertAlmostEqual(angle, 60.0, places=6)


class ScaleFactorStub:
    """A stand-in carrying only the prmtop fields the scale-factor check reads."""

    def __init__(self, scee, scnb):
        self.parm_data = {
            "SCEE_SCALE_FACTOR": scee,
            "SCNB_SCALE_FACTOR": scnb,
        }


@unittest.skipUnless(MD_ENVIRONMENT, SKIP_REASON)
class ScaleFactorTests(unittest.TestCase):
    """ff14SB's 1-4 scale factors, as the prmtop records them per dihedral."""

    def test_the_ff14sb_factors_agree(self):
        check = export.scale_factor_check(
            ScaleFactorStub([1.2, 1.2, 1.2], [2.0, 2.0])
        )
        self.assertTrue(check["agree"])

    def test_a_single_wrong_entry_among_many_is_caught(self):
        # AMBER stores a factor per dihedral type, so one wrong entry changes
        # no count and affects only the dihedrals that use it.
        check = export.scale_factor_check(
            ScaleFactorStub([1.2, 1.2, 1.0], [2.0, 2.0])
        )
        self.assertFalse(check["agree"])
        self.assertIn(1.0, check["distinct_scee"])

    def test_zero_entries_are_not_treated_as_wrong_factors(self):
        # AMBER writes a zero for a dihedral whose 1-4 pair is counted on
        # another term; it is not a scale factor and must not fail the check.
        check = export.scale_factor_check(
            ScaleFactorStub([1.2, 0.0, 1.2], [2.0, 0.0])
        )
        self.assertTrue(check["agree"])

    def test_a_wrong_van_der_waals_factor_is_caught(self):
        check = export.scale_factor_check(
            ScaleFactorStub([1.2], [1.0])
        )
        self.assertFalse(check["agree"])


@unittest.skipUnless(MD_ENVIRONMENT, SKIP_REASON)
class SignatureComparisonTests(unittest.TestCase):
    """Atom identity, which is where protonation state actually lives."""

    def signature(self, names, residue="HIS"):
        return [
            {"name": name, "element": "H" if name.startswith("H") else "C",
             "residue_name": residue, "residue_number": "1"}
            for name in names
        ]

    def test_identical_signatures_agree(self):
        signature = self.signature(["CA", "HD1"])
        self.assertTrue(
            export.compare_signatures(signature, list(signature))["agree"]
        )

    def test_a_different_histidine_tautomer_is_caught(self):
        # HID carries HD1 and HIE carries HE2. The residue is named HIS in
        # both, so the tautomer is only visible in the hydrogen names, which
        # is why names are compared and not merely counted.
        comparison = export.compare_signatures(
            self.signature(["CA", "HD1"]), self.signature(["CA", "HE2"])
        )
        self.assertFalse(comparison["agree"])
        self.assertEqual(comparison["mismatched_positions"], 1)

    def test_residue_numbers_are_not_compared(self):
        # A subset renumbers its residues from one, which is correct. Were
        # numbers compared, every receptor and peptide subset would fail.
        left = self.signature(["CA"])
        right = self.signature(["CA"])
        right[0]["residue_number"] = "464"
        self.assertTrue(export.compare_signatures(left, right)["agree"])

    def test_a_differing_atom_count_is_reported(self):
        comparison = export.compare_signatures(
            self.signature(["CA", "HD1"]), self.signature(["CA"])
        )
        self.assertFalse(comparison["agree"])
        self.assertFalse(comparison["counts_agree"])


@unittest.skipUnless(MD_ENVIRONMENT, SKIP_REASON)
class PreparationBindingTests(unittest.TestCase):
    """An export must be bound to the prepared system it came from."""

    def write_system_dir(self, directory: Path, tamper: bool = False) -> Path:
        system_dir = directory / "prepared"
        system_dir.mkdir()
        contents = {
            "complex_hydrogens.pdb": "ATOM      1  N   ALA A   1\n",
            "system_solvated.pdb": "ATOM      1  N   ALA A   1\n",
            "system.xml": "<System/>\n",
        }
        digests = {}
        for name, text in contents.items():
            path = system_dir / name
            path.write_text(text)
            digests[name] = __import__("hashlib").sha256(
                text.encode()
            ).hexdigest()
        if tamper:
            (system_dir / "system_solvated.pdb").write_text(
                "ATOM      1  N   GLY A   1\n"
            )
        (system_dir / "preparation_manifest.json").write_text(json.dumps({
            "outputs": {
                "complex_hydrogens_pdb_sha256": digests[
                    "complex_hydrogens.pdb"
                ],
                "system_solvated_pdb_sha256": digests["system_solvated.pdb"],
                "system_xml_sha256": digests["system.xml"],
            },
        }))
        return system_dir

    def test_matching_digests_are_accepted(self):
        with tempfile.TemporaryDirectory() as directory:
            system_dir = self.write_system_dir(Path(directory))
            prepared = export.load_preparation(system_dir)
        self.assertEqual(len(prepared["input_sha256"]), 3)

    def test_a_file_replaced_after_preparation_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            system_dir = self.write_system_dir(Path(directory), tamper=True)
            with self.assertRaises(export.TopologyExportError) as caught:
                export.load_preparation(system_dir)
        self.assertIn("not the prepared system", str(caught.exception))

    def test_a_directory_with_no_manifest_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(export.TopologyExportError) as caught:
                export.load_preparation(Path(directory))
        self.assertIn("preparation_manifest.json", str(caught.exception))


@unittest.skipUnless(MD_ENVIRONMENT, SKIP_REASON)
class OverwriteRefusalTests(unittest.TestCase):
    """An existing output directory may hold topologies a record refers to."""

    def test_the_export_refuses_an_existing_output_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            out_dir = Path(directory) / "already_here"
            out_dir.mkdir()
            args = export.build_parser().parse_args([
                "--system-dir", str(Path(directory) / "absent"),
                "--out-dir", str(out_dir),
            ])
            with self.assertRaises(export.TopologyExportError) as caught:
                export.export(args)
        self.assertIn("Refusing to write into", str(caught.exception))

    def test_the_refusal_precedes_reading_any_input(self):
        # The system directory above does not exist. The refusal must come
        # from the output check, or the guard would depend on the inputs
        # happening to be absent.
        with tempfile.TemporaryDirectory() as directory:
            out_dir = Path(directory) / "already_here"
            out_dir.mkdir()
            args = export.build_parser().parse_args([
                "--system-dir", str(Path(directory) / "absent"),
                "--out-dir", str(out_dir),
            ])
            with self.assertRaises(export.TopologyExportError) as caught:
                export.export(args)
        self.assertNotIn("preparation_manifest", str(caught.exception))


@unittest.skipUnless(MD_ENVIRONMENT, SKIP_REASON)
class TleapProposalTests(unittest.TestCase):
    """The alternative is written as a proposal, never run as a fallback."""

    def test_the_proposal_names_the_failures_it_responds_to(self):
        text = export.tleap_alternative_text(
            Path("complex_hydrogens.pdb"),
            ["dry_complex_exceptions did not agree"],
        )
        self.assertIn("dry_complex_exceptions did not agree", text)

    def test_the_proposal_is_marked_as_not_run_and_not_agreed(self):
        text = export.tleap_alternative_text(Path("c.pdb"), ["a failure"])
        self.assertIn("NOT RUN, NOT AGREED", text)
        self.assertIn("decision for the project record", text)

    def test_the_proposal_states_what_must_be_checked_before_it_is_used(self):
        text = export.tleap_alternative_text(Path("c.pdb"), ["a failure"])
        self.assertIn("protonation state", text)
        self.assertIn("atom order", text)
        self.assertIn("disulfide perception", text)
        self.assertIn("mbondi2", text)


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(MD_ENVIRONMENT, SKIP_REASON)
class ZeroLennardJonesSigmaTests(unittest.TestCase):
    """Sigma on an atom that has no Lennard-Jones interaction.

    ff14SB carries types whose well depth is zero -- the hydroxyl hydrogen
    among them. AMBER stores such a type with zero A and B coefficients, from
    which no radius can be recovered, so a prmtop round trip returns sigma as
    zero where OpenMM's force field carried a placeholder of 1 nm. No energy
    reads that sigma. These tests fix the boundary: a difference where the well
    depth is zero on *both* sides passes, and a difference anywhere else does
    not.
    """

    def test_a_sigma_difference_passes_only_where_both_well_depths_are_zero(
        self,
    ):
        reference_system, reference = nonbonded_pair(
            [0.1, -0.1], sigmas=[1.0, 0.3], epsilons=[0.0, 0.5],
        )
        candidate_system, candidate = nonbonded_pair(
            [0.1, -0.1], sigmas=[0.0, 0.3], epsilons=[0.0, 0.5],
        )
        self.assertIsNotNone(reference_system)
        self.assertIsNotNone(candidate_system)
        comparison = export.compare_particle_parameters(reference, candidate)
        self.assertTrue(comparison["agree"])
        self.assertEqual(comparison["atoms_with_no_lennard_jones_interaction"], 1)
        self.assertEqual(
            comparison["atoms_with_no_lennard_jones_and_differing_sigma"], 1
        )
        self.assertEqual(comparison["sigma_compared_on_atoms"], 1)
        # The difference is still on the record, under its own name.
        self.assertAlmostEqual(
            comparison["maximum_sigma_difference_any_atom_nanometres"], 1.0
        )
        self.assertAlmostEqual(
            comparison["maximum_sigma_difference_where_compared_nanometres"],
            0.0,
        )

    def test_a_sigma_difference_on_an_interacting_atom_still_fails(self):
        # The same difference, on an atom whose well depth is nonzero. This is
        # the case the exemption must not reach.
        reference_system, reference = nonbonded_pair(
            [0.1, -0.1], sigmas=[1.0, 0.3], epsilons=[0.5, 0.5],
        )
        candidate_system, candidate = nonbonded_pair(
            [0.1, -0.1], sigmas=[0.0, 0.3], epsilons=[0.5, 0.5],
        )
        self.assertIsNotNone(reference_system)
        self.assertIsNotNone(candidate_system)
        comparison = export.compare_particle_parameters(reference, candidate)
        self.assertFalse(comparison["agree"])
        self.assertEqual(comparison["mismatched_atoms"], 1)
        self.assertEqual(comparison["atoms_with_no_lennard_jones_interaction"], 0)
        self.assertFalse(
            comparison["first_mismatches"][0][
                "lennard_jones_absent_on_both_sides"
            ]
        )

    def test_a_well_depth_zero_on_one_side_only_is_not_exempt(self):
        # The decision is made from the absolute well depths on both sides. An
        # atom that lost its Lennard-Jones interaction in the conversion is a
        # genuine discrepancy, and its sigma is compared as well.
        reference_system, reference = nonbonded_pair(
            [0.1], sigmas=[1.0], epsilons=[0.5],
        )
        candidate_system, candidate = nonbonded_pair(
            [0.1], sigmas=[0.0], epsilons=[0.0],
        )
        self.assertIsNotNone(reference_system)
        self.assertIsNotNone(candidate_system)
        comparison = export.compare_particle_parameters(reference, candidate)
        self.assertFalse(comparison["agree"])
        self.assertEqual(comparison["atoms_with_no_lennard_jones_interaction"], 0)
        self.assertEqual(comparison["sigma_compared_on_atoms"], 1)
        mismatch = comparison["first_mismatches"][0]
        self.assertAlmostEqual(mismatch["reference_epsilon_kj_per_mol"], 0.5)
        self.assertAlmostEqual(mismatch["candidate_epsilon_kj_per_mol"], 0.0)

    def test_the_absolute_well_depths_are_recorded_not_only_the_difference(
        self,
    ):
        # Two equal well depths give a difference of zero whatever they are.
        # Only the absolute values distinguish "no interaction" from "an
        # interaction whose radius is wrong", so both are reported.
        reference_system, reference = nonbonded_pair(
            [0.1], sigmas=[1.0], epsilons=[0.5],
        )
        candidate_system, candidate = nonbonded_pair(
            [0.1], sigmas=[0.5], epsilons=[0.5],
        )
        self.assertIsNotNone(reference_system)
        self.assertIsNotNone(candidate_system)
        comparison = export.compare_particle_parameters(reference, candidate)
        self.assertFalse(comparison["agree"])
        mismatch = comparison["first_mismatches"][0]
        self.assertAlmostEqual(mismatch["epsilon"], 0.0)
        self.assertAlmostEqual(mismatch["reference_epsilon_kj_per_mol"], 0.5)
        self.assertAlmostEqual(mismatch["candidate_epsilon_kj_per_mol"], 0.5)

    def test_a_charge_error_on_a_zero_well_depth_atom_is_still_caught(self):
        # The exemption covers sigma and nothing else.
        reference_system, reference = nonbonded_pair(
            [0.1], sigmas=[1.0], epsilons=[0.0],
        )
        candidate_system, candidate = nonbonded_pair(
            [0.2], sigmas=[0.0], epsilons=[0.0],
        )
        self.assertIsNotNone(reference_system)
        self.assertIsNotNone(candidate_system)
        comparison = export.compare_particle_parameters(reference, candidate)
        self.assertFalse(comparison["agree"])
        self.assertAlmostEqual(
            comparison["maximum_charge_difference_elementary"], 0.1
        )


@unittest.skipUnless(MD_ENVIRONMENT, SKIP_REASON)
class MismatchCountTests(unittest.TestCase):
    """Counts are full counts; the example lists are what is truncated."""

    def test_the_atom_count_is_not_the_length_of_its_example_list(self):
        charges = [0.1] * 25
        reference_system, reference = nonbonded_pair(charges)
        candidate_system, candidate = nonbonded_pair([0.9] * 25)
        self.assertIsNotNone(reference_system)
        self.assertIsNotNone(candidate_system)
        comparison = export.compare_particle_parameters(
            reference, candidate, maximum_reported=10
        )
        self.assertEqual(comparison["mismatched_atoms"], 25)
        self.assertEqual(comparison["examples_shown"], 10)
        self.assertTrue(comparison["examples_truncated"])
        self.assertEqual(len(comparison["first_mismatches"]), 10)

    def test_an_untruncated_list_is_not_marked_truncated(self):
        reference_system, reference = nonbonded_pair([0.1, 0.1, 0.1])
        candidate_system, candidate = nonbonded_pair([0.9, 0.9, 0.1])
        self.assertIsNotNone(reference_system)
        self.assertIsNotNone(candidate_system)
        comparison = export.compare_particle_parameters(
            reference, candidate, maximum_reported=10
        )
        self.assertEqual(comparison["mismatched_atoms"], 2)
        self.assertEqual(comparison["examples_shown"], 2)
        self.assertFalse(comparison["examples_truncated"])

    def test_the_exception_count_is_not_the_length_of_its_example_list(self):
        pairs = [(0, index, 0.4, 0.3, 0.5) for index in range(1, 26)]
        altered = [(0, index, 0.9, 0.3, 0.5) for index in range(1, 26)]
        reference_system, reference = nonbonded_pair([0.1] * 26, pairs)
        candidate_system, candidate = nonbonded_pair([0.1] * 26, altered)
        self.assertIsNotNone(reference_system)
        self.assertIsNotNone(candidate_system)
        comparison = export.compare_exceptions(
            reference, candidate, maximum_reported=10
        )
        self.assertEqual(comparison["mismatched_pairs"], 25)
        self.assertEqual(comparison["examples_shown"], 10)
        self.assertTrue(comparison["examples_truncated"])

    def test_an_atom_label_identifies_the_atom_when_one_is_given(self):
        reference_system, reference = nonbonded_pair([0.1])
        candidate_system, candidate = nonbonded_pair([0.9])
        self.assertIsNotNone(reference_system)
        self.assertIsNotNone(candidate_system)
        comparison = export.compare_particle_parameters(
            reference, candidate, atom_labels=["SER12:HG (H)"]
        )
        self.assertEqual(
            comparison["first_mismatches"][0]["atom"], "SER12:HG (H)"
        )


@unittest.skipUnless(MD_ENVIRONMENT, SKIP_REASON)
class ExceptionZeroLennardJonesTests(unittest.TestCase):
    """The same rule for exceptions, with pair identity and charge kept strict."""

    def test_a_pure_exclusions_sigma_may_differ(self):
        # A pure exclusion carries zero charge product and zero well depth, so
        # it contributes nothing for any sigma. OpenMM's force field and a
        # prmtop round trip record different placeholders for it.
        reference_system, reference = nonbonded_pair(
            [0.1, 0.2], [(0, 1, 0.0, 1.0, 0.0)]
        )
        candidate_system, candidate = nonbonded_pair(
            [0.1, 0.2], [(0, 1, 0.0, 0.5, 0.0)]
        )
        self.assertIsNotNone(reference_system)
        self.assertIsNotNone(candidate_system)
        comparison = export.compare_exceptions(reference, candidate)
        self.assertTrue(comparison["agree"])
        self.assertEqual(comparison["pure_exclusion_pairs"], 1)
        self.assertEqual(
            comparison["pairs_with_no_lennard_jones_interaction"], 1
        )
        self.assertEqual(comparison["sigma_compared_on_pairs"], 0)
        self.assertAlmostEqual(
            comparison["maximum_sigma_difference_any_pair_nanometres"], 0.5
        )

    def test_a_scaled_one_four_pairs_sigma_is_compared(self):
        # A 1-4 pair with a nonzero well depth does read its sigma, so a
        # difference in it changes the interaction and must fail.
        reference_system, reference = nonbonded_pair(
            [0.1, 0.2], [(0, 1, 0.01, 0.3, 0.25)]
        )
        candidate_system, candidate = nonbonded_pair(
            [0.1, 0.2], [(0, 1, 0.01, 0.4, 0.25)]
        )
        self.assertIsNotNone(reference_system)
        self.assertIsNotNone(candidate_system)
        comparison = export.compare_exceptions(reference, candidate)
        self.assertFalse(comparison["agree"])
        self.assertEqual(comparison["mismatched_pairs"], 1)
        self.assertEqual(comparison["sigma_compared_on_pairs"], 1)
        self.assertAlmostEqual(
            comparison["maximum_sigma_difference_where_compared_nanometres"],
            0.1,
        )

    def test_a_charge_product_error_on_an_excluded_pair_is_still_caught(self):
        # Charge product is compared strictly whatever the well depth is: an
        # exclusion that stopped excluding the electrostatics is a real error.
        reference_system, reference = nonbonded_pair(
            [0.1, 0.2], [(0, 1, 0.0, 1.0, 0.0)]
        )
        candidate_system, candidate = nonbonded_pair(
            [0.1, 0.2], [(0, 1, 0.02, 0.5, 0.0)]
        )
        self.assertIsNotNone(reference_system)
        self.assertIsNotNone(candidate_system)
        comparison = export.compare_exceptions(reference, candidate)
        self.assertFalse(comparison["agree"])
        self.assertAlmostEqual(
            comparison["maximum_charge_product_difference"], 0.02
        )

    def test_a_missing_pair_is_still_reported_when_sigma_is_exempt(self):
        # The exemption must not weaken the pair-identity comparison.
        reference_system, reference = nonbonded_pair(
            [0.1, 0.2, 0.3], [(0, 1, 0.0, 1.0, 0.0), (0, 2, 0.0, 1.0, 0.0)]
        )
        candidate_system, candidate = nonbonded_pair(
            [0.1, 0.2, 0.3], [(0, 1, 0.0, 0.5, 0.0)]
        )
        self.assertIsNotNone(reference_system)
        self.assertIsNotNone(candidate_system)
        comparison = export.compare_exceptions(reference, candidate)
        self.assertFalse(comparison["agree"])
        self.assertEqual(comparison["pairs_only_in_openmm_system"], 1)


class DihedralTypeStub:
    """The scale factors a dihedral type carries."""

    def __init__(self, scee, scnb):
        self.scee = scee
        self.scnb = scnb


class ResidueStub:
    def __init__(self, name, idx):
        self.name = name
        self.idx = idx


class AtomStub:
    """An atom, with the index and type index the 1-4 check reads.

    `nb_idx` is AMBER's one-based atom type index, which is how the
    Lennard-Jones coefficient tables are addressed.
    """

    def __init__(self, idx, nb_idx=1, name="CA", residue="ALA"):
        self.idx = idx
        self.nb_idx = nb_idx
        self.name = name
        self.residue = ResidueStub(residue, idx // 4)


class DihedralStub:
    """A dihedral, with the flags that decide whether it computes a 1-4 pair."""

    def __init__(
        self, scee, scnb, ignore_end=False, improper=False, first=0,
        end_types=(1, 1),
    ):
        self.type = DihedralTypeStub(scee, scnb)
        self.ignore_end = ignore_end
        self.improper = improper
        self.atom1 = AtomStub(first, end_types[0], name="OG")
        self.atom2 = AtomStub(first + 1)
        self.atom3 = AtomStub(first + 2)
        self.atom4 = AtomStub(first + 3, end_types[1], name="HG")


# Two atom types: 1 has no Lennard-Jones interaction, 2 has one. Under
# Lorentz-Berthelot a pair involving type 1 has zero well depth, so only the
# (2, 2) combination carries nonzero coefficients. NONBONDED_PARM_INDEX is
# addressed as NTYPES*(i-1) + (j-1) and holds one-based positions into the
# coefficient tables.
ZERO_LJ_TYPE = 1
INTERACTING_TYPE = 2
TWO_TYPE_PARM_DATA = {
    "POINTERS": [0, 2],
    "NONBONDED_PARM_INDEX": [1, 2, 2, 3],
    "LENNARD_JONES_ACOEF": [0.0, 0.0, 581935.56],
    "LENNARD_JONES_BCOEF": [0.0, 0.0, 699.17],
}


class DihedralParmStub:
    """A topology exposing only what the 1-4 check reads."""

    def __init__(self, dihedrals, parm_data=None):
        self.dihedrals = list(dihedrals)
        self.parm_data = (
            dict(TWO_TYPE_PARM_DATA) if parm_data is None else parm_data
        )


def zero_lennard_jones_reference(*pairs):
    """Reference exceptions giving each pair a well depth of exactly zero."""
    return {
        tuple(sorted(pair)): (0.004, 0.5, 0.0) for pair in pairs
    }


@unittest.skipUnless(MD_ENVIRONMENT, SKIP_REASON)
class DihedralOneFourTests(unittest.TestCase):
    """Which dihedrals the anomalous scale factors belong to, and why.

    ParmEd writes `scnb=1e10` on dihedral types whose 1-4 pair has no van der
    Waals interaction to divide. The divisor is exempt only where there is
    nothing to divide: AMBER's stored A and B coefficients for the pair's atom
    types are both exactly zero *and* the original OpenMM system gives the same
    pair a well depth of zero. No value is accepted for being a particular
    number, and the electrostatic factor stays strict throughout.
    """

    def test_ff14sb_factors_on_every_active_dihedral_agree(self):
        check = export.dihedral_one_four_check(DihedralParmStub([
            DihedralStub(1.2, 2.0),
            DihedralStub(1.2, 2.0, first=4),
        ]))
        self.assertTrue(check["agree"])
        self.assertEqual(check["dihedrals_computing_a_one_four"], 2)
        self.assertEqual(check["dihedrals_computing_no_one_four"], 0)
        self.assertEqual(check["zero_lennard_jones_one_fours_accepted"], 0)

    def test_an_anomalous_factor_on_an_ignored_end_dihedral_agrees(self):
        # The second term of a multi-term dihedral: AMBER marks its end atoms
        # ignored, so the factor is never applied to a 1-4 pair and no
        # coefficient lookup is needed.
        check = export.dihedral_one_four_check(DihedralParmStub([
            DihedralStub(1.2, 2.0),
            DihedralStub(1.0, 1.0e10, ignore_end=True, first=4),
        ]))
        self.assertTrue(check["agree"])
        self.assertEqual(check["dihedrals_computing_a_one_four"], 1)
        self.assertEqual(check["dihedrals_computing_no_one_four"], 1)
        self.assertEqual(check["zero_lennard_jones_one_fours_accepted"], 0)

    def test_an_anomalous_factor_on_an_improper_agrees(self):
        check = export.dihedral_one_four_check(DihedralParmStub([
            DihedralStub(1.2, 2.0),
            DihedralStub(1.0, 1.0, improper=True, first=4),
        ]))
        self.assertTrue(check["agree"])

    # -- the exemption, where it applies ---------------------------------

    def test_a_zero_coefficient_pair_accepts_a_nonstandard_divisor(self):
        check = export.dihedral_one_four_check(
            DihedralParmStub([
                DihedralStub(1.2, 1.0e10, end_types=(ZERO_LJ_TYPE, 1)),
            ]),
            zero_lennard_jones_reference((0, 3)),
        )
        self.assertTrue(check["agree"])
        self.assertEqual(check["zero_lennard_jones_one_fours_accepted"], 1)
        accepted = check["first_zero_lennard_jones_one_fours"][0]
        self.assertEqual(accepted["lennard_jones_a"], 0.0)
        self.assertEqual(accepted["lennard_jones_b"], 0.0)
        self.assertEqual(accepted["reference_epsilon_kj_per_mol"], 0.0)
        self.assertEqual(accepted["atom_indices"], [0, 3])

    def test_the_exemption_does_not_depend_on_the_divisors_value(self):
        # Any finite positive divisor leaves zero as zero. 1e10 earns nothing
        # by being 1e10; an ordinary 5.0 is accepted on the same evidence.
        check = export.dihedral_one_four_check(
            DihedralParmStub([DihedralStub(1.2, 5.0)]),
            zero_lennard_jones_reference((0, 3)),
        )
        self.assertTrue(check["agree"])
        self.assertEqual(check["zero_lennard_jones_one_fours_accepted"], 1)

    def test_accepted_pairs_are_counted_apart_from_discrepancies(self):
        check = export.dihedral_one_four_check(
            DihedralParmStub([
                DihedralStub(1.2, 1.0e10),
                DihedralStub(1.2, 2.0, first=4),
                DihedralStub(
                    1.2, 1.0e10, first=8,
                    end_types=(INTERACTING_TYPE, INTERACTING_TYPE),
                ),
            ]),
            zero_lennard_jones_reference((0, 3), (8, 11)),
        )
        self.assertFalse(check["agree"])
        self.assertEqual(check["zero_lennard_jones_one_fours_accepted"], 1)
        self.assertEqual(
            check["dihedrals_computing_a_one_four_with_other_factors"], 1
        )

    def test_the_reference_offset_maps_a_subsets_atoms(self):
        # The peptide's prmtop numbers from zero; its reference parameters are
        # the complex's, where the same atoms sit at an offset.
        check = export.dihedral_one_four_check(
            DihedralParmStub([DihedralStub(1.2, 1.0e10)]),
            zero_lennard_jones_reference((7087, 7090)),
            reference_offset=7087,
        )
        self.assertTrue(check["agree"])
        self.assertEqual(
            check["first_zero_lennard_jones_one_fours"][0][
                "reference_atom_indices"
            ],
            [7087, 7090],
        )

    # -- the exemption, where it does not apply ---------------------------

    def test_a_nonzero_a_coefficient_fails(self):
        check = export.dihedral_one_four_check(
            DihedralParmStub([
                DihedralStub(
                    1.2, 1.0e10,
                    end_types=(INTERACTING_TYPE, INTERACTING_TYPE),
                ),
            ]),
            zero_lennard_jones_reference((0, 3)),
        )
        self.assertFalse(check["agree"])
        self.assertIn(
            "Lennard-Jones interaction",
            check["first_offending_dihedrals"][0]["reasons"][0],
        )

    def test_a_nonzero_b_coefficient_alone_fails(self):
        # B alone is an attractive term with no repulsion: unphysical, but the
        # point is that the test is on both coefficients, not their sum.
        parm_data = dict(TWO_TYPE_PARM_DATA)
        parm_data["LENNARD_JONES_ACOEF"] = [0.0, 0.0, 0.0]
        parm_data["LENNARD_JONES_BCOEF"] = [0.0, 0.0, 699.17]
        check = export.dihedral_one_four_check(
            DihedralParmStub(
                [DihedralStub(
                    1.2, 1.0e10,
                    end_types=(INTERACTING_TYPE, INTERACTING_TYPE),
                )],
                parm_data,
            ),
            zero_lennard_jones_reference((0, 3)),
        )
        self.assertFalse(check["agree"])

    def test_zero_coefficients_but_a_nonzero_reference_well_depth_fails(self):
        # The file says there is no interaction and the original system says
        # there is. That is a conversion that lost a parameter, not a
        # representation difference.
        check = export.dihedral_one_four_check(
            DihedralParmStub([DihedralStub(1.2, 1.0e10)]),
            {(0, 3): (0.004, 0.3, 0.25)},
        )
        self.assertFalse(check["agree"])
        self.assertIn(
            "well depth",
            check["first_offending_dihedrals"][0]["reasons"][0],
        )

    def test_a_wrong_electrostatic_factor_fails_on_a_standard_dihedral(self):
        check = export.dihedral_one_four_check(
            DihedralParmStub([DihedralStub(1.0, 2.0)])
        )
        self.assertFalse(check["agree"])

    def test_a_wrong_electrostatic_factor_fails_even_when_scnb_is_exempt(self):
        # The exemption covers the van der Waals divisor and nothing else:
        # every 1-4 pair has an electrostatic interaction, because every atom
        # carries a charge.
        check = export.dihedral_one_four_check(
            DihedralParmStub([DihedralStub(1.0, 1.0e10)]),
            zero_lennard_jones_reference((0, 3)),
        )
        self.assertFalse(check["agree"])
        self.assertEqual(check["zero_lennard_jones_one_fours_accepted"], 0)
        self.assertIn(
            "scee", check["first_offending_dihedrals"][0]["reasons"][0]
        )

    def test_a_wrong_van_der_waals_factor_on_an_interacting_pair_fails(self):
        check = export.dihedral_one_four_check(
            DihedralParmStub([
                DihedralStub(
                    1.2, 1.0,
                    end_types=(INTERACTING_TYPE, INTERACTING_TYPE),
                ),
            ]),
            zero_lennard_jones_reference((0, 3)),
        )
        self.assertFalse(check["agree"])

    def test_a_divisor_of_zero_is_refused(self):
        check = export.dihedral_one_four_check(
            DihedralParmStub([DihedralStub(1.2, 0.0)]),
            zero_lennard_jones_reference((0, 3)),
        )
        self.assertFalse(check["agree"])
        self.assertIn(
            "finite positive divisor",
            check["first_offending_dihedrals"][0]["reasons"][0],
        )

    def test_a_negative_divisor_is_refused(self):
        check = export.dihedral_one_four_check(
            DihedralParmStub([DihedralStub(1.2, -2.0)]),
            zero_lennard_jones_reference((0, 3)),
        )
        self.assertFalse(check["agree"])

    def test_an_infinite_divisor_is_refused(self):
        # 1e10 is finite. Actual infinity is a corrupt field, not a large
        # divisor, and is not accepted on the strength of resembling one.
        check = export.dihedral_one_four_check(
            DihedralParmStub([DihedralStub(1.2, float("inf"))]),
            zero_lennard_jones_reference((0, 3)),
        )
        self.assertFalse(check["agree"])

    def test_a_not_a_number_divisor_is_refused(self):
        check = export.dihedral_one_four_check(
            DihedralParmStub([DihedralStub(1.2, float("nan"))]),
            zero_lennard_jones_reference((0, 3)),
        )
        self.assertFalse(check["agree"])

    # -- failing closed ---------------------------------------------------

    def test_an_exemption_without_reference_parameters_is_refused(self):
        with self.assertRaises(export.TopologyExportError) as raised:
            export.dihedral_one_four_check(
                DihedralParmStub([DihedralStub(1.2, 1.0e10)])
            )
        self.assertIn("no reference parameters", str(raised.exception))

    def test_a_pair_absent_from_the_reference_is_refused(self):
        with self.assertRaises(export.TopologyExportError) as raised:
            export.dihedral_one_four_check(
                DihedralParmStub([DihedralStub(1.2, 1.0e10)]),
                zero_lennard_jones_reference((5, 9)),
            )
        self.assertIn("no nonbonded exception", str(raised.exception))

    def test_a_missing_coefficient_table_is_refused(self):
        parm_data = dict(TWO_TYPE_PARM_DATA)
        del parm_data["LENNARD_JONES_ACOEF"]
        with self.assertRaises(export.TopologyExportError):
            export.dihedral_one_four_check(
                DihedralParmStub([DihedralStub(1.2, 1.0e10)], parm_data),
                zero_lennard_jones_reference((0, 3)),
            )

    def test_a_missing_type_count_is_refused(self):
        parm_data = dict(TWO_TYPE_PARM_DATA)
        parm_data["POINTERS"] = [0]
        with self.assertRaises(export.TopologyExportError):
            export.dihedral_one_four_check(
                DihedralParmStub([DihedralStub(1.2, 1.0e10)], parm_data),
                zero_lennard_jones_reference((0, 3)),
            )

    def test_a_type_index_outside_the_table_is_refused(self):
        with self.assertRaises(export.TopologyExportError) as raised:
            export.dihedral_one_four_check(
                DihedralParmStub([DihedralStub(1.2, 1.0e10, end_types=(7, 1))]),
                zero_lennard_jones_reference((0, 3)),
            )
        self.assertIn("not a type of this topology", str(raised.exception))

    def test_a_type_pair_with_no_table_entry_is_refused(self):
        parm_data = dict(TWO_TYPE_PARM_DATA)
        parm_data["NONBONDED_PARM_INDEX"] = [0, 2, 2, 3]
        with self.assertRaises(export.TopologyExportError) as raised:
            export.dihedral_one_four_check(
                DihedralParmStub([DihedralStub(1.2, 1.0e10)], parm_data),
                zero_lennard_jones_reference((0, 3)),
            )
        self.assertIn("no entry", str(raised.exception))

    def test_a_ten_twelve_hydrogen_bond_pair_is_refused(self):
        # A negative index means the old 10-12 tables, which ff14SB does not
        # use and whose coefficients are not where this lookup reads.
        parm_data = dict(TWO_TYPE_PARM_DATA)
        parm_data["NONBONDED_PARM_INDEX"] = [-1, 2, 2, 3]
        with self.assertRaises(export.TopologyExportError) as raised:
            export.dihedral_one_four_check(
                DihedralParmStub([DihedralStub(1.2, 1.0e10)], parm_data),
                zero_lennard_jones_reference((0, 3)),
            )
        self.assertIn("10-12", str(raised.exception))

    def test_an_atom_with_no_type_index_is_refused(self):
        dihedral = DihedralStub(1.2, 1.0e10)
        dihedral.atom1.nb_idx = None
        with self.assertRaises(export.TopologyExportError):
            export.dihedral_one_four_check(
                DihedralParmStub([dihedral]),
                zero_lennard_jones_reference((0, 3)),
            )

    def test_a_topology_with_no_dihedrals_is_refused(self):
        with self.assertRaises(export.TopologyExportError):
            export.dihedral_one_four_check(DihedralParmStub([]))

    def test_a_dihedral_with_no_type_is_refused(self):
        dihedral = DihedralStub(1.2, 2.0)
        dihedral.type = None
        with self.assertRaises(export.TopologyExportError):
            export.dihedral_one_four_check(DihedralParmStub([dihedral]))

    # -- reporting --------------------------------------------------------

    def test_the_factors_are_reported_by_the_dihedrals_carrying_them(self):
        check = export.dihedral_one_four_check(DihedralParmStub([
            DihedralStub(1.2, 2.0),
            DihedralStub(1.2, 2.0, first=4),
            DihedralStub(1.0, 1.0e10, ignore_end=True, first=8),
        ]))
        buckets = check["by_scale_factor"]
        self.assertEqual(len(buckets), 2)
        anomalous = [
            bucket for bucket in buckets.values() if bucket["scnb"] == 1.0e10
        ]
        self.assertEqual(len(anomalous), 1)
        self.assertFalse(anomalous[0]["computes_one_four"])
        self.assertEqual(anomalous[0]["dihedrals"], 1)

    def test_the_offending_count_is_a_full_count(self):
        check = export.dihedral_one_four_check(DihedralParmStub([
            DihedralStub(1.0, 2.0, first=index * 4) for index in range(25)
        ]))
        self.assertEqual(
            check["dihedrals_computing_a_one_four_with_other_factors"], 25
        )
        self.assertEqual(check["examples_shown"], 10)
        self.assertTrue(check["examples_truncated"])

    def test_the_accepted_count_is_a_full_count(self):
        dihedrals = [
            DihedralStub(1.2, 1.0e10, first=index * 4) for index in range(25)
        ]
        reference = zero_lennard_jones_reference(
            *[(index * 4, index * 4 + 3) for index in range(25)]
        )
        check = export.dihedral_one_four_check(
            DihedralParmStub(dihedrals), reference
        )
        self.assertTrue(check["agree"])
        self.assertEqual(check["zero_lennard_jones_one_fours_accepted"], 25)
        self.assertEqual(check["zero_lennard_jones_examples_shown"], 10)
        self.assertTrue(check["zero_lennard_jones_examples_truncated"])

    def test_an_accepted_pair_is_identified_by_name(self):
        check = export.dihedral_one_four_check(
            DihedralParmStub([DihedralStub(1.2, 1.0e10)]),
            zero_lennard_jones_reference((0, 3)),
        )
        self.assertEqual(
            check["first_zero_lennard_jones_one_fours"][0]["atoms"],
            ["ALA1:OG", "ALA1:HG"],
        )

    def test_whether_reference_parameters_were_supplied_is_recorded(self):
        check = export.dihedral_one_four_check(
            DihedralParmStub([DihedralStub(1.2, 2.0)])
        )
        self.assertFalse(check["reference_parameters_supplied"])


@unittest.skipUnless(MD_ENVIRONMENT, SKIP_REASON)
class SinglePointEnergyComparisonTests(unittest.TestCase):
    """The independent check: the energy the parameters produce."""

    @staticmethod
    def evaluation(bond=100.0, angle=50.0, torsion=25.0, nonbonded=-1000.0):
        return {
            "platform": "Reference",
            "per_force_kj_per_mol": {
                "HarmonicBondForce": bond,
                "HarmonicAngleForce": angle,
                "PeriodicTorsionForce": torsion,
                "NonbondedForce": nonbonded,
            },
            "total_kj_per_mol": bond + angle + torsion + nonbonded,
        }

    def test_identical_energies_agree(self):
        comparison = export.compare_single_point_energies(
            self.evaluation(), self.evaluation()
        )
        self.assertTrue(comparison["agree"])
        self.assertEqual(comparison["disagreeing_terms"], [])

    def test_a_difference_within_the_relative_tolerance_agrees(self):
        comparison = export.compare_single_point_energies(
            self.evaluation(nonbonded=-1000.0),
            self.evaluation(nonbonded=-1000.0000001),
        )
        self.assertTrue(comparison["agree"])

    def test_a_nonbonded_difference_fails_and_names_the_term(self):
        # The term a wrongly converted Lennard-Jones radius would show up in.
        comparison = export.compare_single_point_energies(
            self.evaluation(nonbonded=-1000.0),
            self.evaluation(nonbonded=-1002.0),
        )
        self.assertFalse(comparison["agree"])
        self.assertEqual(comparison["disagreeing_terms"], ["NonbondedForce"])
        self.assertAlmostEqual(
            comparison["per_force"]["NonbondedForce"][
                "difference_kj_per_mol"
            ],
            2.0,
        )

    def test_a_bonded_difference_fails(self):
        # What the omission of a constrained hydrogen's bond term would show.
        comparison = export.compare_single_point_energies(
            self.evaluation(bond=100.0), self.evaluation(bond=140.0)
        )
        self.assertFalse(comparison["agree"])
        self.assertEqual(
            comparison["disagreeing_terms"], ["HarmonicBondForce"]
        )

    def test_a_term_present_on_one_side_only_fails(self):
        reference = self.evaluation()
        candidate = self.evaluation()
        del candidate["per_force_kj_per_mol"]["PeriodicTorsionForce"]
        comparison = export.compare_single_point_energies(
            reference, candidate
        )
        self.assertFalse(comparison["agree"])
        self.assertIn("PeriodicTorsionForce", comparison["disagreeing_terms"])

    def test_a_term_near_zero_is_held_to_the_absolute_floor(self):
        # A relative test alone would fail any term whose energy is near zero.
        comparison = export.compare_single_point_energies(
            self.evaluation(torsion=0.0), self.evaluation(torsion=1.0e-9)
        )
        self.assertTrue(comparison["agree"])
        comparison = export.compare_single_point_energies(
            self.evaluation(torsion=0.0), self.evaluation(torsion=0.5)
        )
        self.assertFalse(comparison["agree"])

    def test_the_tolerances_are_on_the_record(self):
        comparison = export.compare_single_point_energies(
            self.evaluation(), self.evaluation()
        )
        self.assertEqual(
            comparison["tolerances"]["relative"],
            export.ENERGY_RELATIVE_TOLERANCE,
        )
        self.assertIn("says nothing about binding", comparison["note"])
