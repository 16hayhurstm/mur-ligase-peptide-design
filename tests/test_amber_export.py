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
) -> "openmm.System":
    """Build a minimal system with a NonbondedForce and optional bonded terms.

    `charges` gives one charge per particle, in elementary charge; sigma and
    epsilon are fixed, so any difference a test sees in those comes from what
    the test changed. `exceptions` are (i, j, chargeProd, sigma, epsilon).
    """
    system = openmm.System()
    force = openmm.NonbondedForce()
    for charge in charges:
        system.addParticle(1.0 * unit.dalton)
        force.addParticle(charge, 0.3, 0.5)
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
        # Four of the five atoms are hydrogen: index 0 of each chain is carbon.
        self.assertEqual(counted["hydrogen_atoms"], 3)


@unittest.skipUnless(MD_ENVIRONMENT, SKIP_REASON)
class ParticleParameterTests(unittest.TestCase):
    """Per-atom charges and Lennard-Jones parameters, compared atom by atom."""

    def test_identical_forces_agree(self):
        reference = export.nonbonded_force(nonbonded_system([0.1, -0.2, 0.3]))
        candidate = export.nonbonded_force(nonbonded_system([0.1, -0.2, 0.3]))
        comparison = export.compare_particle_parameters(reference, candidate)
        self.assertTrue(comparison["agree"])
        self.assertEqual(comparison["atoms_compared"], 3)

    def test_compensating_charge_errors_are_still_caught(self):
        # The two systems have the same total charge, so a comparison made on
        # the total alone would pass. Atom 0 is 0.1 too high and atom 1 is 0.1
        # too low.
        reference = export.nonbonded_force(nonbonded_system([0.1, -0.2, 0.3]))
        candidate = export.nonbonded_force(nonbonded_system([0.2, -0.3, 0.3]))
        comparison = export.compare_particle_parameters(reference, candidate)
        self.assertFalse(comparison["agree"])
        self.assertEqual(comparison["mismatched_atoms"], 2)
        self.assertAlmostEqual(
            comparison["maximum_charge_difference_elementary"], 0.1, places=7
        )

    def test_a_subset_is_compared_at_its_offset_in_the_complex(self):
        # The peptide's atom 0 is the complex's atom 1, so the subset agrees
        # only when the offset is applied.
        reference = export.nonbonded_force(nonbonded_system([0.1, -0.2, 0.3]))
        subset = export.nonbonded_force(nonbonded_system([-0.2, 0.3]))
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


@unittest.skipUnless(MD_ENVIRONMENT, SKIP_REASON)
class ExceptionComparisonTests(unittest.TestCase):
    """The 1-4 reconstruction that the project record flagged as unresolved."""

    def scaled(self, charge_product=0.1):
        # One scaled 1-4 pair, carrying a nonzero charge product and epsilon,
        # and one pure exclusion carrying zeros.
        return nonbonded_system(
            [0.1, -0.2, 0.3, 0.4],
            exceptions=[
                (0, 3, charge_product, 0.3, 0.25),
                (0, 1, 0.0, 0.3, 0.0),
            ],
        )

    def test_an_identical_reconstruction_agrees(self):
        comparison = export.compare_exceptions(
            export.nonbonded_force(self.scaled()),
            export.nonbonded_force(self.scaled()),
        )
        self.assertTrue(comparison["agree"])
        self.assertEqual(comparison["scaled_one_four_pairs"], 1)
        self.assertEqual(comparison["pure_exclusion_pairs"], 1)

    def test_a_different_one_four_scale_factor_is_caught(self):
        # 0.1 against 0.0833: the difference a 1.2 divisor applied twice, or
        # not at all, would produce. The counts are identical, so only a
        # parameter comparison catches it.
        comparison = export.compare_exceptions(
            export.nonbonded_force(self.scaled(0.1)),
            export.nonbonded_force(self.scaled(0.0833)),
        )
        self.assertFalse(comparison["agree"])
        self.assertEqual(comparison["mismatched_pairs"], 1)
        self.assertEqual(comparison["candidate_exceptions"], 2)
        self.assertEqual(comparison["reference_exceptions"], 2)

    def test_scaled_pairs_are_counted_apart_from_pure_exclusions(self):
        # Lumping the two together could let a comparison pass while every
        # scaled 1-4 interaction was wrong, because the exclusions, which
        # carry zeros, always agree.
        comparison = export.compare_exceptions(
            export.nonbonded_force(self.scaled()),
            export.nonbonded_force(self.scaled()),
        )
        self.assertEqual(
            comparison["scaled_one_four_pairs"]
            + comparison["pure_exclusion_pairs"],
            comparison["shared_pairs"],
        )

    def test_a_missing_pair_is_reported_on_the_side_it_is_missing_from(self):
        reference = export.nonbonded_force(self.scaled())
        candidate = export.nonbonded_force(
            nonbonded_system(
                [0.1, -0.2, 0.3, 0.4],
                exceptions=[(0, 3, 0.1, 0.3, 0.25)],
            )
        )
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
        reference = export.nonbonded_force(
            nonbonded_system([0.1, 0.2], exceptions=[(0, 1, 0.1, 0.3, 0.25)])
        )
        candidate = export.nonbonded_force(
            nonbonded_system([0.1, 0.2], exceptions=[(1, 0, 0.1, 0.3, 0.25)])
        )
        self.assertTrue(export.compare_exceptions(reference, candidate)["agree"])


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
