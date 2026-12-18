"""Tests for the MurC-peptide MD benchmark's structural checks.

Every fixture is hand-built from coordinates whose answers are arithmetic: the
alanine chain below places consecutive residues 3.829 A apart along x, so that
each C-N separation is exactly 1.329 A, and places CB on the +z side of the
backbone plane, which is the L configuration by the signed-volume convention
`peptide_geometry` calibrated on 1P3D.

These tests need Gemmi and NumPy and nothing else, so they run on the Mac. They
do not touch OpenMM, PDBFixer, a force field or a GPU, and they establish
software behaviour only: nothing here validates a structure biologically.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPOSITORY_ROOT / "python"))

import gemmi  # noqa: E402

import md_complex_checks as checks  # noqa: E402
import peptide_geometry  # noqa: E402

# Spacing that makes the C of one residue exactly 1.329 A from the N of the
# next, given the intra-residue layout in `alanine`.
RESIDUE_SPACING = 3.829


def atom(name: str, element: str, position) -> gemmi.Atom:
    out = gemmi.Atom()
    out.name = name
    out.element = gemmi.Element(element)
    out.pos = gemmi.Position(*position)
    out.occ = 1.0
    out.b_iso = 20.0
    return out


def alanine(
    seqid: int,
    index: int,
    offset=(0.0, 0.0, 0.0),
    with_oxt: bool = False,
    configuration: str = "L",
    omit=(),
) -> gemmi.Residue:
    """One alanine, placed so the chain's bond geometry is readable by hand.

    `index` is the position along the chain, `offset` shifts the whole residue,
    and `configuration` flips CB through the backbone plane to make a D centre.
    """
    base_x = RESIDUE_SPACING * index + offset[0]
    y, z = offset[1], offset[2]
    cb_z = z + (1.53 if configuration == "L" else -1.53)
    atoms = [
        ("N", "N", (base_x, y, z)),
        ("CA", "C", (base_x + 1.45, y + 0.5, z)),
        ("C", "C", (base_x + 2.5, y, z)),
        ("O", "O", (base_x + 2.5, y - 1.23, z)),
        ("CB", "C", (base_x + 1.45, y + 0.5, cb_z)),
    ]
    if with_oxt:
        atoms.append(("OXT", "O", (base_x + 3.6, y + 0.6, z)))
    residue = gemmi.Residue()
    residue.name = "ALA"
    residue.seqid = gemmi.SeqId(seqid, " ")
    residue.het_flag = "A"
    for name, element, position in atoms:
        if name in omit:
            continue
        residue.add_atom(atom(name, element, position))
    return residue


def alanine_chain(
    name: str,
    length: int,
    first_seqid: int = 1,
    offset=(0.0, 0.0, 0.0),
    configuration: str = "L",
    omit_from_last=(),
    with_oxt: bool = True,
    seqid_gap_after: int = -1,
) -> gemmi.Chain:
    """A poly-alanine chain with complete heavy atoms and a complete C terminus."""
    chain = gemmi.Chain(name)
    seqid = first_seqid
    for index in range(length):
        last = index == length - 1
        chain.add_residue(
            alanine(
                seqid,
                index,
                offset=offset,
                with_oxt=last and with_oxt,
                configuration=configuration,
                omit=omit_from_last if last else (),
            )
        )
        seqid += 2 if index == seqid_gap_after else 1
    return chain


def model_of(*chains: gemmi.Chain) -> gemmi.Model:
    model = gemmi.Model("1")
    for chain in chains:
        model.add_chain(chain)
    return model


def structure_of(*chains: gemmi.Chain) -> gemmi.Structure:
    structure = gemmi.Structure()
    structure.spacegroup_hm = "P 1"
    structure.cell = gemmi.UnitCell(1, 1, 1, 90, 90, 90)
    structure.add_model(model_of(*chains))
    structure.setup_entities()
    return structure


def water(seqid: int, position=(50.0, 50.0, 50.0)) -> gemmi.Residue:
    residue = gemmi.Residue()
    residue.name = "HOH"
    residue.seqid = gemmi.SeqId(seqid, " ")
    residue.het_flag = "H"
    residue.add_atom(atom("O", "O", position))
    return residue


def component(name: str, seqid: int, position=(60.0, 60.0, 60.0)) -> gemmi.Residue:
    residue = gemmi.Residue()
    residue.name = name
    residue.seqid = gemmi.SeqId(seqid, " ")
    residue.het_flag = "H"
    residue.add_atom(atom("C1", "C", position))
    return residue


class FixtureSanityTests(unittest.TestCase):
    """The fixtures must have the geometry the other tests assume."""

    def test_the_chain_sequence_is_poly_alanine(self):
        chain = alanine_chain("P", 4)
        self.assertEqual(peptide_geometry.one_letter_sequence(chain), "AAAA")

    def test_consecutive_c_to_n_is_the_ideal_bond_length(self):
        chain = alanine_chain("P", 3)
        residues = peptide_geometry.amino_acid_residues(chain)
        findings = checks.connectivity(residues, "Peptide")
        self.assertEqual(findings["measured_bonds"], 2)
        for bond in findings["bonds"]:
            self.assertEqual(bond["c_to_n_angstrom"], 1.329)

    def test_the_default_configuration_is_read_as_L(self):
        chain = alanine_chain("P", 3)
        findings = peptide_geometry.inspect_peptide_residues(chain)
        self.assertEqual([f.configuration for f in findings], ["L", "L", "L"])

    def test_flipping_cb_makes_a_d_centre(self):
        chain = alanine_chain("P", 3, configuration="D")
        findings = peptide_geometry.inspect_peptide_residues(chain)
        self.assertEqual([f.configuration for f in findings], ["D", "D", "D"])


class CompositionTests(unittest.TestCase):
    def test_a_complete_standard_chain_passes_and_counts_its_atoms(self):
        chain = alanine_chain("P", 3)
        residues = peptide_geometry.amino_acid_residues(chain)
        record = checks.check_standard_residues(residues, "Peptide")
        # Five heavy atoms per alanine, plus OXT on the last residue.
        self.assertEqual(record["heavy_atoms"], 16)
        self.assertEqual(record["residues"], 3)
        self.assertEqual(record["alpha_carbons_L"], 3)

    def test_a_missing_side_chain_atom_is_refused_not_rebuilt(self):
        chain = alanine_chain("P", 3, omit_from_last=("CB",))
        residues = peptide_geometry.amino_acid_residues(chain)
        with self.assertRaises(checks.MdSystemError) as caught:
            checks.check_standard_residues(residues, "Peptide")
        self.assertIn("missing heavy atoms", str(caught.exception))
        self.assertIn("does not reconstruct", str(caught.exception))

    def test_a_d_configured_alpha_carbon_is_refused(self):
        chain = alanine_chain("P", 3, configuration="D")
        residues = peptide_geometry.amino_acid_residues(chain)
        with self.assertRaises(checks.MdSystemError) as caught:
            checks.check_standard_residues(residues, "Peptide")
        self.assertIn("non-L alpha carbon", str(caught.exception))

    def test_a_non_standard_residue_is_refused_with_a_force_field_reason(self):
        chain = alanine_chain("P", 3)
        modified = gemmi.Residue()
        modified.name = "MSE"
        modified.seqid = gemmi.SeqId(9, " ")
        modified.add_atom(atom("CA", "C", (20.0, 0.0, 0.0)))
        chain.add_residue(modified)
        residues = peptide_geometry.amino_acid_residues(chain)
        with self.assertRaises(checks.MdSystemError) as caught:
            checks.check_standard_residues(residues, "Peptide")
        self.assertIn("non-standard residue", str(caught.exception))
        self.assertIn("ff14SB", str(caught.exception))

    def test_an_atom_name_the_template_does_not_define_is_refused(self):
        chain = alanine_chain("P", 2)
        chain[0].add_atom(atom("CZ9", "C", (0.0, 5.0, 0.0)))
        residues = peptide_geometry.amino_acid_residues(chain)
        with self.assertRaises(checks.MdSystemError) as caught:
            checks.check_standard_residues(residues, "Peptide")
        self.assertIn("unexpected atom name", str(caught.exception))


class NumberingTests(unittest.TestCase):
    def test_contiguous_numbering_is_reported_with_its_range(self):
        chain = alanine_chain("A", 5, first_seqid=11)
        residues = peptide_geometry.amino_acid_residues(chain)
        record = checks.numbering_continuity(residues, "Protein")
        self.assertTrue(record["numbering_contiguous"])
        self.assertEqual(record["first_author_number"], 11)
        self.assertEqual(record["last_author_number"], 15)
        self.assertEqual(record["residues"], 5)

    def test_a_gap_in_numbering_is_refused_rather_than_bridged(self):
        chain = alanine_chain("A", 5, first_seqid=11, seqid_gap_after=1)
        residues = peptide_geometry.amino_acid_residues(chain)
        with self.assertRaises(checks.MdSystemError) as caught:
            checks.numbering_continuity(residues, "Protein")
        self.assertIn("gap(s) in author residue numbering", str(caught.exception))
        self.assertIn("not reconstructed", str(caught.exception))


class ConnectivityAndTerminiTests(unittest.TestCase):
    def test_a_broken_chain_is_refused(self):
        chain = gemmi.Chain("P")
        chain.add_residue(alanine(1, 0))
        # Place the second residue far enough away that the C-N separation is
        # past the 1.8 A break threshold.
        chain.add_residue(alanine(2, 3))
        residues = peptide_geometry.amino_acid_residues(chain)
        with self.assertRaises(checks.MdSystemError) as caught:
            checks.connectivity(residues, "Peptide")
        self.assertIn("chain broken", str(caught.exception))

    def test_a_strained_bond_is_recorded_but_not_refused(self):
        # 1.10 A: outside the acceptance window, well inside the break
        # threshold. Minimisation under the force field is what resolves this.
        chain = gemmi.Chain("P")
        chain.add_residue(alanine(1, 0))
        second = alanine(2, 1)
        for site in second:
            site.pos = gemmi.Position(
                site.pos.x - 0.229, site.pos.y, site.pos.z
            )
        chain.add_residue(second)
        residues = peptide_geometry.amino_acid_residues(chain)
        record = checks.connectivity(residues, "Peptide")
        self.assertEqual(record["bonds_outside_window"], ["ALA1-ALA2"])
        self.assertEqual(record["chain_breaks"], [])

    def test_a_missing_oxt_is_refused_with_the_stage_that_places_it(self):
        chain = alanine_chain("P", 3, with_oxt=False)
        residues = peptide_geometry.amino_acid_residues(chain)
        with self.assertRaises(checks.MdSystemError) as caught:
            checks.termini(residues, "Peptide")
        self.assertIn("no OXT", str(caught.exception))
        self.assertIn("does not place atoms", str(caught.exception))

    def test_a_complete_c_terminus_passes(self):
        chain = alanine_chain("P", 3)
        residues = peptide_geometry.amino_acid_residues(chain)
        record = checks.termini(residues, "Peptide")
        self.assertTrue(record["c_terminal_has_oxt"])
        self.assertFalse(record["termini_require_a_decision"])


class DisulfideTests(unittest.TestCase):
    @staticmethod
    def cysteine(seqid: int, sg_position) -> gemmi.Residue:
        residue = gemmi.Residue()
        residue.name = "CYS"
        residue.seqid = gemmi.SeqId(seqid, " ")
        residue.add_atom(atom("SG", "S", sg_position))
        return residue

    def test_a_close_sg_pair_is_reported_as_a_disulfide(self):
        residues = [
            self.cysteine(5, (0.0, 0.0, 0.0)),
            self.cysteine(40, (2.03, 0.0, 0.0)),
        ]
        record = checks.disulfide_candidates(residues)
        self.assertEqual(len(record["disulfide_pairs"]), 1)
        self.assertEqual(
            record["disulfide_pairs"][0]["sg_sg_angstrom"], 2.03
        )
        self.assertEqual(record["free_thiols_expected"], 0)

    def test_a_distant_sg_pair_is_two_free_thiols(self):
        residues = [
            self.cysteine(5, (0.0, 0.0, 0.0)),
            self.cysteine(40, (8.0, 0.0, 0.0)),
        ]
        record = checks.disulfide_candidates(residues)
        self.assertEqual(record["disulfide_pairs"], [])
        self.assertEqual(record["free_thiols_expected"], 2)

    def test_a_cysteine_without_sg_is_refused(self):
        residue = gemmi.Residue()
        residue.name = "CYS"
        residue.seqid = gemmi.SeqId(5, " ")
        residue.add_atom(atom("CA", "C", (0.0, 0.0, 0.0)))
        with self.assertRaises(checks.MdSystemError):
            checks.disulfide_candidates([residue])

    def test_a_cyclised_peptide_is_refused_as_not_linear(self):
        chain = gemmi.Chain("P")
        chain.add_residue(alanine(1, 0))
        # The two SG atoms are placed 2.03 A apart, which is a disulfide
        # bond length, while the backbone stays linear. Only the SG-SG
        # separation is under test here.
        for seqid, index, position in (
            (2, 1, (RESIDUE_SPACING + 1.45, 2.0, 1.8)),
            (3, 2, (RESIDUE_SPACING + 3.48, 2.0, 1.8)),
        ):
            residue = gemmi.Residue()
            residue.name = "CYS"
            residue.seqid = gemmi.SeqId(seqid, " ")
            residue.het_flag = "A"
            base_x = RESIDUE_SPACING * index
            residue.add_atom(atom("N", "N", (base_x, 0.0, 0.0)))
            residue.add_atom(atom("CA", "C", (base_x + 1.45, 0.5, 0.0)))
            residue.add_atom(atom("C", "C", (base_x + 2.5, 0.0, 0.0)))
            residue.add_atom(atom("O", "O", (base_x + 2.5, -1.23, 0.0)))
            residue.add_atom(atom("CB", "C", (base_x + 1.45, 0.5, 1.53)))
            residue.add_atom(atom("SG", "S", position))
            if seqid == 3:
                residue.add_atom(atom("OXT", "O", (base_x + 3.6, 0.6, 0.0)))
            chain.add_residue(residue)
        model = model_of(chain)
        with self.assertRaises(checks.MdSystemError) as caught:
            checks.check_peptide_chain(model, "ACC")
        self.assertIn("disulfide", str(caught.exception))
        self.assertIn("linear", str(caught.exception))


class ComponentCensusTests(unittest.TestCase):
    def test_excluded_components_are_named_with_their_reasons(self):
        chain = alanine_chain("A", 3)
        solvent = gemmi.Chain("K")
        solvent.add_residue(water(1))
        solvent.add_residue(water(2))
        extra = gemmi.Chain("E")
        extra.add_residue(component("UMA", 1))
        census = checks.component_census(model_of(chain, solvent, extra))
        self.assertEqual(
            census["excluded_components"], {"HOH": 2, "UMA": 1}
        )
        self.assertEqual(census["unexplained_components"], {})
        self.assertIn("UMA", census["exclusion_reasons"])
        self.assertEqual(census["component_chains"]["HOH"], ["K"])

    def test_an_unexpected_component_is_reported_as_unexplained(self):
        chain = alanine_chain("A", 3)
        extra = gemmi.Chain("A")
        extra.add_residue(component("SO4", 500))
        census = checks.component_census(model_of(chain, extra))
        self.assertEqual(census["unexplained_components"], {"SO4": 1})

    def test_a_component_sharing_the_protein_chain_is_still_separated(self):
        chain = alanine_chain("A", 3)
        chain.add_residue(component("ANP", 600))
        census = checks.component_census(model_of(chain))
        self.assertEqual(census["excluded_components"], {"ANP": 1})
        self.assertEqual(census["component_chains"]["ANP"], ["A"])


class ChainSelectionTests(unittest.TestCase):
    def test_an_absent_chain_is_refused_and_the_chains_present_are_listed(self):
        model = model_of(alanine_chain("A", 3))
        with self.assertRaises(checks.MdSystemError) as caught:
            checks.select_chain(model, "B", "Protein")
        self.assertIn("'A'", str(caught.exception))

    def test_a_duplicated_chain_identifier_is_refused(self):
        model = model_of(alanine_chain("A", 3), alanine_chain("A", 3))
        with self.assertRaises(checks.MdSystemError) as caught:
            checks.select_chain(model, "A", "Protein")
        self.assertIn("ambiguous", str(caught.exception))

    def test_the_peptide_is_identified_by_sequence_not_by_length(self):
        # The protein chain is the longer one, and the peptide is identified
        # against its own sequence, so chain order and length are irrelevant.
        model = model_of(
            alanine_chain("A", 6, first_seqid=11),
            alanine_chain("P", 3, offset=(0.0, 3.5, 0.0)),
        )
        chain, residues, record = checks.check_peptide_chain(model, "AAA")
        self.assertEqual(chain.name, "P")
        self.assertEqual(len(residues), 3)
        self.assertEqual(record["chain_selection"], "exact one-letter sequence match")

    def test_a_sequence_matching_no_chain_is_refused(self):
        model = model_of(alanine_chain("P", 3))
        with self.assertRaises(peptide_geometry.GeometryError):
            checks.check_peptide_chain(model, "AAAA")

    def test_an_expected_chain_that_disagrees_with_the_sequence_is_refused(self):
        model = model_of(alanine_chain("P", 3))
        with self.assertRaises(checks.MdSystemError) as caught:
            checks.check_peptide_chain(model, "AAA", expected_chain="Q")
        self.assertIn("identifies chain", str(caught.exception))


class FrameAgreementTests(unittest.TestCase):
    def test_identical_coordinates_agree_exactly(self):
        protein = alanine_chain("A", 6, first_seqid=11)
        reference = alanine_chain("A", 6, first_seqid=11)
        record = checks.frame_agreement(
            protein, reference, minimum_matched=3
        )
        self.assertTrue(record["frames_agree"])
        self.assertEqual(record["maximum_ca_deviation_angstrom"], 0.0)
        self.assertEqual(record["matched_ca_atoms"], 6)

    def test_a_shifted_reference_is_refused_rather_than_fitted(self):
        # A fit would absorb this shift entirely and report a perfect RMSD,
        # which is exactly why the comparison is made under the identity.
        protein = alanine_chain("A", 6, first_seqid=11)
        reference = alanine_chain(
            "A", 6, first_seqid=11, offset=(0.0, 0.0, 12.0)
        )
        with self.assertRaises(checks.MdSystemError) as caught:
            checks.frame_agreement(protein, reference, minimum_matched=3)
        self.assertIn("differ by up to", str(caught.exception))

    def test_a_deviation_inside_the_tolerance_still_agrees(self):
        protein = alanine_chain("A", 6, first_seqid=11)
        reference = alanine_chain(
            "A", 6, first_seqid=11, offset=(0.0, 0.0, 0.005)
        )
        record = checks.frame_agreement(protein, reference, minimum_matched=3)
        self.assertTrue(record["frames_agree"])
        self.assertAlmostEqual(
            record["maximum_ca_deviation_angstrom"], 0.005, places=6
        )

    def test_too_few_corresponding_atoms_is_refused(self):
        protein = alanine_chain("A", 6, first_seqid=11)
        reference = alanine_chain("A", 6, first_seqid=500)
        with self.assertRaises(checks.MdSystemError) as caught:
            checks.frame_agreement(protein, reference, minimum_matched=3)
        self.assertIn("CA atoms correspond", str(caught.exception))

    def test_the_default_minimum_rejects_a_handful_of_atoms(self):
        protein = alanine_chain("A", 6, first_seqid=11)
        reference = alanine_chain("A", 6, first_seqid=11)
        with self.assertRaises(checks.MdSystemError):
            checks.frame_agreement(protein, reference)


class InterfaceTests(unittest.TestCase):
    def test_a_peptide_in_contact_is_measured_and_accepted(self):
        protein = alanine_chain("A", 8, first_seqid=11)
        peptide = alanine_chain("P", 3, offset=(0.0, 3.5, 0.0))
        record = checks.interface_report(protein, peptide)
        minimum = record["contacts"]["minimum_distance_angstrom"]
        self.assertGreater(minimum, checks.FUSED_ATOM_ANGSTROM)
        self.assertLess(minimum, checks.MAXIMUM_INTERFACE_SEPARATION_ANGSTROM)

    def test_fused_atoms_are_refused(self):
        protein = alanine_chain("A", 8, first_seqid=11)
        peptide = alanine_chain("P", 3, offset=(0.0, 0.2, 0.0))
        with self.assertRaises(checks.MdSystemError) as caught:
            checks.interface_report(protein, peptide)
        self.assertIn("fusion threshold", str(caught.exception))

    def test_a_peptide_out_of_contact_is_refused_as_a_frame_warning(self):
        protein = alanine_chain("A", 8, first_seqid=11)
        peptide = alanine_chain("P", 3, offset=(0.0, 40.0, 0.0))
        with self.assertRaises(checks.MdSystemError) as caught:
            checks.interface_report(protein, peptide)
        self.assertIn("not in contact", str(caught.exception))
        self.assertIn("same frame", str(caught.exception))

    def test_a_non_protein_atom_in_the_protein_selection_is_refused(self):
        protein = alanine_chain("A", 8, first_seqid=11)
        protein.add_residue(component("ANP", 600, position=(5.0, 3.0, 0.0)))
        peptide = alanine_chain("P", 3, offset=(0.0, 3.5, 0.0))
        with self.assertRaises(checks.MdSystemError) as caught:
            checks.interface_report(protein, peptide)
        self.assertIn("non-amino-acid atoms", str(caught.exception))

    def test_rebuilding_the_chain_from_its_residues_removes_the_component(self):
        # This is how the preparation stage avoids pooling a cofactor that
        # shares an author chain with the protein, as ANP does in the prepared
        # receptor.
        protein = alanine_chain("A", 8, first_seqid=11)
        protein.add_residue(component("ANP", 600, position=(5.0, 3.0, 0.0)))
        peptide = alanine_chain("P", 3, offset=(0.0, 3.5, 0.0))
        filtered = checks.chain_from_residues(
            "A", peptide_geometry.amino_acid_residues(protein)
        )
        record = checks.interface_report(filtered, peptide)
        self.assertEqual(
            record["contacts"]["target_heavy_atoms"],
            8 * 5 + 1,
        )

    def test_residual_clashes_are_recorded_without_blocking(self):
        # The closest pair is 1.27 A apart: a clash by any radius-based
        # definition, but above the 1.0 A fusion threshold, so it is reported
        # and minimisation is what deals with it.
        protein = alanine_chain("A", 8, first_seqid=11)
        peptide = alanine_chain("P", 3, offset=(0.0, 2.5, 0.0))
        record = checks.interface_report(protein, peptide)
        self.assertGreater(record["clash_summary"]["total_clashes"], 0)
        self.assertIn("not treated as blocking", record["interpretation"])


class ProteinProvenanceTests(unittest.TestCase):
    def record(self, **overrides):
        base = {
            "protein_chain": "A",
            "protein_residues": 463,
            "protein_atoms": 3548,
            "hydrogens_added": False,
            "missing_residues_rebuilt": False,
            "replacements": [["15", "MSE", "MET"]],
            "added_atoms": [["15", "SD"], ["473", "OXT"]],
            "terminal_model": "Free termini on resolved segment",
        }
        base.update(overrides)
        return base

    @staticmethod
    def composition(residues=463, atoms=3548):
        return {"residues": residues, "heavy_atoms": atoms}

    def test_matching_counts_are_accepted_with_the_limitation_recorded(self):
        record = checks.check_protein_provenance(
            self.record(), self.composition(), "A"
        )
        self.assertEqual(record["residues"], 463)
        self.assertIn("not by digest", record["limitation"])

    def test_a_residue_count_disagreement_is_refused(self):
        with self.assertRaises(checks.MdSystemError) as caught:
            checks.check_protein_provenance(
                self.record(), self.composition(residues=462), "A"
            )
        self.assertIn("463 residues", str(caught.exception))

    def test_an_atom_count_disagreement_is_refused(self):
        with self.assertRaises(checks.MdSystemError):
            checks.check_protein_provenance(
                self.record(), self.composition(atoms=3547), "A"
            )

    def test_a_chain_disagreement_is_refused(self):
        with self.assertRaises(checks.MdSystemError):
            checks.check_protein_provenance(
                self.record(), self.composition(), "B"
            )

    def test_a_structure_that_already_has_hydrogens_is_refused(self):
        with self.assertRaises(checks.MdSystemError) as caught:
            checks.check_protein_provenance(
                self.record(hydrogens_added=True), self.composition(), "A"
            )
        self.assertIn("assigns hydrogens itself", str(caught.exception))

    def test_rebuilt_residues_are_refused_as_invented_coordinates(self):
        with self.assertRaises(checks.MdSystemError) as caught:
            checks.check_protein_provenance(
                self.record(missing_residues_rebuilt=True),
                self.composition(),
                "A",
            )
        self.assertIn("invented coordinates", str(caught.exception))

    def test_an_incomplete_record_names_what_is_missing(self):
        incomplete = self.record()
        del incomplete["terminal_model"]
        with self.assertRaises(checks.MdSystemError) as caught:
            checks.check_protein_provenance(
                incomplete, self.composition(), "A"
            )
        self.assertIn("terminal_model", str(caught.exception))


class PeptideProvenanceTests(unittest.TestCase):
    REFERENCE_DIGEST = "a" * 64

    def record(self, **overrides):
        base = {
            "design_id": "spec_0574",
            "designed_sequence": "SRGSGTSF",
            "structure_intact": True,
            "blocking_issues": [],
            "inputs": {
                "reference_structure": "receptors/murc_prepared.pdb",
                "reference_structure_sha256": self.REFERENCE_DIGEST,
                "reference_chain": "A",
            },
            "protein_superposition": {"rmsd_angstrom": 0.4443},
        }
        base.update(overrides)
        return base

    def test_a_matching_record_binds_the_alignment_reference(self):
        record = checks.check_peptide_provenance(
            self.record(), "SRGSGTSF", "spec_0574", self.REFERENCE_DIGEST
        )
        self.assertEqual(
            record["alignment_reference_sha256"], self.REFERENCE_DIGEST
        )
        self.assertTrue(record["pose_structure_intact"])

    def test_a_different_frame_reference_file_is_refused(self):
        with self.assertRaises(checks.MdSystemError) as caught:
            checks.check_peptide_provenance(
                self.record(), "SRGSGTSF", "spec_0574", "b" * 64
            )
        self.assertIn("not the structure the peptide was", str(caught.exception))

    def test_a_sequence_disagreement_is_refused(self):
        with self.assertRaises(checks.MdSystemError):
            checks.check_peptide_provenance(
                self.record(), "SRGSGTSG", "spec_0574", self.REFERENCE_DIGEST
            )

    def test_a_design_id_disagreement_is_refused(self):
        with self.assertRaises(checks.MdSystemError):
            checks.check_peptide_provenance(
                self.record(), "SRGSGTSF", "spec_0575", self.REFERENCE_DIGEST
            )

    def test_a_pose_the_stage_itself_called_broken_is_refused(self):
        with self.assertRaises(checks.MdSystemError) as caught:
            checks.check_peptide_provenance(
                self.record(
                    structure_intact=False,
                    blocking_issues=["peptide chain broken at ALA3-ALA4"],
                ),
                "SRGSGTSF",
                "spec_0574",
                self.REFERENCE_DIGEST,
            )
        self.assertIn("chain broken", str(caught.exception))

    def test_a_record_without_a_reference_checksum_is_refused(self):
        broken = self.record()
        del broken["inputs"]["reference_structure_sha256"]
        with self.assertRaises(checks.MdSystemError) as caught:
            checks.check_peptide_provenance(
                broken, "SRGSGTSF", "spec_0574", self.REFERENCE_DIGEST
            )
        self.assertIn("does not record the alignment reference", str(caught.exception))


class OxtProvenanceTests(unittest.TestCase):
    ALIGNED_DIGEST = "c" * 64

    def record(self, placed=True, digest=None):
        return {
            "c_terminal_oxt": (
                {"placed": True, "bond_length_angstrom": 1.25}
                if placed
                else {"placed": False, "reason": "flag not given"}
            ),
            "inputs": {
                "aligned_peptide_pdb_sha256": digest or self.ALIGNED_DIGEST
            },
        }

    def test_a_placed_oxt_is_accepted_and_labelled_constructed(self):
        record = checks.check_oxt_provenance(
            self.record(), self.ALIGNED_DIGEST
        )
        self.assertTrue(record["oxt_placed"])
        self.assertIn("idealised geometry", record["limitation"])

    def test_an_unplaced_oxt_is_refused_as_unaccounted_for(self):
        with self.assertRaises(checks.MdSystemError) as caught:
            checks.check_oxt_provenance(
                self.record(placed=False), self.ALIGNED_DIGEST
            )
        self.assertIn("unaccounted for", str(caught.exception))

    def test_a_ligand_record_made_from_another_pose_is_refused(self):
        with self.assertRaises(checks.MdSystemError) as caught:
            checks.check_oxt_provenance(self.record(), "d" * 64)
        self.assertIn("different aligned peptide", str(caught.exception))

    def test_a_record_without_the_oxt_field_is_refused(self):
        with self.assertRaises(checks.MdSystemError):
            checks.check_oxt_provenance({"inputs": {}}, None)


class MergedComplexTests(unittest.TestCase):
    def test_the_protein_is_written_first_and_the_peptide_second(self):
        protein = peptide_geometry.amino_acid_residues(
            alanine_chain("A", 4, first_seqid=11)
        )
        peptide = peptide_geometry.amino_acid_residues(
            alanine_chain("P", 3, offset=(0.0, 3.5, 0.0))
        )
        merged = checks.merged_complex_structure(protein, peptide, "A", "P")
        chains = [chain.name for chain in merged[0]]
        self.assertEqual(chains, ["A", "P"])
        self.assertEqual(len(merged[0]["A"]), 4)
        self.assertEqual(len(merged[0]["P"]), 3)

    def test_atom_counts_are_the_sum_of_the_two_inputs(self):
        protein = peptide_geometry.amino_acid_residues(
            alanine_chain("A", 4, first_seqid=11)
        )
        peptide = peptide_geometry.amino_acid_residues(
            alanine_chain("P", 3, offset=(0.0, 3.5, 0.0))
        )
        merged = checks.merged_complex_structure(protein, peptide, "A", "P")
        total = sum(
            len(residue)
            for chain in merged[0]
            for residue in chain
        )
        # Four and three alanines, five heavy atoms each, plus one OXT per
        # chain: 4*5 + 1 + 3*5 + 1 = 37.
        self.assertEqual(total, 37)

    def test_hydrogens_present_on_input_are_not_carried_across(self):
        chain = alanine_chain("P", 2)
        chain[0].add_atom(atom("HA", "H", (0.0, 0.0, 5.0)))
        peptide = peptide_geometry.amino_acid_residues(chain)
        protein = peptide_geometry.amino_acid_residues(
            alanine_chain("A", 3, first_seqid=11)
        )
        merged = checks.merged_complex_structure(protein, peptide, "A", "P")
        names = {
            site.name
            for c in merged[0] for residue in c for site in residue
        }
        self.assertNotIn("HA", names)

    def test_coordinates_are_copied_without_any_transform(self):
        protein_chain = alanine_chain("A", 3, first_seqid=11)
        peptide_chain = alanine_chain("P", 3, offset=(0.0, 3.5, 0.0))
        protein = peptide_geometry.amino_acid_residues(protein_chain)
        peptide = peptide_geometry.amino_acid_residues(peptide_chain)
        merged = checks.merged_complex_structure(protein, peptide, "A", "P")
        original = peptide[0]["CA"][0].pos
        copied = merged[0]["P"][0]["CA"][0].pos
        self.assertAlmostEqual(original.dist(copied), 0.0, places=9)

    def test_a_shared_chain_identifier_is_refused(self):
        protein = peptide_geometry.amino_acid_residues(
            alanine_chain("A", 3, first_seqid=11)
        )
        peptide = peptide_geometry.amino_acid_residues(alanine_chain("A", 3))
        with self.assertRaises(checks.MdSystemError) as caught:
            checks.merged_complex_structure(protein, peptide, "A", "A")
        self.assertIn("share chain identifier", str(caught.exception))

    def test_the_merged_structure_survives_a_pdb_round_trip(self):
        protein = peptide_geometry.amino_acid_residues(
            alanine_chain("A", 4, first_seqid=11)
        )
        peptide = peptide_geometry.amino_acid_residues(
            alanine_chain("P", 3, offset=(0.0, 3.5, 0.0))
        )
        merged = checks.merged_complex_structure(protein, peptide, "A", "P")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "complex.pdb"
            merged.write_pdb(str(path))
            reread = peptide_geometry.read_structure(path)
            self.assertEqual(
                [chain.name for chain in reread[0]], ["A", "P"]
            )
            self.assertEqual(
                peptide_geometry.one_letter_sequence(reread[0]["P"]), "AAA"
            )


class ProvenanceHelperTests(unittest.TestCase):
    def test_the_checksum_helper_matches_a_known_digest(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "example.txt"
            path.write_bytes(b"")
            # SHA-256 of the empty byte string.
            self.assertEqual(
                checks.file_sha256(path),
                "e3b0c44298fc1c149afbf4c8996fb924"
                "27ae41e4649b934ca495991b7852b855",
            )

    def test_the_git_revision_reads_this_repository(self):
        record = checks.git_revision(REPOSITORY_ROOT)
        self.assertIsNotNone(record["revision"])
        self.assertEqual(len(record["revision"]), 40)
        self.assertRegex(record["revision"], r"^[0-9a-f]{40}$")

    def test_a_directory_that_is_not_a_repository_reports_why(self):
        with tempfile.TemporaryDirectory() as directory:
            record = checks.git_revision(Path(directory))
            self.assertIsNone(record["revision"])
            self.assertIn("reason", record)

    def test_a_worktree_pointer_is_followed_to_the_common_refs(self):
        # The repository this test runs in may itself be a worktree, whose
        # .git is a file. Either way the revision must resolve, which is what
        # the test above asserts; here the pointer form is asserted to be
        # handled rather than mistaken for a directory.
        git_path = REPOSITORY_ROOT / ".git"
        record = checks.git_revision(REPOSITORY_ROOT)
        if git_path.is_file():
            self.assertTrue(
                git_path.read_text().startswith("gitdir:"),
                "a .git file should be a gitdir pointer",
            )
        self.assertIsNotNone(record["revision"])

    def test_software_versions_name_the_libraries_the_checks_use(self):
        versions = checks.software_versions()
        self.assertEqual(set(versions), {"python", "gemmi", "numpy"})
        self.assertEqual(versions["gemmi"], gemmi.__version__)


class ExclusionPolicyTests(unittest.TestCase):
    def test_every_excluded_component_carries_a_reason(self):
        for name, reason in checks.EXCLUDED_COMPONENTS.items():
            self.assertTrue(reason.strip(), f"{name} has no recorded reason")

    def test_the_benchmark_excludes_the_components_the_task_names(self):
        for name in ("UMA", "ANP", "MN", "HOH"):
            self.assertIn(name, checks.EXCLUDED_COMPONENTS)


class ProteinChainTests(unittest.TestCase):
    def test_a_well_formed_protein_chain_produces_a_complete_record(self):
        model = model_of(alanine_chain("A", 6, first_seqid=11))
        chain, residues, record = checks.check_protein_chain(model, "A")
        self.assertEqual(chain.name, "A")
        self.assertEqual(len(residues), 6)
        self.assertEqual(record["sequence"], "AAAAAA")
        self.assertEqual(record["numbering"]["first_author_number"], 11)
        self.assertTrue(record["termini"]["c_terminal_has_oxt"])
        self.assertEqual(record["disulfides"]["disulfide_pairs"], [])

    def test_a_chain_with_no_amino_acids_is_refused(self):
        solvent = gemmi.Chain("A")
        solvent.add_residue(water(1))
        with self.assertRaises(checks.MdSystemError) as caught:
            checks.check_protein_chain(model_of(solvent), "A")
        self.assertIn("no amino-acid residues", str(caught.exception))

    def test_protonation_sensitive_residues_are_listed_not_counted(self):
        chain = alanine_chain("A", 3, first_seqid=11)
        histidine = gemmi.Residue()
        histidine.name = "HIS"
        histidine.seqid = gemmi.SeqId(20, " ")
        histidine.add_atom(atom("CA", "C", (30.0, 0.0, 0.0)))
        chain.add_residue(histidine)
        residues = peptide_geometry.amino_acid_residues(chain)
        record = checks.protonation_sensitive_residues(residues)
        self.assertEqual(record["histidines"], ["HIS20"])


if __name__ == "__main__":
    unittest.main()
