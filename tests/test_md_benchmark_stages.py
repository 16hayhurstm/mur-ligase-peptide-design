"""Tests for the two executable MD benchmark stages.

**These tests require the Epicac `murc-md` environment and skip without it.**
Both stage scripts import OpenMM at module level, so none of this can run on a
machine with no MD environment; what can be tested without one lives in
`test_md_complex_checks.py` and `test_md_throughput.py`, which run anywhere.

Nothing here runs a simulation. The tests cover refusal to overwrite, the
digest check that binds a benchmark to its prepared system, the charge and box
checks, the protonation record, the solvent census and the MM/GBSA
partitioning, each on a hand-built topology or system whose answer is
arithmetic. The end-to-end preparation of the real complex is an integration
check on Epicac, not a unit test, and is not attempted here.

Run on Epicac with:

    conda activate murc-md
    python -m unittest discover -s tests -t tests \
        -p test_md_benchmark_stages.py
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

    import benchmark_md_throughput as benchmark
    import prepare_md_peptide_system as prepare

    MD_ENVIRONMENT = True
except ImportError:  # pragma: no cover - exercised wherever OpenMM is absent
    MD_ENVIRONMENT = False

SKIP_REASON = (
    "requires the Epicac murc-md environment (OpenMM); not available here"
)


@unittest.skipUnless(MD_ENVIRONMENT, SKIP_REASON)
class OverwriteRefusalTests(unittest.TestCase):
    """Neither stage may write into a directory that already exists."""

    def test_preparation_refuses_an_existing_output_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            out_dir = Path(directory) / "already_here"
            out_dir.mkdir()
            args = prepare.build_parser().parse_args([
                "--protein-structure", "absent_protein.pdb",
                "--protein-record", "absent_protein.json",
                "--peptide-structure", "absent_peptide.pdb",
                "--peptide-pose-record", "absent_pose.json",
                "--peptide-ligand-record", "absent_ligand.json",
                "--designed-sequence", "AAA",
                "--design-id", "fixture",
                "--frame-reference", "absent_reference.pdb",
                "--out-dir", str(out_dir),
            ])
            with self.assertRaises(prepare.SystemPreparationError) as caught:
                prepare.prepare(args)
            self.assertIn("Refusing to write into", str(caught.exception))

    def test_preparation_refuses_before_reading_any_input(self):
        # The inputs above do not exist. The refusal must come from the output
        # directory check, not from a missing input, or the guard would depend
        # on the inputs happening to be absent.
        with tempfile.TemporaryDirectory() as directory:
            out_dir = Path(directory) / "already_here"
            out_dir.mkdir()
            args = prepare.build_parser().parse_args([
                "--protein-structure", "absent_protein.pdb",
                "--protein-record", "absent_protein.json",
                "--peptide-structure", "absent_peptide.pdb",
                "--peptide-pose-record", "absent_pose.json",
                "--peptide-ligand-record", "absent_ligand.json",
                "--designed-sequence", "AAA",
                "--design-id", "fixture",
                "--frame-reference", "absent_reference.pdb",
                "--out-dir", str(out_dir),
            ])
            with self.assertRaises(prepare.SystemPreparationError) as caught:
                prepare.prepare(args)
            self.assertNotIn("not found", str(caught.exception))

    def test_the_benchmark_refuses_an_existing_output_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            out_dir = Path(directory) / "already_here"
            out_dir.mkdir()
            args = benchmark.build_parser().parse_args([
                "--system-dir", directory,
                "--out-dir", str(out_dir),
            ])
            with self.assertRaises(benchmark.BenchmarkError) as caught:
                benchmark.run_benchmark(args)
            self.assertIn("Refusing to write into", str(caught.exception))


@unittest.skipUnless(MD_ENVIRONMENT, SKIP_REASON)
class PreparedSystemBindingTests(unittest.TestCase):
    """A benchmark must run on the bytes its preparation manifest describes."""

    def write_system_dir(self, directory: Path, correct_digests: bool) -> Path:
        system_dir = directory / "system"
        system_dir.mkdir()
        system_xml = system_dir / "system.xml"
        solvated_pdb = system_dir / "system_solvated.pdb"
        system_xml.write_text("<System/>")
        solvated_pdb.write_text("END\n")
        digest = prepare.md_complex_checks.file_sha256
        manifest = {
            "outputs": {
                "system_xml_sha256": (
                    digest(system_xml) if correct_digests else "0" * 64
                ),
                "system_solvated_pdb_sha256": (
                    digest(solvated_pdb) if correct_digests else "0" * 64
                ),
            }
        }
        (system_dir / "preparation_manifest.json").write_text(
            json.dumps(manifest)
        )
        return system_dir

    def test_a_missing_manifest_is_refused_with_the_stage_to_run_first(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(benchmark.BenchmarkError) as caught:
                benchmark.load_prepared_system(Path(directory))
            self.assertIn("prepare_md_peptide_system.py", str(caught.exception))

    def test_a_system_file_that_does_not_match_the_manifest_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            system_dir = self.write_system_dir(Path(directory), False)
            with self.assertRaises(benchmark.BenchmarkError) as caught:
                benchmark.load_prepared_system(system_dir)
            self.assertIn("not the prepared system", str(caught.exception))

    def test_a_missing_system_file_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            system_dir = self.write_system_dir(Path(directory), True)
            (system_dir / "system.xml").unlink()
            with self.assertRaises(benchmark.BenchmarkError) as caught:
                benchmark.load_prepared_system(system_dir)
            self.assertIn("Prepared system file missing", str(caught.exception))


@unittest.skipUnless(MD_ENVIRONMENT, SKIP_REASON)
class ChargeAndBoxTests(unittest.TestCase):
    @staticmethod
    def system_with_charges(charges):
        system = openmm.System()
        force = openmm.NonbondedForce()
        for charge in charges:
            system.addParticle(1.0 * unit.amu)
            force.addParticle(charge, 0.3, 0.5)
        system.addForce(force)
        return system

    def test_the_total_charge_is_summed_from_the_nonbonded_force(self):
        system = self.system_with_charges([0.5, -0.25, -0.25])
        charge, source = prepare.total_charge(system)
        self.assertAlmostEqual(charge, 0.0, places=9)
        self.assertIn("NonbondedForce", source)

    def test_a_net_charge_is_reported_with_its_sign(self):
        system = self.system_with_charges([1.0, -0.5])
        charge, _ = prepare.total_charge(system)
        self.assertAlmostEqual(charge, 0.5, places=9)

    def test_a_system_with_no_nonbonded_force_is_refused(self):
        system = openmm.System()
        system.addParticle(1.0 * unit.amu)
        with self.assertRaises(prepare.SystemPreparationError) as caught:
            prepare.total_charge(system)
        self.assertIn("no NonbondedForce", str(caught.exception))

    @staticmethod
    def cubic_system(edge_nanometres):
        system = openmm.System()
        system.addParticle(1.0 * unit.amu)
        edge = edge_nanometres
        system.setDefaultPeriodicBoxVectors(
            openmm.Vec3(edge, 0, 0) * unit.nanometer,
            openmm.Vec3(0, edge, 0) * unit.nanometer,
            openmm.Vec3(0, 0, edge) * unit.nanometer,
        )
        return system

    def test_an_adequate_box_is_recorded_with_its_edges_and_volume(self):
        record = prepare.box_record(self.cubic_system(8.0))
        self.assertEqual(record["edge_lengths_nanometres"], [8.0, 8.0, 8.0])
        self.assertAlmostEqual(
            record["volume_cubic_nanometres"], 512.0, places=3
        )

    def test_a_box_too_small_for_the_cutoff_is_refused(self):
        # PME needs every box vector to exceed twice the 1.0 nm cutoff.
        with self.assertRaises(prepare.SystemPreparationError) as caught:
            prepare.box_record(self.cubic_system(1.9))
        self.assertIn("twice the", str(caught.exception))
        self.assertIn("padding", str(caught.exception))

    def test_a_box_exactly_twice_the_cutoff_is_refused(self):
        # The requirement is strict: equal is not greater.
        with self.assertRaises(prepare.SystemPreparationError):
            prepare.box_record(self.cubic_system(2.0))


@unittest.skipUnless(MD_ENVIRONMENT, SKIP_REASON)
class TopologyRecordTests(unittest.TestCase):
    @staticmethod
    def topology(chains):
        """Build a topology from (chain id, [(residue name, [atom names])])."""
        topology = app.Topology()
        for chain_id, residues in chains:
            chain = topology.addChain(chain_id)
            for index, (name, atom_names) in enumerate(residues, start=1):
                residue = topology.addResidue(name, chain, id=str(index))
                for atom_name in atom_names:
                    element = app.element.get_by_symbol(
                        "H" if atom_name.startswith("H") else atom_name[0]
                    )
                    topology.addAtom(atom_name, element, residue)
        return topology

    def solvated_topology(self):
        return self.topology([
            ("A", [("ALA", ["N", "CA", "C", "O"]),
                   ("HIS", ["N", "CA", "C", "O"])]),
            ("P", [("SER", ["N", "CA", "C", "O", "OXT"])]),
            ("B", [("HOH", ["O", "H1", "H2"]),
                   ("HOH", ["O", "H1", "H2"]),
                   ("NA", ["NA"]),
                   ("CL", ["CL"])]),
        ])

    def test_the_solvent_census_separates_solute_water_and_ions(self):
        census = prepare.solvent_census(self.solvated_topology())
        self.assertEqual(census["water_molecules"], 2)
        self.assertEqual(census["ions"], {"CL": 1, "NA": 1})
        self.assertEqual(census["ion_total"], 2)
        self.assertEqual(census["solute_atoms"], 13)
        self.assertEqual(census["solvent_atoms"], 8)
        self.assertEqual(census["total_atoms"], 21)

    def test_the_mmgbsa_partition_records_contiguous_zero_based_ranges(self):
        partition = prepare.mmgbsa_partition(
            self.solvated_topology(), "A", "P"
        )
        self.assertEqual(partition["receptor"]["atoms"], 8)
        self.assertEqual(partition["receptor"]["first_atom_index"], 0)
        self.assertEqual(partition["receptor"]["last_atom_index"], 7)
        self.assertEqual(partition["peptide"]["atoms"], 5)
        self.assertEqual(partition["peptide"]["first_atom_index"], 8)
        self.assertEqual(partition["peptide"]["last_atom_index"], 12)
        self.assertEqual(partition["receptor"]["residues"], 2)
        self.assertEqual(partition["peptide"]["residues"], 1)
        self.assertIn("one-based", partition["note"])

    def test_a_non_contiguous_solute_is_refused(self):
        # Solvent written between the two solute chains would make the peptide
        # non-contiguous, and no single AMBER mask could express it.
        split = app.Topology()
        chain_a = split.addChain("A")
        residue = split.addResidue("ALA", chain_a, id="1")
        split.addAtom("N", app.element.nitrogen, residue)
        chain_b = split.addChain("B")
        water = split.addResidue("HOH", chain_b, id="2")
        split.addAtom("O", app.element.oxygen, water)
        chain_a_again = split.addChain("A")
        residue_two = split.addResidue("ALA", chain_a_again, id="3")
        split.addAtom("CA", app.element.carbon, residue_two)
        chain_p = split.addChain("P")
        peptide = split.addResidue("SER", chain_p, id="4")
        split.addAtom("N", app.element.nitrogen, peptide)
        with self.assertRaises(prepare.SystemPreparationError) as caught:
            prepare.mmgbsa_partition(split, "A", "P")
        self.assertIn("contiguous atom range", str(caught.exception))
        self.assertIn("mask", str(caught.exception))

    def test_an_absent_peptide_chain_is_refused(self):
        with self.assertRaises(prepare.SystemPreparationError) as caught:
            prepare.mmgbsa_partition(self.solvated_topology(), "A", "Q")
        self.assertIn("No atoms found", str(caught.exception))


@unittest.skipUnless(MD_ENVIRONMENT, SKIP_REASON)
class HydrogenRecordTests(unittest.TestCase):
    @staticmethod
    def topology():
        topology = app.Topology()
        chain = topology.addChain("A")
        for index, name in enumerate(("ALA", "HIS", "CYS"), start=11):
            residue = topology.addResidue(name, chain, id=str(index))
            for atom_name in ("N", "CA", "C", "O"):
                element = app.element.get_by_symbol(atom_name[0])
                topology.addAtom(atom_name, element, residue)
        return topology

    def test_every_chosen_variant_is_recorded_individually(self):
        record = prepare.hydrogen_record(
            self.topology(), [None, "HIE", "CYX"], 7.4
        )
        self.assertEqual(record["modelled_ph"], 7.4)
        self.assertEqual(len(record["variants_chosen"]), 2)
        self.assertEqual(record["histidine_variants"][0]["residue"], "HIS12")
        self.assertEqual(record["histidine_variant_counts"], {"HIE": 1})

    def test_an_unrecognised_variant_is_refused_rather_than_recorded(self):
        with self.assertRaises(prepare.SystemPreparationError) as caught:
            prepare.hydrogen_record(
                self.topology(), [None, "HIX", None], 7.4
            )
        self.assertIn("unrecognised variant", str(caught.exception))

    def test_a_variant_list_that_does_not_key_the_residues_is_refused(self):
        with self.assertRaises(prepare.SystemPreparationError) as caught:
            prepare.hydrogen_record(self.topology(), [None, "HIE"], 7.4)
        self.assertIn("could not be keyed", str(caught.exception))

    def test_the_terminal_state_of_each_chain_is_recorded(self):
        record = prepare.hydrogen_record(
            self.topology(), [None, "HIE", "CYX"], 7.4
        )
        self.assertEqual(len(record["termini"]), 1)
        self.assertEqual(record["termini"][0]["n_terminal_residue"], "ALA11")
        self.assertEqual(record["termini"][0]["c_terminal_residue"], "CYS13")
        self.assertFalse(record["termini"][0]["c_terminal_has_oxt"])

    def test_the_record_states_that_the_ph_is_an_assumption(self):
        record = prepare.hydrogen_record(
            self.topology(), [None, "HIE", "CYX"], 7.4
        )
        joined = " ".join(record["assumptions"])
        self.assertIn("modelling assumption", joined)
        self.assertIn("No pKa calculation", joined)


@unittest.skipUnless(MD_ENVIRONMENT, SKIP_REASON)
class BenchmarkSettingTests(unittest.TestCase):
    def test_the_default_settings_are_the_ones_the_benchmark_specifies(self):
        args = benchmark.build_parser().parse_args([
            "--system-dir", "system", "--out-dir", "out",
        ])
        self.assertEqual(args.platform, "CUDA")
        self.assertEqual(args.precision, "mixed")
        self.assertEqual(args.timestep_femtoseconds, 2.0)
        self.assertEqual(args.temperature_kelvin, 300.0)
        self.assertEqual(args.pressure_bar, 1.0)
        self.assertEqual(args.warm_up_picoseconds, 50.0)
        self.assertEqual(args.block_picoseconds, 100.0)
        self.assertEqual(args.blocks, 2)
        self.assertEqual(args.trajectory_interval_picoseconds, 10.0)
        self.assertEqual(args.wall_clock_limit_seconds, 1800.0)

    def test_the_preparation_defaults_are_the_ones_the_benchmark_specifies(self):
        args = prepare.build_parser().parse_args([
            "--protein-structure", "p.pdb", "--protein-record", "p.json",
            "--peptide-structure", "l.pdb", "--peptide-pose-record", "l.json",
            "--peptide-ligand-record", "g.json", "--designed-sequence", "AAA",
            "--design-id", "fixture", "--frame-reference", "r.pdb",
            "--out-dir", "out",
        ])
        self.assertEqual(args.ph, 7.4)
        self.assertEqual(args.padding_nanometres, 1.0)
        self.assertEqual(args.ionic_strength_molar, 0.15)
        self.assertEqual(args.protein_chain, "A")
        self.assertEqual(args.peptide_chain, "P")

    def test_a_block_that_is_not_a_whole_number_of_chunks_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            args = benchmark.build_parser().parse_args([
                "--system-dir", directory,
                "--out-dir", str(Path(directory) / "out"),
                "--block-picoseconds", "100",
                "--chunk-picoseconds", "30",
            ])
            with self.assertRaises(benchmark.BenchmarkError) as caught:
                benchmark.run_benchmark(args)
            self.assertIn("whole number of", str(caught.exception))

    def test_the_force_field_is_ff14sb_with_tip3p(self):
        self.assertEqual(
            prepare.PROTEIN_FORCE_FIELD, "amber14/protein.ff14SB.xml"
        )
        self.assertEqual(prepare.WATER_FORCE_FIELD, "amber14/tip3p.xml")

    def test_the_force_fields_named_are_ones_openmm_can_load(self):
        # Loading the force field is what establishes that the file names are
        # right. A typo in either would otherwise surface only during a real
        # run, after the structural checks had already passed.
        field = app.ForceField(
            prepare.PROTEIN_FORCE_FIELD, prepare.WATER_FORCE_FIELD
        )
        self.assertIsNotNone(field)


if __name__ == "__main__":
    unittest.main()
