"""Tests for the MM/GBSA cost stage's input binding and refusals.

These run anywhere: `benchmark_mmgbsa_cost` imports only the standard library,
`md_complex_checks` (Gemmi and NumPy) and `mmgbsa_cost`, so the guards that
decide whether a timing run may start at all can be tested without
AmberTools. Nothing here runs cpptraj, MMPBSA.py or a simulation: the
subprocess stages require the Epicac `murc-md` environment and are covered by
the integration commands in `md/mmgbsa_cost_benchmark.md`.

The checks tested here are the ones that stop a cost measurement being made
against the wrong inputs: topologies that failed validation, a prmtop replaced
after export, a trajectory that is not the recorded one, and an output
directory that already exists.
"""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPOSITORY_ROOT / "python"))

import benchmark_mmgbsa_cost as cost_benchmark  # noqa: E402
import mmgbsa_cost  # noqa: E402

sys.path.insert(0, str(REPOSITORY_ROOT / "tests"))

from test_mmgbsa_cost import write_dcd_with_frames  # noqa: E402

# A small atom count, so a 20-frame fixture stays a few hundred kilobytes. The
# real system has 61,593 atoms; nothing tested here depends on the number, only
# on it being larger than the stripped complex's.
FIXTURE_ATOMS = 500

TOPOLOGY_FILES = (
    "complex_solvated.prmtop",
    "complex_dry.prmtop",
    "receptor_dry.prmtop",
    "peptide_dry.prmtop",
)


def write_topology_dir(
    directory: Path,
    validated: bool = True,
    tamper: bool = False,
    omit_reference_pdb: bool = False,
) -> Path:
    """Write a topology directory whose digests match its manifest.

    The prmtop contents are placeholder text: nothing here reads a prmtop, and
    what is under test is whether the digests bind the files to the manifest,
    which is true of any bytes.
    """
    topology_dir = directory / "topologies"
    topology_dir.mkdir()
    outputs = {}
    for name in TOPOLOGY_FILES:
        text = f"placeholder for {name}\n"
        (topology_dir / name).write_text(text)
        outputs[name.replace(".prmtop", "")] = {
            "path": str(topology_dir / name),
            "sha256": hashlib.sha256(text.encode()).hexdigest(),
        }
    if tamper:
        (topology_dir / "complex_dry.prmtop").write_text("something else\n")
    if not omit_reference_pdb:
        (topology_dir / "complex_dry.pdb").write_text(
            "ATOM      1  N   ALA A   1      11.1  13.2   2.1  1.00  0.00\n"
        )
    (topology_dir / "topology_manifest.json").write_text(json.dumps({
        "validated": validated,
        "failures": [] if validated else ["dry_complex_exceptions"],
        "outputs": outputs,
        "gb_model": mmgbsa_cost.gb_model_record(),
        "software": {"parmed": "4.2.2", "openmm": "8.1.1"},
        "stage_seconds": {"topology_preparation_total": 42.0},
        "partition": {"masks": {
            "receptor": ":1-463",
            "peptide": ":464-471",
            "solvent_strip": mmgbsa_cost.solvent_strip_mask(),
        }},
    }))
    return topology_dir


def write_throughput_dir(
    directory: Path, frames: int = 20, frames_expected: int = 20,
    unit_cell: bool = True,
) -> Path:
    """Write a throughput directory holding a DCD header and a result record.

    `unit_cell` defaults to True, matching what OpenMM's DCDReporter writes for
    a periodic system: each frame carries its own box, which an NPT trajectory
    must have for imaging to be correct.
    """
    throughput_dir = directory / "throughput"
    throughput_dir.mkdir()
    # Edges that vary slightly from frame to frame, as an NPT trajectory's do
    # under the barostat. These are the boxes imaging would use.
    edges = [(86.751 - index * 0.01,) * 3 for index in range(frames)]
    write_dcd_with_frames(
        throughput_dir / "timed_blocks.dcd", edges, atoms=FIXTURE_ATOMS,
        unit_cell=unit_cell,
    )
    (throughput_dir / "throughput_result.json").write_text(json.dumps({
        "inputs": {"design_id": "spec_0106"},
        "aggregate_throughput": {"simulated_nanoseconds": 0.2},
        "trajectory": {
            "frames_expected": frames_expected,
            "interval_picoseconds": 10.0,
        },
    }))
    return throughput_dir


class TopologyBindingTests(unittest.TestCase):
    """Which exported topologies a timing run may be made against."""

    def test_a_validated_set_with_matching_digests_is_accepted(self):
        with tempfile.TemporaryDirectory() as directory:
            topology_dir = write_topology_dir(Path(directory))
            loaded = cost_benchmark.load_topologies(topology_dir)
        self.assertEqual(len(loaded["sha256"]), 4)
        self.assertEqual(loaded["manifest"]["gb_model"]["igb"], 2)

    def test_topologies_that_failed_validation_are_refused(self):
        # Timing a calculation on topologies whose conversion could not be
        # validated would give a duration for a calculation nobody should run.
        with tempfile.TemporaryDirectory() as directory:
            topology_dir = write_topology_dir(Path(directory), validated=False)
            with self.assertRaises(cost_benchmark.MmgbsaBenchmarkError) as caught:
                cost_benchmark.load_topologies(topology_dir)
        self.assertIn("did not pass validation", str(caught.exception))

    def test_a_prmtop_replaced_after_export_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            topology_dir = write_topology_dir(Path(directory), tamper=True)
            with self.assertRaises(cost_benchmark.MmgbsaBenchmarkError) as caught:
                cost_benchmark.load_topologies(topology_dir)
        self.assertIn("not the exported topology", str(caught.exception))

    def test_a_missing_reference_pdb_is_refused(self):
        # Without it the processed trajectory's atom identity cannot be
        # checked against the topology the energies would be evaluated with.
        with tempfile.TemporaryDirectory() as directory:
            topology_dir = write_topology_dir(
                Path(directory), omit_reference_pdb=True
            )
            with self.assertRaises(cost_benchmark.MmgbsaBenchmarkError) as caught:
                cost_benchmark.load_topologies(topology_dir)
        self.assertIn("complex_dry.pdb", str(caught.exception))

    def test_a_directory_with_no_manifest_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(cost_benchmark.MmgbsaBenchmarkError) as caught:
                cost_benchmark.load_topologies(Path(directory))
        self.assertIn("topology_manifest.json", str(caught.exception))


class TrajectoryBindingTests(unittest.TestCase):
    """Binding the cost measurement to one recorded MD benchmark."""

    def test_the_trajectory_header_is_read_and_the_record_loaded(self):
        with tempfile.TemporaryDirectory() as directory:
            throughput_dir = write_throughput_dir(Path(directory))
            loaded = cost_benchmark.load_trajectory(throughput_dir, None)
        self.assertEqual(loaded["header"]["frames"], 20)
        self.assertEqual(loaded["header"]["atoms"], FIXTURE_ATOMS)
        self.assertTrue(loaded["frames_agree_with_throughput_record"])
        self.assertEqual(loaded["design_id"], "spec_0106")

    def test_the_expected_result_digest_is_enforced_when_given(self):
        with tempfile.TemporaryDirectory() as directory:
            throughput_dir = write_throughput_dir(Path(directory))
            with self.assertRaises(cost_benchmark.MmgbsaBenchmarkError) as caught:
                cost_benchmark.load_trajectory(throughput_dir, "0" * 64)
        self.assertIn("not the expected", str(caught.exception))

    def test_the_matching_digest_is_accepted(self):
        with tempfile.TemporaryDirectory() as directory:
            throughput_dir = write_throughput_dir(Path(directory))
            digest = hashlib.sha256(
                (throughput_dir / "throughput_result.json").read_bytes()
            ).hexdigest()
            loaded = cost_benchmark.load_trajectory(throughput_dir, digest)
        self.assertEqual(loaded["throughput_result_sha256"], digest)

    def test_a_frame_count_the_record_did_not_expect_is_reported(self):
        # The frames actually present are what gets used; the disagreement is
        # recorded rather than resolved in favour of either number.
        with tempfile.TemporaryDirectory() as directory:
            throughput_dir = write_throughput_dir(
                Path(directory), frames=18, frames_expected=20
            )
            loaded = cost_benchmark.load_trajectory(throughput_dir, None)
        self.assertEqual(loaded["header"]["frames"], 18)
        self.assertFalse(loaded["frames_agree_with_throughput_record"])

    def test_the_per_frame_box_is_reported_when_the_trajectory_carries_it(self):
        with tempfile.TemporaryDirectory() as directory:
            throughput_dir = write_throughput_dir(Path(directory))
            loaded = cost_benchmark.load_trajectory(throughput_dir, None)
        self.assertTrue(loaded["header"]["has_per_frame_unit_cell"])

    def test_a_trajectory_without_a_per_frame_box_is_refused(self):
        # The timed blocks ran under NPT, so the barostat changed the box.
        # Imaging every frame against the topology's single starting box would
        # be wrong for all but the frame it came from, and would be wrong
        # silently: autoimage does not fail, it just images against the box it
        # was given.
        with tempfile.TemporaryDirectory() as directory:
            throughput_dir = write_throughput_dir(
                Path(directory), unit_cell=False
            )
            with self.assertRaises(cost_benchmark.MmgbsaBenchmarkError) as caught:
                cost_benchmark.load_trajectory(throughput_dir, None)
        message = str(caught.exception)
        self.assertIn("no per-frame periodic box", message)
        self.assertIn("NPT", message)

    def test_a_missing_trajectory_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            throughput_dir = write_throughput_dir(Path(directory))
            (throughput_dir / "timed_blocks.dcd").unlink()
            with self.assertRaises(cost_benchmark.MmgbsaBenchmarkError) as caught:
                cost_benchmark.load_trajectory(throughput_dir, None)
        self.assertIn("No trajectory", str(caught.exception))

    def test_a_missing_result_record_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(cost_benchmark.MmgbsaBenchmarkError):
                cost_benchmark.load_trajectory(Path(directory), None)


class OverwriteRefusalTests(unittest.TestCase):
    """An existing output directory may hold another record's measurement."""

    def test_an_existing_output_directory_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            out_dir = Path(directory) / "already_here"
            out_dir.mkdir()
            args = cost_benchmark.build_parser().parse_args([
                "--topology-dir", str(Path(directory) / "absent"),
                "--throughput-dir", str(Path(directory) / "absent"),
                "--out-dir", str(out_dir),
            ])
            with self.assertRaises(cost_benchmark.MmgbsaBenchmarkError) as caught:
                cost_benchmark.run_benchmark(args)
        self.assertIn("Refusing to write into", str(caught.exception))

    def test_the_refusal_precedes_reading_any_input(self):
        with tempfile.TemporaryDirectory() as directory:
            out_dir = Path(directory) / "already_here"
            out_dir.mkdir()
            args = cost_benchmark.build_parser().parse_args([
                "--topology-dir", str(Path(directory) / "absent"),
                "--throughput-dir", str(Path(directory) / "absent"),
                "--out-dir", str(out_dir),
            ])
            with self.assertRaises(cost_benchmark.MmgbsaBenchmarkError) as caught:
                cost_benchmark.run_benchmark(args)
        self.assertNotIn("topology_manifest", str(caught.exception))


class DefaultsTests(unittest.TestCase):
    """The defaults this stage would run with."""

    def test_the_default_snapshot_counts_are_five_and_twenty(self):
        args = cost_benchmark.build_parser().parse_args([
            "--topology-dir", "t", "--throughput-dir", "r", "--out-dir", "o",
        ])
        self.assertEqual(args.snapshot_counts, [5, 20])

    def test_the_processed_trajectory_defaults_to_dcd(self):
        # So its frame and atom counts can be read back from the file's own
        # header rather than only from cpptraj's log.
        args = cost_benchmark.build_parser().parse_args([
            "--topology-dir", "t", "--throughput-dir", "r", "--out-dir", "o",
        ])
        self.assertEqual(args.processed_trajectory_format, "dcd")

    def test_the_child_environment_requests_one_thread(self):
        environment = cost_benchmark.serial_environment()
        for name in cost_benchmark.SERIAL_THREAD_VARIABLES:
            self.assertEqual(environment[name], "1")

    def test_the_cpu_allocation_records_what_the_process_may_use(self):
        allocation = cost_benchmark.cpu_allocation()
        self.assertEqual(allocation["threads_requested"], 1)
        self.assertIn("serial", allocation["parallelism"])
        self.assertGreaterEqual(allocation["cpus_available"], 1)


if __name__ == "__main__":
    unittest.main()
