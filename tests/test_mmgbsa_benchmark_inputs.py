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

import argparse
import hashlib
import json
import os
import subprocess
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


REPO_ROOT = Path(__file__).resolve().parent.parent

# A stub cpptraj. It opens exactly the paths it is given, resolving nothing
# itself, because whether those paths can be opened from the working directory
# it is launched in is the thing under test. Real cpptraj exits non-zero with
# "Could not open input file" when its -i argument cannot be opened, and so
# does this.
STUB_CPPTRAJ = '''
import re, shutil, sys
from pathlib import Path
sys.path.insert(0, "@TESTS@")
sys.path.insert(0, "@PYTHON@")
from test_mmgbsa_cost import write_dcd_with_frames
import mmgbsa_cost

arguments = sys.argv[1:]
script = Path(arguments[arguments.index("-i") + 1])
if not script.is_file():
    sys.stderr.write("Error: Could not open input file '%s'\\n" % script)
    raise SystemExit(1)
text = script.read_text()
for name, pattern in (("parm", r"^parm (\\S+)"), ("trajin", r"^trajin (\\S+)")):
    target = Path(re.search(pattern, text, re.M).group(1))
    if not target.is_file():
        sys.stderr.write("Error: could not open %s file '%s'\\n" % (name, target))
        raise SystemExit(1)
frames = mmgbsa_cost.dcd_frame_count(
    Path(re.search(r"^trajin (\\S+)", text, re.M).group(1))
)["frames"]
reference = Path("@REFERENCE@")
atoms = sum(
    1 for line in reference.read_text().splitlines() if line.startswith("ATOM")
)
for line in text.splitlines():
    parts = line.split()
    if not parts or parts[0] != "trajout":
        continue
    target, fmt = Path(parts[1]), parts[2]
    if not target.parent.is_dir():
        sys.stderr.write("Error: no directory for output '%s'\\n" % target)
        raise SystemExit(1)
    if fmt == "dcd":
        write_dcd_with_frames(
            target, [(86.751,) * 3] * frames, atoms=atoms,
            unit_cell="nobox" not in parts,
        )
    elif fmt == "pdb":
        shutil.copy(reference, target)
'''

# A stub MMPBSA.py. Same principle: it opens what it is given.
STUB_MMPBSA = '''
import sys
from pathlib import Path

arguments = sys.argv[1:]

def value(flag):
    return Path(arguments[arguments.index(flag) + 1])

# The installed MMPBSA.py 14 validates its input file before it opens any
# topology or trajectory, and rejects a key it does not know. This stub does
# the same, with the same message, so a key this version would reject fails
# here too.
SUPPORTED = {
    "general": {
        "startframe", "endframe", "interval", "verbose", "keep_files",
        "entropy", "netcdf", "strip_mask", "receptor_mask", "ligand_mask",
    },
    "gb": {
        "igb", "saltcon", "surften", "surfoff", "molsurf", "probe",
        "msoffset", "ifqnt",
    },
}
import re as _re
namelist = None
for line in value("-i").read_text().splitlines():
    stripped = line.strip()
    if stripped.startswith("&"):
        namelist = stripped[1:].strip()
        continue
    if stripped in ("/", "") or namelist is None:
        continue
    key = stripped.split("=")[0].strip()
    if key not in SUPPORTED.get(namelist, set()):
        sys.stderr.write(
            "InputError: Unknown variable %s in &%s\\n" % (key, namelist)
        )
        raise SystemExit(1)

for flag in ("-i", "-cp", "-rp", "-lp", "-y"):
    if flag not in arguments:
        sys.stderr.write("Error: missing %s\\n" % flag)
        raise SystemExit(1)
    target = value(flag)
    if not target.is_file():
        sys.stderr.write("Error: cannot open %s file %s\\n" % (flag, target))
        raise SystemExit(1)
import re
text = value("-i").read_text()

def setting(name):
    found = re.search(name + r"\\s*=\\s*(\\d+)", text)
    if found is None:
        sys.stderr.write("Error: no %s in the input file\\n" % name)
        raise SystemExit(1)
    return int(found.group(1))

frames = list(range(
    setting("startframe"), setting("endframe") + 1, setting("interval")
))
value("-o").write_text("Stub results\\n")
value("-eo").write_text(
    "Frame #,Complex Energy\\n"
    + "".join("%d,-1.0\\n" % frame for frame in frames)
)
'''


def write_stub_executables(directory: Path, reference_pdb: Path) -> Path:
    """Write stub cpptraj and MMPBSA.py into a directory, and return it."""
    binary_dir = directory / "bin"
    binary_dir.mkdir()
    for name, body in (
        ("cpptraj", STUB_CPPTRAJ), ("MMPBSA.py", STUB_MMPBSA),
    ):
        script = binary_dir / f"{name}.py"
        source = body
        for token, path in (
            ("@TESTS@", REPO_ROOT / "tests"),
            ("@PYTHON@", REPO_ROOT / "python"),
            ("@REFERENCE@", reference_pdb),
        ):
            # Replaced including the quotes, so the path is inserted as a
            # Python literal and a brace in the stub body means a brace.
            source = source.replace(f'"{token}"', repr(str(path)))
        script.write_text(source)
        launcher = binary_dir / name
        launcher.write_text(
            f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n'
        )
        launcher.chmod(0o755)
    return binary_dir


class WorkingDirectoryTests(unittest.TestCase):
    """The benchmark launched from a working directory of its own.

    Both subprocesses are given a working directory different from the one the
    benchmark was launched in -- cpptraj gets the output directory and
    `MMPBSA.py` gets a run directory one level below it. A relative path built
    from a relative command-line argument is resolved by the child against that
    directory, not against the one it was built relative to, so the parent sees
    the file and the child does not. These tests launch the real script as a
    real subprocess from a directory that is neither the repository root nor
    the output directory.
    """

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.work = Path(self.temporary.name)
        topology_dir = write_topology_dir(self.work)
        # A reference PDB with more than one atom, so "fewer atoms after the
        # strip" is a real comparison against the 500-atom input.
        (topology_dir / "complex_dry.pdb").write_text("".join(
            f"ATOM  {index:5d}  CA  ALA A{index:4d}"
            f"       1.000   2.000   3.000  1.00  0.00\n"
            for index in range(1, 25)
        ))
        write_throughput_dir(self.work)
        self.bin = write_stub_executables(
            self.work, topology_dir / "complex_dry.pdb"
        )
        self.addCleanup(self.temporary.cleanup)

    def run_benchmark(self, cwd: Path, topology, throughput, out):
        environment = dict(os.environ)
        environment["PATH"] = f"{self.bin}{os.pathsep}{environment['PATH']}"
        return subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "python" / "benchmark_mmgbsa_cost.py"),
                "--topology-dir", str(topology),
                "--throughput-dir", str(throughput),
                "--out-dir", str(out),
            ],
            cwd=str(cwd), env=environment,
            capture_output=True, text=True, timeout=300,
        )

    def test_relative_arguments_from_the_launch_directory_work(self):
        # The failing case: relative arguments, and a launch directory that is
        # not the output directory. Before the fix cpptraj was handed
        # "out/process_trajectory.cpptraj" while running in "out", and looked
        # for "out/out/process_trajectory.cpptraj".
        finished = self.run_benchmark(
            self.work, "topologies", "throughput", "out",
        )
        self.assertEqual(
            finished.returncode, 0,
            f"stdout:\n{finished.stdout}\nstderr:\n{finished.stderr}",
        )
        self.assertTrue((self.work / "out" / "mmgbsa_cost_result.json").is_file())

    def test_absolute_arguments_work(self):
        finished = self.run_benchmark(
            self.work,
            self.work / "topologies",
            self.work / "throughput",
            self.work / "absolute_out",
        )
        self.assertEqual(
            finished.returncode, 0,
            f"stdout:\n{finished.stdout}\nstderr:\n{finished.stderr}",
        )

    def test_a_launch_directory_above_the_inputs_works(self):
        # Relative arguments that descend through a directory, launched from
        # the parent of everything.
        nested = self.work / "nested"
        nested.mkdir()
        finished = self.run_benchmark(
            self.work, "topologies", "throughput", "nested/out",
        )
        self.assertEqual(
            finished.returncode, 0,
            f"stdout:\n{finished.stdout}\nstderr:\n{finished.stderr}",
        )
        self.assertTrue((nested / "out" / "cpptraj.log").is_file())

    def test_every_path_in_the_generated_script_is_absolute(self):
        # The direct regression on the root cause: the script cpptraj reads
        # must name no relative path, because cpptraj reads it from elsewhere.
        finished = self.run_benchmark(
            self.work, "topologies", "throughput", "out",
        )
        self.assertEqual(finished.returncode, 0, finished.stderr)
        script = (self.work / "out" / "process_trajectory.cpptraj").read_text()
        for line in script.splitlines():
            parts = line.split()
            if not parts or parts[0] not in ("parm", "trajin", "trajout"):
                continue
            self.assertTrue(
                Path(parts[1]).is_absolute(),
                f"{parts[0]} names a relative path: {parts[1]}",
            )

    def test_the_mmpbsa_arguments_are_absolute(self):
        # MMPBSA.py runs one directory below the output directory, so the same
        # defect there would have gone unnoticed until cpptraj was fixed.
        finished = self.run_benchmark(
            self.work, "topologies", "throughput", "out",
        )
        self.assertEqual(finished.returncode, 0, finished.stderr)
        result = json.loads(
            (self.work / "out" / "mmgbsa_cost_result.json").read_text()
        )
        for run in result["runs"]:
            command = run["command"]
            for flag in ("-i", "-o", "-eo", "-cp", "-rp", "-lp", "-y"):
                argument = command[command.index(flag) + 1]
                self.assertTrue(
                    Path(argument).is_absolute(),
                    f"{flag} names a relative path: {argument}",
                )

    def test_the_resolved_directories_are_recorded(self):
        finished = self.run_benchmark(
            self.work, "topologies", "throughput", "out",
        )
        self.assertEqual(finished.returncode, 0, finished.stderr)
        result = json.loads(
            (self.work / "out" / "mmgbsa_cost_result.json").read_text()
        )
        self.assertTrue(
            Path(result["inputs"]["topology_dir"]).is_absolute()
        )


class PathResolutionTests(unittest.TestCase):
    """The resolver itself."""

    def test_a_relative_path_resolves_against_the_current_directory(self):
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name).resolve()
            previous = Path.cwd()
            os.chdir(directory)
            try:
                resolved = cost_benchmark.absolute("inner/file.txt")
            finally:
                os.chdir(previous)
            self.assertTrue(resolved.is_absolute())
            self.assertEqual(resolved, directory / "inner" / "file.txt")

    def test_a_path_that_does_not_exist_yet_still_resolves(self):
        # --out-dir must not exist; resolution of a missing path is lexical.
        with tempfile.TemporaryDirectory() as name:
            resolved = cost_benchmark.absolute(Path(name) / "not_created_yet")
            self.assertTrue(resolved.is_absolute())
            self.assertFalse(resolved.exists())

    def test_an_absolute_path_is_unchanged(self):
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name).resolve()
            self.assertEqual(cost_benchmark.absolute(directory), directory)

    def test_resolve_arguments_makes_every_directory_absolute(self):
        namespace = argparse.Namespace(
            topology_dir=Path("topologies"),
            throughput_dir=Path("throughput"),
            out_dir=Path("out"),
        )
        resolved = cost_benchmark.resolve_arguments(namespace)
        for name in ("topology_dir", "throughput_dir", "out_dir"):
            self.assertTrue(getattr(resolved, name).is_absolute())

    def test_resolve_arguments_is_idempotent(self):
        namespace = argparse.Namespace(
            topology_dir=Path("topologies"),
            throughput_dir=Path("throughput"),
            out_dir=Path("out"),
        )
        once = cost_benchmark.resolve_arguments(namespace)
        values = {
            name: getattr(once, name)
            for name in ("topology_dir", "throughput_dir", "out_dir")
        }
        twice = cost_benchmark.resolve_arguments(once)
        for name, value in values.items():
            self.assertEqual(getattr(twice, name), value)


class PreflightTests(unittest.TestCase):
    """The input file put to a real executable before anything is timed."""

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.work = Path(self.temporary.name)
        topology_dir = write_topology_dir(self.work)
        (topology_dir / "complex_dry.pdb").write_text("".join(
            f"ATOM  {index:5d}  CA  ALA A{index:4d}"
            f"       1.000   2.000   3.000  1.00  0.00\n"
            for index in range(1, 25)
        ))
        write_throughput_dir(self.work)
        self.bin = write_stub_executables(
            self.work, topology_dir / "complex_dry.pdb"
        )
        self.addCleanup(self.temporary.cleanup)

    def run_benchmark(self, out, *extra):
        environment = dict(os.environ)
        environment["PATH"] = f"{self.bin}{os.pathsep}{environment['PATH']}"
        return subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "python" / "benchmark_mmgbsa_cost.py"),
                "--topology-dir", "topologies",
                "--throughput-dir", "throughput",
                "--out-dir", str(out),
                *extra,
            ],
            cwd=str(self.work), env=environment,
            capture_output=True, text=True, timeout=300,
        )

    def reject(self, namelist, key):
        """Make the stub MMPBSA.py reject one key, as version 14 rejects
        intdiel."""
        script = self.bin / "MMPBSA.py.py"
        source = script.read_text()
        marker = f'"{key}",'
        self.assertIn(marker, source, f"{key} is not in the stub's key set")
        script.write_text(source.replace(marker, "", 1))

    def test_the_generated_input_passes_the_parser(self):
        finished = self.run_benchmark("out", "--preflight-only")
        self.assertEqual(
            finished.returncode, 0,
            f"stdout:\n{finished.stdout}\nstderr:\n{finished.stderr}",
        )
        self.assertIn("accepted by the installed MMPBSA.py", finished.stdout)

    def test_preflight_only_processes_no_trajectory(self):
        # The point of a preflight is to cost seconds, so it must not run
        # cpptraj first.
        finished = self.run_benchmark("out", "--preflight-only")
        self.assertEqual(finished.returncode, 0, finished.stderr)
        self.assertFalse((self.work / "out" / "cpptraj.log").exists())
        self.assertFalse(
            (self.work / "out" / "complex_dry_imaged.dcd").exists()
        )

    def test_a_rejected_key_stops_the_run_before_any_timing(self):
        # The failure that was met on Epicac: a key this version does not know.
        self.reject("gb", "igb")
        finished = self.run_benchmark("out")
        self.assertEqual(finished.returncode, 2)
        self.assertIn("rejected by the installed MMPBSA.py", finished.stderr)
        self.assertIn("&gb.igb", finished.stderr)
        self.assertFalse((self.work / "out" / "snapshots_05").exists())

    def test_every_rejected_key_is_named_not_only_the_first(self):
        # Three unsupported keys would otherwise cost three runs to find.
        for key in ("igb", "saltcon", "molsurf"):
            self.reject("gb", key)
        finished = self.run_benchmark("out", "--preflight-only")
        self.assertEqual(finished.returncode, 2)
        for key in ("&gb.igb", "&gb.saltcon", "&gb.molsurf"):
            self.assertIn(key, finished.stderr)

    def test_a_supported_key_is_not_reported_as_unsupported(self):
        self.reject("gb", "molsurf")
        finished = self.run_benchmark("out", "--preflight-only")
        self.assertEqual(finished.returncode, 2)
        self.assertIn("&gb.molsurf", finished.stderr)
        self.assertNotIn("&gb.igb", finished.stderr)
        self.assertNotIn("&general.startframe", finished.stderr)

    def test_the_preflight_is_recorded_in_the_result(self):
        finished = self.run_benchmark("out")
        self.assertEqual(finished.returncode, 0, finished.stderr)
        result = json.loads(
            (self.work / "out" / "mmgbsa_cost_result.json").read_text()
        )
        preflight = result["input_preflight"]
        self.assertTrue(preflight["input_parsed"])
        self.assertEqual(len(preflight["keys_offered"]), 11)
        self.assertTrue(Path(preflight["input_file"]).is_absolute())

    def test_the_preflight_runs_before_the_timed_calculations(self):
        finished = self.run_benchmark("out")
        self.assertEqual(finished.returncode, 0, finished.stderr)
        self.assertTrue((self.work / "out" / "preflight" / "preflight.in").is_file())

    def test_the_dielectric_provenance_reaches_the_result(self):
        finished = self.run_benchmark("out")
        self.assertEqual(finished.returncode, 0, finished.stderr)
        result = json.loads(
            (self.work / "out" / "mmgbsa_cost_result.json").read_text()
        )
        gb_model = result["gb_model"]
        self.assertEqual(gb_model["interior_dielectric"], 1.0)
        self.assertEqual(gb_model["exterior_dielectric"], 78.5)
        self.assertFalse(gb_model["dielectrics_set_in_input"])
