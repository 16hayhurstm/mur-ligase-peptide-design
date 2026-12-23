"""Tests for the HX2 benchmark execution scripts and their helpers.

These run anywhere. `verify_benchmark_inputs` uses the standard library alone,
and `check_openmm_platform` defers its OpenMM import, so the platform-refusal
logic can be exercised against a stub registry on a machine with no MD
environment. Nothing here runs a simulation, a scheduler, cpptraj or
MMPBSA.py.

What is tested
--------------
1. Input portability. The claim that nothing reads the absolute paths the
   manifests record is made observable: a manifest whose every recorded path
   belongs to another machine still verifies, provided the files are present
   under the directory named on the command line. The converse matters as
   much, so a tampered file and an absent required file both fail.
2. Platform selection. A requested platform that is not registered is refused,
   with the registered platforms named, and no other platform is substituted.
3. The scheduler scripts themselves: that they parse, and that the settings
   the comparison depends on are the ones written into them.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPOSITORY_ROOT / "python"))

import check_openmm_api as api_check  # noqa: E402
import check_openmm_platform as platform_check  # noqa: E402
import verify_benchmark_inputs as verifier  # noqa: E402

GPU_SCRIPT = REPOSITORY_ROOT / "scripts" / "hx2_gpu_throughput_benchmark.sbatch"
CPU_SCRIPT = REPOSITORY_ROOT / "scripts" / "hx2_cpu_mmgbsa_benchmark.sbatch"

# The one recorded MD benchmark the cost measurement is bound to. Written here
# independently of the script so that a change to either is a test failure
# rather than a silent rebinding to a different trajectory.
THROUGHPUT_RESULT_SHA256 = (
    "070faa420d686c73635f14333a99d0f2a25f261a9a86c60d3b58804858d67861"
)

# A directory on a machine this test is certainly not running on. Every
# recorded path in the fixtures below sits under it, which is the point: it
# stands in for Epicac's run directory after a transfer.
FOREIGN_DIRECTORY = "/epicac/home/someone/murc-md-pilot/runs/topologies"


def digest_of(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def write_nested_manifest(
    directory: Path,
    validated: bool = True,
    tamper: bool = False,
    omit: str = "",
) -> Path:
    """Write a topology-shaped directory: outputs as path/sha256 mappings.

    Every recorded path is under `FOREIGN_DIRECTORY`, so a verification that
    succeeds here has resolved the files by name beneath the given directory
    and not by following a recorded path.
    """
    contents = {
        "complex_solvated.prmtop": "solvated prmtop\n",
        "complex_dry.prmtop": "dry prmtop\n",
        "receptor_dry.prmtop": "receptor prmtop\n",
        "peptide_dry.prmtop": "peptide prmtop\n",
        "complex_dry.pdb": "ATOM      1  N   MET A   1\n",
        "complex_dry.inpcrd": "coordinates\n",
    }
    outputs = {}
    for name, text in contents.items():
        if name != omit:
            (directory / name).write_text(text)
        key = name.replace(".", "_")
        outputs[key] = {
            "path": f"{FOREIGN_DIRECTORY}/{name}",
            "sha256": digest_of(text),
            "purpose": "a described output",
        }
    if tamper:
        (directory / "complex_dry.prmtop").write_text("altered after export\n")
    manifest = {
        "validated": validated,
        "failures": [] if validated else ["a recorded discrepancy"],
        "outputs": {
            **outputs,
            # Neither of these is a digested file, and neither should be
            # reported as an undigested output.
            "topology_manifest": f"{FOREIGN_DIRECTORY}/topology_manifest.json",
            "round_trip_checks": {"agree": True},
        },
    }
    path = directory / "topology_manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    return path


def write_flat_manifest(directory: Path, omit: str = "") -> Path:
    """Write a preparation-shaped directory: `<key>` beside `<key>_sha256`."""
    contents = {
        "system.xml": "<System/>\n",
        "system_solvated.pdb": "ATOM      1  N   MET A   1\n",
        "complex_heavy_atoms.pdb": "ATOM      1  N   MET A   1\n",
    }
    keys = {
        "system.xml": "system_xml",
        "system_solvated.pdb": "system_solvated_pdb",
        "complex_heavy_atoms.pdb": "complex_heavy_atoms_pdb",
    }
    outputs = {}
    for name, text in contents.items():
        if name != omit:
            (directory / name).write_text(text)
        key = keys[name]
        outputs[key] = f"{FOREIGN_DIRECTORY}/{name}"
        outputs[f"{key}_sha256"] = digest_of(text)
    manifest = {"outputs": outputs, "preparation_seconds": 12.0}
    path = directory / "preparation_manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    return path


class ManifestShapeTests(unittest.TestCase):
    """Both manifest shapes are read, and non-file entries are skipped."""

    def test_the_nested_shape_yields_one_record_per_digested_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            write_nested_manifest(directory)
            manifest = json.loads(
                (directory / "topology_manifest.json").read_text()
            )
            records = verifier.manifest_digest_records(manifest["outputs"])
        self.assertEqual(len(records), 6)
        self.assertTrue(all(r["shape"] == "nested" for r in records))

    def test_the_flat_shape_pairs_a_path_with_its_digest_key(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            write_flat_manifest(directory)
            manifest = json.loads(
                (directory / "preparation_manifest.json").read_text()
            )
            records = verifier.manifest_digest_records(manifest["outputs"])
        self.assertEqual(len(records), 3)
        self.assertEqual(
            sorted(str(r["key"]) for r in records),
            ["complex_heavy_atoms_pdb", "system_solvated_pdb", "system_xml"],
        )

    def test_an_entry_with_no_digest_is_not_a_record(self):
        records = verifier.manifest_digest_records({
            "topology_manifest": "/elsewhere/topology_manifest.json",
            "round_trip_checks": {"agree": True},
            "preparation_seconds": 12.0,
        })
        self.assertEqual(records, [])

    def test_a_digest_with_no_sibling_path_is_not_a_record(self):
        # A digest alone does not say which file it belongs to.
        records = verifier.manifest_digest_records({"mystery_sha256": "ab" * 32})
        self.assertEqual(records, [])


class PortabilityTests(unittest.TestCase):
    """Recorded paths are provenance; files are found by name, under the
    directory given on the command line."""

    def test_a_manifest_whose_paths_are_all_foreign_still_verifies(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            write_nested_manifest(directory)
            record = verifier.verify(
                directory, "topology_manifest.json", require_validated=True
            )
        self.assertTrue(record["verified"], record["failures"])
        manifest = record["manifest_verification"]
        self.assertEqual(manifest["files_verified"], 6)
        # Every recorded path is on another machine, and that is reported
        # rather than treated as a fault.
        self.assertEqual(manifest["recorded_paths_not_resolving_here"], 6)

    def test_no_recorded_path_is_opened(self):
        # If a recorded path were followed, a directory holding the files but
        # a manifest pointing elsewhere could not verify. It does.
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            write_nested_manifest(directory)
            record = verifier.verify(directory, "topology_manifest.json")
            for entry in record["manifest_verification"]["files"]:
                self.assertTrue(
                    str(entry["recorded_path"]).startswith(FOREIGN_DIRECTORY)
                )
                self.assertFalse(entry["recorded_path_resolves_here"])
                self.assertEqual(entry["status"], "verified")

    def test_the_flat_shape_verifies_the_same_way(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            write_flat_manifest(directory)
            record = verifier.verify(
                directory,
                "preparation_manifest.json",
                required_names=["system.xml", "system_solvated.pdb"],
            )
        self.assertTrue(record["verified"], record["failures"])
        self.assertEqual(record["manifest_verification"]["files_verified"], 3)

    def test_the_relocation_note_is_recorded(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            write_nested_manifest(directory)
            record = verifier.verify(directory, "topology_manifest.json")
        self.assertIn(
            "provenance", record["manifest_verification"]["relocation_note"]
        )


class TamperingTests(unittest.TestCase):
    """A file that is present is always checked against its recorded digest."""

    def test_a_file_altered_after_export_fails(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            write_nested_manifest(directory, tamper=True)
            record = verifier.verify(directory, "topology_manifest.json")
        self.assertFalse(record["verified"])
        self.assertEqual(len(record["failures"]), 1)
        self.assertIn("complex_dry.prmtop", record["failures"][0])

    def test_tolerating_absence_does_not_tolerate_a_wrong_digest(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            write_nested_manifest(directory, tamper=True)
            record = verifier.verify(
                directory, "topology_manifest.json", allow_absent=True
            )
        self.assertFalse(record["verified"])

    def test_an_unvalidated_manifest_fails_when_validation_is_required(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            write_nested_manifest(directory, validated=False)
            record = verifier.verify(
                directory, "topology_manifest.json", require_validated=True
            )
        self.assertFalse(record["verified"])
        self.assertIn("validated=False", " ".join(record["failures"]))

    def test_an_unvalidated_manifest_passes_when_validation_is_not_required(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            write_nested_manifest(directory, validated=False)
            record = verifier.verify(directory, "topology_manifest.json")
        self.assertTrue(record["verified"], record["failures"])


class AbsenceTests(unittest.TestCase):
    """A transfer may be a subset, but not of the files the stage opens."""

    def test_an_untransferred_output_fails_by_default(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            write_nested_manifest(directory, omit="complex_dry.inpcrd")
            record = verifier.verify(directory, "topology_manifest.json")
        self.assertFalse(record["verified"])
        self.assertIn("complex_dry.inpcrd", " ".join(record["failures"]))

    def test_an_untransferred_output_is_tolerated_when_allowed(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            write_nested_manifest(directory, omit="complex_dry.inpcrd")
            record = verifier.verify(
                directory, "topology_manifest.json", allow_absent=True
            )
        self.assertTrue(record["verified"], record["failures"])
        self.assertEqual(
            record["manifest_verification"]["files_absent_but_tolerated"], 1
        )

    def test_a_required_file_is_never_tolerated_absent(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            write_nested_manifest(directory, omit="complex_dry.prmtop")
            record = verifier.verify(
                directory,
                "topology_manifest.json",
                required_names=["complex_dry.prmtop"],
                allow_absent=True,
            )
        self.assertFalse(record["verified"])
        self.assertIn("complex_dry.prmtop", " ".join(record["failures"]))

    def test_a_required_file_the_manifest_does_not_digest_must_be_present(self):
        # The trajectory is this case: nothing digests it in advance.
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / "throughput_result.json").write_text("{}\n")
            record = verifier.verify(
                directory, None, required_names=["timed_blocks.dcd"]
            )
        self.assertFalse(record["verified"])
        self.assertIn("timed_blocks.dcd", " ".join(record["failures"]))

    def test_a_required_file_that_is_present_passes_without_a_manifest(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / "timed_blocks.dcd").write_bytes(b"CORD")
            record = verifier.verify(
                directory, None, required_names=["timed_blocks.dcd"]
            )
        self.assertTrue(record["verified"], record["failures"])
        self.assertEqual(record["required_files"]["files"][0]["bytes"], 4)


class ExpectedDigestTests(unittest.TestCase):
    """The trajectory's binding to one recorded MD run."""

    def test_the_expected_digest_is_checked(self):
        recorded = digest_of("recorded run\n")
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / "throughput_result.json").write_text("recorded run\n")
            record = verifier.verify(
                directory,
                None,
                expectations=[f"throughput_result.json={recorded}"],
            )
        self.assertTrue(record["verified"], record["failures"])

    def test_a_different_run_fails(self):
        recorded = digest_of("recorded run\n")
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / "throughput_result.json").write_text("another run\n")
            record = verifier.verify(
                directory,
                None,
                expectations=[f"throughput_result.json={recorded}"],
            )
        self.assertFalse(record["verified"])
        self.assertIn("not the expected", " ".join(record["failures"]))

    def test_a_malformed_expectation_is_refused(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(verifier.InputVerificationError):
                verifier.verify(
                    Path(temporary), None, expectations=["no-equals-sign"]
                )

    def test_an_absent_expected_file_fails(self):
        with tempfile.TemporaryDirectory() as temporary:
            record = verifier.verify(
                Path(temporary), None,
                expectations=[f"throughput_result.json={'ab' * 32}"],
            )
        self.assertFalse(record["verified"])


class ManifestRefusalTests(unittest.TestCase):
    """Conditions under which no verification can be made at all."""

    def test_an_absent_manifest_is_refused(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(verifier.InputVerificationError):
                verifier.verify(Path(temporary), "topology_manifest.json")

    def test_unparseable_json_is_refused(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / "topology_manifest.json").write_text("{not json")
            with self.assertRaises(verifier.InputVerificationError):
                verifier.verify(directory, "topology_manifest.json")

    def test_a_manifest_digesting_nothing_is_refused(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / "topology_manifest.json").write_text(
                json.dumps({"outputs": {"note": "no files here"}})
            )
            with self.assertRaises(verifier.InputVerificationError):
                verifier.verify(directory, "topology_manifest.json")

    def test_a_missing_directory_is_refused(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(verifier.InputVerificationError):
                verifier.verify(
                    Path(temporary) / "absent", "topology_manifest.json"
                )


class CommandLineTests(unittest.TestCase):
    """The verifier as the scheduler scripts invoke it, in a real subprocess."""

    def run_verifier(self, arguments, cwd):
        return subprocess.run(
            [sys.executable,
             str(REPOSITORY_ROOT / "python" / "verify_benchmark_inputs.py"),
             *arguments],
            cwd=str(cwd), capture_output=True, text=True, timeout=120,
        )

    def test_a_relative_directory_resolves_against_the_working_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory = root / "runs" / "topologies"
            directory.mkdir(parents=True)
            write_nested_manifest(directory)
            finished = self.run_verifier(
                ["--directory", "runs/topologies",
                 "--manifest", "topology_manifest.json",
                 "--require-validated",
                 "--require", "complex_dry.prmtop",
                 "--allow-absent"],
                cwd=root,
            )
        self.assertEqual(finished.returncode, 0, finished.stderr)
        self.assertIn("All inputs match", finished.stdout)

    def test_a_tampered_input_exits_nonzero(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory = root / "topologies"
            directory.mkdir()
            write_nested_manifest(directory, tamper=True)
            finished = self.run_verifier(
                ["--directory", "topologies",
                 "--manifest", "topology_manifest.json"],
                cwd=root,
            )
        self.assertEqual(finished.returncode, 1)
        self.assertIn("FAILED", finished.stdout)

    def test_a_record_is_written_where_asked(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory = root / "topologies"
            directory.mkdir()
            write_nested_manifest(directory)
            finished = self.run_verifier(
                ["--directory", "topologies",
                 "--manifest", "topology_manifest.json",
                 "--record", "out/verification.json"],
                cwd=root,
            )
            self.assertEqual(finished.returncode, 0, finished.stderr)
            written = json.loads((root / "out" / "verification.json").read_text())
        self.assertEqual(written["schema"], verifier.SCHEMA)
        self.assertTrue(written["verified"])

    def test_asking_for_nothing_is_refused(self):
        with tempfile.TemporaryDirectory() as temporary:
            finished = self.run_verifier(["--directory", "."], cwd=temporary)
        self.assertEqual(finished.returncode, 2)
        self.assertIn("Nothing to verify", finished.stderr)


class StubPlatform:
    """The part of an OpenMM platform this check reads."""

    def __init__(self, name: str) -> None:
        self._name = name

    def getName(self) -> str:  # noqa: N802 - OpenMM's spelling
        return self._name


class StubPlatformRegistry:
    """A stand-in for `openmm.Platform`, with a chosen set of platforms."""

    def __init__(self, names, plugin_failures=()):
        self._platforms = [StubPlatform(name) for name in names]
        self._plugin_failures = list(plugin_failures)

    def getNumPlatforms(self):  # noqa: N802
        return len(self._platforms)

    def getPlatform(self, index):  # noqa: N802
        return self._platforms[index]

    def getPlatformByName(self, name):  # noqa: N802
        for platform in self._platforms:
            if platform.getName() == name:
                return platform
        raise AssertionError(
            "getPlatformByName was called for a platform that is not "
            "registered; the check should have refused before this point."
        )

    def getPluginLoadFailures(self):  # noqa: N802
        return list(self._plugin_failures)


class StubOpenMM:
    def __init__(self, names, plugin_failures=()):
        self.Platform = StubPlatformRegistry(names, plugin_failures)


class PlatformRefusalTests(unittest.TestCase):
    """The requested platform is required by name and never substituted."""

    def test_a_registered_platform_is_returned(self):
        stub = StubOpenMM(["Reference", "CPU", "OpenCL", "CUDA"])
        platform = platform_check.require_platform("CUDA", stub)
        self.assertEqual(platform.getName(), "CUDA")

    def test_an_absent_platform_is_refused(self):
        stub = StubOpenMM(["Reference", "CPU"])
        with self.assertRaises(platform_check.PlatformCheckError) as caught:
            platform_check.require_platform("CUDA", stub)
        self.assertIn("CUDA", str(caught.exception))

    def test_the_refusal_names_the_platforms_that_do_exist(self):
        stub = StubOpenMM(["Reference", "CPU", "OpenCL"])
        with self.assertRaises(platform_check.PlatformCheckError) as caught:
            platform_check.require_platform("CUDA", stub)
        message = str(caught.exception)
        for name in ("Reference", "CPU", "OpenCL"):
            self.assertIn(name, message)

    def test_the_refusal_reports_plugin_load_failures(self):
        # A missing CUDA platform beside a failed CUDA plugin is the shape of
        # a misconfigured installation, and saying so saves a second job.
        stub = StubOpenMM(
            ["Reference", "CPU"],
            plugin_failures=["libOpenMMCUDA.so: libcuda.so.1: not found"],
        )
        with self.assertRaises(platform_check.PlatformCheckError) as caught:
            platform_check.require_platform("CUDA", stub)
        self.assertIn("libcuda.so.1", str(caught.exception))

    def test_no_other_platform_is_substituted(self):
        # The stub raises if a name lookup happens for an unregistered
        # platform, so a fallback would show up as an AssertionError rather
        # than as the refusal this test expects.
        stub = StubOpenMM(["CPU"])
        with self.assertRaises(platform_check.PlatformCheckError):
            platform_check.require_platform("CUDA", stub)

    def test_an_empty_registry_is_reported_as_none(self):
        stub = StubOpenMM([])
        with self.assertRaises(platform_check.PlatformCheckError) as caught:
            platform_check.require_platform("CUDA", stub)
        self.assertIn("none", str(caught.exception))

    def test_registered_names_come_from_the_registry(self):
        stub = StubOpenMM(["Reference", "CUDA"])
        self.assertEqual(
            platform_check.registered_platform_names(stub),
            ["Reference", "CUDA"],
        )


class SmokeSystemTests(unittest.TestCase):
    """The small argon box, which needs no OpenMM to describe."""

    def test_the_lattice_holds_the_cube_of_the_edge(self):
        self.assertEqual(len(platform_check.lattice_positions(8)), 512)

    def test_the_lattice_is_deterministic(self):
        self.assertEqual(
            platform_check.lattice_positions(3),
            platform_check.lattice_positions(3),
        )

    def test_no_two_lattice_points_coincide(self):
        positions = platform_check.lattice_positions(4)
        self.assertEqual(len(set(positions)), len(positions))

    def test_the_cutoff_is_within_half_the_periodic_edge(self):
        # OpenMM refuses a cutoff beyond half the smallest edge, and a refused
        # cutoff would make the smoke test fail for its own reasons rather
        # than the platform's.
        for per_side in (2, 4, 8, 12):
            edge = platform_check.box_edge_nanometres(per_side)
            self.assertLess(platform_check.cutoff_nanometres(edge), edge / 2.0)

    def test_the_box_holds_the_lattice(self):
        per_side = 6
        edge = platform_check.box_edge_nanometres(per_side)
        largest = max(max(point) for point in
                      platform_check.lattice_positions(per_side))
        self.assertLess(largest, edge)

    def test_too_small_a_lattice_is_refused(self):
        with self.assertRaises(platform_check.PlatformCheckError):
            platform_check.lattice_positions(1)


class OpenMMApiSurfaceTests(unittest.TestCase):
    """Every OpenMM name the smoke test evaluates at run time.

    `unit.nanometre` is a valid Python expression and a British spelling of a
    unit OpenMM calls `nanometer`. It raises `AttributeError` only when it is
    evaluated, which on the GPU job happens inside an allocation: HX2 job
    2001794 died six seconds in for exactly that reason. These tests pull the
    attribute names out of the source with `ast`, so the names are the ones
    the code will evaluate, and check them against the module's declared API
    surface. Where OpenMM is importable they are checked against OpenMM
    itself, which is the authority; on a machine without it, the declaration
    plus the drift test is what remains.
    """

    MODULES = ("check_openmm_platform.py", "check_openmm_api.py")

    def source(self, name: str) -> str:
        return (REPOSITORY_ROOT / "python" / name).read_text()

    def attributes_of(self, name: str, base: str) -> set:
        """Return every `<base>.<attr>` attribute name used in that module."""
        tree = ast.parse(self.source(name))
        found = set()
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id == base
            ):
                found.add(node.attr)
        return found

    def test_every_unit_attribute_used_is_declared(self):
        declared = set(platform_check.REQUIRED_UNIT_ATTRIBUTES)
        for name in self.MODULES:
            used = self.attributes_of(name, "unit")
            undeclared = used - declared
            self.assertEqual(
                undeclared, set(),
                f"{name} evaluates openmm.unit attributes that the "
                f"compatibility check does not verify: {sorted(undeclared)}",
            )

    def test_the_declaration_has_not_drifted_from_the_code(self):
        # A declared name nothing uses would be checked on HX2 for no reason,
        # and, worse, would let the suite pass while the real spelling went
        # unchecked.
        used = set()
        for name in self.MODULES:
            used |= self.attributes_of(name, "unit")
        self.assertEqual(set(platform_check.REQUIRED_UNIT_ATTRIBUTES), used)

    def test_every_openmm_attribute_used_is_declared(self):
        declared = set(platform_check.REQUIRED_OPENMM_ATTRIBUTES)
        declared |= {
            dotted.split(".", 1)[0]
            for dotted in platform_check.REQUIRED_OPENMM_MEMBERS
        }
        for name in self.MODULES:
            used = self.attributes_of(name, "openmm")
            undeclared = used - declared
            self.assertEqual(
                undeclared, set(),
                f"{name} uses openmm attributes the compatibility check does "
                f"not verify: {sorted(undeclared)}",
            )

    def test_no_british_unit_spelling_anywhere_in_python(self):
        # The repository is UK English in prose and in its own identifiers.
        # Attribute names on openmm.unit are the library's, and OpenMM has no
        # British spelling of any of them. This scans every module, not only
        # the two above, because the next one to be written is the risk.
        # The scan is over attribute accesses in the parsed code, not over the
        # text: the docstrings above name `unit.nanometre` on purpose, and a
        # test that could not tell prose from code would have to be deleted
        # the first time someone explained the bug in a comment.
        british = re.compile(r"metre|litre|gramme|_molar_mass")
        offences = []
        for path in sorted((REPOSITORY_ROOT / "python").glob("*.py")):
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Attribute)
                    and isinstance(node.value, ast.Name)
                    and node.value.id == "unit"
                    and british.search(node.attr)
                ):
                    offences.append(f"{path.name}:{node.lineno}: unit.{node.attr}")
        self.assertEqual(offences, [], "; ".join(offences))

    def test_the_declaration_names_the_american_spellings(self):
        self.assertIn("nanometer", platform_check.REQUIRED_UNIT_ATTRIBUTES)
        self.assertNotIn("nanometre", platform_check.REQUIRED_UNIT_ATTRIBUTES)

    def test_the_compatibility_check_calls_the_shipped_builders(self):
        # The check is only worth running if it exercises the smoke test's own
        # construction code rather than a copy of it.
        source = self.source("check_openmm_api.py")
        self.assertIn("build_argon_system", source)
        self.assertIn("build_integrator", source)
        self.assertIn("from check_openmm_platform import", source)

    def test_the_smoke_test_builds_its_system_through_the_builder(self):
        source = self.source("check_openmm_platform.py")
        self.assertIn("system, positions, edge, cutoff = build_argon_system(", source)

    def test_the_context_property_names_are_the_openmm_7_spellings(self):
        # OpenMM 6 called these CudaPrecision and CudaDeviceIndex; an
        # unrecognised property name makes Context construction raise, which
        # is the same failure mode as a misspelled unit, inside the allocation.
        self.assertEqual(
            platform_check.DEVICE_PROPERTY_NAMES, ("Precision", "DeviceIndex")
        )

    def test_the_smoke_test_sets_properties_from_the_declaration(self):
        source = self.source("check_openmm_platform.py")
        self.assertIn("properties[DEVICE_PROPERTY_NAMES[0]] = precision", source)

    def test_the_compatibility_check_does_not_fail_an_unregistered_platform(self):
        # A login node without a GPU driver registers no CUDA platform. The
        # check must report that, not call it a failure, or it would be
        # unusable in the one place it is meant to be run.
        source = self.source("check_openmm_api.py")
        self.assertIn('"registered_here": False', source)

    def test_the_compatibility_check_needs_no_gpu_by_default(self):
        parser = api_check.build_parser()
        args = parser.parse_args([])
        self.assertIsNone(args.context_platform)

    def test_the_compatibility_check_reports_an_absent_openmm(self):
        # Exercised on this machine, where OpenMM is genuinely absent, and a
        # no-op where it is installed: either way the record must say which.
        record = api_check.run()
        self.assertIn("openmm_importable", record)
        if not record["openmm_importable"]:
            self.assertTrue(record["failures"])
            self.assertIn("OpenMM", api_check.human_summary(record))

    @unittest.skipUnless(
        importlib.util.find_spec("openmm") is not None,
        "OpenMM is not installed here; this is the HX2 half of the check",
    )
    def test_every_declared_name_exists_in_the_installed_openmm(self):
        import openmm
        from openmm import unit

        for name in platform_check.REQUIRED_UNIT_ATTRIBUTES:
            self.assertTrue(
                hasattr(unit, name), f"openmm.unit has no {name!r}"
            )
        for name in platform_check.REQUIRED_OPENMM_ATTRIBUTES:
            self.assertTrue(hasattr(openmm, name), f"openmm has no {name!r}")
        for dotted in platform_check.REQUIRED_OPENMM_MEMBERS:
            owner_name, member = dotted.split(".", 1)
            owner = getattr(openmm, owner_name)
            self.assertTrue(hasattr(owner, member), f"openmm has no {dotted}")


class TransferManifestTests(unittest.TestCase):
    """The Epicac transfer manifest check both scripts make first.

    `SHA256SUMS` covers all 17 transferred files, `timed_blocks.dcd` included,
    which no internal manifest digests. Its paths are repository-relative, so
    `sha256sum -c` is run from the repository root.
    """

    DEFAULT_LOCATION = (
        "$HOME/murc-md-hx2-env-20261221/benchmark_inputs/SHA256SUMS"
    )

    def script(self, path: Path) -> str:
        return path.read_text()

    def check_line(self, path: Path) -> str:
        """The script's own `sha256sum -c` line, so the tests below run it."""
        lines = [
            line.strip() for line in self.script(path).splitlines()
            if line.strip().startswith("sha256sum -c")
        ]
        self.assertEqual(len(lines), 1, f"{path.name}: {lines}")
        return lines[0]

    def test_both_scripts_check_the_manifest_with_sha256sum(self):
        for path in (GPU_SCRIPT, CPU_SCRIPT):
            self.assertIn('sha256sum -c "$MURC_TRANSFER_MANIFEST"',
                          self.script(path))

    def test_the_location_is_configurable_with_the_documented_default(self):
        for path in (GPU_SCRIPT, CPU_SCRIPT):
            text = self.script(path)
            self.assertIn(
                f'MURC_TRANSFER_MANIFEST="${{MURC_TRANSFER_MANIFEST:-'
                f'{self.DEFAULT_LOCATION}}}"',
                text,
            )

    def test_the_check_precedes_the_internal_verification(self):
        for path in (GPU_SCRIPT, CPU_SCRIPT):
            text = self.script(path)
            self.assertLess(
                text.index('sha256sum -c "$MURC_TRANSFER_MANIFEST"'),
                text.index("verify_benchmark_inputs.py"),
            )

    def test_the_check_precedes_every_expensive_step(self):
        gpu = self.script(GPU_SCRIPT)
        check = gpu.index('sha256sum -c "$MURC_TRANSFER_MANIFEST"')
        self.assertLess(check, gpu.index("check_openmm_platform.py"))
        self.assertLess(check, gpu.index("benchmark_md_throughput.py"))
        cpu = self.script(CPU_SCRIPT)
        self.assertLess(
            cpu.index('sha256sum -c "$MURC_TRANSFER_MANIFEST"'),
            cpu.index("benchmark_mmgbsa_cost.py"),
        )

    def test_it_supplements_rather_than_replaces_the_internal_checks(self):
        # The per-stage digest checks must still happen: this manifest says
        # the transfer arrived intact, not that each file matches the record
        # the stage that wrote it keeps.
        for path in (GPU_SCRIPT, CPU_SCRIPT):
            self.assertIn("verify_benchmark_inputs.py", self.script(path))
        self.assertIn("--require-validated", self.script(CPU_SCRIPT))

    def test_the_check_is_not_softened(self):
        for path in (GPU_SCRIPT, CPU_SCRIPT):
            line = self.check_line(path)
            self.assertNotIn("|| true", line)
            self.assertNotIn("||", line)
            # Piped into tee, so pipefail is what propagates the failure.
            self.assertIn("set -euo pipefail", self.script(path))

    def test_an_absent_manifest_stops_the_job(self):
        for path in (GPU_SCRIPT, CPU_SCRIPT):
            text = self.script(path)
            self.assertIn('if [[ ! -f "$MURC_TRANSFER_MANIFEST" ]]; then', text)
            self.assertIn("transfer manifest not found", text)

    def test_the_manifest_digest_is_recorded_in_the_job_record(self):
        for path in (GPU_SCRIPT, CPU_SCRIPT):
            text = self.script(path)
            self.assertIn(
                'TRANSFER_MANIFEST_SHA256=$(sha256sum "$MURC_TRANSFER_MANIFEST"',
                text,
            )
            self.assertIn('"transfer_manifest_sha256"', text)
            self.assertIn('"transfer_manifest"', text)

    def test_a_failed_check_still_writes_a_job_record(self):
        # The error trap must be installed before the check, or a mismatch
        # would leave a log and no record.
        for path in (GPU_SCRIPT, CPU_SCRIPT):
            text = self.script(path)
            self.assertLess(
                text.index("trap 'write_job_record \"failed\"' ERR"),
                text.index('sha256sum -c "$MURC_TRANSFER_MANIFEST"'),
            )

    def test_the_original_manifests_are_not_rewritten(self):
        for path in (GPU_SCRIPT, CPU_SCRIPT):
            text = self.script(path)
            # Only read with -c; never regenerated into the manifest's place.
            self.assertNotIn("> \"$MURC_TRANSFER_MANIFEST\"", text)
            self.assertNotIn("sha256sum --tag", text)

    def run_check_line(self, path: Path, root: Path, manifest: Path) -> int:
        """Run the script's own check line from a fixture repository root."""
        snippet = (
            "set -euo pipefail\n"
            f'cd "{root}"\n'
            f'MURC_TRANSFER_MANIFEST="{manifest}"\n'
            f'OUT_DIR="{root}/out"\n'
            "mkdir -p \"$OUT_DIR\"\n"
            f"{self.check_line(path)}\n"
        )
        finished = subprocess.run(
            ["bash", "-c", snippet], capture_output=True, text=True, timeout=60
        )
        return finished.returncode

    def write_transfer_fixture(self, root: Path, tamper: bool = False) -> Path:
        """A repository root with repository-relative SHA256SUMS beside it."""
        (root / "runs" / "topologies").mkdir(parents=True)
        payload = root / "runs" / "topologies" / "timed_blocks.dcd"
        payload.write_bytes(b"CORD frames\n")
        manifest = root / "SHA256SUMS"
        manifest.write_text(
            f"{hashlib.sha256(payload.read_bytes()).hexdigest()}  "
            "runs/topologies/timed_blocks.dcd\n"
        )
        if tamper:
            payload.write_bytes(b"CORD altered\n")
        return manifest

    @unittest.skipUnless(
        shutil.which("sha256sum"), "sha256sum is not on PATH"
    )
    def test_the_check_line_passes_on_an_intact_transfer(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = self.write_transfer_fixture(root)
            for path in (GPU_SCRIPT, CPU_SCRIPT):
                self.assertEqual(
                    self.run_check_line(path, root, manifest), 0, path.name
                )

    @unittest.skipUnless(
        shutil.which("sha256sum"), "sha256sum is not on PATH"
    )
    def test_the_check_line_fails_on_an_altered_file(self):
        # Through a pipe into tee, so this also establishes that pipefail is
        # doing its job: without it the pipeline would report tee's success.
        for path in (GPU_SCRIPT, CPU_SCRIPT):
            with tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                manifest = self.write_transfer_fixture(root, tamper=True)
                self.assertNotEqual(
                    self.run_check_line(path, root, manifest), 0, path.name
                )

    @unittest.skipUnless(
        shutil.which("sha256sum"), "sha256sum is not on PATH"
    )
    def test_the_check_line_fails_when_a_listed_file_is_absent(self):
        for path in (GPU_SCRIPT, CPU_SCRIPT):
            with tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                manifest = self.write_transfer_fixture(root)
                (root / "runs" / "topologies" / "timed_blocks.dcd").unlink()
                self.assertNotEqual(
                    self.run_check_line(path, root, manifest), 0, path.name
                )


class SchedulerScriptTests(unittest.TestCase):
    """The scripts parse, and carry the settings the comparison depends on."""

    def script(self, path: Path) -> str:
        return path.read_text()

    def test_both_scripts_parse(self):
        for path in (GPU_SCRIPT, CPU_SCRIPT):
            finished = subprocess.run(
                ["bash", "-n", str(path)],
                capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(finished.returncode, 0, finished.stderr)

    def test_both_scripts_stop_on_an_error(self):
        for path in (GPU_SCRIPT, CPU_SCRIPT):
            self.assertIn("set -euo pipefail", self.script(path))

    def test_both_scripts_activate_the_isolated_environment(self):
        for path in (GPU_SCRIPT, CPU_SCRIPT):
            text = self.script(path)
            self.assertIn("murc-md-hx2", text)
            self.assertIn("conda activate", text)
            # Activation is checked, not assumed: a prefix that did not
            # activate would otherwise run the job against the login
            # environment's tools.
            self.assertIn("CONDA_PREFIX", text)

    def test_both_scripts_verify_input_checksums(self):
        for path in (GPU_SCRIPT, CPU_SCRIPT):
            self.assertIn("verify_benchmark_inputs.py", self.script(path))

    def test_both_scripts_use_a_job_specific_output_directory(self):
        for path in (GPU_SCRIPT, CPU_SCRIPT):
            text = self.script(path)
            self.assertIn("SLURM_JOB_ID", text)
            self.assertIn("already exists; refusing", text)

    def test_both_scripts_write_a_job_record(self):
        for path in (GPU_SCRIPT, CPU_SCRIPT):
            text = self.script(path)
            self.assertIn("slurm_job_record.json", text)
            self.assertIn("job_seconds_including_setup", text)
            self.assertIn("git_revision", text)

    def test_the_gpu_script_runs_the_smoke_test_before_the_benchmark(self):
        text = self.script(GPU_SCRIPT)
        self.assertLess(
            text.index("check_openmm_platform.py"),
            text.index("benchmark_md_throughput.py"),
        )

    def test_the_gpu_script_requests_one_gpu_for_thirty_minutes(self):
        text = self.script(GPU_SCRIPT)
        self.assertIn("#SBATCH --gres=gpu:1", text)
        self.assertIn("#SBATCH --time=00:30:00", text)
        self.assertIn("#SBATCH --nodes=1", text)

    def test_the_gpu_script_keeps_the_recorded_md_settings(self):
        text = self.script(GPU_SCRIPT)
        for setting in (
            "--timestep-femtoseconds 2.0",
            "--temperature-kelvin 300",
            "--pressure-bar 1.0",
            "--warm-up-picoseconds 50",
            "--block-picoseconds 100",
            "--blocks 2",
            "--chunk-picoseconds 10",
            "--trajectory-interval-picoseconds 10",
            "--precision mixed",
        ):
            self.assertIn(setting, text, setting)

    def test_the_gpu_script_attempts_cuda_without_a_fallback(self):
        text = self.script(GPU_SCRIPT)
        self.assertIn("MURC_PLATFORM:-CUDA", text)
        for fallback in ("--platform OpenCL", "--platform CPU",
                         "--platform Reference"):
            self.assertNotIn(fallback, text)

    def test_the_gpu_stage_limit_is_below_the_slurm_limit(self):
        # A stage that stops itself writes a result; one that Slurm kills
        # writes nothing.
        text = self.script(GPU_SCRIPT)
        self.assertIn("--wall-clock-limit-seconds 1200", text)
        self.assertIn("#SBATCH --time=00:30:00", text)

    def test_the_cpu_script_asks_for_one_core(self):
        text = self.script(CPU_SCRIPT)
        self.assertIn("#SBATCH --cpus-per-task=1", text)
        self.assertIn("#SBATCH --ntasks=1", text)
        self.assertIn("export OMP_NUM_THREADS=1", text)
        self.assertNotIn("MMPBSA.py.MPI", text)

    def test_the_cpu_script_binds_the_measurement_to_the_recorded_run(self):
        self.assertIn(THROUGHPUT_RESULT_SHA256, self.script(CPU_SCRIPT))

    def test_the_cpu_script_requires_validated_topologies(self):
        self.assertIn("--require-validated", self.script(CPU_SCRIPT))

    def test_the_cpu_script_benchmarks_and_projects_the_asked_for_counts(self):
        text = self.script(CPU_SCRIPT)
        self.assertIn("--snapshot-counts 5 20", text)
        self.assertIn("--projection-counts 50 100 500", text)

    def test_the_cpu_script_runs_the_preflight_before_the_timed_runs(self):
        text = self.script(CPU_SCRIPT)
        self.assertIn("--preflight-only", text)
        self.assertLess(
            text.index("--preflight-only"),
            text.index("--projection-counts"),
        )

    def test_the_cpu_run_timeout_is_below_the_slurm_limit(self):
        # Preflight + processing + two runs of at most 3,000 s each stays
        # inside two hours, so the stage stops a run itself.
        text = self.script(CPU_SCRIPT)
        self.assertIn("--run-timeout-seconds 3000", text)
        self.assertIn("#SBATCH --time=02:00:00", text)

    def test_neither_script_hard_codes_a_user_or_a_home_directory(self):
        for path in (GPU_SCRIPT, CPU_SCRIPT):
            text = self.script(path)
            self.assertNotIn("/Users/", text)
            self.assertNotIn("/home/", text)

    def test_neither_script_runs_a_state_changing_git_command(self):
        # Git ownership belongs to the user; the scripts read the revision and
        # nothing more.
        for path in (GPU_SCRIPT, CPU_SCRIPT):
            text = self.script(path)
            self.assertIn("git -C", text)
            for forbidden in (
                "git commit", "git push", "git pull", "git fetch",
                "git checkout", "git stash", "git reset", "git clean",
                "git add",
            ):
                self.assertNotIn(forbidden, text, forbidden)

    def test_neither_script_prepares_a_system_or_exports_topologies(self):
        for path in (GPU_SCRIPT, CPU_SCRIPT):
            text = self.script(path)
            self.assertNotIn("prepare_md_peptide_system.py", text)
            self.assertNotIn("export_amber_topologies.py", text)

    def test_the_two_jobs_are_independent(self):
        # The CPU job reuses the Epicac trajectory and must not be made to
        # wait on the GPU job's identifier.
        text = self.script(CPU_SCRIPT)
        self.assertNotIn("--dependency", text)
        self.assertNotIn("hx2_gpu_throughput", text)


if __name__ == "__main__":
    unittest.main()
