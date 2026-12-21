"""Measure MM/GBSA processing time on the existing MurC-peptide trajectory.

Stage three-b of the MurC-peptide benchmark. It images and strips the
trajectory the throughput stage already wrote, then times two serial CPU
`MMPBSA.py` runs, over 5 and over 20 snapshots, so that the fixed cost of an
invocation can be separated from the marginal cost of one more snapshot.

    python python/benchmark_mmgbsa_cost.py \
        --topology-dir  runs/mmgbsa_topologies_20261219 \
        --throughput-dir runs/md_throughput_spec_0106_20261218_opencl \
        --out-dir       runs/mmgbsa_cost_20261219

No molecular dynamics is run. The trajectory is the one already measured, and
this stage adds nothing to it.

What is measured
----------------
Wall-clock seconds: topology preparation (read from the export stage's own
record), trajectory processing, and each MM/GBSA run. Snapshot counts are
recorded as requested *and* as actually used, because a selection that yielded
a different number would make the cost per snapshot wrong in proportion
without failing.

What is deliberately not measured, and not read
-----------------------------------------------
The energies. This stage records that the output files exist, their sizes and
their digests, and the number of frames each calculation actually processed,
but it does not parse an interaction energy from them and no energy appears in
its result. The trajectory is 200 ps of unequilibrated dynamics, sampled every
10 ps, of a system containing neither the nucleotide nor the catalytic metals.
An MM/GBSA average over it is not a binding free energy, and the surest way to
stop one being quoted as though it were is not to extract it here.

Entropy and per-residue decomposition are excluded. Both multiply the cost, so
the figures here are a lower bound on a calculation that included either, and
the cost of including them cannot be inferred from these numbers.

Serial CPU timing
-----------------
The serial `MMPBSA.py` is used, not `MMPBSA.py.MPI`, and the thread-count
environment variables are set to one for the child process, so each run
measures one core doing the work. The CPUs available to the process are
recorded: a machine that was busy with something else measures contention.
The two runs are executed one after another and never concurrently, for the
same reason.
"""

from __future__ import annotations

import argparse
import json
import os
import platform as platform_module
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))

import md_complex_checks  # noqa: E402
import mmgbsa_cost  # noqa: E402

SCHEMA = "mur-ligase-md-mmgbsa-cost-result/1"

# Snapshot counts to time. Two points are the minimum from which a fixed
# overhead can be separated from a marginal per-snapshot cost, and they are
# chosen so the smaller set is a subset of the larger (see
# mmgbsa_cost.selections_are_nested).
DEFAULT_SNAPSHOT_COUNTS = (5, 20)

# Thread-count variables set to one in the child environment. MMPBSA.py's
# serial driver calls into sander and into numerical libraries that would
# otherwise take every core they can see, which would make "serial CPU timing"
# untrue without changing anything visible in the output.
SERIAL_THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


class MmgbsaBenchmarkError(RuntimeError):
    """The MM/GBSA cost benchmark could not be run."""


def absolute(path) -> Path:
    """Resolve a path to an absolute one, without requiring it to exist yet.

    Every path this script hands to a subprocess, or writes into a cpptraj
    script, goes through here. `subprocess.run(cwd=...)` changes the child's
    working directory, so a relative path built from a relative command-line
    argument is resolved by the child against a directory that is not the one
    it was built from. The parent sees the file and the child does not.

    Resolution happens in the parent, which is still in the directory the
    relative path was written relative to, so nothing about either machine's
    layout is assumed.
    """
    return Path(path).expanduser().resolve()


def resolve_arguments(args: argparse.Namespace) -> argparse.Namespace:
    """Make every directory argument absolute, at the command-line boundary.

    Called once, before anything reads a path off `args`. `--out-dir` need not
    exist: resolution is lexical where the path does not exist yet.
    """
    for name in ("topology_dir", "throughput_dir", "out_dir"):
        value = getattr(args, name, None)
        if value is not None:
            setattr(args, name, absolute(value))
    return args


def load_topologies(topology_dir: Path) -> Dict[str, object]:
    """Load the exported topologies, refusing a set that failed validation.

    Timing a calculation on topologies whose conversion could not be validated
    would produce a duration for a calculation nobody should run. The refusal
    is deliberate: the export stage records the discrepancy and proposes a
    tleap alternative, and that decision belongs in the project record before
    anything is timed.
    """
    manifest_path = topology_dir / "topology_manifest.json"
    if not manifest_path.is_file():
        raise MmgbsaBenchmarkError(
            f"No topology_manifest.json in {topology_dir}. Run "
            "export_amber_topologies.py first."
        )
    manifest = json.loads(manifest_path.read_text())
    if not manifest.get("validated"):
        raise MmgbsaBenchmarkError(
            f"The topologies in {topology_dir} did not pass validation: "
            f"{manifest.get('failures')}. Resolve the discrepancy before "
            "timing a calculation on them."
        )

    required = {
        "complex_solvated": topology_dir / "complex_solvated.prmtop",
        "complex_dry": topology_dir / "complex_dry.prmtop",
        "receptor_dry": topology_dir / "receptor_dry.prmtop",
        "peptide_dry": topology_dir / "peptide_dry.prmtop",
    }
    digests: Dict[str, str] = {}
    for role, path in required.items():
        if not path.is_file():
            raise MmgbsaBenchmarkError(f"Exported topology missing: {path}")
        digest = md_complex_checks.file_sha256(path)
        recorded = manifest["outputs"][role]["sha256"]
        if digest != recorded:
            raise MmgbsaBenchmarkError(
                f"{path.name} does not match the topology manifest "
                f"({digest} vs {recorded}); it is not the exported topology."
            )
        digests[role] = digest

    reference_pdb = topology_dir / "complex_dry.pdb"
    if not reference_pdb.is_file():
        raise MmgbsaBenchmarkError(
            f"No complex_dry.pdb in {topology_dir}; the processed "
            "trajectory's atom identity could not be checked against the "
            "topology it will be evaluated with."
        )

    return {
        "manifest": manifest,
        "manifest_sha256": md_complex_checks.file_sha256(manifest_path),
        "paths": required,
        "sha256": digests,
        "reference_pdb": reference_pdb,
    }


def load_trajectory(
    throughput_dir: Path, expected_result_sha256: Optional[str]
) -> Dict[str, object]:
    """Load the measured trajectory and bind it to the throughput record.

    The throughput result's own digest is checked when one is supplied,
    because the trajectory and the record that describes it are only one
    measurement if they came from the same run, and the trajectory file
    carries no provenance of its own.
    """
    result_path = throughput_dir / "throughput_result.json"
    if not result_path.is_file():
        raise MmgbsaBenchmarkError(
            f"No throughput_result.json in {throughput_dir}."
        )
    digest = md_complex_checks.file_sha256(result_path)
    if expected_result_sha256 and digest != expected_result_sha256:
        raise MmgbsaBenchmarkError(
            f"throughput_result.json has digest {digest}, not the expected "
            f"{expected_result_sha256}. This is not the recorded benchmark."
        )
    result = json.loads(result_path.read_text())

    trajectory = throughput_dir / "timed_blocks.dcd"
    if not trajectory.is_file():
        raise MmgbsaBenchmarkError(f"No trajectory at {trajectory}.")
    header = mmgbsa_cost.dcd_frame_count(trajectory)

    # The timed blocks ran under NPT, so the barostat changed the box volume
    # and no single box describes the whole trajectory. Imaging must therefore
    # use each frame's own box, which a DCD carries only when CHARMM control
    # word 10 is set. Without it cpptraj would image every frame against the
    # topology's single starting box, which is wrong for all but the frame it
    # came from -- and imaging silently against a wrong box is exactly the
    # failure that leaves a peptide in a neighbouring periodic image.
    if not header["has_per_frame_unit_cell"]:
        raise MmgbsaBenchmarkError(
            f"{trajectory} carries no per-frame periodic box (CHARMM control "
            "word 10 is clear), but it was run under NPT, where the box "
            "changes. Imaging it against the topology's single box would be "
            "wrong for all but one frame."
        )

    expected_frames = result.get("trajectory", {}).get("frames_expected")
    frames_agree = expected_frames == header["frames"]
    return {
        "throughput_result_path": str(result_path),
        "throughput_result_sha256": digest,
        "trajectory_path": trajectory,
        "trajectory_sha256": md_complex_checks.file_sha256(trajectory),
        "header": header,
        "frames_expected_by_throughput_record": expected_frames,
        "frames_agree_with_throughput_record": frames_agree,
        "simulated_nanoseconds": result.get("aggregate_throughput", {}).get(
            "simulated_nanoseconds"
        ),
        "trajectory_interval_picoseconds": result.get("trajectory", {}).get(
            "interval_picoseconds"
        ),
        "design_id": result.get("inputs", {}).get("design_id"),
    }


def required_executable(name: str) -> str:
    """Return an executable's path, failing with a useful message if absent."""
    path = shutil.which(name)
    if path is None:
        raise MmgbsaBenchmarkError(
            f"{name} is not on PATH. Activate the murc-md environment; this "
            "stage does not install anything."
        )
    return path


def tool_version(executable: str, flag: str = "--version") -> Optional[str]:
    """Read a tool's self-reported version, or say that it reported none.

    Only the output of a successful invocation is treated as a version. A tool
    that exits nonzero has reported an error, and the first line of an error is
    not a version: recording it as one would put a traceback or a usage message
    into the provenance where a reader expects a version string.
    """
    try:
        finished = subprocess.run(
            [executable, flag], capture_output=True, text=True,
            timeout=120, check=False,
        )
    except (OSError, subprocess.SubprocessError) as error:
        return f"not reported ({error.__class__.__name__})"
    if finished.returncode != 0:
        return f"not reported ({flag} exited {finished.returncode})"
    output = (finished.stdout or "") + (finished.stderr or "")
    first = next(
        (line.strip() for line in output.splitlines() if line.strip()), None
    )
    return first if first else f"not reported (no output from {flag})"


def serial_environment() -> Dict[str, str]:
    """Build the child environment for a single-threaded run."""
    environment = dict(os.environ)
    for name in SERIAL_THREAD_VARIABLES:
        environment[name] = "1"
    return environment


def cpu_allocation() -> Dict[str, object]:
    """Record the CPUs this process may use, and what was asked of the child.

    `os.cpu_count` reports the machine's cores, which is not what a process
    confined by an affinity mask or a cgroup may use. Both are recorded: a
    duration measured on a contended or confined machine is a measurement of
    that machine's state, and the state has to be visible for the number to
    mean anything later.
    """
    affinity: Optional[int] = None
    if hasattr(os, "sched_getaffinity"):
        affinity = len(os.sched_getaffinity(0))
    return {
        "machine_cpu_count": os.cpu_count(),
        "cpus_available": affinity if affinity is not None else os.cpu_count(),
        "cpus_available_source": (
            "sched_getaffinity" if affinity is not None else "os.cpu_count"
        ),
        "threads_requested": 1,
        "thread_variables_set": {
            name: "1" for name in SERIAL_THREAD_VARIABLES
        },
        "parallelism": "serial MMPBSA.py; MMPBSA.py.MPI was not used",
        "runs_executed": "one after another, never concurrently",
        "load_average": (
            list(os.getloadavg()) if hasattr(os, "getloadavg") else None
        ),
        "load_average_note": (
            "Read once, at the start of the stage. It is evidence about the "
            "machine's state, not a guarantee that nothing else ran during "
            "the timed runs."
        ),
    }


def process_trajectory(
    args: argparse.Namespace,
    topologies: Dict[str, object],
    trajectory: Dict[str, object],
    out_dir: Path,
) -> Dict[str, object]:
    """Image and strip the trajectory with cpptraj, then verify what came out.

    Imaging is what stops the peptide being evaluated in a neighbouring
    periodic image of the receptor; see `mmgbsa_cost.cpptraj_script_text`. The
    output is checked three ways: the processed trajectory's own header gives
    its frame and atom counts independently of cpptraj's log, and the one-frame
    PDB cpptraj writes alongside is compared atom for atom against the dry
    complex the energies will be evaluated with.
    """
    cpptraj = required_executable("cpptraj")
    masks = topologies["manifest"]["partition"]["masks"]
    out_dir = absolute(out_dir)
    processed = out_dir / f"complex_dry_imaged.{args.processed_trajectory_format}"
    frame_pdb = out_dir / "processed_frame_1.pdb"
    script_path = out_dir / "process_trajectory.cpptraj"
    # cpptraj runs with its working directory set to out_dir, so every path it
    # reads -- its own script, the topology, the trajectory, and the two
    # outputs -- is made absolute here, in the directory those paths were
    # built relative to.
    script = mmgbsa_cost.cpptraj_script_text(
        solvated_topology=str(absolute(topologies["paths"]["complex_solvated"])),
        input_trajectory=str(absolute(trajectory["trajectory_path"])),
        output_trajectory=str(processed),
        output_format=args.processed_trajectory_format,
        reference_pdb=str(frame_pdb),
        receptor_mask=masks["receptor"],
        peptide_mask=masks["peptide"],
        strip_mask=masks["solvent_strip"],
    )
    script_path.write_text(script)

    # The boxes autoimage will use, read out of the trajectory before cpptraj
    # is invoked. This is the box diagnostic: cpptraj's own `box` command sets
    # box information rather than reporting it, so it cannot stand in for this
    # and must not appear in the script at all.
    input_unit_cells = mmgbsa_cost.dcd_unit_cells(
        trajectory["trajectory_path"]
    )
    if input_unit_cells["unit_cells"] is None:
        raise MmgbsaBenchmarkError(
            "The input trajectory's per-frame boxes could not be read: "
            f"{input_unit_cells['reason']}. Imaging would then fall back to "
            "the topology's single box, which an NPT run has made wrong for "
            "all but one frame."
        )

    started = time.perf_counter()
    finished = subprocess.run(
        [cpptraj, "-i", str(script_path)],
        capture_output=True, text=True, timeout=args.run_timeout_seconds,
        check=False, env=serial_environment(), cwd=str(out_dir),
    )
    elapsed = time.perf_counter() - started
    log_path = out_dir / "cpptraj.log"
    log_path.write_text(
        (finished.stdout or "") + "\n--- stderr ---\n" + (finished.stderr or "")
    )
    if finished.returncode != 0:
        raise MmgbsaBenchmarkError(
            f"cpptraj exited {finished.returncode}; see {log_path}."
        )
    if not processed.is_file():
        raise MmgbsaBenchmarkError(
            f"cpptraj wrote no trajectory at {processed}; see {log_path}."
        )

    record: Dict[str, object] = {
        "cpptraj": cpptraj,
        "script": str(script_path),
        "script_sha256": md_complex_checks.file_sha256(script_path),
        "log": str(log_path),
        "processed_trajectory": str(processed),
        "processed_trajectory_sha256": md_complex_checks.file_sha256(processed),
        "processed_trajectory_bytes": processed.stat().st_size,
        "format": args.processed_trajectory_format,
        "masks": masks,
        "operations": [
            "autoimage, anchored on the receptor with the peptide held to it",
            "strip of explicit water and counter-ions",
        ],
        "periodic_box": {
            "per_frame_unit_cell_in_input": trajectory["header"][
                "has_per_frame_unit_cell"
            ],
            "input_unit_cells": input_unit_cells,
            "diagnostic_note": (
                "The per-frame boxes were read directly out of the input DCD "
                "before cpptraj was invoked, which is read-only. cpptraj's "
                "`box` command is an action that sets box information rather "
                "than a diagnostic, so no box command appears in the script: "
                "one before autoimage could overwrite the very boxes imaging "
                "must use."
            ),
            "imaging_box_source": (
                "each frame's own periodic box, as carried by the DCD. The "
                "trajectory was run under NPT, so the box changes from frame "
                "to frame and the topology's single box describes only the "
                "frame it came from."
            ),
            "topology_box_role": (
                "the starting box recorded in complex_solvated.prmtop, used "
                "by cpptraj only where a frame supplies none"
            ),
        },
        "elapsed_seconds": elapsed,
        "input_frames": trajectory["header"]["frames"],
        "input_atoms": trajectory["header"]["atoms"],
    }

    if args.processed_trajectory_format == "dcd":
        header = mmgbsa_cost.dcd_frame_count(processed)
        record["processed_header"] = header
        record["frames_processed"] = header["frames"]
        record["frames_processed_source"] = (
            "the processed trajectory's own DCD header"
        )
        record["atoms_after_strip"] = header["atoms"]

        # Every frame must have survived the imaging and the strip. Losing one
        # would change the snapshot counts the cost is divided by, and the
        # strip removes atoms, never frames.
        if header["frames"] != trajectory["header"]["frames"]:
            raise MmgbsaBenchmarkError(
                f"The processed trajectory holds {header['frames']} frames but "
                f"the input held {trajectory['header']['frames']}. Imaging and "
                "stripping remove atoms, not frames."
            )
        if header["atoms"] >= trajectory["header"]["atoms"]:
            raise MmgbsaBenchmarkError(
                f"The processed trajectory holds {header['atoms']} atoms, not "
                f"fewer than the input's {trajectory['header']['atoms']}. The "
                "solvent strip removed nothing."
            )

        # `nobox` must have taken effect: the stripped complex is evaluated by
        # a Generalised Born calculation against non-periodic topologies, and a
        # box carried into that would bring the minimum-image convention into a
        # calculation that has no cutoff. The flag is read from the written
        # file, because whether cpptraj honoured `nobox` is the question.
        if header["has_per_frame_unit_cell"]:
            raise MmgbsaBenchmarkError(
                f"{processed} still carries a per-frame periodic box although "
                "it was written with nobox. The Generalised Born calculation "
                "reads it against non-periodic topologies, which must not "
                "carry a box."
            )
        record["nobox_verified"] = {
            "per_frame_unit_cell_in_processed": False,
            "frames_retained": header["frames"],
            "atoms_after_strip": header["atoms"],
            "atoms_removed": (
                trajectory["header"]["atoms"] - header["atoms"]
            ),
            "note": (
                "Read from the written file's own header: the frame count and "
                "atom count are what imaging and stripping should leave, and "
                "the unit-cell flag is clear because the trajectory was "
                "written with nobox after imaging."
            ),
        }
    else:
        # Imaging and stripping change no frame count, so the input count is a
        # sound assumption -- but it is an assumption, and it is recorded as
        # one rather than presented as a reading of the processed file. This is
        # why DCD is the default output format.
        record["processed_header"] = None
        record["frames_processed"] = trajectory["header"]["frames"]
        record["frames_processed_source"] = (
            "assumed equal to the input frame count; the processed trajectory "
            "is not DCD, so its own header was not read"
        )
        record["atoms_after_strip"] = None
        record["nobox_verified"] = None
        record["nobox_note"] = (
            "The processed trajectory is not DCD, so neither its retained "
            "frame and atom counts nor the absence of a periodic box could be "
            "read back from its own header. This is why DCD is the default."
        )

    if not frame_pdb.is_file():
        raise MmgbsaBenchmarkError(
            f"cpptraj wrote no one-frame PDB at {frame_pdb}; the processed "
            "trajectory's atom identity could not be checked."
        )
    expected_atoms = mmgbsa_cost.count_pdb_atom_records(
        topologies["reference_pdb"]
    )
    actual_atoms = mmgbsa_cost.count_pdb_atom_records(frame_pdb)
    correspondence = mmgbsa_cost.compare_atom_sequences(
        expected_atoms, actual_atoms, "dry_complex", "processed_trajectory"
    )
    record["atom_correspondence"] = correspondence
    if not correspondence["agree"]:
        raise MmgbsaBenchmarkError(
            "The processed trajectory's atoms are not the dry complex's atoms "
            f"in the same order: {correspondence['first_mismatches']}. MM/GBSA "
            "would evaluate the wrong atoms without failing."
        )
    if record["atoms_after_strip"] is None:
        record["atoms_after_strip"] = correspondence["actual_atoms"]
    elif record["atoms_after_strip"] != correspondence["actual_atoms"]:
        raise MmgbsaBenchmarkError(
            f"The processed trajectory's header reports "
            f"{record['atoms_after_strip']} atoms but its first frame holds "
            f"{correspondence['actual_atoms']}."
        )
    return record


def probe_one_key(
    mmpbsa: str,
    namelist: str,
    key: str,
    value: object,
    directory: Path,
    timeout: float,
) -> Dict[str, object]:
    """Put one input-file key to the installed parser, on its own.

    The invocation is expected to fail: no topology or trajectory is given. The
    question is only *how* it fails. MMPBSA.py reads and validates its input
    file before it opens anything, so an unknown-variable complaint means the
    key is not supported by this version, and any other failure means the key
    was accepted and the run stopped later, on the missing files.
    """
    directory.mkdir(parents=True, exist_ok=True)
    input_path = directory / f"{namelist}_{key}.in"
    input_path.write_text(
        mmgbsa_cost.single_key_input_text(
            namelist, key, value, f"probe {namelist}.{key}"
        )
    )
    try:
        finished = subprocess.run(
            [mmpbsa, "-O", "-i", str(absolute(input_path))],
            capture_output=True, text=True, timeout=timeout, check=False,
            env=serial_environment(), cwd=str(directory),
        )
        output = (finished.stdout or "") + "\n" + (finished.stderr or "")
        code: Optional[int] = finished.returncode
    except subprocess.TimeoutExpired:
        return {
            "namelist": namelist, "key": key, "value": value,
            "supported": None, "return_code": None,
            "detail": "the probe timed out",
        }
    except (OSError, subprocess.SubprocessError) as error:
        return {
            "namelist": namelist, "key": key, "value": value,
            "supported": None, "return_code": None,
            "detail": f"{type(error).__name__}: {error}",
        }

    complaint = mmgbsa_cost.unknown_variable(output)
    rejected = complaint is not None and complaint[0] == key
    return {
        "namelist": namelist,
        "key": key,
        "value": value,
        "supported": not rejected,
        "return_code": code,
        "detail": (
            f"rejected: Unknown variable {complaint[0]} in &{complaint[1]}"
            if complaint is not None
            else "accepted by the parser; the run stopped later, as expected"
        ),
        "log": output[-2000:],
    }


def preflight_input_parsing(
    args: argparse.Namespace,
    mmpbsa: str,
    out_dir: Path,
    selection: Dict[str, object],
    gb_model: Dict[str, object],
) -> Dict[str, object]:
    """Put the real input file to the real parser before anything is timed.

    One unsupported key stops MMPBSA.py at the first one it meets, so a
    rendered input file with three of them costs three runs to discover. This
    writes the input file the timed runs will use, puts it to the installed
    executable, and -- if the parser rejects anything -- goes on to put **every
    key to it separately**, so one preflight names every unsupported key rather
    than the first.

    No topology or trajectory is given, so nothing is evaluated and nothing is
    timed. The input file is validated before those are opened, which is what
    makes this cost seconds.
    """
    directory = out_dir / "preflight"
    directory.mkdir(parents=True, exist_ok=False)
    namelists = mmgbsa_cost.mmpbsa_namelists(selection, gb_model)
    input_path = directory / "preflight.in"
    input_path.write_text(
        mmgbsa_cost.mmpbsa_input_text(selection, gb_model, "preflight")
    )

    started = time.perf_counter()
    try:
        finished = subprocess.run(
            [mmpbsa, "-O", "-i", str(absolute(input_path))],
            capture_output=True, text=True,
            timeout=args.run_timeout_seconds, check=False,
            env=serial_environment(), cwd=str(directory),
        )
        output = (finished.stdout or "") + "\n" + (finished.stderr or "")
    except (OSError, subprocess.SubprocessError) as error:
        raise MmgbsaBenchmarkError(
            f"The input-file preflight could not run MMPBSA.py: "
            f"{type(error).__name__}: {error}"
        ) from error
    elapsed = time.perf_counter() - started
    (directory / "preflight.log").write_text(output)

    parsed = mmgbsa_cost.input_was_parsed(output)
    record: Dict[str, object] = {
        "input_file": str(input_path),
        "log": str(directory / "preflight.log"),
        "seconds": elapsed,
        "input_parsed": parsed,
        "keys_offered": [
            {"namelist": name, "key": key}
            for name, entries in namelists for key, _ in entries
        ],
        "note": (
            "The input file the timed runs will use, put to the installed "
            "MMPBSA.py with no topology or trajectory. MMPBSA.py validates "
            "its input before it opens anything, so this costs seconds and "
            "evaluates no energy. A failure here is a failure of the input "
            "file; a failure on the missing files is the expected outcome."
        ),
    }

    if not parsed:
        # Name every unsupported key, not only the first.
        probes = [
            probe_one_key(
                mmpbsa, name, key, value, directory / "keys",
                args.run_timeout_seconds,
            )
            for name, entries in namelists for key, value in entries
        ]
        record["key_probes"] = probes
        unsupported = [
            f"&{probe['namelist']}.{probe['key']}"
            for probe in probes if probe["supported"] is False
        ]
        undetermined = [
            f"&{probe['namelist']}.{probe['key']}"
            for probe in probes if probe["supported"] is None
        ]
        record["unsupported_keys"] = unsupported
        record["undetermined_keys"] = undetermined
        raise MmgbsaBenchmarkError(
            "The generated MM/GBSA input file was rejected by the installed "
            f"MMPBSA.py. Unsupported keys: {unsupported or 'none identified'}"
            + (f"; undetermined: {undetermined}" if undetermined else "")
            + f". Every key was put to the parser separately, so this is the "
            f"complete list rather than the first failure. See "
            f"{directory / 'preflight.log'} and {directory / 'keys'}. No "
            "calculation was timed."
        )
    return record


def run_one_mmgbsa(
    args: argparse.Namespace,
    topologies: Dict[str, object],
    processed_trajectory: Path,
    selection: Dict[str, object],
    gb_model: Dict[str, object],
    out_dir: Path,
    label: str,
) -> Dict[str, object]:
    """Run and time one `MMPBSA.py` calculation in a fresh directory.

    A fresh directory per run is not tidiness. `MMPBSA.py` writes temporary
    files with fixed names into its working directory and refuses, or
    overwrites, depending on the version; two runs sharing a directory would
    time the second one reading the first one's leavings.
    """
    mmpbsa = required_executable("MMPBSA.py")
    out_dir = absolute(out_dir)
    run_dir = out_dir / label
    if run_dir.exists():
        raise MmgbsaBenchmarkError(f"Refusing to reuse {run_dir}.")
    run_dir.mkdir(parents=True, exist_ok=False)

    input_path = run_dir / "mmgbsa.in"
    input_path.write_text(
        mmgbsa_cost.mmpbsa_input_text(selection, gb_model, label)
    )
    results_path = run_dir / "FINAL_RESULTS_MMPBSA.dat"
    per_frame_path = run_dir / "per_frame_energies.csv"
    command = [
        mmpbsa, "-O",
        "-i", str(input_path),
        "-o", str(results_path),
        "-eo", str(per_frame_path),
        "-cp", str(absolute(topologies["paths"]["complex_dry"])),
        "-rp", str(absolute(topologies["paths"]["receptor_dry"])),
        "-lp", str(absolute(topologies["paths"]["peptide_dry"])),
        "-y", str(absolute(processed_trajectory)),
    ]

    started = time.perf_counter()
    try:
        finished = subprocess.run(
            command, capture_output=True, text=True,
            timeout=args.run_timeout_seconds, check=False,
            env=serial_environment(), cwd=str(run_dir),
        )
        elapsed = time.perf_counter() - started
        return_code: Optional[int] = finished.returncode
        stdout, stderr = finished.stdout or "", finished.stderr or ""
        timed_out = False
    except subprocess.TimeoutExpired as expired:
        elapsed = time.perf_counter() - started
        return_code = None
        stdout = (expired.stdout or b"").decode(errors="replace") if isinstance(
            expired.stdout, bytes
        ) else (expired.stdout or "")
        stderr = (expired.stderr or b"").decode(errors="replace") if isinstance(
            expired.stderr, bytes
        ) else (expired.stderr or "")
        timed_out = True

    (run_dir / "mmpbsa_stdout.txt").write_text(stdout)
    (run_dir / "mmpbsa_stderr.txt").write_text(stderr)

    record: Dict[str, object] = {
        "label": label,
        "command": command,
        "working_directory": str(run_dir),
        "input_file": str(input_path),
        "input_file_sha256": md_complex_checks.file_sha256(input_path),
        "input_file_text": input_path.read_text(),
        "selection": selection,
        "requested_snapshots": selection["requested_snapshots"],
        "wall_clock_seconds": elapsed,
        "return_code": return_code,
        "timed_out": timed_out,
        "timeout_seconds": args.run_timeout_seconds,
        "actual_snapshots": None,
        "failure": None,
    }
    if timed_out:
        record["failure"] = (
            f"MMPBSA.py did not finish within {args.run_timeout_seconds} s"
        )
        return record
    if return_code != 0:
        tail = "\n".join((stderr or stdout).splitlines()[-20:])
        record["failure"] = f"MMPBSA.py exited {return_code}: {tail}"
        return record

    for path, key in (
        (results_path, "results_file"),
        (per_frame_path, "per_frame_file"),
    ):
        if path.is_file():
            record[key] = {
                "path": str(path),
                "sha256": md_complex_checks.file_sha256(path),
                "bytes": path.stat().st_size,
            }
        else:
            record[key] = None
            record["failure"] = f"MMPBSA.py wrote no {path.name}"

    if per_frame_path.is_file():
        frames = mmgbsa_cost.count_energy_csv_frames(
            per_frame_path.read_text()
        )
        record["frame_count_check"] = frames
        record["actual_snapshots"] = frames.get("frames")
        if frames.get("frames") != selection["requested_snapshots"]:
            record["failure"] = (
                f"The calculation processed {frames.get('frames')} frames but "
                f"{selection['requested_snapshots']} were requested; the cost "
                "per snapshot would be wrong in proportion."
            )
    record["energies_note"] = (
        "The energy files are recorded by path, size and digest only. No "
        "interaction energy is parsed here, and none should be read from them: "
        "the trajectory is 200 ps of unequilibrated dynamics of a system "
        "without its nucleotide or catalytic metals."
    )
    return record


def run_benchmark(args: argparse.Namespace) -> Dict[str, object]:
    """Run the whole cost benchmark and return the result record."""
    started = time.perf_counter()
    # The path boundary. Every path below is built from these three
    # directories, and two subprocesses run with a working directory of their
    # own, so they are made absolute before anything reads them. Idempotent, so
    # calling main() -- which resolves at the command line -- costs nothing.
    args = resolve_arguments(args)
    out_dir: Path = args.out_dir
    if out_dir.exists():
        raise MmgbsaBenchmarkError(
            f"Refusing to write into the existing directory {out_dir}. Choose "
            "a new output directory."
        )

    # Both executables are required before anything is written. cpptraj is not
    # reached until after the topologies are read, and MMPBSA.py not until
    # after the trajectory has been processed, so checking them here is what
    # stops the stage failing on a missing tool with work already done.
    executables = {
        name: required_executable(name) for name in ("cpptraj", "MMPBSA.py")
    }

    topologies = load_topologies(args.topology_dir)
    trajectory = load_trajectory(
        args.throughput_dir, args.expected_throughput_result_sha256
    )
    gb_model = topologies["manifest"]["gb_model"]
    allocation = cpu_allocation()

    out_dir.mkdir(parents=True, exist_ok=False)
    failures: List[str] = []
    warnings: List[str] = []

    if not trajectory["frames_agree_with_throughput_record"]:
        warnings.append(
            f"The trajectory holds {trajectory['header']['frames']} frames but "
            f"the throughput record expected "
            f"{trajectory['frames_expected_by_throughput_record']}. The frames "
            "actually present are what was used."
        )

    # --preflight-only stops here, before cpptraj. The point of the preflight
    # is to find an input-file fault in seconds, so it must be reachable
    # without first processing a trajectory. The frame count comes from the
    # input trajectory; imaging and stripping remove atoms, not frames, which
    # process_trajectory verifies when it does run.
    if args.preflight_only:
        preflight = preflight_input_parsing(
            args, executables["MMPBSA.py"], out_dir,
            mmgbsa_cost.frame_selection(
                trajectory["header"]["frames"], min(args.snapshot_counts)
            ),
            gb_model,
        )
        preflight_result: Dict[str, object] = {
            "schema": SCHEMA,
            "preflight_only": True,
            "input_preflight": preflight,
            "run_utc": datetime.now(timezone.utc).isoformat(),
            "git_revision": md_complex_checks.git_revision(
                Path(__file__).resolve().parent.parent
            ),
            "gb_model": gb_model,
            "inputs": {
                "topology_dir": str(args.topology_dir),
                "throughput_dir": str(args.throughput_dir),
                "out_dir": str(out_dir),
            },
            "elapsed_seconds": time.perf_counter() - started,
            "failures": [],
            "warnings": [],
            "note": (
                "Input-file preflight only. No trajectory was processed and no "
                "energy was evaluated, so there is no timing here."
            ),
        }
        # Written out like any other run, so a preflight leaves a record.
        result_path = out_dir / "preflight_result.json"
        summary_path = out_dir / "preflight_summary.txt"
        preflight_result["outputs"] = {
            "result_json": str(result_path),
            "summary_text": str(summary_path),
        }
        result_path.write_text(json.dumps(preflight_result, indent=2) + "\n")
        summary_path.write_text(
            "MM/GBSA input-file preflight\n"
            f"Input file: {preflight['input_file']}\n"
            f"Parsed:     {preflight['input_parsed']}\n"
            f"Keys:       {len(preflight['keys_offered'])}\n"
        )
        return preflight_result

    processing = process_trajectory(args, topologies, trajectory, out_dir)
    available_frames = processing["frames_processed"]
    if processing["frames_processed_source"].startswith("assumed"):
        warnings.append(
            "The processed trajectory's frame count was assumed from the "
            "input rather than read from the processed file: "
            f"{processing['frames_processed_source']}."
        )

    selections = []
    for count in args.snapshot_counts:
        selections.append(
            mmgbsa_cost.frame_selection(available_frames, count)
        )
    nesting = mmgbsa_cost.selections_are_nested(selections)
    if not nesting["nested"]:
        warnings.append(
            "The frame selections are not nested, so the difference between "
            "the run durations is not attributable to the snapshot count "
            "alone."
        )

    # The input file goes to the real parser before any calculation is timed.
    # It costs seconds and it is the step that would have turned an overnight
    # failure into an immediate one.
    preflight = preflight_input_parsing(
        args, executables["MMPBSA.py"], out_dir, selections[0], gb_model
    )

    runs: List[Dict[str, object]] = []
    for count, selection in zip(args.snapshot_counts, selections):
        label = f"snapshots_{count:02d}"
        run = run_one_mmgbsa(
            args, topologies, Path(processing["processed_trajectory"]),
            selection, gb_model, out_dir, label,
        )
        runs.append(run)
        if run["failure"]:
            failures.append(f"{label}: {run['failure']}")

    model = mmgbsa_cost.cost_model(runs)
    elapsed = time.perf_counter() - started

    result: Dict[str, object] = {
        "schema": SCHEMA,
        "input_preflight": preflight,
        "run_utc": datetime.now(timezone.utc).isoformat(),
        "git_revision": md_complex_checks.git_revision(
            Path(__file__).resolve().parent.parent
        ).get("revision"),
        "design_id": trajectory["design_id"],
        "inputs": {
            "topology_dir": str(args.topology_dir),
            "topology_manifest_sha256": topologies["manifest_sha256"],
            "topology_sha256": topologies["sha256"],
            "throughput_dir": str(args.throughput_dir),
            "throughput_result_sha256": trajectory["throughput_result_sha256"],
            "expected_throughput_result_sha256": (
                args.expected_throughput_result_sha256
            ),
            "trajectory_sha256": trajectory["trajectory_sha256"],
            "no_md_was_run": True,
        },
        "code": {
            "script_sha256": md_complex_checks.file_sha256(Path(__file__)),
            "mmgbsa_cost_sha256": md_complex_checks.file_sha256(
                Path(mmgbsa_cost.__file__)
            ),
        },
        "software": {
            "mmpbsa_py": tool_version(executables["MMPBSA.py"]),
            "mmpbsa_py_path": executables["MMPBSA.py"],
            "cpptraj": tool_version(executables["cpptraj"]),
            "cpptraj_path": executables["cpptraj"],
            "parmed": topologies["manifest"]["software"].get("parmed"),
            "openmm_at_export": topologies["manifest"]["software"].get("openmm"),
            "platform_machine": platform_module.platform(),
            **md_complex_checks.software_versions(),
        },
        "cpu_allocation": allocation,
        "gb_model": gb_model,
        "trajectory": {
            "source": str(trajectory["trajectory_path"]),
            "frames_available": available_frames,
            "frames_processed": available_frames,
            "atoms_before_strip": trajectory["header"]["atoms"],
            "atoms_after_strip": processing["atoms_after_strip"],
            "interval_picoseconds": trajectory[
                "trajectory_interval_picoseconds"
            ],
            "simulated_nanoseconds": trajectory["simulated_nanoseconds"],
            "processing": processing,
            "sampling_note": (
                "A 10 ps saving interval over 200 ps of unequilibrated "
                "dynamics. Far too coarse, and far too short, for an ensemble "
                "average; it is enough to measure how long the arithmetic "
                "takes and nothing else."
            ),
        },
        "frame_selection": {
            "selections": selections,
            "nesting": nesting,
        },
        "runs": runs,
        "cost_model": model,
        "projections": mmgbsa_cost.project_cost(model, args.projection_counts),
        "stage_seconds": {
            "topology_preparation": topologies["manifest"]["stage_seconds"][
                "topology_preparation_total"
            ],
            "trajectory_processing": processing["elapsed_seconds"],
            **{
                str(run["label"]): run["wall_clock_seconds"] for run in runs
            },
            "stage_total": elapsed,
        },
        "failures": failures,
        "warnings": warnings,
        "interpretation": (
            "A processing-time measurement for MM/GBSA on one short "
            "trajectory, on this machine's CPU, with entropy and per-residue "
            "decomposition excluded. It establishes what the calculation "
            "costs, not that its result would mean anything. No energy is "
            "reported here and none should be read from the output files as "
            "evidence of binding."
        ),
    }

    result_path = out_dir / "mmgbsa_cost_result.json"
    result_path.write_text(json.dumps(result, indent=2, default=str) + "\n")
    summary_path = out_dir / "mmgbsa_cost_summary.txt"
    summary_path.write_text(mmgbsa_cost.human_summary(result) + "\n")
    result["outputs"] = {
        "result_json": str(result_path),
        "summary_text": str(summary_path),
    }
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--topology-dir", type=Path, required=True,
        help="Directory written by export_amber_topologies.py",
    )
    parser.add_argument(
        "--throughput-dir", type=Path, required=True,
        help="Directory written by benchmark_md_throughput.py",
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--preflight-only", action="store_true",
        help=(
            "Put the generated input file to the installed MMPBSA.py and "
            "stop. Processes no trajectory and evaluates no energy; names "
            "every input-file key the parser rejects, not just the first"
        ),
    )
    parser.add_argument(
        "--expected-throughput-result-sha256", default=None,
        help=(
            "Require throughput_result.json to have this digest, binding the "
            "cost measurement to one recorded MD benchmark"
        ),
    )
    parser.add_argument(
        "--snapshot-counts", type=int, nargs="+",
        default=list(DEFAULT_SNAPSHOT_COUNTS),
        help="Snapshot counts to time, in order (default: 5 20)",
    )
    parser.add_argument(
        "--projection-counts", type=int, nargs="+", default=[50, 100, 500],
        help="Snapshot counts to project the fitted cost model onto",
    )
    parser.add_argument(
        "--processed-trajectory-format", default="dcd",
        choices=("dcd", "netcdf"),
        help=(
            "Format cpptraj writes the stripped trajectory in. DCD is the "
            "default because its frame and atom counts can be read back from "
            "the file's own header without a trajectory reader."
        ),
    )
    parser.add_argument(
        "--run-timeout-seconds", type=float, default=7200.0,
        help="Limit on each subprocess (default 7200 s = 2 hours)",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = resolve_arguments(build_parser().parse_args(argv))
    try:
        result = run_benchmark(args)
    except (MmgbsaBenchmarkError, mmgbsa_cost.MmgbsaCostError) as error:
        print(f"MM/GBSA cost benchmark could not run: {error}", file=sys.stderr)
        return 2

    if result.get("preflight_only"):
        preflight = result["input_preflight"]
        print("MM/GBSA input-file preflight")
        print("=" * 44)
        print(f"Input file:   {preflight['input_file']}")
        print(f"Log:          {preflight['log']}")
        print(f"Keys offered: {len(preflight['keys_offered'])}")
        print(f"Parsed:       {preflight['input_parsed']}")
        print(f"Seconds:      {preflight['seconds']:.2f}")
        print()
        print(
            "The input file is accepted by the installed MMPBSA.py. No "
            "calculation was run."
        )
    else:
        print(mmgbsa_cost.human_summary(result))
    print()
    print("Result:", result["outputs"]["result_json"])
    print("Summary:", result["outputs"]["summary_text"])
    return 1 if result["failures"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
