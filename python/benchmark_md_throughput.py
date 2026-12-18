"""Measure MD throughput for one prepared MurC-peptide system on a GPU.

Stage two of the throughput benchmark. It takes the directory written by
`prepare_md_peptide_system.py`, verifies that the system and coordinates are
the bytes that manifest describes, minimises, runs a short operational warm-up,
and then times two consecutive integration blocks.

    python python/benchmark_md_throughput.py \
        --system-dir runs/md_benchmark_system_20261218 \
        --out-dir    runs/md_throughput_20261218

What is measured
----------------
Wall-clock cost per integration step, on this GPU, for this system, at these
settings. Initialisation, minimisation, warm-up and each timed block are
recorded separately, because they answer different questions: context
initialisation is a compilation cost paid once, while the timed blocks are the
cost of every nanosecond thereafter. Throughput is computed only from steps the
integrator actually completed, by `md_throughput.throughput_from_steps`.

The warm-up is not equilibration
--------------------------------
50 ps of NPT at the target temperature and pressure, with no restraints and no
temperature ramp, starting from minimised coordinates with velocities drawn
from a Maxwell-Boltzmann distribution at the target temperature. Its purpose is
operational: to get the box volume, the solvent structure and the constraint
machinery into the state a running simulation is in, so the timed blocks
measure steady-state cost rather than start-up transients.

**It is not scientific equilibration.** 50 ps does not converge the box volume,
does not relax the protein's slower degrees of freedom, and does not sample
anything. No structural or energetic quantity from this run means anything, and
the peptide's position after it is not evidence about the pose.

Ensemble and restraints
-----------------------
NPT throughout: Langevin integration at `--temperature-kelvin` with a
1 ps^-1 friction coefficient, and a Monte Carlo barostat at `--pressure-bar`
attempting a volume move every 25 steps. No positional, distance or torsional
restraint is applied at any stage, so the protein and the peptide are both free
to move from the first step. The barostat's cost is part of the measured
throughput because it is part of the settings being measured.

Timing and GPU synchronisation
------------------------------
GPU work is asynchronous: `Simulation.step` returns before the GPU has
finished. Every timing boundary therefore reads a state with energy, which
blocks until the queued work completes, so each recorded elapsed time brackets
completed integration work only. The synchronisation used is recorded with each
block rather than assumed by the reader.

Safety and bounded running
--------------------------
Integration runs in bounded chunks. After each chunk the potential energy is
read -- the same read that synchronises the GPU -- and the run stops on a
nonfinite energy, on an energy far outside the post-minimisation magnitude, or
on nonfinite coordinates at a block boundary. A configurable wall-clock limit,
30 minutes by default, covers the whole GPU stage; when it expires the current
block is closed with the steps it completed, and the result is written with
that block marked as terminated early. A result file is written whatever
happens, including on failure, so a partial measurement is never lost.

Nothing here is a scientific result. It does not establish that the system is
equilibrated, that the trajectory is usable, or anything whatever about binding.
"""

from __future__ import annotations

import argparse
import json
import math
import platform as platform_module
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import openmm
from openmm import XmlSerializer, unit
from openmm import app

sys.path.insert(0, str(Path(__file__).resolve().parent))

import md_complex_checks  # noqa: E402
import md_throughput  # noqa: E402

SCHEMA = "mur-ligase-md-throughput-result/1"

# Langevin friction. 1 ps^-1 is the usual choice for condensed-phase
# biomolecular simulation: strong enough to thermostat, weak enough that it
# does not dominate the dynamics.
FRICTION_PER_PICOSECOND = 1.0

# Monte Carlo barostat volume-move interval, in steps. 25 is OpenMM's own
# default and is recorded because it affects the measured cost.
BAROSTAT_INTERVAL_STEPS = 25

# Energy magnitude beyond which the simulation is called unstable, as a
# multiple of the post-minimisation potential energy magnitude. Heating from
# minimised coordinates raises the potential energy substantially but not by
# an order of magnitude; a blow-up changes it by many.
INSTABILITY_ENERGY_FACTOR = 10.0

# Minimisation stopping criterion. The default is OpenMM's; it is named here so
# the manifest can record it rather than leaving it implicit.
MINIMISATION_TOLERANCE_KJ_PER_MOL_NM = 10.0


class BenchmarkError(RuntimeError):
    """The benchmark could not be run, or had to be stopped."""


class InstabilityError(BenchmarkError):
    """The simulation produced a nonfinite or implausible energy."""


def load_prepared_system(system_dir: Path) -> Dict[str, object]:
    """Load the prepared system, checking it against its preparation manifest.

    The manifest records a digest for every file it wrote. Those digests are
    re-derived here and required to match: a benchmark whose inputs were
    replaced after preparation would otherwise report timings for a system no
    record describes.
    """
    manifest_path = system_dir / "preparation_manifest.json"
    if not manifest_path.is_file():
        raise BenchmarkError(
            f"No preparation_manifest.json in {system_dir}. Run "
            "prepare_md_peptide_system.py first."
        )
    manifest = json.loads(manifest_path.read_text())
    outputs = manifest["outputs"]

    system_xml = system_dir / "system.xml"
    solvated_pdb = system_dir / "system_solvated.pdb"
    for path, key in (
        (system_xml, "system_xml_sha256"),
        (solvated_pdb, "system_solvated_pdb_sha256"),
    ):
        if not path.is_file():
            raise BenchmarkError(f"Prepared system file missing: {path}")
        digest = md_complex_checks.file_sha256(path)
        if digest != outputs[key]:
            raise BenchmarkError(
                f"{path.name} does not match the preparation manifest "
                f"({digest} vs {outputs[key]}); it is not the prepared system."
            )

    system = XmlSerializer.deserialize(system_xml.read_text())
    pdb = app.PDBFile(str(solvated_pdb))
    if system.getNumParticles() != pdb.topology.getNumAtoms():
        raise BenchmarkError(
            f"Serialised system has {system.getNumParticles()} particles but "
            f"the coordinates hold {pdb.topology.getNumAtoms()} atoms."
        )
    return {
        "manifest": manifest,
        "manifest_path": manifest_path,
        "manifest_sha256": md_complex_checks.file_sha256(manifest_path),
        "system": system,
        "topology": pdb.topology,
        "positions": pdb.positions,
        "system_xml_sha256": outputs["system_xml_sha256"],
        "system_solvated_pdb_sha256": outputs["system_solvated_pdb_sha256"],
    }


def gpu_identification(context: openmm.Context) -> Dict[str, object]:
    """Identify the GPU the context is running on.

    The platform's own `DeviceName` property is preferred because it names the
    device this context actually bound to. `nvidia-smi` is a fallback and is
    weaker evidence: it lists the machine's devices, not the one in use. Which
    source was used is recorded, so the two are never confused.
    """
    platform = context.getPlatform()
    for name in ("DeviceName", "DeviceIndex"):
        try:
            value = platform.getPropertyValue(context, name)
        except Exception:  # pragma: no cover - property absent on some platforms
            continue
        if name == "DeviceName" and value:
            return {
                "gpu_name": value,
                "gpu_identification_source": "OpenMM platform DeviceName",
            }
    try:
        finished = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=30, check=False,
        )
        if finished.returncode == 0 and finished.stdout.strip():
            return {
                "gpu_name": finished.stdout.strip().splitlines()[0],
                "gpu_identification_source": (
                    "nvidia-smi: the machine's first listed device, not "
                    "necessarily the device this context bound to"
                ),
            }
    except (OSError, subprocess.SubprocessError):
        pass
    return {"gpu_name": None, "gpu_identification_source": "not determined"}


def platform_properties(context: openmm.Context) -> Dict[str, object]:
    """Record the platform's properties as the context actually resolved them.

    The requested precision and the realised precision are not always the same:
    a platform may fall back. The value read back from the context is the one
    recorded, which is why it is read at all.
    """
    platform = context.getPlatform()
    properties: Dict[str, object] = {}
    for name in platform.getPropertyNames():
        try:
            properties[name] = platform.getPropertyValue(context, name)
        except Exception:  # pragma: no cover - some properties are write-only
            properties[name] = None
    return {
        "platform": platform.getName(),
        "platform_speed": platform.getSpeed(),
        "precision": properties.get("Precision"),
        "properties": properties,
        "openmm_version": openmm.version.version,
        "plugin_load_failures": list(openmm.Platform.getPluginLoadFailures()),
    }


class EnergyGuard:
    """Read the potential energy, synchronising the GPU and checking stability.

    Reading a state with energy blocks until queued GPU work has finished, so
    this is both the stability check and the synchronisation that makes a
    timing boundary meaningful. The two are one operation deliberately: a
    timing boundary without a synchronisation measures the wrong interval, and
    doing them separately would invite one without the other.
    """

    def __init__(self, context: openmm.Context):
        self.context = context
        self.reference_magnitude: Optional[float] = None

    def read(self, where: str, tolerate_nonfinite: bool = False) -> float:
        """Read the potential energy, raising on an unstable one.

        `tolerate_nonfinite` is for the one read taken **before**
        minimisation. A freshly solvated system can legitimately have an
        infinite energy from a single overlapping water, and minimisation is
        what resolves it; raising there would report a failure for the normal
        starting condition. Every read afterwards is a stability check.
        """
        state = self.context.getState(getEnergy=True)
        energy = state.getPotentialEnergy().value_in_unit(
            unit.kilojoule_per_mole
        )
        if tolerate_nonfinite and not math.isfinite(energy):
            return energy
        if not math.isfinite(energy):
            raise InstabilityError(
                f"Potential energy is {energy} at {where}; the simulation has "
                "diverged."
            )
        if self.reference_magnitude is not None:
            limit = INSTABILITY_ENERGY_FACTOR * self.reference_magnitude
            if abs(energy) > limit:
                raise InstabilityError(
                    f"Potential energy {energy:.3e} kJ/mol at {where} exceeds "
                    f"{INSTABILITY_ENERGY_FACTOR} times the post-minimisation "
                    f"magnitude ({limit:.3e} kJ/mol); the simulation is "
                    "unstable."
                )
        return energy

    def set_reference(self, energy: float) -> None:
        self.reference_magnitude = max(abs(energy), 1.0)

    def check_coordinates(self, where: str) -> Dict[str, object]:
        """Confirm every coordinate is finite at a block boundary.

        Done at block boundaries only: it transfers every position from the
        device, which is not free, and a coordinate that has gone nonfinite
        makes the energy nonfinite too, so the per-chunk energy read catches a
        divergence first in almost every case.
        """
        positions = self.context.getState(getPositions=True).getPositions(
            asNumpy=True
        ).value_in_unit(unit.nanometer)
        finite = bool(np.all(np.isfinite(positions)))
        if not finite:
            raise InstabilityError(
                f"Nonfinite coordinates at {where}; the simulation has diverged."
            )
        return {
            "where": where,
            "coordinates_finite": True,
            "maximum_absolute_coordinate_nanometres": float(
                np.max(np.abs(positions))
            ),
        }


def run_chunked(
    simulation: app.Simulation,
    guard: EnergyGuard,
    total_steps: int,
    chunk_steps: int,
    label: str,
    deadline: Optional[float],
) -> Dict[str, object]:
    """Integrate `total_steps` in bounded chunks, stopping at the deadline.

    Returns the completed step count and elapsed time. The elapsed time is
    measured between two energy reads, so it brackets completed GPU work at
    both ends and includes the per-chunk checks: those checks are part of the
    cost of running this way and excluding them would report a throughput the
    benchmark did not achieve.
    """
    guard.read(f"{label} start")
    started = time.perf_counter()
    completed = 0
    terminated_early = False
    reason: Optional[str] = None
    chunk_energies: List[float] = []
    while completed < total_steps:
        if deadline is not None and time.perf_counter() >= deadline:
            terminated_early = True
            reason = "GPU-stage wall-clock limit reached"
            break
        this_chunk = min(chunk_steps, total_steps - completed)
        simulation.step(this_chunk)
        completed += this_chunk
        chunk_energies.append(
            guard.read(f"{label} after {completed} of {total_steps} steps")
        )
    elapsed = time.perf_counter() - started
    return {
        "completed_steps": completed,
        "elapsed_seconds": elapsed,
        "terminated_early": terminated_early,
        "termination_reason": reason,
        "chunk_steps": chunk_steps,
        "chunk_potential_energies_kj_per_mol": [
            round(value, 3) for value in chunk_energies
        ],
    }


def run_benchmark(args: argparse.Namespace) -> Dict[str, object]:
    """Run the whole benchmark and return the result record.

    A result is returned on every path: a failure or an early termination
    produces a record carrying whatever was measured before it, because a
    partial measurement is still the answer to "how fast is this", and
    discarding it would mean running the whole thing again to find out why it
    stopped.
    """
    out_dir: Path = args.out_dir
    if out_dir.exists():
        raise BenchmarkError(
            f"Refusing to write into the existing directory {out_dir}. Choose "
            "a new output directory."
        )

    timestep_fs = args.timestep_femtoseconds
    to_steps = md_throughput.picoseconds_to_steps
    warm_up_steps = to_steps(args.warm_up_picoseconds, timestep_fs)
    block_steps = to_steps(args.block_picoseconds, timestep_fs)
    chunk_steps = to_steps(args.chunk_picoseconds, timestep_fs)
    trajectory_interval_steps = to_steps(
        args.trajectory_interval_picoseconds, timestep_fs
    )
    if block_steps % chunk_steps:
        raise BenchmarkError(
            f"A {args.block_picoseconds} ps block is not a whole number of "
            f"{args.chunk_picoseconds} ps chunks."
        )

    prepared = load_prepared_system(args.system_dir)
    system = prepared["system"]
    topology = prepared["topology"]
    manifest = prepared["manifest"]

    out_dir.mkdir(parents=True, exist_ok=False)
    trajectory_path = out_dir / "timed_blocks.dcd"

    durations: Dict[str, float] = {
        "system_preparation": float(manifest.get("preparation_seconds", 0.0)),
    }
    blocks: List[Dict[str, object]] = []
    failures: List[str] = []
    warnings: List[str] = []
    coordinate_checks: List[Dict[str, object]] = []
    energies: Dict[str, object] = {}
    platform_record: Dict[str, object] = {}
    gpu: Dict[str, object] = {}
    warm_up_record: Optional[Dict[str, object]] = None
    simulation: Optional[app.Simulation] = None
    trajectory_reporter: Optional[app.DCDReporter] = None
    gpu_stage_started: Optional[float] = None
    gpu_stage_seconds: Optional[float] = None

    try:
        barostat = openmm.MonteCarloBarostat(
            args.pressure_bar * unit.bar,
            args.temperature_kelvin * unit.kelvin,
            BAROSTAT_INTERVAL_STEPS,
        )
        barostat.setRandomNumberSeed(args.seed)
        system.addForce(barostat)

        integrator = openmm.LangevinMiddleIntegrator(
            args.temperature_kelvin * unit.kelvin,
            FRICTION_PER_PICOSECOND / unit.picosecond,
            timestep_fs * unit.femtosecond,
        )
        integrator.setRandomNumberSeed(args.seed)

        platform = openmm.Platform.getPlatformByName(args.platform)
        properties: Dict[str, str] = {}
        if args.platform in ("CUDA", "OpenCL"):
            properties["Precision"] = args.precision
            properties["DeviceIndex"] = str(args.device_index)

        gpu_stage_started = time.perf_counter()
        deadline = gpu_stage_started + args.wall_clock_limit_seconds
        simulation = app.Simulation(
            topology, system, integrator, platform, properties
        )
        simulation.context.setPositions(prepared["positions"])
        if manifest["system"]["periodic_box"]["vectors_nanometres"]:
            simulation.context.setPeriodicBoxVectors(
                *system.getDefaultPeriodicBoxVectors()
            )
        guard = EnergyGuard(simulation.context)
        initial_energy = guard.read(
            "context initialisation", tolerate_nonfinite=True
        )
        durations["context_initialisation"] = (
            time.perf_counter() - gpu_stage_started
        )
        platform_record = platform_properties(simulation.context)
        gpu = gpu_identification(simulation.context)
        if platform_record["plugin_load_failures"]:
            warnings.append(
                "OpenMM reported plugin load failures: "
                f"{platform_record['plugin_load_failures']}"
            )
        if args.platform in ("CUDA", "OpenCL") and (
            platform_record["precision"] != args.precision
        ):
            warnings.append(
                f"Requested {args.precision} precision but the context reports "
                f"{platform_record['precision']}."
            )

        started = time.perf_counter()
        simulation.minimizeEnergy(
            tolerance=(
                MINIMISATION_TOLERANCE_KJ_PER_MOL_NM
                * unit.kilojoule_per_mole / unit.nanometer
            ),
            maxIterations=args.minimisation_max_iterations,
        )
        minimised_energy = guard.read("minimisation")
        durations["minimisation"] = time.perf_counter() - started
        guard.set_reference(minimised_energy)
        coordinate_checks.append(guard.check_coordinates("after minimisation"))

        simulation.context.setVelocitiesToTemperature(
            args.temperature_kelvin * unit.kelvin, args.seed
        )
        warm_up = run_chunked(
            simulation, guard, warm_up_steps, chunk_steps, "warm-up", deadline
        )
        durations["warm_up"] = warm_up["elapsed_seconds"]
        warm_up_record = md_throughput.block_record(
            name="warm-up",
            requested_steps=warm_up_steps,
            completed_steps=int(warm_up["completed_steps"]),
            timestep_femtoseconds=timestep_fs,
            elapsed_seconds=float(warm_up["elapsed_seconds"]),
            synchronisation="potential energy read after every chunk",
            terminated_early=bool(warm_up["terminated_early"]),
            termination_reason=warm_up["termination_reason"],
        )
        warm_up_record["purpose"] = (
            "operational warm-up, not scientific equilibration; its "
            "throughput is reported for comparison with the timed blocks and "
            "is not part of the aggregate"
        )
        warm_up_energy = guard.read("warm-up end")
        coordinate_checks.append(guard.check_coordinates("after warm-up"))
        if warm_up["terminated_early"]:
            failures.append(
                "The warm-up did not finish within the wall-clock limit; no "
                "timed block was run."
            )
        else:
            trajectory_reporter = app.DCDReporter(
                str(trajectory_path), trajectory_interval_steps
            )
            simulation.reporters.append(trajectory_reporter)
            for index in range(1, args.blocks + 1):
                label = f"timed block {index}"
                if time.perf_counter() >= deadline:
                    failures.append(
                        f"{label} was not started: the wall-clock limit was "
                        "already reached."
                    )
                    break
                outcome = run_chunked(
                    simulation, guard, block_steps, chunk_steps, label, deadline
                )
                blocks.append(
                    md_throughput.block_record(
                        name=label,
                        requested_steps=block_steps,
                        completed_steps=int(outcome["completed_steps"]),
                        timestep_femtoseconds=timestep_fs,
                        elapsed_seconds=float(outcome["elapsed_seconds"]),
                        synchronisation=(
                            "potential energy read before the first step and "
                            "after every chunk, which blocks until queued GPU "
                            "work has completed"
                        ),
                        terminated_early=bool(outcome["terminated_early"]),
                        termination_reason=outcome["termination_reason"],
                    )
                    | {
                        "chunk_steps": outcome["chunk_steps"],
                        "chunk_potential_energies_kj_per_mol": outcome[
                            "chunk_potential_energies_kj_per_mol"
                        ],
                    }
                )
                coordinate_checks.append(
                    guard.check_coordinates(f"after {label}")
                )
                if outcome["terminated_early"]:
                    failures.append(
                        f"{label} stopped at "
                        f"{outcome['completed_steps']} of {block_steps} steps: "
                        f"{outcome['termination_reason']}."
                    )
                    break

        energies = {
            "initial_kj_per_mol": (
                round(initial_energy, 3)
                if math.isfinite(initial_energy)
                else str(initial_energy)
            ),
            "initial_energy_note": (
                "Read before minimisation. A nonfinite value here is a single "
                "overlapping solvent contact, not a failure; minimisation is "
                "what resolves it, and every later read is a stability check."
            ),
            "after_minimisation_kj_per_mol": round(minimised_energy, 3),
            "after_warm_up_kj_per_mol": round(warm_up_energy, 3),
            "instability_factor": INSTABILITY_ENERGY_FACTOR,
            "note": (
                "Energies are recorded to show the run did not diverge. They "
                "are not thermodynamic results and the system is not "
                "equilibrated."
            ),
        }
    except InstabilityError as error:
        failures.append(f"Simulation stopped: {error}")
    except BenchmarkError as error:
        failures.append(str(error))
    except md_throughput.ThroughputError as error:
        failures.append(f"Throughput record could not be assembled: {error}")
    except openmm.OpenMMException as error:
        failures.append(f"OpenMM error: {error}")
    finally:
        if gpu_stage_started is not None:
            gpu_stage_seconds = time.perf_counter() - gpu_stage_started
        if simulation is not None:
            simulation.reporters.clear()
        # Drop the last reference to the trajectory writer so its file is
        # closed and flushed before its size is measured. DCDReporter exposes
        # no close method and closes in its destructor, so the size read below
        # would otherwise be short by whatever the final write left buffered.
        trajectory_reporter = None

    trajectory_bytes = (
        trajectory_path.stat().st_size if trajectory_path.is_file() else 0
    )
    recorded_ns = md_throughput.simulated_nanoseconds(
        sum(int(b["completed_steps"]) for b in blocks), timestep_fs
    )

    result: Dict[str, object] = {
        "schema": SCHEMA,
        "run_utc": datetime.now(timezone.utc).isoformat(),
        "git_revision": md_complex_checks.git_revision(
            Path(__file__).resolve().parent.parent
        ).get("revision"),
        "inputs": {
            "system_dir": str(args.system_dir),
            "preparation_manifest_sha256": prepared["manifest_sha256"],
            "system_xml_sha256": prepared["system_xml_sha256"],
            "system_solvated_pdb_sha256": prepared["system_solvated_pdb_sha256"],
            "design_id": manifest.get("design_id"),
            "designed_sequence": manifest.get("designed_sequence"),
        },
        "platform": {**platform_record, **gpu, "host": platform_module.platform()},
        "settings": {
            "requested_platform": args.platform,
            "requested_precision": args.precision,
            "device_index": args.device_index,
            "nonbonded_method": "PME",
            "nonbonded_cutoff_nanometres": manifest["system"]["periodic_box"][
                "benchmark_cutoff_nanometres"
            ],
            "constraints": "HBonds, rigid water",
            "integrator": "LangevinMiddleIntegrator",
            "friction_per_picosecond": FRICTION_PER_PICOSECOND,
            "timestep_femtoseconds": timestep_fs,
            "temperature_kelvin": args.temperature_kelvin,
            "pressure_bar": args.pressure_bar,
            "barostat": "MonteCarloBarostat",
            "barostat_interval_steps": BAROSTAT_INTERVAL_STEPS,
            "ensemble": "NPT throughout, minimisation aside",
            "restraints": "none at any stage",
            "random_seed": args.seed,
            "seed_applies_to": [
                "LangevinMiddleIntegrator",
                "MonteCarloBarostat",
                "initial velocities",
            ],
            "warm_up_picoseconds": args.warm_up_picoseconds,
            "warm_up_steps": warm_up_steps,
            "block_picoseconds": args.block_picoseconds,
            "block_steps": block_steps,
            "blocks_requested": args.blocks,
            "chunk_picoseconds": args.chunk_picoseconds,
            "trajectory_interval_picoseconds": (
                args.trajectory_interval_picoseconds
            ),
            "wall_clock_limit_seconds": args.wall_clock_limit_seconds,
            "minimisation_tolerance_kj_per_mol_nm": (
                MINIMISATION_TOLERANCE_KJ_PER_MOL_NM
            ),
            "minimisation_max_iterations": args.minimisation_max_iterations,
            "warm_up_schedule": (
                f"{args.warm_up_picoseconds} ps of NPT at "
                f"{args.temperature_kelvin} K and {args.pressure_bar} bar, no "
                "restraints, no temperature ramp, velocities drawn from a "
                "Maxwell-Boltzmann distribution at the target temperature "
                "immediately after minimisation. Operational only: this is "
                "not scientific equilibration."
            ),
        },
        "system": {
            "total_atoms": manifest["system"]["total_atoms"],
            "water_molecules": manifest["solvation"]["water_molecules"],
            "ions": manifest["solvation"]["ions"],
            "ion_total": manifest["solvation"]["ion_total"],
            "solute_atoms_with_hydrogen": manifest["system"][
                "solute_atoms_with_hydrogen"
            ],
            "constraints": manifest["system"]["constraints"],
            "total_charge_elementary": manifest["system"][
                "total_charge_elementary"
            ],
            "periodic_box": manifest["system"]["periodic_box"],
        },
        "stage_timings": md_throughput.stage_timings(durations),
        "gpu_stage_seconds": gpu_stage_seconds,
        "gpu_stage_note": (
            "Wall clock from context construction to the end of the GPU work, "
            "against which the limit is applied. It overlaps the stage "
            "timings and is not part of their total."
        ),
        "warm_up": warm_up_record,
        "blocks": blocks,
        "aggregate_throughput": md_throughput.aggregate_throughput(
            blocks, timestep_fs
        ),
        "energies": energies,
        "coordinate_checks": coordinate_checks,
        "trajectory": {
            "path": str(trajectory_path) if trajectory_bytes else None,
            "format": "DCD",
            "interval_picoseconds": args.trajectory_interval_picoseconds,
            "interval_steps": trajectory_interval_steps,
            "frames_expected": (
                sum(int(b["completed_steps"]) for b in blocks)
                // trajectory_interval_steps
            ),
            "written_during": "the timed blocks only",
        },
        "storage": md_throughput.storage_estimate(trajectory_bytes, recorded_ns),
        "failures": failures,
        "warnings": warnings,
        "early_termination": any(b.get("terminated_early") for b in blocks),
        "interpretation": (
            "A computational cost measurement for one solvated MurC-peptide "
            "system on one GPU at the settings recorded above. The warm-up is "
            "operational and is not scientific equilibration. Nothing here is "
            "evidence about the pose, about binding, or about the usability of "
            "the trajectory."
        ),
    }

    result_path = out_dir / "throughput_result.json"
    result_path.write_text(json.dumps(result, indent=2) + "\n")
    summary_path = out_dir / "throughput_summary.txt"
    summary_path.write_text(md_throughput.human_summary(result) + "\n")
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
        "--system-dir", type=Path, required=True,
        help="Directory written by prepare_md_peptide_system.py",
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--platform", default="CUDA")
    parser.add_argument(
        "--precision", default="mixed", choices=("single", "mixed", "double")
    )
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--timestep-femtoseconds", type=float, default=2.0)
    parser.add_argument("--temperature-kelvin", type=float, default=300.0)
    parser.add_argument("--pressure-bar", type=float, default=1.0)
    parser.add_argument("--warm-up-picoseconds", type=float, default=50.0)
    parser.add_argument("--block-picoseconds", type=float, default=100.0)
    parser.add_argument("--blocks", type=int, default=2)
    parser.add_argument("--chunk-picoseconds", type=float, default=10.0)
    parser.add_argument(
        "--trajectory-interval-picoseconds", type=float, default=10.0
    )
    parser.add_argument("--minimisation-max-iterations", type=int, default=5000)
    parser.add_argument(
        "--wall-clock-limit-seconds", type=float, default=1800.0,
        help="Limit on the whole GPU stage (default 1800 s = 30 minutes)",
    )
    parser.add_argument("--seed", type=int, default=20261218)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = run_benchmark(args)
    except (BenchmarkError, md_throughput.ThroughputError) as error:
        print(f"benchmark could not start: {error}", file=sys.stderr)
        return 2

    print(md_throughput.human_summary(result))
    print()
    print("Result:", result["outputs"]["result_json"])
    print("Summary:", result["outputs"]["summary_text"])
    return 1 if result["failures"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
