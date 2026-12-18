"""Throughput arithmetic and record assembly for the MurC MD benchmark.

This module deliberately imports nothing beyond the standard library. Every
number a throughput benchmark reports is a quotient of a step count, a timestep
and an elapsed time, and a quotient that is wrong is indistinguishable from a
slow machine. Keeping the arithmetic here, free of OpenMM, lets it be checked
on any machine against values worked out by hand.

Definitions used throughout
---------------------------
`completed_steps`
    Integration steps the integrator actually finished inside a timed block.
    Never the number requested: a block stopped by the wall-clock limit
    completed fewer, and reporting the request would overstate the throughput.

`timestep_femtoseconds`
    The integrator timestep. Simulated time is `completed_steps` times this,
    exactly; there is no other route to it in this module.

`elapsed_seconds`
    Wall-clock seconds between two synchronisation points that bracket only
    completed integration work. GPU work is asynchronous, so an elapsed time
    measured without synchronising at both boundaries would attribute work to
    the wrong block; the caller is responsible for that, and this module
    records which synchronisation was used rather than assuming one.

Throughput
----------
    simulated_ns = completed_steps * timestep_femtoseconds / 1e6
    steps_per_second = completed_steps / elapsed_seconds
    ns_per_day = simulated_ns / elapsed_seconds * 86400

What these numbers are not
--------------------------
A measurement of this machine on this system at these settings. They say
nothing about binding, about whether the simulation is equilibrated, or about
whether the trajectory is long enough to mean anything. Nanoseconds per day
from a 100 ps block is an extrapolation of a rate, not a statement that a day
of simulation would be usable.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

FEMTOSECONDS_PER_NANOSECOND = 1.0e6
SECONDS_PER_DAY = 86400.0
BYTES_PER_MEBIBYTE = 1024.0 ** 2
BYTES_PER_GIBIBYTE = 1024.0 ** 3

SCHEMA = "mur-ligase-md-throughput/1"


class ThroughputError(ValueError):
    """A quantity from which throughput cannot be computed."""


def picoseconds_to_steps(
    picoseconds: float, timestep_femtoseconds: float
) -> int:
    """Convert a duration to a whole number of steps, refusing a remainder.

    A duration that is not a whole number of steps would silently become a
    different duration, and every throughput figure derived from it would be
    for a block nobody asked for. Rounding it quietly is the specific error
    this refusal exists to prevent.
    """
    if timestep_femtoseconds <= 0:
        raise ThroughputError(
            f"timestep_femtoseconds must be positive, got {timestep_femtoseconds}"
        )
    exact = picoseconds * 1000.0 / timestep_femtoseconds
    steps = int(round(exact))
    if abs(exact - steps) > 1e-9:
        raise ThroughputError(
            f"{picoseconds} ps is {exact} steps at a {timestep_femtoseconds} fs "
            "timestep, which is not a whole number of steps."
        )
    if steps <= 0:
        raise ThroughputError(
            f"{picoseconds} ps is {steps} steps; there is nothing to run."
        )
    return steps


def simulated_nanoseconds(
    completed_steps: int, timestep_femtoseconds: float
) -> float:
    """Return the simulated time of `completed_steps` steps, in nanoseconds."""
    if completed_steps < 0:
        raise ThroughputError(
            f"completed_steps must not be negative, got {completed_steps}"
        )
    if timestep_femtoseconds <= 0:
        raise ThroughputError(
            f"timestep_femtoseconds must be positive, got {timestep_femtoseconds}"
        )
    return completed_steps * timestep_femtoseconds / FEMTOSECONDS_PER_NANOSECOND


def throughput_from_steps(
    completed_steps: int,
    timestep_femtoseconds: float,
    elapsed_seconds: float,
) -> Dict[str, float]:
    """Compute throughput from completed steps, timestep and elapsed time.

    This is the only place throughput is calculated. The inputs are the three
    quantities a benchmark actually measures, and nothing is inferred from a
    reporter interval, a requested step count or a block label.

    Raises `ThroughputError` for a non-positive elapsed time, because a rate
    over zero seconds is not a large rate but an undefined one, and a zero
    elapsed time means the timing was not taken where it was thought to be.
    """
    if elapsed_seconds <= 0:
        raise ThroughputError(
            f"elapsed_seconds must be positive, got {elapsed_seconds}. A zero "
            "or negative elapsed time means the timing boundaries did not "
            "bracket the work."
        )
    simulated_ns = simulated_nanoseconds(completed_steps, timestep_femtoseconds)
    return {
        "completed_steps": int(completed_steps),
        "timestep_femtoseconds": float(timestep_femtoseconds),
        "elapsed_seconds": float(elapsed_seconds),
        "simulated_nanoseconds": simulated_ns,
        "steps_per_second": completed_steps / elapsed_seconds,
        "nanoseconds_per_day": simulated_ns / elapsed_seconds * SECONDS_PER_DAY,
    }


def block_record(
    name: str,
    requested_steps: int,
    completed_steps: int,
    timestep_femtoseconds: float,
    elapsed_seconds: float,
    synchronisation: str,
    terminated_early: bool = False,
    termination_reason: Optional[str] = None,
) -> Dict[str, object]:
    """Assemble one timed block's record, including its throughput.

    `requested_steps` is recorded alongside `completed_steps` so a short block
    is visible as a short block rather than as an unexpectedly slow one.
    """
    if completed_steps > requested_steps:
        raise ThroughputError(
            f"Block {name!r} completed {completed_steps} of {requested_steps} "
            "requested steps; more cannot be completed than were requested."
        )
    record: Dict[str, object] = {
        "block": name,
        "requested_steps": int(requested_steps),
        "synchronisation": synchronisation,
        "terminated_early": bool(terminated_early),
        "termination_reason": termination_reason,
        "complete": bool(completed_steps == requested_steps and not terminated_early),
    }
    record.update(throughput_from_steps(
        completed_steps, timestep_femtoseconds, elapsed_seconds
    ))
    return record


def aggregate_throughput(
    blocks: Sequence[Dict[str, object]], timestep_femtoseconds: float
) -> Dict[str, object]:
    """Aggregate several timed blocks into one measured throughput.

    The aggregate is the total completed steps over the total elapsed time, not
    the mean of the per-block rates. Those differ whenever the blocks are of
    unequal length, and the total is the quantity that answers "how long would
    this take": a mean of rates weights a short block as heavily as a long one.

    Blocks that completed no steps are counted in `blocks_without_steps` and
    excluded from the elapsed total, because time spent in a block that
    integrated nothing is not time spent integrating.
    """
    usable = [b for b in blocks if int(b["completed_steps"]) > 0]
    without = [str(b["block"]) for b in blocks if int(b["completed_steps"]) == 0]
    if not usable:
        return {
            "blocks_measured": 0,
            "blocks_without_steps": without,
            "completed_steps": 0,
            "elapsed_seconds": 0.0,
            "simulated_nanoseconds": 0.0,
            "steps_per_second": None,
            "nanoseconds_per_day": None,
            "method": "no block completed any integration step",
        }
    total_steps = sum(int(b["completed_steps"]) for b in usable)
    total_elapsed = sum(float(b["elapsed_seconds"]) for b in usable)
    aggregate = throughput_from_steps(
        total_steps, timestep_femtoseconds, total_elapsed
    )
    aggregate.update(
        {
            "blocks_measured": len(usable),
            "blocks_without_steps": without,
            "per_block_nanoseconds_per_day": [
                float(b["nanoseconds_per_day"]) for b in usable
            ],
            "method": (
                "total completed steps over total elapsed time across the "
                "timed blocks; not the mean of the per-block rates"
            ),
        }
    )
    return aggregate


def storage_estimate(
    trajectory_bytes: int, simulated_nanoseconds_recorded: float
) -> Dict[str, object]:
    """Estimate trajectory storage per simulated nanosecond.

    The estimate is only valid for the save interval actually used, which the
    caller records alongside it: halving the interval doubles the figure. It
    covers the trajectory file alone and not checkpoints, logs or the system
    and topology files, which do not grow with simulated time.
    """
    if simulated_nanoseconds_recorded <= 0:
        return {
            "trajectory_bytes": int(trajectory_bytes),
            "simulated_nanoseconds_recorded": float(simulated_nanoseconds_recorded),
            "bytes_per_nanosecond": None,
            "mebibytes_per_nanosecond": None,
            "gibibytes_per_100_nanoseconds": None,
            "note": "no simulated time was recorded to the trajectory",
        }
    per_ns = trajectory_bytes / simulated_nanoseconds_recorded
    return {
        "trajectory_bytes": int(trajectory_bytes),
        "simulated_nanoseconds_recorded": float(simulated_nanoseconds_recorded),
        "bytes_per_nanosecond": per_ns,
        "mebibytes_per_nanosecond": per_ns / BYTES_PER_MEBIBYTE,
        "gibibytes_per_100_nanoseconds": per_ns * 100.0 / BYTES_PER_GIBIBYTE,
        "note": (
            "Trajectory file only, at the save interval recorded with this "
            "estimate. It scales inversely with that interval and excludes "
            "checkpoints, logs and the system and topology files."
        ),
    }


def stage_timings(durations: Dict[str, float]) -> Dict[str, object]:
    """Record each stage's duration separately, with their total.

    Stages are recorded individually because they answer different questions: a
    slow context initialisation is a compilation cost paid once, while a slow
    timed block is the cost of every nanosecond thereafter. A single total
    conflates the two.
    """
    for name, seconds in durations.items():
        if seconds < 0:
            raise ThroughputError(
                f"Stage {name!r} has a negative duration {seconds}"
            )
    return {
        "seconds": {name: float(value) for name, value in durations.items()},
        "total_seconds": float(sum(durations.values())),
        "note": (
            "Wall-clock seconds per stage. GPU stages are bracketed by "
            "synchronisation, so each covers completed work only."
        ),
    }


def human_summary(result: Dict[str, object]) -> str:
    """Render a concise human-readable summary of a benchmark result.

    The summary states the measurement and its limits in the same breath. It is
    not a shortened form of the JSON: anything a reader could misread as a
    scientific result is qualified here, where they will actually see it.
    """
    lines: List[str] = []
    system = result.get("system", {})
    platform = result.get("platform", {})
    settings = result.get("settings", {})
    aggregate = result.get("aggregate_throughput", {})

    lines.append("MurC-peptide OpenMM throughput benchmark")
    lines.append("=" * 48)
    lines.append(f"Git revision:        {result.get('git_revision')}")
    lines.append(f"OpenMM:              {platform.get('openmm_version')}")
    lines.append(
        f"Platform:            {platform.get('platform')} "
        f"(precision {platform.get('precision')})"
    )
    lines.append(f"GPU:                 {platform.get('gpu_name')}")
    lines.append("")
    lines.append(f"Total atoms:         {system.get('total_atoms')}")
    lines.append(f"Water molecules:     {system.get('water_molecules')}")
    lines.append(f"Ions:                {system.get('ions')}")
    lines.append(
        f"Timestep:            {settings.get('timestep_femtoseconds')} fs "
        f"({settings.get('ensemble')})"
    )
    lines.append("")

    timings = result.get("stage_timings", {}).get("seconds", {})
    for stage in (
        "system_preparation",
        "context_initialisation",
        "minimisation",
        "warm_up",
    ):
        if stage in timings:
            lines.append(f"{stage.replace('_', ' '):20s} {timings[stage]:10.2f} s")
    lines.append("")

    for block in result.get("blocks", []):
        lines.append(
            f"{block['block']:20s} {block['completed_steps']:>9} steps  "
            f"{block['elapsed_seconds']:8.2f} s  "
            f"{block['steps_per_second']:9.1f} steps/s  "
            f"{block['nanoseconds_per_day']:7.2f} ns/day"
            + ("  [EARLY]" if block.get("terminated_early") else "")
        )
    lines.append("")

    if aggregate.get("nanoseconds_per_day") is None:
        lines.append("Aggregate throughput: not measured (no completed steps)")
    else:
        lines.append(
            f"Aggregate throughput: {aggregate['nanoseconds_per_day']:.2f} ns/day "
            f"over {aggregate['completed_steps']} steps "
            f"({aggregate['simulated_nanoseconds']:.3f} ns simulated)"
        )

    storage = result.get("storage", {})
    if storage.get("mebibytes_per_nanosecond") is not None:
        lines.append(
            f"Trajectory storage:   "
            f"{storage['mebibytes_per_nanosecond']:.1f} MiB per simulated ns "
            f"at a {settings.get('trajectory_interval_picoseconds')} ps interval"
        )

    failures = result.get("failures", [])
    warnings = result.get("warnings", [])
    lines.append("")
    lines.append(f"Failures: {failures if failures else 'none'}")
    lines.append(f"Warnings: {warnings if warnings else 'none'}")
    lines.append("")
    lines.append(
        "This is a computational cost measurement. The warm-up is operational "
        "only and is not scientific equilibration; nothing here is evidence of "
        "binding, of a converged simulation, or of a usable trajectory."
    )
    return "\n".join(lines)
