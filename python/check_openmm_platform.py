"""Confirm OpenMM runs on one named platform, on the device actually allocated.

A short smoke test, run inside a scheduler allocation immediately before the
throughput benchmark. It builds a few hundred argon atoms, integrates them for
a few hundred steps, and reports the platform and device that did the work.
No prepared system, force field or trajectory is involved, and nothing it
writes is scientific data: it answers one operational question, which is
whether the GPU in this allocation can be driven through this platform at all.

Why this exists as its own step
-------------------------------
The throughput benchmark is bound to one allocation and one GPU, and a
platform that cannot initialise costs the whole allocation to discover. A
system of 61,593 atoms takes minutes to deserialise and minimise before the
platform is exercised; argon takes a second.

No fallback
-----------
The requested platform is required by name. If it is not registered, this
reports the platforms that are and fails; it never selects another one. It
then checks that the context it created is on the requested platform, because
a platform that is registered is not thereby one that a context could be
built on, and a benchmark that quietly measured a different platform would be
a throughput figure for the wrong stack. Plugin load failures are recorded
whether or not the test passes: a registered CUDA platform alongside a CUDA
plugin that failed to load is the shape of a misconfigured installation.

What a pass does and does not establish
---------------------------------------
A pass establishes that a context can be created on this platform and device,
that it integrates without producing a nonfinite energy, and what the device
reports itself to be. It is not a correctness check on the platform, a
numerical validation, and no throughput figure should be read from it: argon
with a short cutoff is not the benchmark system, and the step rate here does
not predict the step rate of a solvated protein.

OpenMM is imported lazily, inside the functions that need it, so that the
pure helpers can be tested on a machine with no MD environment.

    python python/check_openmm_platform.py \
        --platform CUDA --precision mixed --device-index 0 \
        --record runs/hx2_gpu_throughput_20261221/platform_smoke_test.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

SCHEMA = "mur-ligase-md-platform-smoke-test/1"

# Argon, as a system small enough to be irrelevant to cost and large enough
# for a nonbonded force to have work to do. Values are the standard
# Lennard-Jones argon parameters; nothing here depends on them being right,
# only on them being finite and repeatable.
ARGON_MASS_AMU = 39.948
ARGON_SIGMA_NANOMETRES = 0.3405
ARGON_EPSILON_KJ_PER_MOL = 0.996

# Lattice spacing, chosen above sigma so the starting configuration has no
# overlapping pair and needs no minimisation to integrate stably.
LATTICE_SPACING_NANOMETRES = 0.4

# The platforms for which a device index and a precision are meaningful.
DEVICE_PLATFORMS = ("CUDA", "OpenCL", "HIP")

# The context properties set on those platforms. OpenMM 7 renamed the
# platform-prefixed names (`CudaPrecision`, `CudaDeviceIndex`) to these, and
# an unrecognised property name makes `Context` construction raise, so these
# are as much a run-time-only spelling as the unit names are.
DEVICE_PROPERTY_NAMES = ("Precision", "DeviceIndex")

# The OpenMM API surface this module uses, declared so it can be checked
# against the installed OpenMM without a GPU, and so a test can assert that
# the declaration has not drifted from the code.
#
# Unit names are the library's own spellings, which are American. This is the
# one place in the repository where UK English does not apply: `unit.nanometre`
# does not exist in OpenMM and raises AttributeError at run time, which is a
# failure that no amount of reading the code aloud catches. Prose, comments and
# our own identifiers stay in UK English; attribute names on `openmm.unit` are
# whatever OpenMM calls them.
REQUIRED_UNIT_ATTRIBUTES = (
    "amu",
    "elementary_charge",
    "femtosecond",
    "kelvin",
    "kilojoule_per_mole",
    "nanometer",
    "picosecond",
)

# Attributes read from the `openmm` module itself, as `openmm.<name>`.
REQUIRED_OPENMM_ATTRIBUTES = (
    "Context",
    "LangevinMiddleIntegrator",
    "NonbondedForce",
    "Platform",
    "System",
    "Vec3",
    "version",
)

# Methods called on those objects, as "<attribute>.<method>", recorded for the
# compatibility check. Only names resolvable without constructing anything are
# listed; the rest are exercised by building the argon system.
REQUIRED_OPENMM_MEMBERS = (
    "NonbondedForce.CutoffPeriodic",
    "Platform.getNumPlatforms",
    "Platform.getPlatform",
    "Platform.getPlatformByName",
    "Platform.getPluginLoadFailures",
)


class PlatformCheckError(RuntimeError):
    """The requested platform could not be used, or did not behave."""


def _openmm():
    """Import OpenMM, with a message that names what to activate."""
    try:
        import openmm  # noqa: WPS433 - deliberately deferred
    except ImportError as error:  # pragma: no cover - needs no MD environment
        raise PlatformCheckError(
            "OpenMM is not importable. Activate the MD environment; this "
            f"check installs nothing. ({error})"
        ) from error
    return openmm


def registered_platform_names(openmm_module) -> List[str]:
    """Return the names of every platform this OpenMM build registered.

    Taken from the registry rather than from a failed lookup's message, so the
    refusal below can name the alternatives.
    """
    return [
        openmm_module.Platform.getPlatform(index).getName()
        for index in range(openmm_module.Platform.getNumPlatforms())
    ]


def openmm_version(openmm_module) -> str:
    """Return the installed OpenMM version string, or 'unknown'.

    `openmm.version.version` is the documented spelling and is what OpenMM
    8.6.1 provides. It is read defensively because this is a provenance field,
    and a record that cannot name its OpenMM version is worth far more than a
    job that dies after the device has been allocated for want of a label.
    """
    version_module = getattr(openmm_module, "version", None)
    value = getattr(version_module, "version", None)
    if value is None:
        value = getattr(openmm_module, "__version__", None)
    return str(value) if value is not None else "unknown"


def require_platform(name: str, openmm_module=None):
    """Return the named platform, or fail naming the platforms that exist.

    Never substitutes another platform. This is the whole point of the check:
    a benchmark that fell back to the CPU platform would still produce a
    throughput figure, and that figure would be for the wrong stack.
    """
    openmm_module = openmm_module if openmm_module is not None else _openmm()
    available = registered_platform_names(openmm_module)
    if name not in available:
        raise PlatformCheckError(
            f"OpenMM has no registered platform called {name!r}. Registered: "
            f"{', '.join(available) if available else 'none'}. Refusing to "
            "run on another platform: a throughput figure measured on one "
            "platform is not a figure for another. Plugin load failures: "
            f"{list(openmm_module.Platform.getPluginLoadFailures())}"
        )
    return openmm_module.Platform.getPlatformByName(name)


def particles_per_side(requested: int) -> int:
    """Validate the lattice edge, which must be a positive whole number."""
    if requested < 2:
        raise PlatformCheckError(
            f"--particles-per-side must be at least 2; got {requested}."
        )
    return requested


def lattice_positions(
    per_side: int, spacing_nanometres: float = LATTICE_SPACING_NANOMETRES
) -> List[Tuple[float, float, float]]:
    """Return a simple cubic lattice of `per_side` cubed points, in nanometres.

    Deterministic, so two runs of this check on the same platform integrate the
    same configuration and a difference between them is a difference in the
    platform, not in the starting coordinates.
    """
    per_side = particles_per_side(per_side)
    return [
        (i * spacing_nanometres, j * spacing_nanometres, k * spacing_nanometres)
        for i in range(per_side)
        for j in range(per_side)
        for k in range(per_side)
    ]


def box_edge_nanometres(
    per_side: int, spacing_nanometres: float = LATTICE_SPACING_NANOMETRES
) -> float:
    """Return the periodic edge that holds the lattice with one spacing spare."""
    return particles_per_side(per_side) * spacing_nanometres


def cutoff_nanometres(edge: float) -> float:
    """Return a nonbonded cutoff OpenMM will accept for this box.

    OpenMM requires the cutoff to be no more than half the smallest periodic
    edge. A quarter of the edge is used, which satisfies that with margin and
    keeps the neighbour list small.
    """
    return edge / 4.0


def platform_properties(context, platform) -> Dict[str, Optional[str]]:
    """Read every property the platform exposes for this context.

    Property names differ between platforms and between OpenMM versions, so
    the names are taken from the platform itself rather than listed here. A
    property that cannot be read is recorded as absent, not omitted.
    """
    properties: Dict[str, Optional[str]] = {}
    for name in platform.getPropertyNames():
        try:
            properties[name] = platform.getPropertyValue(context, name)
        except Exception:  # noqa: BLE001 - a property may not apply here
            properties[name] = None
    return properties


def build_argon_system(per_side: int = 8):
    """Build the argon `System` and its positions, with no platform involved.

    Returns `(system, positions, edge_nanometres, cutoff_nanometres)`, where
    the positions are plain tuples in nanometres. Requires OpenMM but no GPU
    and no platform: every unit attribute and every force API call this module
    makes on an OpenMM object happens here, so running this function is what
    establishes that the API surface is the one the installed OpenMM provides.
    That is why it is separate from `smoke_test`, which needs an allocated
    device: the compatibility check calls this on a login node.

    Assumptions: the lattice spacing exceeds sigma, so no pair overlaps and no
    minimisation is needed. Limitation: nothing here is scientific data; the
    parameters only have to be finite and repeatable.
    """
    openmm = _openmm()
    from openmm import unit  # noqa: WPS433 - deferred with openmm

    positions = lattice_positions(per_side)
    edge = box_edge_nanometres(per_side)
    cutoff = cutoff_nanometres(edge)

    system = openmm.System()
    system.setDefaultPeriodicBoxVectors(
        openmm.Vec3(edge, 0.0, 0.0) * unit.nanometer,
        openmm.Vec3(0.0, edge, 0.0) * unit.nanometer,
        openmm.Vec3(0.0, 0.0, edge) * unit.nanometer,
    )
    nonbonded = openmm.NonbondedForce()
    nonbonded.setNonbondedMethod(openmm.NonbondedForce.CutoffPeriodic)
    nonbonded.setCutoffDistance(cutoff * unit.nanometer)
    for _ in positions:
        system.addParticle(ARGON_MASS_AMU * unit.amu)
        nonbonded.addParticle(
            0.0 * unit.elementary_charge,
            ARGON_SIGMA_NANOMETRES * unit.nanometer,
            ARGON_EPSILON_KJ_PER_MOL * unit.kilojoule_per_mole,
        )
    system.addForce(nonbonded)
    return system, positions, edge, cutoff


def build_integrator(
    timestep_femtoseconds: float = 2.0,
    temperature_kelvin: float = 300.0,
    seed: int = 20261221,
):
    """Build the Langevin integrator, with no platform involved.

    Separate from `smoke_test` for the same reason as `build_argon_system`:
    the integrator's unit attributes and its seed API can be checked on a
    login node. 1/ps friction, which is the usual Langevin coupling and is not
    a scientific setting here.
    """
    openmm = _openmm()
    from openmm import unit  # noqa: WPS433 - deferred with openmm

    integrator = openmm.LangevinMiddleIntegrator(
        temperature_kelvin * unit.kelvin,
        1.0 / unit.picosecond,
        timestep_femtoseconds * unit.femtosecond,
    )
    integrator.setRandomNumberSeed(seed)
    return integrator


def smoke_test(
    platform_name: str,
    precision: str = "mixed",
    device_index: int = 0,
    per_side: int = 8,
    steps: int = 500,
    timestep_femtoseconds: float = 2.0,
    temperature_kelvin: float = 300.0,
    seed: int = 20261221,
) -> Dict[str, object]:
    """Integrate a small argon box on one platform and report what did the work.

    Returns a record; raises `PlatformCheckError` if the platform is absent,
    if the context ended up on a different platform, or if either energy is
    not finite.
    """
    openmm = _openmm()
    from openmm import unit  # noqa: WPS433 - deferred with openmm

    platform = require_platform(platform_name, openmm)
    system, positions, edge, cutoff = build_argon_system(per_side)
    integrator = build_integrator(
        timestep_femtoseconds=timestep_femtoseconds,
        temperature_kelvin=temperature_kelvin,
        seed=seed,
    )

    properties: Dict[str, str] = {}
    if platform_name in DEVICE_PLATFORMS:
        properties[DEVICE_PROPERTY_NAMES[0]] = precision
        properties[DEVICE_PROPERTY_NAMES[1]] = str(device_index)

    started = time.perf_counter()
    context = openmm.Context(system, integrator, platform, properties)
    context.setPositions([openmm.Vec3(*p) * unit.nanometer for p in positions])
    context.setVelocitiesToTemperature(temperature_kelvin * unit.kelvin, seed)
    context_seconds = time.perf_counter() - started

    actual = context.getPlatform().getName()
    if actual != platform_name:
        raise PlatformCheckError(
            f"A context was requested on {platform_name!r} but reports "
            f"{actual!r}. Refusing to benchmark: the measurement would name "
            "a platform that did not do the work."
        )

    initial = context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(
        unit.kilojoule_per_mole
    )
    integration_started = time.perf_counter()
    integrator.step(steps)
    final_state = context.getState(getEnergy=True)
    integration_seconds = time.perf_counter() - integration_started
    final = final_state.getPotentialEnergy().value_in_unit(
        unit.kilojoule_per_mole
    )

    record: Dict[str, object] = {
        "schema": SCHEMA,
        "recorded_utc": datetime.now(timezone.utc).isoformat(),
        "requested": {
            "platform": platform_name,
            "precision": precision if platform_name in DEVICE_PLATFORMS else None,
            "device_index": (
                device_index if platform_name in DEVICE_PLATFORMS else None
            ),
            "particles_per_side": per_side,
            "steps": steps,
            "timestep_femtoseconds": timestep_femtoseconds,
            "temperature_kelvin": temperature_kelvin,
            "seed": seed,
        },
        "system": {
            "particles": system.getNumParticles(),
            "periodic_edge_nanometres": edge,
            "nonbonded_cutoff_nanometres": cutoff,
            "content": "Lennard-Jones argon; not the benchmark system",
        },
        "platform": {
            "name": actual,
            "openmm_version": openmm_version(openmm),
            "properties": platform_properties(context, platform),
            "plugin_load_failures": list(
                openmm.Platform.getPluginLoadFailures()
            ),
        },
        "energies_kilojoule_per_mole": {
            "initial_potential": initial,
            "final_potential": final,
        },
        "seconds": {
            "context_creation": round(context_seconds, 4),
            "integration": round(integration_seconds, 4),
        },
        "interpretation": (
            "The requested platform created a context on this device and "
            "integrated without a nonfinite energy. This is an operational "
            "check, not a numerical validation, and its step rate does not "
            "predict the benchmark system's."
        ),
    }

    nonfinite = [
        name for name, value in record["energies_kilojoule_per_mole"].items()
        if not math.isfinite(value)
    ]
    if nonfinite:
        raise PlatformCheckError(
            f"{platform_name} produced a nonfinite energy ({', '.join(nonfinite)}) "
            f"after {steps} steps of argon. The platform or the device is not "
            f"usable. Plugin load failures: {record['platform']['plugin_load_failures']}"
        )
    del context, integrator
    return record


def human_summary(record: Dict[str, object]) -> str:
    """One readable block, for a scheduler job's log."""
    platform = record["platform"]
    requested = record["requested"]
    energies = record["energies_kilojoule_per_mole"]
    seconds = record["seconds"]
    lines = [
        "OpenMM platform smoke test",
        "=" * 44,
        f"Platform:  {platform['name']} (OpenMM {platform['openmm_version']})",
        f"Precision: {requested['precision']}",
        f"Device:    index {requested['device_index']}",
    ]
    for name in ("DeviceName", "DeviceIndex", "Precision"):
        if name in platform["properties"]:
            lines.append(f"  {name}: {platform['properties'][name]}")
    lines.extend([
        f"Particles: {record['system']['particles']}",
        f"Steps:     {requested['steps']}",
        f"Energy:    {energies['initial_potential']:.3f} -> "
        f"{energies['final_potential']:.3f} kJ/mol",
        f"Seconds:   {seconds['context_creation']:.3f} context, "
        f"{seconds['integration']:.3f} integration",
    ])
    if platform["plugin_load_failures"]:
        lines.append("Plugin load failures:")
        lines.extend(f"  - {f}" for f in platform["plugin_load_failures"])
    lines.append("PASS: this platform and device can be benchmarked.")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--platform", default="CUDA",
        help="Platform to require by name. Never substituted (default: CUDA)",
    )
    parser.add_argument(
        "--precision", default="mixed", choices=("single", "mixed", "double")
    )
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument(
        "--particles-per-side", type=int, default=8,
        help="Cube edge of the argon lattice (default 8, so 512 particles)",
    )
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--timestep-femtoseconds", type=float, default=2.0)
    parser.add_argument("--temperature-kelvin", type=float, default=300.0)
    parser.add_argument("--seed", type=int, default=20261221)
    parser.add_argument(
        "--record", type=Path, default=None,
        help="Write the smoke-test record here as JSON",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        record = smoke_test(
            platform_name=args.platform,
            precision=args.precision,
            device_index=args.device_index,
            per_side=args.particles_per_side,
            steps=args.steps,
            timestep_femtoseconds=args.timestep_femtoseconds,
            temperature_kelvin=args.temperature_kelvin,
            seed=args.seed,
        )
    except PlatformCheckError as error:
        print(f"platform smoke test failed: {error}", file=sys.stderr)
        return 2

    if args.record is not None:
        args.record.parent.mkdir(parents=True, exist_ok=True)
        args.record.write_text(json.dumps(record, indent=2, default=str) + "\n")
    print(human_summary(record))
    if args.record is not None:
        print(f"Record: {args.record}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
