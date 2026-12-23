"""Check the OpenMM API the smoke test uses, without allocating a GPU.

Purpose
-------
`python/check_openmm_platform.py` names OpenMM attributes that only exist at
run time: a wrong spelling such as `unit.nanometre` is a valid Python
expression that raises `AttributeError` the moment it is evaluated, and the
first evaluation used to happen inside a GPU allocation. This script evaluates
the same expressions on a login node, in seconds, so the cost of a spelling
error is a command rather than a queued job.

Inputs: none but an importable OpenMM, which means an activated environment.
Outputs: a human-readable report on stdout, optionally a JSON record, and an
exit status. Units are those of the smoke test it checks (nanometres,
kilojoules per mole, kelvin, femtoseconds).

What it checks, in order
------------------------
1. OpenMM imports, and its version is reported.
2. Every name in `REQUIRED_UNIT_ATTRIBUTES` exists on `openmm.unit`, and every
   name in `REQUIRED_OPENMM_ATTRIBUTES` and `REQUIRED_OPENMM_MEMBERS` exists
   on `openmm`. Each is reported individually, so a report names every missing
   spelling rather than stopping at the first.
3. If the device platform (CUDA by default) is registered here, that it knows
   the context property names the smoke test sets, `Precision` and
   `DeviceIndex`. Not being registered on a login node is reported, not failed.
4. The argon `System` and the integrator are built by calling the smoke test's
   own `build_argon_system` and `build_integrator`. This is the check that
   matters: it evaluates every unit expression and every force API call the
   smoke test makes, in the smoke test's own code, not in a copy of it.
5. The registered platforms are listed, with any plugin load failures.
6. Optionally, with `--context-platform`, a context is created and a few steps
   are integrated on a platform that needs no allocated device.

Limitations
-----------
This is not the smoke test and replaces nothing. It says nothing about whether
CUDA can bind to an H200, because no GPU is allocated here; the GPU job's own
smoke test remains the only answer to that, and it still refuses to fall back
to another platform. No throughput figure should be read from step 6: it is on
the wrong platform, on argon, for a handful of steps. A pass means the API
surface exists and the system can be built, nothing further.

Failure conditions: exit 1 if any checked name is absent or any construction
raises; exit 2 if OpenMM cannot be imported at all.

    conda activate "$HOME/murc-md-hx2"
    cd "$HOME/murc-md-throughput-pilot-hx2"
    python python/check_openmm_api.py --context-platform Reference
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))

from check_openmm_platform import (  # noqa: E402 - after the path insert
    REQUIRED_OPENMM_ATTRIBUTES,
    REQUIRED_OPENMM_MEMBERS,
    REQUIRED_UNIT_ATTRIBUTES,
    PlatformCheckError,
    build_argon_system,
    build_integrator,
    openmm_version,
    registered_platform_names,
)

SCHEMA = "mur-ligase-md-openmm-api-check/1"


def check_unit_attributes(unit_module) -> List[Dict[str, object]]:
    """Report, for each required unit name, whether `openmm.unit` has it.

    Reports every name rather than raising on the first absence: a report that
    names one missing spelling invites one more round trip per spelling.
    """
    checks: List[Dict[str, object]] = []
    for name in REQUIRED_UNIT_ATTRIBUTES:
        present = hasattr(unit_module, name)
        checks.append({
            "name": f"openmm.unit.{name}",
            "present": present,
            "repr": repr(getattr(unit_module, name)) if present else None,
        })
    return checks


def check_openmm_attributes(openmm_module) -> List[Dict[str, object]]:
    """Report, for each required `openmm` name and member, whether it exists."""
    checks: List[Dict[str, object]] = []
    for name in REQUIRED_OPENMM_ATTRIBUTES:
        checks.append({
            "name": f"openmm.{name}",
            "present": hasattr(openmm_module, name),
            "repr": None,
        })
    for dotted in REQUIRED_OPENMM_MEMBERS:
        owner_name, member = dotted.split(".", 1)
        owner = getattr(openmm_module, owner_name, None)
        checks.append({
            "name": f"openmm.{dotted}",
            "present": owner is not None and hasattr(owner, member),
            "repr": None,
        })
    return checks


def check_construction(per_side: int = 8) -> Dict[str, object]:
    """Build the smoke test's argon system and integrator, and describe them.

    Calls the smoke test's own builders, so this exercises the shipped code
    path. Raises whatever OpenMM raises; the caller turns that into a report.
    """
    from openmm import unit  # noqa: WPS433 - deferred; OpenMM is present here

    system, positions, edge, cutoff = build_argon_system(per_side)
    integrator = build_integrator()
    return {
        "particles": system.getNumParticles(),
        "positions": len(positions),
        "forces": [
            system.getForce(index).__class__.__name__
            for index in range(system.getNumForces())
        ],
        "periodic_edge_nanometres": edge,
        "nonbonded_cutoff_nanometres": cutoff,
        "integrator": integrator.__class__.__name__,
        "integrator_step_size_femtoseconds": (
            integrator.getStepSize().value_in_unit(unit.femtosecond)
        ),
    }


def check_platform_properties(platform_name: str) -> Dict[str, object]:
    """Report whether a registered platform knows the properties we set.

    `Context` construction raises on an unrecognised property name, so
    `Precision` and `DeviceIndex` are the same class of run-time-only spelling
    as the unit names. Property names can be read from the platform without
    creating a context and so without a device.

    A platform that is not registered here is reported as such and is not a
    failure: a login node without a GPU driver registers no CUDA platform, and
    that says nothing about the compute node. The GPU job's own smoke test is
    what refuses, by name, if CUDA is missing where it matters.
    """
    import openmm  # noqa: WPS433 - deferred; this module runs where OpenMM is

    from check_openmm_platform import DEVICE_PROPERTY_NAMES

    registered = registered_platform_names(openmm)
    if platform_name not in registered:
        return {
            "platform": platform_name,
            "registered_here": False,
            "registered": registered,
            "note": (
                "Not registered on this machine. Expected on a login node "
                "with no GPU driver; checked again by the GPU job's smoke "
                "test, which refuses rather than substituting a platform."
            ),
        }
    platform = openmm.Platform.getPlatformByName(platform_name)
    names = list(platform.getPropertyNames())
    return {
        "platform": platform_name,
        "registered_here": True,
        "property_names": names,
        "required_properties": {
            name: name in names for name in DEVICE_PROPERTY_NAMES
        },
    }


def check_context(platform_name: str, steps: int = 20) -> Dict[str, object]:
    """Create a context on a platform needing no allocated device, and step it.

    Used only for the API surface around `Context`, `setPositions` and
    `getState`. The platform is required by name, exactly as the smoke test
    requires its own: no substitution happens here either, because a report
    that silently named a different platform would be a report about nothing.
    """
    import openmm  # noqa: WPS433 - deferred; this module runs where OpenMM is
    from openmm import unit  # noqa: WPS433

    from check_openmm_platform import require_platform

    platform = require_platform(platform_name, openmm)
    system, positions, _edge, _cutoff = build_argon_system()
    integrator = build_integrator()
    context = openmm.Context(system, integrator, platform)
    context.setPositions([openmm.Vec3(*p) * unit.nanometer for p in positions])
    initial = context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(
        unit.kilojoule_per_mole
    )
    integrator.step(steps)
    final = context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(
        unit.kilojoule_per_mole
    )
    finite = math.isfinite(initial) and math.isfinite(final)
    del context, integrator
    return {
        "platform": platform_name,
        "steps": steps,
        "initial_potential_kilojoule_per_mole": initial,
        "final_potential_kilojoule_per_mole": final,
        "energies_finite": finite,
        "note": (
            "Not a throughput measurement and not the GPU smoke test: a "
            "different platform, argon, and a handful of steps."
        ),
    }


def run(
    context_platform: Optional[str] = None,
    per_side: int = 8,
    device_platform: str = "CUDA",
) -> Dict[str, object]:
    """Run every check and return one record. Never raises for a failed check."""
    record: Dict[str, object] = {
        "schema": SCHEMA,
        "recorded_utc": datetime.now(timezone.utc).isoformat(),
        "checked_module": "python/check_openmm_platform.py",
        "failures": [],
    }
    failures: List[str] = record["failures"]  # type: ignore[assignment]

    try:
        import openmm  # noqa: WPS433 - the point of the check
        from openmm import unit  # noqa: WPS433
    except ImportError as error:
        record["openmm_importable"] = False
        record["import_error"] = str(error)
        failures.append(
            "OpenMM is not importable; activate the MD environment "
            f"({error})"
        )
        return record

    record["openmm_importable"] = True
    record["openmm_version"] = openmm_version(openmm)
    record["python_version"] = sys.version.split()[0]

    names = check_unit_attributes(unit) + check_openmm_attributes(openmm)
    record["names"] = names
    for check in names:
        if not check["present"]:
            failures.append(f"{check['name']} does not exist in this OpenMM")

    try:
        record["platforms"] = registered_platform_names(openmm)
        record["plugin_load_failures"] = list(
            openmm.Platform.getPluginLoadFailures()
        )
    except Exception as error:  # noqa: BLE001 - reported, not raised
        failures.append(f"enumerating platforms raised {error!r}")

    try:
        properties = check_platform_properties(device_platform)
        record["device_platform_properties"] = properties
        missing = [
            name for name, present in
            properties.get("required_properties", {}).items() if not present
        ]
        if missing:
            failures.append(
                f"{device_platform} does not recognise the context "
                f"propert{'y' if len(missing) == 1 else 'ies'} "
                f"{', '.join(missing)}, which the smoke test sets"
            )
    except Exception as error:  # noqa: BLE001 - reported, not raised
        failures.append(
            f"reading {device_platform} properties raised "
            f"{type(error).__name__}: {error}"
        )

    try:
        record["construction"] = check_construction(per_side)
    except Exception as error:  # noqa: BLE001 - reported, not raised
        failures.append(
            f"building the argon system raised {type(error).__name__}: {error}"
        )

    if context_platform:
        try:
            record["context"] = check_context(context_platform)
            if not record["context"]["energies_finite"]:
                failures.append(
                    f"{context_platform} produced a nonfinite argon energy"
                )
        except PlatformCheckError as error:
            failures.append(f"context platform: {error}")
        except Exception as error:  # noqa: BLE001 - reported, not raised
            failures.append(
                f"creating a context on {context_platform} raised "
                f"{type(error).__name__}: {error}"
            )
    return record


def human_summary(record: Dict[str, object]) -> str:
    """One readable block, for a terminal or a job log."""
    lines = [
        "OpenMM API compatibility check",
        "=" * 44,
        f"Checked:   {record['checked_module']}",
    ]
    if not record.get("openmm_importable"):
        lines.append(f"OpenMM:    not importable ({record.get('import_error')})")
    else:
        lines.append(
            f"OpenMM:    {record.get('openmm_version')} "
            f"(Python {record.get('python_version')})"
        )
        lines.append(f"Platforms: {', '.join(record.get('platforms', []))}")
        for check in record.get("names", []):
            mark = "ok " if check["present"] else "NO "
            lines.append(f"  {mark} {check['name']}")
        properties = record.get("device_platform_properties") or {}
        if properties.get("registered_here"):
            lines.append(
                f"{properties['platform']} properties: "
                + ", ".join(
                    f"{name}={'ok' if present else 'NO'}"
                    for name, present in properties["required_properties"].items()
                )
            )
        elif properties:
            lines.append(
                f"{properties['platform']}: not registered here "
                "(expected without a GPU driver; the GPU job still requires it)"
            )
        construction = record.get("construction")
        if construction:
            lines.append(
                f"Built:     {construction['particles']} particles, "
                f"{', '.join(construction['forces'])}, "
                f"{construction['integrator']}"
            )
        context = record.get("context")
        if context:
            lines.append(
                f"Context:   {context['platform']}, {context['steps']} steps, "
                f"{context['initial_potential_kilojoule_per_mole']:.3f} -> "
                f"{context['final_potential_kilojoule_per_mole']:.3f} kJ/mol"
            )
        for failure in record.get("plugin_load_failures", []):
            lines.append(f"Plugin load failure: {failure}")
    failures = record.get("failures", [])
    if failures:
        lines.append(f"FAIL: {len(failures)} problem(s)")
        lines.extend(f"  - {failure}" for failure in failures)
    else:
        lines.append(
            "PASS: every OpenMM name the smoke test uses exists here, and its "
            "argon system builds. This says nothing about CUDA on an H200."
        )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--context-platform", default=None,
        help=(
            "Also create a context and step it on this platform, which should "
            "be one needing no allocated device, such as Reference or CPU. "
            "Omitted by default; this is not the GPU smoke test."
        ),
    )
    parser.add_argument(
        "--device-platform", default="CUDA",
        help=(
            "Platform whose context property names are checked if it is "
            "registered here (default: CUDA). Not registered is not a failure."
        ),
    )
    parser.add_argument("--particles-per-side", type=int, default=8)
    parser.add_argument(
        "--record", type=Path, default=None,
        help="Write the check record here as JSON",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    record = run(
        context_platform=args.context_platform,
        per_side=args.particles_per_side,
        device_platform=args.device_platform,
    )
    if args.record is not None:
        args.record.parent.mkdir(parents=True, exist_ok=True)
        args.record.write_text(json.dumps(record, indent=2, default=str) + "\n")
    print(human_summary(record))
    if args.record is not None:
        print(f"Record: {args.record}")
    if not record.get("openmm_importable"):
        return 2
    return 1 if record["failures"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
