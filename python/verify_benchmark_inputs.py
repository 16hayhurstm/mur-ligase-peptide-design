"""Verify a benchmark stage's inputs against the manifest that describes them.

Stage 01F.3 moves measured inputs between machines: the prepared system, the
exported AMBER topologies and the timed trajectory were all written on Epicac
and are read again on HX2. This module is the check made in the job script,
before a scheduler allocation is spent, that the bytes on this machine are the
bytes the recording machine described.

It uses the standard library alone, so it runs under any interpreter the
cluster provides, including one outside the MD environment, and is testable on
a laptop.

Why basenames, not recorded paths
---------------------------------
Every manifest this project writes records the **absolute path** each output
had on the machine that wrote it. Those strings are provenance: they say where
a file came from, and on a second machine they do not resolve. Nothing in the
benchmark stages reads them. `benchmark_md_throughput.load_prepared_system`,
`benchmark_mmgbsa_cost.load_topologies` and
`benchmark_mmgbsa_cost.load_trajectory` each build their file paths by joining
a fixed file name onto the directory given on the command line, and check the
digest the manifest records for it.

This module resolves files the same way, deliberately: a recorded path is
taken for its file name only. It then *reports* which recorded paths fail to
resolve here, so the portability claim is observed on each run rather than
asserted once. A recorded path that does not resolve is not a failure. A file
that is absent from the named directory, or whose digest differs, is.

That is also why no relocation handling exists. Rewriting the recorded paths
would change a record of what happened on Epicac, and nothing would read the
rewritten values.

Failure conditions
------------------
`InputVerificationError` is raised when the manifest is absent, unreadable, or
records no digests at all; when a described file is missing from the named
directory; when a digest differs; when `--require-validated` is given and the
manifest does not record a passed validation; and when an `--expect` digest
does not match. Each is a condition under which a measurement would be made
against inputs no record describes, so none is tolerated and continued past.

`--allow-absent` relaxes one of those, and only one: a recorded output that
was not transferred. A transfer is allowed to be a subset, because the
preparation manifest records four files of which the throughput stage reads
two. It does not relax whether a file that *is* present is the recorded bytes.
`--require` names the files that must be there whatever it says.

    python python/verify_benchmark_inputs.py \
        --directory runs/mmgbsa_topologies_20261220_retry4 \
        --manifest topology_manifest.json \
        --require-validated \
        --record runs/hx2_cpu_mmgbsa_20261221/input_verification.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence

SCHEMA = "mur-ligase-md-input-verification/1"

# Read in blocks rather than whole: a solvated trajectory is hundreds of
# megabytes and a login node is shared.
DIGEST_BLOCK_BYTES = 1 << 20


class InputVerificationError(RuntimeError):
    """An input does not match the record that describes it."""


def file_sha256(path: Path) -> str:
    """Return a file's SHA-256 digest, read in blocks.

    Matches `md_complex_checks.file_sha256` in value. It is reimplemented here
    only so this module needs neither Gemmi nor NumPy, and so that a large
    trajectory is not held in memory to be hashed.
    """
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(DIGEST_BLOCK_BYTES), b""):
            digest.update(block)
    return digest.hexdigest()


def manifest_digest_records(outputs: Mapping[str, object]) -> List[Dict[str, object]]:
    """Extract every (recorded path, digest) pair from a manifest's outputs.

    The two manifests in this project record their outputs in two shapes, and
    both are read here rather than one being normalised into the other, which
    would mean editing a written record.

    - Nested, as `export_amber_topologies.py` writes it: each output is a
      mapping with `path` and `sha256` keys, alongside descriptive fields.
    - Flat, as `prepare_md_peptide_system.py` writes it: a key holding a path
      string beside a `<key>_sha256` key holding its digest.

    Entries carrying no digest are skipped, not reported as undigested
    outputs: `topology_manifest` names the manifest itself, which cannot
    record its own digest, and `round_trip_checks` is a nested check record,
    not a file. Both are deliberate, and neither is a file this stage reads.

    Returns one record per pair, ordered by key, each with `key`,
    `recorded_path`, `sha256` and `shape`.
    """
    records: List[Dict[str, object]] = []
    for key in sorted(outputs):
        value = outputs[key]
        if isinstance(value, Mapping):
            path_value = value.get("path")
            digest_value = value.get("sha256")
            if isinstance(path_value, str) and isinstance(digest_value, str):
                records.append({
                    "key": key,
                    "recorded_path": path_value,
                    "sha256": digest_value,
                    "shape": "nested",
                })
            continue
        if not key.endswith("_sha256"):
            continue
        stem = key[: -len("_sha256")]
        path_value = outputs.get(stem)
        if isinstance(path_value, str) and isinstance(value, str):
            records.append({
                "key": stem,
                "recorded_path": path_value,
                "sha256": value,
                "shape": "flat",
            })
    return records


def read_manifest(directory: Path, manifest_name: str) -> Dict[str, object]:
    """Read a manifest, failing with a message that names what to run."""
    manifest_path = directory / manifest_name
    if not manifest_path.is_file():
        raise InputVerificationError(
            f"No {manifest_name} in {directory}. This is not a directory "
            "written by the stage that produces it; check the transfer."
        )
    try:
        manifest = json.loads(manifest_path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise InputVerificationError(
            f"{manifest_path} could not be read as JSON: {error}"
        ) from error
    if not isinstance(manifest, dict):
        raise InputVerificationError(
            f"{manifest_path} does not hold a JSON object."
        )
    return manifest


def verify_recorded_outputs(
    directory: Path,
    manifest_name: str,
    require_validated: bool = False,
    required_names: Sequence[str] = (),
    allow_absent: bool = False,
) -> Dict[str, object]:
    """Check every digested output a manifest records against this directory.

    `directory` is where the files are now; the manifest's recorded paths are
    used for their file names alone, and are reported on separately. The
    manifest's own digest is recorded so a later reader can tell which record
    this verification was made against.

    `allow_absent` exists because a transfer is allowed to be a subset. The
    preparation manifest records four coordinate and system files, of which
    the throughput stage reads two; a transfer that moved only what is read is
    complete for this purpose, and calling it a failure would block a job for
    no reason. A file that *is* present is always verified, whatever this flag
    says: `allow_absent` relaxes what must be transferred, never whether what
    was transferred is the recorded bytes.

    `required_names` are file names that must be present whatever
    `allow_absent` says. Give it the files the stage actually opens.
    """
    manifest_path = directory / manifest_name
    manifest = read_manifest(directory, manifest_name)
    outputs = manifest.get("outputs")
    if not isinstance(outputs, Mapping):
        raise InputVerificationError(
            f"{manifest_path} records no outputs mapping."
        )
    records = manifest_digest_records(outputs)
    if not records:
        raise InputVerificationError(
            f"{manifest_path} records no file digests, so nothing about this "
            "directory can be verified against it."
        )

    required = set(required_names)
    covered: set = set()
    checked: List[Dict[str, object]] = []
    failures: List[str] = []
    relocated = 0
    for record in records:
        recorded = Path(str(record["recorded_path"]))
        local = directory / recorded.name
        covered.add(recorded.name)
        entry: Dict[str, object] = {
            **record,
            "local_path": str(local),
            "recorded_path_is_absolute": recorded.is_absolute(),
            "recorded_path_resolves_here": recorded.is_file(),
            "recorded_directory": str(recorded.parent),
            "required": recorded.name in required,
        }
        if not recorded.is_file():
            relocated += 1
        if not local.is_file():
            tolerated = allow_absent and recorded.name not in required
            entry["status"] = "absent" if tolerated else "missing"
            if not tolerated:
                failures.append(
                    f"{record['key']}: no {recorded.name} in {directory}"
                )
        else:
            observed = file_sha256(local)
            entry["sha256_observed"] = observed
            if observed == record["sha256"]:
                entry["status"] = "verified"
            else:
                entry["status"] = "mismatched"
                failures.append(
                    f"{record['key']}: {recorded.name} has digest {observed}, "
                    f"not the recorded {record['sha256']}"
                )
        checked.append(entry)

    # A required file the manifest does not digest is still required to be
    # there. The trajectory is the case this is for: no manifest records its
    # digest, because the stage that wrote it computes the digest afterwards.
    for name in sorted(required - covered):
        path = directory / name
        present = path.is_file()
        checked.append({
            "key": name,
            "recorded_path": None,
            "sha256": None,
            "shape": "required-presence-only",
            "local_path": str(path),
            "required": True,
            "status": "present" if present else "missing",
        })
        if not present:
            failures.append(
                f"{name}: required but not present in {directory}, and the "
                "manifest records no digest for it"
            )

    validated = manifest.get("validated")
    if require_validated and validated is not True:
        failures.append(
            f"{manifest_name} does not record a passed validation "
            f"(validated={validated!r}); its failures are "
            f"{manifest.get('failures')}"
        )

    return {
        "directory": str(directory),
        "manifest": str(manifest_path),
        "manifest_sha256": file_sha256(manifest_path),
        "manifest_records_validation": validated,
        "validation_required": require_validated,
        "files_checked": len(checked),
        "files_verified": sum(1 for e in checked if e["status"] == "verified"),
        "files_absent_but_tolerated": sum(
            1 for e in checked if e["status"] == "absent"
        ),
        "files_required": sorted(required),
        "absent_tolerated": allow_absent,
        "recorded_paths_not_resolving_here": relocated,
        "relocation_note": (
            "Recorded paths are provenance from the machine that wrote them. "
            "No stage reads them; files are located by name beneath the "
            "directory given on the command line. A recorded path that does "
            "not resolve here is expected after a transfer and is not a "
            "failure."
        ),
        "files": checked,
        "failures": failures,
    }


def verify_expected_digests(
    directory: Path, expectations: Sequence[str]
) -> Dict[str, object]:
    """Check named files against digests given on the command line.

    This is for a file no manifest digests, which the stage nonetheless binds
    a measurement to: `throughput_result.json` carries no provenance of its
    own, and its digest is how the trajectory and the record describing it are
    established to be one measurement.

    Each expectation is `NAME=DIGEST`, where NAME is a file name beneath
    `directory`.
    """
    checked: List[Dict[str, object]] = []
    failures: List[str] = []
    for expectation in expectations:
        name, separator, expected = expectation.partition("=")
        if not separator or not name.strip() or not expected.strip():
            raise InputVerificationError(
                f"--expect takes NAME=SHA256; could not read {expectation!r}."
            )
        name = name.strip()
        expected = expected.strip().lower()
        path = directory / name
        entry: Dict[str, object] = {
            "name": name,
            "local_path": str(path),
            "sha256_expected": expected,
        }
        if not path.is_file():
            entry["status"] = "missing"
            failures.append(f"{name}: not present in {directory}")
        else:
            observed = file_sha256(path)
            entry["sha256_observed"] = observed
            if observed == expected:
                entry["status"] = "verified"
            else:
                entry["status"] = "mismatched"
                failures.append(
                    f"{name}: digest {observed}, not the expected {expected}"
                )
        checked.append(entry)
    return {"files": checked, "failures": failures}


def verify_required_present(
    directory: Path, required_names: Sequence[str]
) -> Dict[str, object]:
    """Check that named files are present, with no manifest to check against.

    Used for a directory that carries no digest record of its own: the
    throughput output directory holds the trajectory and the result JSON, and
    only the result JSON's digest is known, from the command line.
    """
    checked: List[Dict[str, object]] = []
    failures: List[str] = []
    for name in required_names:
        path = directory / name
        present = path.is_file()
        checked.append({
            "name": name,
            "local_path": str(path),
            "status": "present" if present else "missing",
            "bytes": path.stat().st_size if present else None,
        })
        if not present:
            failures.append(f"{name}: required but not present in {directory}")
    return {"files": checked, "failures": failures}


def verify(
    directory: Path,
    manifest_name: Optional[str],
    require_validated: bool = False,
    expectations: Sequence[str] = (),
    required_names: Sequence[str] = (),
    allow_absent: bool = False,
) -> Dict[str, object]:
    """Run every requested check over one directory and collect the outcome."""
    directory = Path(directory)
    if not directory.is_dir():
        raise InputVerificationError(f"Not a directory: {directory}")

    record: Dict[str, object] = {
        "schema": SCHEMA,
        "directory": str(directory.resolve()),
        "manifest_name": manifest_name,
    }
    failures: List[str] = []
    if manifest_name:
        manifest_result = verify_recorded_outputs(
            directory,
            manifest_name,
            require_validated,
            required_names,
            allow_absent,
        )
        record["manifest_verification"] = manifest_result
        failures.extend(manifest_result["failures"])
    elif required_names:
        presence = verify_required_present(directory, required_names)
        record["required_files"] = presence
        failures.extend(presence["failures"])
    if expectations:
        expected_result = verify_expected_digests(directory, expectations)
        record["expected_digests"] = expected_result
        failures.extend(expected_result["failures"])
    record["failures"] = failures
    record["verified"] = not failures
    return record


def human_summary(record: Mapping[str, object]) -> str:
    """One readable block, for a scheduler job's log."""
    lines = [
        "Benchmark input verification",
        "=" * 44,
        f"Directory: {record['directory']}",
    ]
    manifest = record.get("manifest_verification")
    if isinstance(manifest, Mapping):
        lines.append(f"Manifest:  {record['manifest_name']}")
        lines.append(f"  digest {manifest['manifest_sha256']}")
        lines.append(
            f"  {manifest['files_verified']} of {manifest['files_checked']} "
            "recorded files verified by digest"
        )
        if manifest["files_absent_but_tolerated"]:
            lines.append(
                f"  {manifest['files_absent_but_tolerated']} recorded file(s) "
                "were not transferred; absence is tolerated and any file "
                "present was still verified"
            )
        lines.append(
            f"  {manifest['recorded_paths_not_resolving_here']} recorded "
            "path(s) do not resolve on this machine (provenance only)"
        )
        if manifest["validation_required"]:
            lines.append(
                f"  validation recorded: {manifest['manifest_records_validation']}"
            )
    presence = record.get("required_files")
    if isinstance(presence, Mapping):
        for entry in presence["files"]:
            lines.append(f"Required:  {entry['name']} {entry['status']}")
    expected = record.get("expected_digests")
    if isinstance(expected, Mapping):
        for entry in expected["files"]:
            lines.append(f"Expected:  {entry['name']} {entry['status']}")
    failures = list(record.get("failures") or [])
    if failures:
        lines.append(f"FAILED ({len(failures)}):")
        lines.extend(f"  - {failure}" for failure in failures)
    else:
        lines.append("All inputs match the records that describe them.")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--directory", type=Path, required=True,
        help="Directory holding the transferred inputs",
    )
    parser.add_argument(
        "--manifest", default=None,
        help=(
            "Manifest file name within the directory, e.g. "
            "preparation_manifest.json or topology_manifest.json"
        ),
    )
    parser.add_argument(
        "--require-validated", action="store_true",
        help="Fail unless the manifest records validated=true",
    )
    parser.add_argument(
        "--expect", action="append", default=[], metavar="NAME=SHA256",
        help=(
            "Require a named file in the directory to have this digest. "
            "Repeatable. For a file no manifest digests."
        ),
    )
    parser.add_argument(
        "--require", action="append", default=[], metavar="NAME",
        help=(
            "A file name that must be present whatever --allow-absent says. "
            "Repeatable. Give the files the stage actually opens."
        ),
    )
    parser.add_argument(
        "--allow-absent", action="store_true",
        help=(
            "Do not fail on a recorded output that was not transferred. Every "
            "file that is present is still verified against its digest."
        ),
    )
    parser.add_argument(
        "--record", type=Path, default=None,
        help="Write the verification record here as JSON",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.manifest and not args.expect and not args.require:
        print(
            "Nothing to verify: give --manifest, --expect or --require.",
            file=sys.stderr,
        )
        return 2
    try:
        record = verify(
            args.directory,
            args.manifest,
            args.require_validated,
            args.expect,
            args.require,
            args.allow_absent,
        )
    except InputVerificationError as error:
        print(f"input verification could not run: {error}", file=sys.stderr)
        return 2

    if args.record is not None:
        args.record.parent.mkdir(parents=True, exist_ok=True)
        args.record.write_text(json.dumps(record, indent=2) + "\n")
    print(human_summary(record))
    if args.record is not None:
        print(f"Record: {args.record}")
    return 0 if record["verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
