#!/usr/bin/env bash
#SBATCH --job-name=murc-md-gpu
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=runs/slurm/%x-%j.out
#SBATCH --error=runs/slurm/%x-%j.err
#
# Stage 2 of the MurC-peptide benchmark, on HX2: GPU throughput of the
# already-prepared spec_0106 system, through OpenMM on one H200.
#
#   mkdir -p runs/slurm
#   sbatch scripts/hx2_gpu_throughput_benchmark.sbatch
#
# Partition and GRES names above are this repository's assumption, not a
# verified fact about HX2. Confirm with `sinfo -o '%P %G %l'` and override on
# the command line, which beats the directives in this file:
#
#   sbatch --partition=<name> --gres=gpu:h200:1 \
#       scripts/hx2_gpu_throughput_benchmark.sbatch
#
# No molecular dynamics beyond the benchmark's own 50 ps warm-up and 200 ps of
# timed blocks is run, nothing is prepared or re-prepared, and no scientific
# setting is changed: the stage is invoked with the settings already recorded
# in md/throughput_benchmark.md, so the only difference from the Epicac
# measurement is the machine and the platform.
#
# Environment overrides, all optional:
#   MURC_REPO             repository root      (default $HOME/murc-md-throughput-pilot-hx2)
#   MURC_MD_ENV           Conda prefix         (default $HOME/murc-md-hx2)
#   MURC_CONDA_MODULE     module to load       (default Miniforge3/26.7.2-0)
#   MURC_SYSTEM_DIR       prepared system      (default runs/md_benchmark_system_spec_0106_20261218_retry1)
#   MURC_PLATFORM         OpenMM platform      (default CUDA; never falls back)
#   MURC_REQUIRE_DEVICE   substring the GPU must report (default H200; empty to skip)
#   MURC_TRANSFER_MANIFEST  Epicac SHA256SUMS  (default $HOME/murc-md-hx2-env-20261221/benchmark_inputs/SHA256SUMS)

set -euo pipefail

JOB_STARTED_EPOCH=$(date +%s)
JOB_STARTED_UTC=$(date -u +%Y-%m-%dT%H:%M:%SZ)

MURC_REPO="${MURC_REPO:-$HOME/murc-md-throughput-pilot-hx2}"
MURC_MD_ENV="${MURC_MD_ENV:-$HOME/murc-md-hx2}"
MURC_CONDA_MODULE="${MURC_CONDA_MODULE:-Miniforge3/26.7.2-0}"
MURC_SYSTEM_DIR="${MURC_SYSTEM_DIR:-runs/md_benchmark_system_spec_0106_20261218_retry1}"
MURC_PLATFORM="${MURC_PLATFORM:-CUDA}"
MURC_REQUIRE_DEVICE="${MURC_REQUIRE_DEVICE-H200}"
MURC_TRANSFER_MANIFEST="${MURC_TRANSFER_MANIFEST:-$HOME/murc-md-hx2-env-20261221/benchmark_inputs/SHA256SUMS}"

JOB_ID="${SLURM_JOB_ID:-nojob$(date +%Y%m%d%H%M%S)}"

cd "$MURC_REPO"

if [[ ! -d "$MURC_SYSTEM_DIR" ]]; then
    echo "error: prepared system directory not found: $MURC_REPO/$MURC_SYSTEM_DIR" >&2
    echo "This stage reuses the transferred system; it does not prepare one." >&2
    exit 2
fi

# A fresh, job-specific output directory. The benchmark stage refuses an
# existing one, and naming it after the job identifier makes a collision
# impossible and ties the outputs to the scheduler's own accounting record.
OUT_DIR="runs/hx2_gpu_throughput_${JOB_ID}"
if [[ -e "$OUT_DIR" ]]; then
    echo "error: $OUT_DIR already exists; refusing to write into it." >&2
    exit 2
fi
mkdir -p "$OUT_DIR"

echo "=== MurC-peptide GPU throughput benchmark, HX2 ==============="
echo "job            ${JOB_ID} on $(hostname)"
echo "started        ${JOB_STARTED_UTC}"
echo "repository     ${MURC_REPO}"
echo "environment    ${MURC_MD_ENV}"
echo "prepared input ${MURC_SYSTEM_DIR}"
echo "output         ${OUT_DIR}"
echo

# ---- environment ------------------------------------------------------------
# `module` is a shell function, absent from a non-interactive shell on some
# installations. Initialise it only if it is not already there.
if ! command -v module >/dev/null 2>&1; then
    for candidate in \
        /etc/profile.d/lmod.sh \
        /etc/profile.d/modules.sh \
        /usr/share/lmod/lmod/init/bash \
        /usr/share/Modules/init/bash
    do
        if [[ -r "$candidate" ]]; then
            # shellcheck disable=SC1090
            source "$candidate"
            break
        fi
    done
fi

if command -v module >/dev/null 2>&1; then
    module purge || true
    module load "$MURC_CONDA_MODULE"
else
    echo "warning: no module command; expecting conda already on PATH" >&2
fi

if ! command -v conda >/dev/null 2>&1; then
    echo "error: conda is not on PATH after loading ${MURC_CONDA_MODULE}." >&2
    exit 2
fi
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$MURC_MD_ENV"

if [[ "${CONDA_PREFIX:-}" != "$MURC_MD_ENV" ]]; then
    echo "error: CONDA_PREFIX is ${CONDA_PREFIX:-unset}, not ${MURC_MD_ENV}." >&2
    echo "The isolated HX2 environment was not activated." >&2
    exit 2
fi

echo "--- software ---"
echo "python         $(python -c 'import sys; print(sys.version.split()[0])')"
echo "openmm         $(python -c 'import openmm; print(openmm.version.version)')"
echo "conda prefix   ${CONDA_PREFIX}"
echo

echo "--- hardware and allocation ---"
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=index,name,memory.total,driver_version \
        --format=csv,noheader || true
else
    echo "nvidia-smi not available"
fi
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "SLURM_JOB_GRES=${SLURM_JOB_GRES:-unset}"
echo

# ---- the job's own provenance record ----------------------------------------
# The stage result records software, hardware, Git revision and its own stage
# timings. This record adds what only the scheduler knows: the resources that
# were requested, the node that served them, and the elapsed time of the whole
# job including setup.
GIT_HEAD=$(git -C "$MURC_REPO" rev-parse HEAD 2>/dev/null || echo unknown)
GIT_DIRTY_FILES=$(git -C "$MURC_REPO" status --porcelain 2>/dev/null | wc -l | tr -d ' ')
GPU_INVENTORY=$(nvidia-smi --query-gpu=index,name,memory.total,driver_version \
    --format=csv,noheader 2>/dev/null | tr '\n' ';' || echo "unavailable")

# The Epicac transfer manifest. Its own digest is recorded, so the job record
# names which manifest the inputs were checked against and not merely that
# some manifest verified.
if ! command -v sha256sum >/dev/null 2>&1; then
    echo "error: sha256sum is not on PATH; the transfer manifest cannot be" >&2
    echo "verified, and this job does not start without that check." >&2
    exit 2
fi
if [[ ! -f "$MURC_TRANSFER_MANIFEST" ]]; then
    echo "error: transfer manifest not found: $MURC_TRANSFER_MANIFEST" >&2
    echo "Set MURC_TRANSFER_MANIFEST to its location on this machine." >&2
    exit 2
fi
TRANSFER_MANIFEST_SHA256=$(sha256sum "$MURC_TRANSFER_MANIFEST" | cut -d' ' -f1)

write_job_record () {
    local stage_status="$1"
    local finished_epoch
    finished_epoch=$(date +%s)
    STAGE_STATUS="$stage_status" \
    JOB_ID="$JOB_ID" \
    JOB_STARTED_UTC="$JOB_STARTED_UTC" \
    JOB_STARTED_EPOCH="$JOB_STARTED_EPOCH" \
    JOB_FINISHED_EPOCH="$finished_epoch" \
    OUT_DIR="$OUT_DIR" \
    MURC_SYSTEM_DIR="$MURC_SYSTEM_DIR" \
    MURC_PLATFORM="$MURC_PLATFORM" \
    MURC_MD_ENV="$MURC_MD_ENV" \
    MURC_CONDA_MODULE="$MURC_CONDA_MODULE" \
    GIT_HEAD="$GIT_HEAD" \
    GIT_DIRTY_FILES="$GIT_DIRTY_FILES" \
    GPU_INVENTORY="$GPU_INVENTORY" \
    MURC_TRANSFER_MANIFEST="$MURC_TRANSFER_MANIFEST" \
    TRANSFER_MANIFEST_SHA256="$TRANSFER_MANIFEST_SHA256" \
    python - <<'PY'
import json, os, platform, socket
from datetime import datetime, timezone

started = int(os.environ["JOB_STARTED_EPOCH"])
finished = int(os.environ["JOB_FINISHED_EPOCH"])
record = {
    "schema": "mur-ligase-md-hx2-job-record/1",
    "stage": "gpu_throughput",
    "status": os.environ["STAGE_STATUS"],
    "recorded_utc": datetime.now(timezone.utc).isoformat(),
    "scheduler": {
        "system": "slurm",
        "job_id": os.environ["JOB_ID"],
        "job_name": os.environ.get("SLURM_JOB_NAME"),
        "partition": os.environ.get("SLURM_JOB_PARTITION"),
        "node_list": os.environ.get("SLURM_JOB_NODELIST"),
        "requested_cpus_per_task": os.environ.get("SLURM_CPUS_PER_TASK"),
        "requested_memory_per_node": os.environ.get("SLURM_MEM_PER_NODE"),
        "requested_gres": os.environ.get("SLURM_JOB_GRES"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "submit_directory": os.environ.get("SLURM_SUBMIT_DIR"),
    },
    "host": {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "gpu_inventory": os.environ["GPU_INVENTORY"],
    },
    "software": {
        "conda_prefix": os.environ["MURC_MD_ENV"],
        "conda_module": os.environ["MURC_CONDA_MODULE"],
        "python": platform.python_version(),
    },
    "git_revision": {
        "head": os.environ["GIT_HEAD"],
        "modified_or_untracked_files": int(os.environ["GIT_DIRTY_FILES"]),
        "note": (
            "A commit hash alone does not identify modified working code; the "
            "count above is how many files differ from it."
        ),
    },
    "inputs": {
        "system_dir": os.environ["MURC_SYSTEM_DIR"],
        "platform_requested": os.environ["MURC_PLATFORM"],
        "transfer_manifest": os.environ["MURC_TRANSFER_MANIFEST"],
        "transfer_manifest_sha256": os.environ["TRANSFER_MANIFEST_SHA256"],
    },
    "elapsed": {
        "job_started_utc": os.environ["JOB_STARTED_UTC"],
        "job_seconds_including_setup": finished - started,
    },
}
path = os.path.join(os.environ["OUT_DIR"], "slurm_job_record.json")
with open(path, "w") as handle:
    handle.write(json.dumps(record, indent=2) + "\n")
print(f"Job record: {path}")
PY
}
trap 'write_job_record "failed"' ERR

# ---- step 1: verify the Epicac transfer manifest ----------------------------
# The manifest Epicac wrote, covering all 17 transferred files, checked from
# the repository root because its paths are repository-relative. This is the
# first thing done, before any expensive computation, and it is required: the
# job stops here if any listed file differs.
#
# It supplements the per-stage checks that follow rather than replacing them.
# This one establishes that the transfer as a whole arrived intact, including
# timed_blocks.dcd, which no internal manifest digests. Those establish that
# each file matches the record the stage that wrote it keeps. Neither
# manifest is regenerated or modified by this job.
echo "--- transfer manifest verification ---"
echo "manifest ${MURC_TRANSFER_MANIFEST}"
echo "digest   ${TRANSFER_MANIFEST_SHA256}"
sha256sum -c "$MURC_TRANSFER_MANIFEST" | tee "$OUT_DIR/transfer_manifest_check.txt"
echo

# ---- step 2: verify the transferred inputs against their own manifest -------
echo "--- input verification ---"
python python/verify_benchmark_inputs.py \
    --directory "$MURC_SYSTEM_DIR" \
    --manifest preparation_manifest.json \
    --require system.xml \
    --require system_solvated.pdb \
    --allow-absent \
    --record "$OUT_DIR/input_verification.json"
echo

# ---- step 3: a short smoke test on the GPU this allocation was given --------
# Argon, a few hundred steps, seconds. It establishes that a context can be
# created on the requested platform and this device before minutes are spent
# deserialising a 61,593-atom system. It never substitutes another platform.
echo "--- platform smoke test ---"
python python/check_openmm_platform.py \
    --platform "$MURC_PLATFORM" \
    --precision mixed \
    --device-index 0 \
    --record "$OUT_DIR/platform_smoke_test.json"
echo

if [[ -n "$MURC_REQUIRE_DEVICE" ]]; then
    DEVICE_NAME=$(python -c '
import json, sys
record = json.load(open(sys.argv[1]))
print(record["platform"]["properties"].get("DeviceName") or "")
' "$OUT_DIR/platform_smoke_test.json")
    # Upper-cased with tr rather than ${var^^}, which needs bash 4.
    DEVICE_UPPER=$(printf '%s' "$DEVICE_NAME" | tr '[:lower:]' '[:upper:]')
    REQUIRE_UPPER=$(printf '%s' "$MURC_REQUIRE_DEVICE" | tr '[:lower:]' '[:upper:]')
    if [[ "$DEVICE_UPPER" != *"$REQUIRE_UPPER"* ]]; then
        echo "error: the allocated device reports '${DEVICE_NAME}', which does" >&2
        echo "not contain '${MURC_REQUIRE_DEVICE}'. Refusing to benchmark: the" >&2
        echo "comparison with Epicac names a specific GPU. Re-submit with the" >&2
        echo "right --gres, or set MURC_REQUIRE_DEVICE= to measure this one" >&2
        echo "deliberately." >&2
        exit 2
    fi
    echo "device confirmed: ${DEVICE_NAME}"
    echo
fi

# ---- step 4: the throughput benchmark ---------------------------------------
# Settings are those recorded for the Epicac measurement, so the two runs
# differ in machine and platform only. The stage's own wall-clock limit is set
# below the Slurm limit so that the stage stops itself and writes a result,
# rather than being killed with nothing recorded. 250 ps at the Epicac rate of
# 51.68 ns/day is about seven minutes; 20 minutes is ample for a faster card
# and still leaves ten minutes of the allocation for setup and records.
echo "--- throughput benchmark ---"
BENCHMARK_STARTED=$(date +%s)
set +e
python python/benchmark_md_throughput.py \
    --system-dir "$MURC_SYSTEM_DIR" \
    --out-dir    "$OUT_DIR/throughput" \
    --platform "$MURC_PLATFORM" --precision mixed --device-index 0 \
    --timestep-femtoseconds 2.0 \
    --temperature-kelvin 300 --pressure-bar 1.0 \
    --warm-up-picoseconds 50 \
    --block-picoseconds 100 --blocks 2 \
    --chunk-picoseconds 10 \
    --trajectory-interval-picoseconds 10 \
    --wall-clock-limit-seconds 1200 \
    --seed 20261218
BENCHMARK_STATUS=$?
set -e
BENCHMARK_SECONDS=$(( $(date +%s) - BENCHMARK_STARTED ))
echo
echo "benchmark exit status ${BENCHMARK_STATUS} after ${BENCHMARK_SECONDS} s"

trap - ERR
if [[ "$BENCHMARK_STATUS" -eq 0 ]]; then
    write_job_record "completed"
else
    write_job_record "benchmark_exit_${BENCHMARK_STATUS}"
fi

echo
echo "=== finished in $(( $(date +%s) - JOB_STARTED_EPOCH )) s =================="
echo "Outputs under ${MURC_REPO}/${OUT_DIR}"
exit "$BENCHMARK_STATUS"
