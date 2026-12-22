#!/usr/bin/env bash
#SBATCH --job-name=murc-md-mmgbsa
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=runs/slurm/%x-%j.out
#SBATCH --error=runs/slurm/%x-%j.err
#
# Stage 3b of the MurC-peptide benchmark, on HX2: serial single-core CPU
# MM/GBSA processing cost over the Epicac trajectory, reusing the validated
# AMBER topologies.
#
#   mkdir -p runs/slurm
#   sbatch scripts/hx2_cpu_mmgbsa_benchmark.sbatch
#
# Independent of the GPU job: it reuses the trajectory Epicac already measured
# and waits for nothing. Submit both at once.
#
# The partition name above is this repository's assumption, not a verified
# fact about HX2. Confirm with `sinfo -o '%P %c %m %l'` and override on the
# command line, which beats the directive in this file:
#
#   sbatch --partition=<name> scripts/hx2_cpu_mmgbsa_benchmark.sbatch
#
# Wall time. Epicac measured 388.92 s for 5 snapshots and 1313.11 s for 20,
# so 1,702 s of energy evaluation, plus trajectory processing. The two hours
# requested is about four times that, which covers a slower core without being
# an open-ended request. --run-timeout-seconds is set to 3,000 s so that the
# stage stops a run itself, and writes a record, before Slurm kills the job:
# preflight + processing + 3,000 + 3,000 stays inside two hours.
#
# No molecular dynamics is run, no topology is exported, and no scientific
# setting is changed. igb=2, mbondi2 radii and saltcon=0.15 M come from the
# topology manifest and the stage's own defaults, and entropy and per-residue
# decomposition stay excluded.
#
# Environment overrides, all optional:
#   MURC_REPO           repository root (default $HOME/murc-md-throughput-pilot-hx2)
#   MURC_MD_ENV         Conda prefix    (default $HOME/murc-md-hx2)
#   MURC_CONDA_MODULE   module to load  (default Miniforge3/26.7.2-0)
#   MURC_TOPOLOGY_DIR   default runs/mmgbsa_topologies_20261220_retry4
#   MURC_THROUGHPUT_DIR default runs/md_throughput_spec_0106_20261218_opencl
#   MURC_TRANSFER_MANIFEST  Epicac SHA256SUMS
#                       (default $HOME/murc-md-hx2-env-20261221/benchmark_inputs/SHA256SUMS)

set -euo pipefail

JOB_STARTED_EPOCH=$(date +%s)
JOB_STARTED_UTC=$(date -u +%Y-%m-%dT%H:%M:%SZ)

MURC_REPO="${MURC_REPO:-$HOME/murc-md-throughput-pilot-hx2}"
MURC_MD_ENV="${MURC_MD_ENV:-$HOME/murc-md-hx2}"
MURC_CONDA_MODULE="${MURC_CONDA_MODULE:-Miniforge3/26.7.2-0}"
MURC_TOPOLOGY_DIR="${MURC_TOPOLOGY_DIR:-runs/mmgbsa_topologies_20261220_retry4}"
MURC_THROUGHPUT_DIR="${MURC_THROUGHPUT_DIR:-runs/md_throughput_spec_0106_20261218_opencl}"
MURC_TRANSFER_MANIFEST="${MURC_TRANSFER_MANIFEST:-$HOME/murc-md-hx2-env-20261221/benchmark_inputs/SHA256SUMS}"

# The digest of the one recorded MD benchmark this cost measurement is bound
# to. The trajectory file carries no provenance of its own, so this is what
# establishes that the frames and the record describing them are one
# measurement. It is the Epicac OpenCL run's throughput_result.json.
THROUGHPUT_RESULT_SHA256=070faa420d686c73635f14333a99d0f2a25f261a9a86c60d3b58804858d67861

JOB_ID="${SLURM_JOB_ID:-nojob$(date +%Y%m%d%H%M%S)}"

cd "$MURC_REPO"

for required_dir in "$MURC_TOPOLOGY_DIR" "$MURC_THROUGHPUT_DIR"; do
    if [[ ! -d "$required_dir" ]]; then
        echo "error: input directory not found: $MURC_REPO/$required_dir" >&2
        echo "This stage reuses transferred inputs; it exports nothing." >&2
        exit 2
    fi
done

OUT_DIR="runs/hx2_cpu_mmgbsa_${JOB_ID}"
if [[ -e "$OUT_DIR" ]]; then
    echo "error: $OUT_DIR already exists; refusing to write into it." >&2
    exit 2
fi
mkdir -p "$OUT_DIR"

echo "=== MurC-peptide MM/GBSA cost benchmark, HX2 ================="
echo "job            ${JOB_ID} on $(hostname)"
echo "started        ${JOB_STARTED_UTC}"
echo "repository     ${MURC_REPO}"
echo "environment    ${MURC_MD_ENV}"
echo "topologies     ${MURC_TOPOLOGY_DIR}"
echo "trajectory     ${MURC_THROUGHPUT_DIR}"
echo "output         ${OUT_DIR}"
echo

# ---- environment ------------------------------------------------------------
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

# Serial means serial. The stage sets these in each child's environment
# already; they are set here too so that nothing earlier in the job, and no
# library loaded before the stage runs, takes more than one core.
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""

echo "--- software ---"
echo "python         $(python -c 'import sys; print(sys.version.split()[0])')"
echo "cpptraj        $(command -v cpptraj || echo 'NOT FOUND')"
echo "MMPBSA.py      $(command -v MMPBSA.py || echo 'NOT FOUND')"
echo "conda prefix   ${CONDA_PREFIX}"
echo

echo "--- hardware and allocation ---"
echo "cpus allocated ${SLURM_CPUS_PER_TASK:-unset}"
echo "memory         ${SLURM_MEM_PER_NODE:-unset} MB"
grep -m1 'model name' /proc/cpuinfo 2>/dev/null || echo "cpu model unavailable"
echo

GIT_HEAD=$(git -C "$MURC_REPO" rev-parse HEAD 2>/dev/null || echo unknown)
GIT_DIRTY_FILES=$(git -C "$MURC_REPO" status --porcelain 2>/dev/null | wc -l | tr -d ' ')
CPU_MODEL=$(grep -m1 'model name' /proc/cpuinfo 2>/dev/null | cut -d: -f2- | sed 's/^ *//' || echo unavailable)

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
    MURC_TOPOLOGY_DIR="$MURC_TOPOLOGY_DIR" \
    MURC_THROUGHPUT_DIR="$MURC_THROUGHPUT_DIR" \
    THROUGHPUT_RESULT_SHA256="$THROUGHPUT_RESULT_SHA256" \
    MURC_MD_ENV="$MURC_MD_ENV" \
    MURC_CONDA_MODULE="$MURC_CONDA_MODULE" \
    GIT_HEAD="$GIT_HEAD" \
    GIT_DIRTY_FILES="$GIT_DIRTY_FILES" \
    CPU_MODEL="$CPU_MODEL" \
    MURC_TRANSFER_MANIFEST="$MURC_TRANSFER_MANIFEST" \
    TRANSFER_MANIFEST_SHA256="$TRANSFER_MANIFEST_SHA256" \
    python - <<'PY'
import json, os, platform, socket
from datetime import datetime, timezone

started = int(os.environ["JOB_STARTED_EPOCH"])
finished = int(os.environ["JOB_FINISHED_EPOCH"])
record = {
    "schema": "mur-ligase-md-hx2-job-record/1",
    "stage": "cpu_mmgbsa_cost",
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
        "submit_directory": os.environ.get("SLURM_SUBMIT_DIR"),
    },
    "host": {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "cpu_model": os.environ["CPU_MODEL"],
        "cpus_visible_to_process": len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity") else None,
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
        "topology_dir": os.environ["MURC_TOPOLOGY_DIR"],
        "throughput_dir": os.environ["MURC_THROUGHPUT_DIR"],
        "throughput_result_sha256_required": os.environ[
            "THROUGHPUT_RESULT_SHA256"
        ],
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
# each file matches the record the stage that wrote it keeps, and that the
# topology manifest records a passed validation. Neither manifest is
# regenerated or modified by this job.
echo "--- transfer manifest verification ---"
echo "manifest ${MURC_TRANSFER_MANIFEST}"
echo "digest   ${TRANSFER_MANIFEST_SHA256}"
sha256sum -c "$MURC_TRANSFER_MANIFEST" | tee "$OUT_DIR/transfer_manifest_check.txt"
echo

# ---- step 2: verify the transferred inputs ----------------------------------
# The topologies carry a manifest that digests every file it wrote, and the
# manifest must record a passed validation: timing a calculation on topologies
# whose conversion could not be validated would produce a duration for a
# calculation nobody should run.
echo "--- topology verification ---"
python python/verify_benchmark_inputs.py \
    --directory "$MURC_TOPOLOGY_DIR" \
    --manifest topology_manifest.json \
    --require-validated \
    --require complex_solvated.prmtop \
    --require complex_dry.prmtop \
    --require receptor_dry.prmtop \
    --require peptide_dry.prmtop \
    --require complex_dry.pdb \
    --allow-absent \
    --record "$OUT_DIR/topology_verification.json"
echo

# The throughput directory has no manifest of its own. The result JSON's
# digest is the binding, and is checked here as well as inside the stage.
echo "--- trajectory verification ---"
python python/verify_benchmark_inputs.py \
    --directory "$MURC_THROUGHPUT_DIR" \
    --require timed_blocks.dcd \
    --expect "throughput_result.json=${THROUGHPUT_RESULT_SHA256}" \
    --record "$OUT_DIR/trajectory_verification.json"
echo

# ---- step 3: the input-file parser preflight --------------------------------
# Seconds. MMPBSA.py validates its input file before it opens a topology and
# stops at the first unknown key, so a key this version does not accept costs
# a whole run to discover. This puts the generated input file to the installed
# MMPBSA.py with no trajectory, and on rejection names every key it refuses in
# one pass. It processes no trajectory and evaluates no energy.
echo "--- MM/GBSA input preflight ---"
python python/benchmark_mmgbsa_cost.py \
    --topology-dir   "$MURC_TOPOLOGY_DIR" \
    --throughput-dir "$MURC_THROUGHPUT_DIR" \
    --out-dir        "$OUT_DIR/preflight" \
    --expected-throughput-result-sha256 "$THROUGHPUT_RESULT_SHA256" \
    --snapshot-counts 5 20 \
    --preflight-only
echo

# ---- step 4: the timed benchmark --------------------------------------------
echo "--- MM/GBSA cost benchmark ---"
BENCHMARK_STARTED=$(date +%s)
set +e
python python/benchmark_mmgbsa_cost.py \
    --topology-dir   "$MURC_TOPOLOGY_DIR" \
    --throughput-dir "$MURC_THROUGHPUT_DIR" \
    --out-dir        "$OUT_DIR/cost" \
    --expected-throughput-result-sha256 "$THROUGHPUT_RESULT_SHA256" \
    --snapshot-counts 5 20 \
    --projection-counts 50 100 500 \
    --processed-trajectory-format dcd \
    --run-timeout-seconds 3000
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
