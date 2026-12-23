# Repeating the MurC-peptide benchmarks on HX2

Task 01F.3. Two short, independent Slurm jobs that repeat on HX2 the two cost
measurements already made on Epicac, reusing the same prepared system, the
same validated AMBER topologies and the same trajectory. Nothing is prepared
again, no topology is exported again, no production MD is run, and no
scientific setting is changed.

| Stage | Script | Resource |
| --- | --- | --- |
| 2. GPU throughput | `scripts/hx2_gpu_throughput_benchmark.sbatch` | HX2 `gpu`, one H200 |
| 3b. CPU MM/GBSA cost | `scripts/hx2_cpu_mmgbsa_benchmark.sbatch` | HX2 `small`, one core |

The two are independent. The CPU job reuses the Epicac trajectory and waits
for nothing, so both are submitted at once and neither carries a
`--dependency`.

## The Epicac baseline being repeated

Measured on Epicac, RTX A6000:

| Quantity | Value |
| --- | --- |
| OpenMM throughput, OpenCL, mixed precision | 51.68 ns/day |
| MM/GBSA, 5 snapshots | 388.92 s |
| MM/GBSA, 20 snapshots | 1,313.11 s |
| MM/GBSA marginal cost | 61.61 s per snapshot |
| Validated AMBER topology preparation | 323.52 s |

The HX2 environment is a separate Conda prefix at `$HOME/murc-md-hx2`, built
from Epicac's explicit package manifest under Miniforge3/26.7.2-0, with
OpenMM 8.6.1, ParmEd 4.3.1, MMPBSA.py 14.0 and cpptraj 7.6.2 verified. The
HX2 repository is `$HOME/murc-md-throughput-pilot-hx2`, and all 17 transferred
input and result files passed SHA-256 verification. Both facts are the user's
report; nothing here was run on HX2.

## Input portability: audited, and no relocation implemented

Every manifest this project writes records the **absolute path** each output
had on the machine that wrote it — `"path": "/…/runs/…/complex_dry.prmtop"`
in the topology manifest, `"system_xml": "/…/system.xml"` in the preparation
manifest. After a transfer, those strings do not resolve.

They are never read. Each stage builds its file paths by joining a fixed file
name onto the directory given on its command line, and then checks the digest
the manifest records for it:

- `benchmark_md_throughput.load_prepared_system` → `system_dir / "system.xml"`,
  `system_dir / "system_solvated.pdb"`.
- `benchmark_mmgbsa_cost.load_topologies` → `topology_dir / "<role>.prmtop"`,
  `topology_dir / "complex_dry.pdb"`.
- `benchmark_mmgbsa_cost.load_trajectory` → `throughput_dir /
  "throughput_result.json"`, `throughput_dir / "timed_blocks.dcd"`.

So no relocation handling was implemented. Rewriting a recorded path would
alter a record of what happened on Epicac, and nothing would read the
rewritten value. The manifests are unchanged, and so is every digest check.

What was added instead is a verification step that makes the claim
observable, `python/verify_benchmark_inputs.py`, run by both scripts before
anything expensive starts. It locates each described file by name beneath the
directory given on the command line, re-derives its digest, and requires it to
match. It then *reports* how many recorded paths failed to resolve on this
machine — on HX2 that will be all of them — without treating any of them as a
fault. A recorded path that does not resolve after a transfer is expected. A
file absent from the named directory, or whose digest differs, is not, and
fails the job.

### The Epicac transfer manifest comes first

Before any of that, and before any expensive computation, both jobs verify the
manifest Epicac itself wrote:

```bash
sha256sum -c "$MURC_TRANSFER_MANIFEST"
```

Default location `$HOME/murc-md-hx2-env-20261221/benchmark_inputs/SHA256SUMS`,
overridable with `MURC_TRANSFER_MANIFEST`. Its paths are repository-relative,
so it is checked from the repository root, which both scripts have already
`cd`-ed to. It is required: the check is piped into `tee` under
`set -o pipefail`, so a single altered or absent file stops the job, and the
error trap is installed beforehand so a failure still writes a job record.
The manifest's own digest is read with `sha256sum` and recorded in that job
record, so it names *which* manifest the inputs were checked against rather
than only that some manifest verified.

This supplements the per-stage checks rather than replacing them, and the two
answer different questions. The transfer manifest establishes that the
transfer as a whole arrived intact — all 17 files, `timed_blocks.dcd`
included, which no internal manifest digests in advance. The per-stage checks
establish that each file matches the record the stage that wrote it keeps, and
that the topology manifest records a passed validation. Neither manifest is
regenerated or modified: both are read, never written.

Two details the audit forced:

- **A transfer may be a subset.** The preparation manifest records four files
  of which the throughput stage reads two; the topology manifest records a
  reference `.inpcrd` that MM/GBSA never opens. `--allow-absent` tolerates an
  output that was not transferred, while `--require` names the files that must
  be there. A file that *is* present is always verified, whatever
  `--allow-absent` says.
- **The trajectory carries no digest in advance.** `timed_blocks.dcd` is
  digested by the stage that consumes it, not recorded beforehand, so it is
  checked for presence only by the per-stage verifier, and
  `throughput_result.json` is checked against the digest given on the command
  line. The Epicac transfer manifest covers the trajectory itself, which is
  why it is checked first. That digest,
  `070faa420d686c73635f14333a99d0f2a25f261a9a86c60d3b58804858d67861`, is what
  binds the cost measurement to one recorded MD run.

## The GPU job

```
#SBATCH --partition=gpu     --gres=gpu:1
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=16G
#SBATCH --time=00:30:00
```

Four cores and 16 GB are modest on purpose: the work is on the device, and the
host side is deserialising a 61,593-atom system and writing a 20-frame DCD.
Thirty minutes is the requested limit; 250 ps at the Epicac rate of
51.68 ns/day is about seven minutes, so a faster card has ample margin and the
rest of the allocation covers setup, the smoke test and the records.

The stage's own limit is set to **1,200 s**, below the Slurm limit. A stage
that stops itself writes a result reporting what was completed; a stage Slurm
kills writes nothing.

### The smoke test, and no fallback

`python/check_openmm_platform.py` runs inside the allocation, immediately
before the benchmark. It builds 512 Lennard-Jones argon atoms in a periodic
box, integrates 500 steps, and reports the platform and device that did the
work. It takes seconds, where discovering the same fault through the benchmark
costs minutes of deserialisation and minimisation first — and, on a scheduler,
the whole allocation.

The requested platform is required **by name**, from OpenMM's own registry.
If CUDA is not registered the check fails, naming the platforms that are and
any plugin load failures, and never selects another one. It then checks that
the context it created reports the requested platform, because a registered
platform is not thereby one a context could be built on. A benchmark that
quietly fell back to OpenCL or the CPU would still produce a throughput
figure, and that figure would be for a different stack.

The script then reads `DeviceName` out of the smoke-test record and refuses to
continue unless it contains `H200`, because the comparison with Epicac names a
specific GPU. Set `MURC_REQUIRE_DEVICE=` to an empty string to measure
whatever the partition allocated, deliberately.

A pass establishes that a context can be created on this platform and device
and integrates without a nonfinite energy. It is not a numerical validation,
and its step rate says nothing about the benchmark system's: argon with a
short cutoff is not a solvated protein.

### Checking the OpenMM API before the queue

HX2 GPU job 2001794 failed six seconds in, before any CUDA context was
created, on `unit.nanometre`: a British spelling of a unit OpenMM calls
`nanometer`. It is a valid Python expression, it parses, and it raises
`AttributeError` only when it is evaluated — which, for the smoke test, first
happened inside a GPU allocation.

Two things were changed in response. The spelling was corrected, and the smoke
test's system construction was moved into `build_argon_system` and
`build_integrator`, which take no platform and need no device. Every unit
attribute and every force API call the smoke test makes on an OpenMM object
now happens inside those two functions.

`python/check_openmm_api.py` calls them. It imports OpenMM, checks that every
name in `REQUIRED_UNIT_ATTRIBUTES`, `REQUIRED_OPENMM_ATTRIBUTES` and
`REQUIRED_OPENMM_MEMBERS` exists in the installed OpenMM, reports each
individually rather than stopping at the first, and then builds the argon
system and the integrator through the shipped code. Run it on a login node in
an activated environment and it takes a second:

```bash
python python/check_openmm_api.py --context-platform Reference
```

`--context-platform Reference` additionally creates a context and integrates
twenty steps on a platform that needs no allocated device, which covers
`Context`, `setPositions` and `getState`. No throughput figure should be read
from it: wrong platform, argon, twenty steps. It is not the GPU smoke test and
replaces nothing; it says nothing about whether CUDA can bind to an H200,
which only the GPU job's own smoke test answers, and which it still answers by
refusing rather than substituting.

The context property names `Precision` and `DeviceIndex` are the same class of
run-time-only spelling — OpenMM 7 renamed them from `CudaPrecision` and
`CudaDeviceIndex`, and an unrecognised property name makes `Context`
construction raise. They are now declared as `DEVICE_PROPERTY_NAMES`, and the
compatibility check verifies them against the platform's own property names if
the platform is registered where it runs. A login node with no GPU driver
registers no CUDA platform; that is reported, not failed, because it says
nothing about the compute node.

Nothing in the GPU job changed: the same CUDA requirement, the same H200
verification, the same settings, the same provenance checks, the same
scientific validation.

### Settings

Those already recorded in `throughput_benchmark.md`, so the two runs differ in
machine and platform only: 2 fs timestep, 300 K, 1 bar, mixed precision, 50 ps
warm-up, two 100 ps timed blocks in 10 ps chunks, trajectory written every
10 ps, seed 20261218.

## The CPU job

```
#SBATCH --partition=small
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=1 --mem=8G
#SBATCH --time=02:00:00
```

One core, because the measurement is of serial `MMPBSA.py`, not of
`MMPBSA.py.MPI`. The four thread-count variables are exported as 1 in the job
as well as in each child's environment, and `CUDA_VISIBLE_DEVICES` is emptied
so nothing reaches for a GPU.

**Wall time.** Epicac measured 388.92 s and 1,313.11 s, so 1,702 s of energy
evaluation plus trajectory processing — about half an hour. Two hours is
roughly four times that, which covers a slower core without being an
open-ended request. `--run-timeout-seconds` is set to **3,000 s** so the stage
stops a run itself and writes a record: preflight (seconds) plus processing
plus 3,000 plus 3,000 stays inside two hours.

If the job is killed at two hours, the HX2 core is more than about four times
slower than Epicac's, which is itself the finding; re-submit with a longer
`--time` and a matching `--run-timeout-seconds`, keeping the stage's limit
below the scheduler's.

### The preflight runs first

MMPBSA.py validates its input file before it opens a topology and stops at the
first unknown key, so a key this version does not accept costs a whole run to
discover. The job runs `--preflight-only` into its own subdirectory first:
seconds, no trajectory processed, no energy evaluated, and on a rejection it
names every key the installed parser refuses in one pass. This matters more on
HX2 than on Epicac, because the HX2 environment is a separate build.

### Settings

`igb=2` with mbondi2 radii, `saltcon=0.15` M, the existing nonpolar settings,
entropy and per-residue decomposition excluded, 5 and 20 snapshots timed,
50/100/500 projected, DCD as the processed trajectory format. The GB model
comes from the topology manifest, not from the script, so the HX2 run uses the
model the topologies were exported for.

## What each job records

The stage result JSONs already record software versions, hardware, the Git
revision, stage timings and every input digest. Each job adds
`slurm_job_record.json`, holding what only the scheduler knows:

- job id, name, partition, node list, requested cores, requested memory,
  requested GRES, and `CUDA_VISIBLE_DEVICES`;
- hostname, platform string, CPU model or GPU inventory from `nvidia-smi`;
- the Conda prefix and module the job activated;
- the Epicac transfer manifest's path and its own SHA-256 digest;
- `HEAD` and the number of files differing from it — a commit hash alone does
  not identify modified working code;
- the elapsed seconds of the whole job, setup included, beside the stage's own
  timings.

It is written whether the stage succeeds or fails, with a `status` field
saying which, so a failed allocation leaves a record rather than only a log.

Outputs go to `runs/hx2_gpu_throughput_<jobid>/` and
`runs/hx2_cpu_mmgbsa_<jobid>/`. Naming them after the job id makes a collision
impossible and ties the outputs to the scheduler's own accounting. Everything
under `runs/` is Git-ignored and is not backed up.

## Submission and monitoring

Run these yourself on the HX2 login node. Nothing here was executed.

**Once, before the first submission.** Confirm the partition, GRES and module
names, which this repository has assumed and not verified:

```bash
cd ~/murc-md-throughput-pilot-hx2
sinfo -o '%P %c %m %G %l'          # partitions, cores, memory, GRES, time limit
module avail Miniforge             # the Conda module's exact name
mkdir -p runs/slurm                # Slurm writes the job logs here

# The Epicac transfer manifest both jobs check first. If it is not here, set
# MURC_TRANSFER_MANIFEST to where it is.
ls -l "$HOME/murc-md-hx2-env-20261221/benchmark_inputs/SHA256SUMS"
```

**Check the environment and run the portable tests on the login node.** Cheap,
and it catches a bad transfer before any queue time:

```bash
module load Miniforge3/26.7.2-0
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$HOME/murc-md-hx2"

python -m unittest discover -s tests -t tests -p 'test_hx2*.py' -v
python -m unittest discover -s tests -t tests -p 'test_mmgbsa*.py'

# The OpenMM API the GPU smoke test uses. Seconds, and no GPU.
python python/check_openmm_api.py --context-platform Reference

# The same transfer check the jobs make, from the repository root.
sha256sum -c "$HOME/murc-md-hx2-env-20261221/benchmark_inputs/SHA256SUMS"

python python/verify_benchmark_inputs.py \
    --directory runs/mmgbsa_topologies_20261220_retry4 \
    --manifest topology_manifest.json \
    --require-validated \
    --require complex_solvated.prmtop --require complex_dry.prmtop \
    --require receptor_dry.prmtop --require peptide_dry.prmtop \
    --require complex_dry.pdb \
    --allow-absent
```

**Submit both, in either order.**

```bash
sbatch scripts/hx2_gpu_throughput_benchmark.sbatch
sbatch scripts/hx2_cpu_mmgbsa_benchmark.sbatch
```

If `sinfo` gave different names, override on the command line, which beats the
directives in the files:

```bash
sbatch --partition=<gpu-partition> --gres=gpu:h200:1 \
    scripts/hx2_gpu_throughput_benchmark.sbatch
sbatch --partition=<cpu-partition> \
    scripts/hx2_cpu_mmgbsa_benchmark.sbatch
```

**Monitor.**

```bash
squeue -u "$USER" -o '%.10i %.14j %.10P %.8T %.10M %.10l %.6D %R'
tail -f runs/slurm/murc-md-gpu-<jobid>.out
tail -f runs/slurm/murc-md-mmgbsa-<jobid>.out
```

**Afterwards**, for the resources actually consumed, which the job record does
not hold:

```bash
sacct -j <jobid> --format=JobID,JobName,Partition,AllocCPUS,ReqTRES,Elapsed,MaxRSS,State,ExitCode
```

**Read the results.**

```bash
cat runs/hx2_gpu_throughput_<jobid>/throughput/throughput_summary.txt
cat runs/hx2_gpu_throughput_<jobid>/platform_smoke_test.json
cat runs/hx2_gpu_throughput_<jobid>/transfer_manifest_check.txt
cat runs/hx2_cpu_mmgbsa_<jobid>/cost/mmgbsa_cost_summary.txt
cat runs/hx2_cpu_mmgbsa_<jobid>/slurm_job_record.json
```

## Limitations

**The GPU comparison is not a GPU comparison.** Epicac measured an RTX A6000
through **OpenCL**; HX2 will measure an H200 through **CUDA**. The ratio
between the two numbers is the ratio between two complete stacks — card,
driver, platform, OpenMM build, and the host doing the barostat's work — not
between two pieces of silicon. OpenMM's CUDA platform is generally faster than
its OpenCL platform on the same NVIDIA card, so some unknown part of any
speed-up belongs to the platform rather than the device. Separating the two
would need the A6000 measured through CUDA, or the H200 through OpenCL, and
neither is in this task.

**The CPU comparison is a comparison of one core each**, on two machines whose
core clocks, cache and memory bandwidth differ and are not controlled for. A
compute node's core is often slower than a workstation's. The record holds the
CPU model so the comparison can at least be described.

**Contention is not controlled.** Epicac is a shared workstation and its
figures may include contention. A scheduler allocation is usually exclusive
for what it allocates, but a shared node's memory bandwidth is not. The job
records what was allocated; they cannot record what else was running.

**Neither figure is scientific.** Both measure processing time. The trajectory
is 200 ps of unequilibrated dynamics sampled every 10 ps, of a system
containing neither the nucleotide nor the catalytic metals, and the MM/GBSA
stage deliberately parses no energy from it.

**A smoke-test pass is operational.** It says a context was created and
integrated. It is not a numerical check on the platform, and no throughput
should be read from it.

**Unverified on HX2.** The partition names `gpu` and `small`, the GRES
spelling `gpu:1`, the module name `Miniforge3/26.7.2-0` and the availability
of `module`, `nvidia-smi`, `git`, `sha256sum` and `/proc/cpuinfo` on the
compute nodes are
this repository's assumptions from the task description. Each is checked or
guarded at run time and named in an error rather than worked around, but
`sinfo` and `module avail` are what settle them, and nothing in this task was
run on HX2.

## Tests

`tests/test_hx2_benchmark_scripts.py`, 89 tests, runs anywhere:
`verify_benchmark_inputs` is standard library alone, and
`check_openmm_platform` defers its OpenMM import so the platform refusal can
be exercised against a stub registry on a machine with no MD environment.

- Portability: a manifest whose every recorded path belongs to another machine
  still verifies, provided the files are present under the directory named on
  the command line. This is the audit's conclusion made into a check that
  fails if the conclusion stops being true.
- Both manifest shapes, nested and flat, and the entries that carry no digest
  and must not be reported as undigested outputs.
- A file altered after export fails; an absent required file fails; tolerating
  absence does not tolerate a wrong digest; an unvalidated topology manifest
  fails when validation is required.
- The CLI in a real subprocess from a different working directory, with a
  relative `--directory`.
- Platform selection: an unregistered platform is refused, the refusal names
  the platforms that do exist and any plugin load failures, and the stub
  raises if a name lookup happens for an unregistered platform, so a fallback
  would surface as an error rather than as the expected refusal.
- The argon box: lattice determinism, no coincident points, and a cutoff
  within half the periodic edge, which OpenMM requires.
- The OpenMM API surface. Every `unit.<name>` and `openmm.<name>` the two
  check scripts evaluate is pulled out of the source with `ast` and compared
  with the declared surface, in both directions: a name used but not declared
  fails, and a name declared but unused fails, because a declaration that has
  drifted from the code would let the suite pass while the real spelling went
  unchecked. A separate scan parses every module under `python/` and fails any
  `unit.<name>` attribute with a British spelling. The scan is over parsed
  attribute accesses, not over the text, so the docstrings that name
  `unit.nanometre` while explaining this failure do not trip it. Where OpenMM
  is importable — on HX2, not here — each declared name is checked against
  OpenMM itself, which is the authority; that test is skipped on the Mac and
  is the one skip in this file.
- The transfer manifest check: that it is configurable with the documented
  default, runs before the per-stage verification and before every expensive
  step, is not softened with `|| true`, refuses an absent manifest, records
  the manifest's digest, and sits after the error trap so a mismatch still
  writes a record. The scripts' own `sha256sum -c` line is extracted from the
  script text and run against a fixture repository root: it passes on an
  intact transfer and fails both on an altered file and on an absent one,
  which through the pipe into `tee` also establishes that `pipefail` is doing
  its job.
- The scripts themselves: that they parse under `bash -n`, stop on an error,
  activate and then *verify* the isolated prefix, verify input checksums, use
  a job-specific fresh output directory, write a job record, run the smoke
  test before the benchmark and the preflight before the timed runs, keep each
  recorded MD and MM/GBSA setting, hold the throughput digest, set each
  stage's own limit below the scheduler's, hard-code no home directory, run no
  state-changing Git command, prepare nothing and export nothing.

Mutation-checked. On the helpers: following the recorded paths instead of the
file names fails 9 tests; falling back to the first registered platform breaks
5 (four failures and one error, the error being the stub refusing a name
lookup for an unregistered platform); tolerating a digest mismatch alongside a
tolerated absence fails 1; restoring `unit.nanometre`, the spelling that
failed job 2001794, fails 3. On the scripts: dropping `--require-validated`
fails 1; softening the transfer manifest check with `|| true` fails 3;
removing that check breaks 8; dropping the manifest's digest from the job
record fails 1; hard-coding the manifest's location fails 1.

Full Mac suite: 1,349 tests, `OK (skipped=183)`, up from 1,336. Not run:
anything needing OpenMM, AmberTools, a GPU or a scheduler, so
`check_openmm_platform.smoke_test` itself and both scripts end to end are
unverified until HX2 runs them. The spelling that failed job 2001794 is the
reminder of what that means: a test suite that cannot import OpenMM cannot
confirm an OpenMM name, which is why `check_openmm_api.py` exists and why it
is worth running on the login node before the next submission.
