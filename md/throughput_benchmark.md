# MurC–peptide OpenMM throughput benchmark

This measures the computational cost of simulating **one** solvated
MurC–peptide complex on Epicac. It is a feasibility measurement, not a
production simulation, not an equilibration, and not an assessment of binding.

Two executable stages, plus a post-processing stage that is designed here and
implemented separately:

| Stage | Script | Runs where |
| --- | --- | --- |
| 1. System preparation | `python/prepare_md_peptide_system.py` | Epicac, `murc-md` |
| 2. Throughput measurement | `python/benchmark_md_throughput.py` | Epicac, `murc-md`, GPU |
| 3a. AMBER topology export | `python/export_amber_topologies.py` | Epicac, `murc-md` |
| 3b. MM/GBSA cost measurement | `python/benchmark_mmgbsa_cost.py` | Epicac, `murc-md`, CPU |

Shared, dependency-light helpers live in `python/md_complex_checks.py`
(Gemmi and NumPy only) and `python/md_throughput.py` (standard library only),
so the structural checks and the throughput arithmetic can be tested without
an MD environment.

Stage 2 is additionally scripted for the HX2 cluster, as a Slurm job that
reuses this prepared system unchanged; see
[hx2_benchmarks.md](hx2_benchmarks.md), which also records why an H200 through
CUDA against an A6000 through OpenCL compares two complete stacks rather than
two GPUs.

## What this benchmark system is

MurC protein chain A and one standard linear peptide, in TIP3P water, with
sodium and chloride counter-ions.

UMA, ANP, manganese and the crystallographic waters are excluded **for this
benchmark only**. That exclusion is what makes the system parameterisable by
ff14SB alone, with no non-standard residue needing parameters chosen, which is
what a throughput measurement needs. It is not a finding that the nucleotide,
the catalytic metals or the ordered waters are unimportant. A system without
the nucleotide and without the metals is not a model of the catalytic complex,
and no energetic quantity should be read from it.

The peptide is parameterised as an ordinary polypeptide. No PDBQT atom type
and no docking partial charge from the scoring pilot is used anywhere: AutoDock
atom types are not force-field atom types, and Gasteiger charges are not ff14SB
charges.

## Stage 1 — system preparation

### Inputs, all named explicitly

Nothing is discovered by pattern and no candidate is selected from a cohort.
Every input is a command-line argument:

| Argument | What it must be |
| --- | --- |
| `--protein-structure` | The repaired MurC protein, heavy atoms, from `repair_md_protein.py` |
| `--protein-record` | The `protein_repair.json` written beside it |
| `--peptide-structure` | The placed peptide with a complete C-terminal carboxyl, in the receptor frame (`<design>_with_oxt.pdb` from `prepare_peptide_ligand.py`) |
| `--peptide-pose-record` | `<design>_pose.json` from `prepare_peptide_pose.py` |
| `--peptide-ligand-record` | `<design>_ligand.json` from `prepare_peptide_ligand.py` |
| `--frame-reference` | The receptor structure the peptide was aligned to |
| `--designed-sequence`, `--design-id` | The design's identity, checked against both records |

### Why the frame is checked rather than assumed

The peptide's coordinates are expressed in the frame of the prepared receptor
it was aligned to. The protein simulated here was repaired independently from
the deposited coordinates. Those two frames coincide only if neither route
moved anything, which is a fact about the files and not a consequence of their
provenance.

So `--frame-reference` must be the very structure the pose record names — its
SHA-256 is required to equal the digest recorded in `inputs` — and
corresponding CA atoms are then compared **under the identity transform**, with
no fitting of any kind. A fit would succeed whatever the frames were and could
not detect the error this exists to catch. The tolerance is 0.01 Å, which is
PDB's own three-decimal resolution and nothing more.

### What is checked, and what each check cannot catch

- **Components.** Every non-amino-acid residue is named. UMA, ANP, MN and HOH
  are dropped with the reason recorded; anything else stops the run rather than
  being dropped silently.
- **Protein composition.** Standard residues only, all heavy atoms present, all
  alpha carbons L, no atom name the residue template does not define. Reuses
  `peptide_geometry.inspect_peptide_residues`, so the protein and the peptide
  are judged by one implementation. It cannot catch an atom that is present,
  correctly named and implausibly placed within its own residue.
- **Numbering.** A gap in author residue numbering is refused. A gap is how an
  unresolved loop presents itself, and simulating across one means either
  rebuilding it, which invents coordinates, or leaving two fragments whose new
  termini carry formal charges mid-protein.
- **Connectivity.** Consecutive C–N distances, reusing
  `prepare_peptide_pose.peptide_bond_findings`. A break is fatal. A bond outside
  the acceptance window is recorded but not fatal: minimisation under the force
  field is what resolves a strained bond.
- **Termini.** Both termini must be chemically complete. A C-terminal residue
  with no OXT is refused, because a ff14SB C terminus is a carboxylate with two
  oxygens. This stage does not place atoms; `prepare_peptide_ligand.py
  --place-c-terminal-oxt` is the stage that does, as a recorded decision.
- **Peptide identity.** The chain is identified by exact one-letter sequence
  match, never by chain length or order. An intramolecular disulfide is refused:
  this prepares a standard linear peptide.
- **Interface.** Protein–peptide heavy-atom distances, reusing
  `peptide_contacts`. Residual clashes are recorded and are **not** blocking —
  minimisation precedes the timed blocks, and the benchmark measures the cost of
  simulating the system it was given. Two conditions are fatal: atoms closer
  than 1.0 Å, which share a position and which no minimiser recovers from, and a
  minimum separation above 5.0 Å, which in practice means the two files were not
  in one frame after all.
- **Provenance.** The protein record's chain, residue count and heavy-atom count
  must agree with the structure, hydrogens must not already have been added, and
  no missing residue may have been rebuilt. `repair_md_protein.py` does not
  checksum its own output, so this agreement is on **counts and declarations,
  not on a digest**: a different file with the same counts would pass. The
  manifest records that limitation rather than implying a stronger link.

### Protonation

Hydrogens are assigned by `Modeller.addHydrogens` at pH 7.4 by default. The
variant chosen for every residue that has one is recorded individually,
histidines separately, with the terminal state of each chain.

Both chains carry standard charged termini: a protonated N-terminal amine and a
deprotonated C-terminal carboxylate. No capping group is applied. The protein's
termini are those of the **resolved crystallographic segment**, residues 11–473,
not of the full-length protein.

The modelled pH is an assumption. No pKa calculation is performed, no
bound-state shift is considered, and OpenMM's histidine tautomer choice comes
from its own hydrogen-bond analysis at that pH — in a system that contains
neither the nucleotide nor the manganese ions, so not in the catalytic
environment. Cysteine state follows OpenMM's disulfide perception from SG–SG
distance; the SG–SG pairs within 3.0 Å, which is OpenMM's own criterion, are
measured independently and the two counts are required to agree.

### Force field, solvation and system checks

ff14SB (`amber14/protein.ff14SB.xml`) with TIP3P (`amber14/tip3p.xml`).
Periodic box with 1.0 nm padding, charge neutralisation, and a **requested**
0.15 M NaCl. The realised concentration is reported separately: ion counts are
integers, a share of them neutralises the solute rather than contributing to
the salt, and an NPT run changes the box volume.

Checked after parameterisation: particle count against atom count; total charge
summed from the `NonbondedForce` the simulation will actually use, within
1×10⁻⁵ e; every periodic box vector greater than twice the 1.0 nm cutoff PME
will run at; the serialised system deserialising to the same particle count; and
both written PDBs re-read with coordinates agreeing to 0.0015 Å. Force-field
coverage is established by `createSystem` completing: a residue or atom the
force field does not cover raises there, so completion is the check.

### Outputs

`complex_heavy_atoms.pdb`, `complex_hydrogens.pdb`, `system_solvated.pdb`,
`system.xml` and `preparation_manifest.json`. An existing output directory is
refused rather than replaced.

Ion placement replaces randomly chosen water molecules, so Python's global
random state is seeded and the seed recorded. That is a precaution, not a
verified guarantee: identical output across runs should be confirmed by
repeating the preparation, not inferred from the seed.

## Stage 2 — throughput measurement

### Settings

| Setting | Value |
| --- | --- |
| Platform | CUDA, mixed precision (the realised precision is read back from the context) |
| Electrostatics | PME, 1.0 nm nonbonded cutoff |
| Integrator | `LangevinMiddleIntegrator`, 2 fs timestep, 1 ps⁻¹ friction |
| Thermostat / barostat | 300 K; `MonteCarloBarostat` at 1 bar, every 25 steps |
| Constraints | HBonds, rigid water |
| Seed | Recorded; applied to the integrator, the barostat and the initial velocities |

The benchmark verifies that `system.xml` and `system_solvated.pdb` are the bytes
the preparation manifest describes before it runs. A benchmark whose inputs were
replaced after preparation would otherwise report timings for a system no record
describes.

### Warm-up schedule, ensemble and restraints

Energy minimisation, then **50 ps of NPT at 300 K and 1 bar**, with velocities
drawn from a Maxwell–Boltzmann distribution at 300 K immediately after
minimisation. No temperature ramp. **No positional, distance or torsional
restraint at any stage**, so the protein and the peptide are both free to move
from the first step. The barostat runs throughout, including during the timed
blocks, because its cost is part of the settings being measured.

The warm-up is operational. Its purpose is to get the box volume, the solvent
structure and the constraint machinery into the state a running simulation is
in, so that the timed blocks measure steady-state cost rather than start-up
transients.

**It is not scientific equilibration.** 50 ps does not converge the box volume,
does not relax the protein's slower degrees of freedom and does not sample
anything. No structural or energetic quantity from this run means anything, and
the peptide's position after it is not evidence about the pose.

### Then two consecutive timed blocks of 100 ps each

Coordinates are saved every 10 ps, during the timed blocks only.

### Timing and GPU synchronisation

GPU work is asynchronous: `Simulation.step` returns before the GPU has
finished. Every timing boundary therefore reads a state with energy, which
blocks until the queued work completes, so each recorded elapsed time brackets
completed integration work only. The synchronisation used is recorded with each
block rather than left to the reader to assume.

Throughput is computed from completed steps, the timestep and the elapsed time,
and from nothing else:

    simulated_ns     = completed_steps × timestep_fs / 1e6
    steps_per_second = completed_steps / elapsed_seconds
    ns_per_day       = simulated_ns / elapsed_seconds × 86400

The aggregate is total completed steps over total elapsed time, **not** the mean
of the per-block rates; those differ whenever the blocks are of unequal length,
and a mean of rates weights a short block as heavily as a long one. Steps
actually completed are used throughout: a block stopped by the wall-clock limit
completed fewer than were requested, and reporting the request would overstate
the throughput.

### Bounded running, stopping conditions and partial results

Integration runs in bounded chunks of 10 ps. After each chunk the potential
energy is read — the same read that synchronises the GPU — and the run stops on
a nonfinite energy or on an energy more than ten times the post-minimisation
magnitude. Coordinates are checked finite at each block boundary; that check
transfers every position from the device, and a coordinate that has gone
nonfinite makes the energy nonfinite too, so the per-chunk energy read catches a
divergence first in almost every case.

A configurable wall-clock limit, **30 minutes by default**, covers the whole GPU
stage from context construction onwards. When it expires the current block is
closed with the steps it completed and marked as terminated early. A result file
is written whatever happens, including on failure, so a partial measurement is
never lost.

### Outputs

`throughput_result.json` and `throughput_summary.txt`, carrying: the Git
revision and input checksums; the OpenMM version, platform and realised
precision; the GPU identification and where it came from; total atoms, water
molecules and ions; preparation, context-initialisation, minimisation, warm-up
and per-block durations; completed step counts; steps per second and ns/day per
block and in aggregate; trajectory size and storage per simulated nanosecond;
and every failure, warning and early termination.

## Stage 3 — MM/GBSA compatibility, designed here and implemented separately

**Implemented, and not run.** What follows is the design: the minimum
additional work identified, so the decision about whether to do it could be
taken with the cost visible. It is now implemented in
[mmgbsa_cost_benchmark.md](mmgbsa_cost_benchmark.md), which records what was
built against each item below and resolves the unresolved decision at the end
of this section. Nothing has been executed on Epicac.

Any energy such a stage computed would be an MM/GBSA estimate from a
short, unequilibrated trajectory of a system missing its nucleotide and its
catalytic metals. It would not be a binding affinity and must never be reported
as one.

Stage 1 already records what the partitioning needs: `mmgbsa_partition` in the
preparation manifest gives the receptor's and the peptide's atom index ranges in
the solvated topology, read from the topology rather than inferred, and
**requires each to be contiguous** — `MMPBSA.py` partitions by a receptor mask
and a ligand mask, and a non-contiguous solute cannot be expressed as one. The
protein is written before the peptide for exactly this reason. The indices are
zero-based; AMBER masks are one-based.

The minimum additional work:

1. **A second, unconstrained system for export.** The benchmark system is built
   with `constraints=HBonds` and `rigidWater=True`, so the bonds involving
   hydrogen are constraints rather than `HarmonicBondForce` terms. A prmtop
   written from it would be missing those bond parameters. The export needs its
   own `createSystem(..., constraints=None, rigidWater=False,
   nonbondedMethod=NoCutoff)` on the **dry** complex topology.
2. **Four topologies, mutually consistent.** Solvated complex, dry complex, dry
   receptor and dry peptide, with the dry complex's atom order equal to receptor
   followed by peptide. `parmed.openmm.load_topology(topology, system=system)`
   then `Structure.save(...)` is the route; `Structure[selection]` gives the two
   subsets.
3. **A trajectory cpptraj can read, with solvent stripped.** `MMPBSA.py` strips
   solvent itself given `-sp` alongside `-cp`, `-rp` and `-lp`. DCD is readable
   by cpptraj, so the benchmark's own trajectory would serve, at a 10 ps
   interval that is far too coarse for an ensemble average. The implemented
   stage strips with cpptraj explicitly instead, because the trajectory must
   also be **imaged** first: under periodic boundary conditions the peptide can
   be wrapped into a neighbouring image a box length from the receptor, and
   MM/GBSA would then report a near-zero interaction without failing.

What can be validated without running MM/GBSA, and should be:

- that each prmtop round-trips through ParmEd and reports the atom, residue and
  charge counts the OpenMM system does;
- that the dry complex equals the receptor plus the peptide atom for atom, on
  names, residue identity and partial charge, not merely on counts;
- that each prmtop's total charge matches the corresponding OpenMM system's to
  the same tolerance the preparation stage uses;
- that `MMPBSA.py` is on `PATH` and reports a version.

**The decision, as taken.** Writing prmtops from an OpenMM `System` through
ParmEd reconstructs the nonbonded exceptions, and whether it reproduces
ff14SB's 1-4 scaling exactly for this system is something to be checked, not
assumed. The alternative is to build the AMBER topologies directly with
`tleap` from `complex_hydrogens.pdb` and then require them to agree with the
OpenMM system atom for atom. That route avoids the reconstruction entirely but
introduces a second parameterisation that must be shown to match.

The implemented route is ParmEd, with the reconstruction **checked rather than
trusted**: each written prmtop is reloaded, turned back into an OpenMM system,
and its nonbonded exceptions compared pair by pair against the original's, with
scaled 1-4 pairs counted apart from pure exclusions. If that comparison fails,
the export stops, records the discrepancy and writes a `tleap` proposal for the
project record; it does not fall back, because a second parameterisation that
has not been shown to agree atom for atom is a different force-field
assignment. See [mmgbsa_cost_benchmark.md](mmgbsa_cost_benchmark.md).

## Testing

Run on the Mac, with Gemmi and NumPy and no MD environment — 107 tests:

- `tests/test_md_throughput.py` (36): throughput arithmetic against values
  worked out by hand and stated in each test, including that the aggregate is
  not the mean of the block rates; the step conversion's refusal of a duration
  that is not a whole number of steps; the refusal of a zero elapsed time;
  storage estimates; stage timing records; and the human summary.
- `tests/test_md_complex_checks.py` (71): every structural check, on hand-built
  poly-alanine fixtures whose bond lengths and chirality are arithmetic —
  composition, numbering gaps, connectivity, termini, disulfides, the component
  census, chain selection by sequence, frame agreement under the identity
  transform, the interface thresholds, all three provenance cross-checks, the
  merge, and the Git revision reader.

Requires the Epicac `murc-md` environment and skips without it — 26 tests:

- `tests/test_md_benchmark_stages.py`: refusal to overwrite in both stages, the
  digest check that binds a benchmark to its prepared system, the charge and box
  checks, the protonation record, the solvent census and the MM/GBSA
  partitioning, each on a hand-built topology or system. These skipped on the
  Mac and have **not** been executed anywhere yet.

Nothing in either suite runs a simulation, and none of it validates a structure
biologically. The end-to-end preparation of the real complex is an integration
check on Epicac, where the structural inputs actually are.

## Commands to run on Epicac

From the repository root, with `conda activate murc-md`. Substitute the design's
own identity and paths; the scripts select nothing for you. The pilot's existing
records name `spec_0574` / `SRGSGTSF` as the peptide carried through the scoring
pilot, so those are the natural values **if that is the design intended here** —
confirm it rather than inheriting it from this example.

First, the tests that need this environment:

    python -m unittest discover -s tests -t tests \
        -p test_md_benchmark_stages.py -v

Then stage 1:

    python python/prepare_md_peptide_system.py \
      --protein-structure md/uma_pilot_20261207/prep/protein_heavy_repaired.pdb \
      --protein-record    md/uma_pilot_20261207/prep/protein_repair.json \
      --protein-chain A \
      --peptide-structure ligands/<DESIGN_ID>/<DESIGN_ID>_with_oxt.pdb \
      --peptide-pose-record   poses/<DESIGN_ID>/<DESIGN_ID>_pose.json \
      --peptide-ligand-record ligands/<DESIGN_ID>/<DESIGN_ID>_ligand.json \
      --peptide-chain P \
      --designed-sequence <SEQUENCE> \
      --design-id <DESIGN_ID> \
      --frame-reference receptors/<RECEPTOR>_prepared.pdb \
      --frame-reference-chain A \
      --ph 7.4 \
      --padding-nanometres 1.0 \
      --ionic-strength-molar 0.15 \
      --out-dir runs/md_benchmark_system_20261218

`--frame-reference` must be the receptor named in `<DESIGN_ID>_pose.json` under
`inputs.reference_structure`; the run refuses any other file. Check the printed
box edges, total charge, histidine variants and residual clash count before
going on.

Then stage 2, on the GPU:

    python python/benchmark_md_throughput.py \
      --system-dir runs/md_benchmark_system_20261218 \
      --out-dir    runs/md_throughput_20261218 \
      --platform CUDA --precision mixed --device-index 0 \
      --timestep-femtoseconds 2.0 \
      --temperature-kelvin 300 --pressure-bar 1.0 \
      --warm-up-picoseconds 50 \
      --block-picoseconds 100 --blocks 2 \
      --chunk-picoseconds 10 \
      --trajectory-interval-picoseconds 10 \
      --wall-clock-limit-seconds 1800 \
      --seed 20261218

Both scripts refuse an existing output directory, so use a fresh one each time.
Everything under `runs/` is Git-ignored and is not backed up.

If the 30-minute limit is reached, the result still reports what was completed,
and the limit can be raised with `--wall-clock-limit-seconds`. If the GPU is
shared, record that: a contended device measures contention, not throughput.
