# MurC–peptide MM/GBSA computational cost benchmark

This measures **how long an MM/GBSA calculation takes** on the trajectory the
throughput benchmark already produced. It is a cost measurement, not a binding
calculation, and it runs no additional molecular dynamics.

It is stage 3 of [throughput_benchmark.md](throughput_benchmark.md), which
designed it and deliberately left it unimplemented so the decision to do it
could be taken with the cost visible. This document describes the
implementation.

| Stage | Script | Runs where |
| --- | --- | --- |
| 3a. AMBER topology export | `python/export_amber_topologies.py` | Epicac, `murc-md` |
| 3b. MM/GBSA cost measurement | `python/benchmark_mmgbsa_cost.py` | Epicac, `murc-md`, CPU |

Shared helpers live in `python/mmgbsa_cost.py`, which imports nothing beyond
the standard library, so the frame arithmetic, the input generation, the DCD
header reading and the cost model can all be tested without AmberTools.

Stage 3b is additionally scripted for the HX2 cluster, as a serial single-core
Slurm job reusing these validated topologies and the same trajectory; see
[hx2_benchmarks.md](hx2_benchmarks.md).

## What this does not establish

Any energy these calculations produce is an MM/GBSA estimate from **200 ps of
unequilibrated dynamics**, sampled every 10 ps, of a system that contains
neither the nucleotide nor the catalytic manganese ions. It is not a binding
free energy, it is not evidence that the peptide binds, and it must never be
reported as either.

The cost stage therefore records the result files by path, size and digest and
**does not parse an energy from them**. No energy appears anywhere in its
output. That is deliberate: a number that is never extracted is a number that
cannot be quoted out of context, and there is no scientific question this
trajectory's energies could answer.

## The measured MD run this consumes

| | |
| --- | --- |
| System | `runs/md_benchmark_system_spec_0106_20261218_retry1/` |
| Benchmark | `runs/md_throughput_spec_0106_20261218_opencl/` |
| Total atoms | 61,593 |
| Throughput | 51.68 ns/day, RTX A6000, OpenCL, mixed precision |
| Timed MD | 200 ps, sampled every 10 ps |
| Frames available | 20 |
| `throughput_result.json` SHA-256 | `070faa420d686c73635f14333a99d0f2a25f261a9a86c60d3b58804858d67861` |

The cost stage takes that digest as `--expected-throughput-result-sha256` and
refuses to run against anything else, because the trajectory file carries no
provenance of its own and is only part of that measurement if it came from the
same run.

## Stage 3a — AMBER topology export

### The constrained-bond problem, and why `system.xml` is not read

The benchmark system was built with `constraints=HBonds` and
`rigidWater=True`. OpenMM implements a constrained bond as a **constraint**,
not as a `HarmonicBondForce` term, so every bond involving hydrogen carries no
force constant and no equilibrium length at all in `system.xml`. Rigid water
has no internal bonded terms whatever. A prmtop written from that system would
describe a molecule whose hydrogens are attached by nothing, and MM/GBSA would
evaluate it without complaint.

So this stage does not read `system.xml` for parameters. It re-runs
`createSystem` on the same topology, with the same two force-field files, and
`constraints=None, rigidWater=False, nonbondedMethod=NoCutoff`. That is the
same force-field assignment, re-expressed with the X-H bonds present as bonded
terms; it is not a second parameterisation.

The substitution is then made **visible rather than asserted**. The manifest
records, for the benchmark system and the export system alike, the constraint
count, the `HarmonicBondForce` term count, and how many bonds to hydrogen each
holds as a bonded term and as a constraint. The two systems are required to
agree on particle count and on total charge to 1×10⁻⁵ e, and the export is
refused outright if the re-derived system carries no bonded terms for bonds to
hydrogen.

### Four mutually consistent topologies

| File | What it is | What it is for |
| --- | --- | --- |
| `complex_solvated.prmtop` | the full solvated system | **cpptraj only**: reading and imaging the DCD |
| `complex_dry.prmtop` | receptor + peptide, no solvent | `-cp` |
| `receptor_dry.prmtop` | the protein chain alone | `-rp` |
| `peptide_dry.prmtop` | the peptide chain alone | `-lp` |

The receptor and peptide prmtops are taken **from the dry complex structure
itself**, by atom index, so they cannot drift from it. The dry complex's atom
order is required to be the receptor followed immediately by the peptide,
which the preparation stage guaranteed by writing the protein first, and each
chain is required to occupy a contiguous atom range — a non-contiguous solute
cannot be expressed as one AMBER mask.

No energy is ever evaluated from `complex_solvated.prmtop`. It exists because
cpptraj needs a topology to read the trajectory and a periodic box to image
it.

### The periodic box

The solvated topology must carry a box and the three dry ones must not, and
neither is left to the converter to decide.

**ParmEd returns no box.** `parmed.openmm.load_topology` produced a structure
whose `box` was `None`, although the box is present and valid in every input:
86.751 Å on each axis in the PDB's `CRYST1` record, 8.6751 nm in the OpenMM
topology read from it, and 8.675072919400069 nm in the serialised benchmark
system. The export therefore does not rely on the box surviving the
conversion. It is read from the inputs, validated, and assigned explicitly.

**Three records, required to agree.** The box is the one quantity in this
export that cannot be checked against the atoms: a wrong box produces no
mismatch anywhere else, and cpptraj would image the trajectory against it
without complaint. So it is read from the solvated PDB's `CRYST1` record, from
the serialised benchmark `System` and from the system re-derived here, and all
three must agree before anything is written.

The serialised benchmark system is authoritative: it carries the box at full
double precision, it is the box the simulation started from, and its file's
digest was verified against the preparation manifest. The PDB's box is the
same box rounded to three decimals by the format, so the tolerance is 0.002 Å
— PDB's own resolution and nothing wider. On the real system the two differ by
0.00027 Å, which is that rounding; a difference ten times larger is a
different box and is refused rather than chosen between.

**Conversion.** AMBER and ParmEd's `Structure.box` take three edge lengths in
Angstroms and the three angles between them in degrees, so the six parameters
are computed from the vectors themselves — `a = |v1|`, `alpha = angle(v2, v3)`
and so on — by `mmgbsa_cost.box_lengths_and_angles`. No dimension is
hardcoded and a triclinic or truncated-octahedral box converts correctly; a
cubic box falls out of the same arithmetic without being a special case. The
assigned box is then read back off the structure and compared against the
verified one.

**On the written file.** `write_parm` checks the box after writing *and
reloading* each prmtop, because whether a box survives
`AmberParm.from_structure`, the writer's `IFBOX` flag and the reader is
precisely the question, and only a round trip answers it. The solvated prmtop
must come back periodic with the verified box; each dry prmtop must come back
with no box at all. `MMPBSA.py` refuses a periodic prmtop for a Generalised
Born calculation, and rightly: GB is a continuum model with no box, and a box
would reintroduce the minimum-image convention into a calculation that has no
cutoff.

**The box in the prmtop is a starting box.** The timed blocks ran under NPT, so
the barostat changed the volume and no single box describes the whole
trajectory; see the imaging section below.

### Generalised Born model

**igb=2**, Onufriev–Bashford–Case GB-OBC model I, with **mbondi2** radii.

The pairing is enforced, not merely recorded. Each AMBER GB model was
parameterised against a particular radius set, and the radii enter the Born
integrals directly, so a prmtop carrying a different set is a mismatch rather
than an alternative choice. `mmgbsa_cost.gb_model_record` refuses igb=2 with
anything but mbondi2, the radii are set explicitly with ParmEd's `changeRadii`
rather than left at a converter's default, and the `RADIUS_SET` field is read
back from each written file — it is free text, and a converter that ignored
the request would leave a prmtop that looks right and screens wrongly.

Salt screening is set analytically to 0.15 M, matching the concentration
requested of the preparation stage. The explicit ions are stripped before this
stage, so the salt is represented once and in one place.

**The dielectrics are the engine's, not this input file's.** The intended
values are an interior dielectric of 1.0 and an exterior of 78.5, and they are
recorded, but they are *not written into the `&gb` namelist*. The installed
MMPBSA.py 14 has no `intdiel` or `extdiel` in its `&gb` parser — those were
added in a later AmberTools — and rejects them outright: `Unknown variable
intdiel in &gb`, which cost one run. `epsin` and `epsout`, which this version
does accept, are the **Poisson–Boltzmann solver's** variables and belong to
`&pb`; writing them into `&gb` would either be rejected in turn or accepted and
ignored, and an ignored dielectric is worse than a rejected one, because the
input file would then read as though it had set something.

So the calculation takes sander's own Generalised Born dielectrics. Those are
the intended values — but obtained by default rather than by instruction,
which is a weaker guarantee, and the record says so rather than hiding it:
`dielectrics_set_in_input` is `false`, `dielectric_source` names sander's
defaults, and **`dielectrics_established_by` is `null` until they are
measured**. They are not confirmed by anything here. To establish them, run one
frame with `keep_files=2` and read `intdiel` and `extdiel` out of the sander
`mdin` MMPBSA.py generates; until then they are the intent, not a measurement,
and should not be quoted as settings.

### The input-file preflight

MMPBSA.py validates its input file before it opens a topology or a trajectory,
and stops at the **first** key it does not know. Three unsupported keys
therefore cost three runs to discover, one at a time, each after the
trajectory has been processed. That is how a parser mismatch turns into a
sequence of lost evenings.

The namelists are now built as data rather than rendered as text, so each key
can be put to the installed parser on its own, and a preflight runs before
anything is timed:

    python python/benchmark_mmgbsa_cost.py ... --preflight-only

It writes the input file the timed runs will use, hands it to the real
`MMPBSA.py` with no topology and no trajectory, and asks only *how* it fails.
A complaint about a missing file means every key was accepted. A complaint
about an unknown variable means it was not — and then **every key is put to
the parser separately**, so one preflight names the complete set rather than
the first one. Reintroducing `intdiel` and `extdiel` locally reports
`Unsupported keys: ['&gb.intdiel', '&gb.extdiel']` in a single pass.

It costs seconds, processes no trajectory, evaluates no energy, and leaves
`preflight_result.json` behind. The same check also runs unconditionally
inside a full benchmark, before the first timed calculation, so a parser
mismatch can no longer be discovered after cpptraj has run.

**Entropy and per-residue decomposition are excluded.** Both multiply the
cost, and a normal-mode or quasi-harmonic entropy over 20 frames of
unequilibrated dynamics would not be meaningful in any case. The figures this
benchmark produces are therefore a **lower bound** on a calculation that
included either, and the cost of including them cannot be inferred from them.

### What is validated, and what each check catches

Every check below is run on the written files, reloaded, not on the objects in
memory:

- **Atom identity.** Atom name, element and residue name compared position by
  position against the OpenMM topology. Residue *numbers* are deliberately not
  compared, because a subset correctly renumbers from one. Names carry the
  protonation state: HD1 against HE2 is the only thing that distinguishes a
  HID from a HIE whose residues are both named HIS, so comparing names is the
  protonation check.
- **Per-atom charge and Lennard-Jones parameters.** Atom by atom, to 1×10⁻⁵ e,
  not in total: two compensating errors sum to zero. A subset is compared at
  its offset in the complex, and that index range is validated before anything
  is read — an offset running past the end of the reference is refused by name,
  rather than surfacing as OpenMM's own out-of-range assertion from inside the
  comparison loop. An empty force is refused outright: a comparison of nothing
  against nothing would report agreement.

  **Sigma is compared wherever it can affect an energy, and only there.** ff14SB
  carries atom types whose Lennard-Jones well depth is zero — the hydroxyl
  hydrogen among them. AMBER stores such a type with zero *A* and *B*
  coefficients, and a radius cannot be recovered from those, so a prmtop round
  trip returns sigma as zero where OpenMM's force field carried a placeholder
  of 1 nm. No energy reads that sigma: the Lennard-Jones term is scaled by the
  well depth, which is zero. The exemption is decided from **the absolute well
  depth on both sides**, never from the difference between them: two epsilons
  that differ by nothing may both be 0.5 kJ/mol, in which case a sigma
  difference changes the interaction and fails. A well depth of zero on one
  side only is a genuine discrepancy — the atom lost its Lennard-Jones
  interaction in the conversion — and is failed on the epsilon comparison with
  its sigma compared too. Atoms with no Lennard-Jones interaction are counted,
  and those whose sigma differs are listed by residue and atom name, so the
  claim can be checked against the force field rather than taken on trust.
- **1–4 interactions.** The unresolved question the project record flagged.
  Each prmtop is reloaded, turned **back** into an OpenMM system with
  `createSystem`, and its nonbonded exceptions compared pair by pair against
  the original's — charge product, sigma and epsilon. Scaled 1–4 pairs, which
  carry nonzero values, are counted separately from pure exclusions, which
  carry zeros: a comparison that lumped them together could pass while every
  1–4 interaction was wrong, because the exclusions always agree. Pairs are
  matched unordered, since OpenMM may store an exception either way round.

  Sigma follows the same rule as for the particles: a pair whose well depth is
  zero on both sides — every pure exclusion, and any pair involving an atom
  with no Lennard-Jones interaction — contributes no Lennard-Jones energy for
  any sigma, so its sigma is a placeholder that the two representations write
  differently. **Pair identity, charge product and well depth stay strict on
  every pair**, exempt or not: an exclusion that stopped excluding the
  electrostatics carries a nonzero charge product and fails.
- **1–4 scale factors, attributed to the dihedrals carrying them.** SCEE and
  SCNB are stored per dihedral type, so one wrong entry changes no count — and
  the raw values alone cannot say whether a factor matters. A dihedral computes
  a 1–4 pair only when it is a proper dihedral whose end atoms are not ignored;
  AMBER marks the rest — impropers, and the second and later terms of a
  multi-term or ring-closing dihedral — as contributing no 1–4 pair, and the
  factor on those is never applied to anything. ParmEd writes `scee=1.0` and
  `scnb=1e10` on exactly such types.

  So the requirement is checked where it bites, and the two factors are not
  held to the same rule, because they are not in the same position:

  - **SCEE is strict on every dihedral that computes a 1–4 pair.** It must be
    ff14SB's 1.2. There is no equivalent of an absent interaction here: every
    atom carries a charge, so every 1–4 pair has an electrostatic interaction.
  - **SCNB must be ff14SB's 2.0 unless there is nothing to divide.** The
    exemption requires two independent things to hold, and is refused if
    either cannot be established: the *A* and *B* coefficients AMBER stores for
    the pair's two atom types are **both exactly zero**, read through
    `NONBONDED_PARM_INDEX` from the written file's own tables; **and** the
    original OpenMM system gives the same pair a Lennard-Jones well depth of
    zero. Where both hold, the van der Waals 1–4 energy is zero before the
    division and any finite positive divisor leaves it zero.

  **The divisor's value earns it nothing.** `1e10` is not accepted for being
  `1e10`; an ordinary 5.0 is accepted on the same evidence, and `1e10` on a
  pair with any nonzero coefficient fails. A divisor that is zero, negative,
  infinite or not a number is refused outright — those are corrupt fields, not
  large divisors, and a regression test covers each. Dihedrals that compute no
  1–4 pair are still counted and reported *by the factors they carry*, so an
  anomalous value can be seen to belong to a term that computes nothing.

  **Pairs accepted under the exemption are counted and identified separately
  from discrepancies**, by residue, atom name, both atom indices, the two
  coefficients and the reference well depth, so the claim is auditable rather
  than asserted. A subset topology numbers from zero, so its atoms are mapped
  onto the reference by an offset, recorded alongside.

  **It fails closed.** A missing coefficient table, an unreported type count, a
  type index outside the table, a type pair with no table entry, a pair stored
  in the old 10–12 hydrogen-bond tables, an atom with no type index, a pair
  absent from the reference system's exceptions, and reference parameters not
  supplied at all each **raise**. A pair whose coefficients cannot be
  established is never treated as though they were zero.

  A scale factor is a divisor and an exception is the result, so what
  establishes that the realised 1–4 interactions are right is the exception
  comparison above and the energy comparison below, not this one. All three
  are reported.
- **Single-point energy, as an independent check.** Every other comparison here
  reads parameters. This one reads what they produce: the potential energy of
  the unconstrained dry OpenMM system and of the system rebuilt from the
  written prmtop, at identical coordinates, term by term — bonds, angles,
  torsions, nonbonded. It is the check that makes the sigma exemption
  falsifiable: if a sigma carried on an atom with no well depth did affect the
  energy, the nonbonded term would differ here. Agreement is a relative
  1×10⁻⁶ with an absolute floor of 1×10⁻³ kJ/mol, so a term whose energy is
  near zero is not held to a relative test it cannot pass; this is a new check
  and replaces no existing tolerance. The Reference platform is used because it
  is double precision and falls back on nothing, which with no cutoff means an
  all-pairs evaluation and is not fast. `--no-single-point-energy` skips it,
  and skipping is recorded as *not verified* rather than as a pass; so is a
  failure to create the context. It is not a simulation and says nothing about
  binding.
- **Complex equals receptor plus peptide.** Atom for atom on name, element and
  residue, and charge by charge at the right index offset — not on counts.
  Their total charges are required to sum to the complex's.
- **No bond crosses the partition.** If one did, each subset would be missing a
  bonded term and the complex would not be the sum of its parts.
- **Bonded term counts.** Particles, bonds and angles are required to match
  between the export system and the prmtop round trip. Torsion counts are
  recorded but **not** required to be equal: OpenMM counts proper and improper
  torsions together and AMBER splits a multi-term dihedral across entries. The
  exception comparison is what tests the torsions' 1–4 consequences.
- **Solute correspondence.** The solvated topology's first atoms must be the
  dry complex's atoms in the same order, since the trajectory is indexed by the
  first and the energies by the second.

**Counts are full counts.** Every comparison reports the whole number of
discrepancies it found, with a separate, truncated list of examples and a flag
saying when the list was truncated. An earlier version returned the length of
its own example list as the count, which capped every report at ten whatever
the real number was — two independent checks reporting exactly ten was what
gave it away.

### If validation fails

The stage **stops**, records every discrepancy in `topology_manifest.json`
with `validated: false`, and writes `tleap_alternative.txt` proposing a tleap
route to the same topologies.

It does not fall back to tleap and it does not adjust the force field to make a
check pass. tleap is a **second parameterisation** of the same complex, and a
second parameterisation that has not been shown to agree with the first atom
for atom is a different force-field assignment whatever its atom types are
called. The proposal lists what would have to be checked first — that every
protonation state OpenMM chose is already named in the PDB, that the atom
order matches, that the charges agree to the same tolerance, that the
disulfide perception agrees — and it is a decision for the project record,
not a configuration switch.

The cost stage refuses any topology directory whose manifest does not say
`validated: true`.

## Stage 3b — trajectory processing and timed runs

### Trajectory preprocessing

cpptraj, in this order, which matters:

    parm complex_solvated.prmtop
    trajin timed_blocks.dcd
    autoimage anchor :1-463 fixed :464-471
    strip :WAT,HOH,NA,Na+,CL,Cl-
    trajout complex_dry_imaged.dcd dcd nobox
    trajout processed_frame_1.pdb pdb onlyframes 1

**Imaging comes first, and it is not cosmetic.** The trajectory was run under
periodic boundary conditions, so the peptide can be wrapped into a neighbouring
image and sit a box length from the receptor it is bound to. MM/GBSA would then
be computed on a separated pair and would report a near-zero interaction
without failing anywhere. `autoimage` anchored on the receptor, with the
peptide held fixed to it, reassembles the complex around the receptor.
Stripping comes second because imaging needs the box the solvent defines.

**Imaging uses each frame's own box, not the topology's.** The timed blocks ran
under NPT, so the barostat changed the volume and the box differs from frame to
frame; the topology's single starting box describes only the frame it came
from. A DCD carries a per-frame unit cell when CHARMM control word 10 is set,
which is what OpenMM's `DCDReporter` writes for a periodic system, and
`mmgbsa_cost.dcd_frame_count` reads that flag straight from the header. **A
trajectory without it is refused before any imaging happens**, because
`autoimage` would not fail — it would quietly image every frame against the one
box it was given, which is the failure that leaves a peptide in a neighbouring
periodic image.

**No box-setting command appears in the script, and the diagnostic is
read-only.** cpptraj's `box` is an *action that sets* box information, not a
report; one placed before `autoimage` could overwrite the very per-frame boxes
imaging must use. So the boxes are reported instead by
`mmgbsa_cost.dcd_unit_cells`, which reads each frame's 48-byte unit-cell record
out of the DCD with the standard library and can modify nothing. It runs before
cpptraj is invoked, and its record — the first and last box, the minimum and
maximum edges, and whether the edges vary at all, as an NPT trajectory's
should — is what makes "imaging used the original per-frame boxes" a statement
on the record rather than an assumption. Angles stored as cosines and angles
stored in degrees are both handled, and which was found is recorded, because
the ambiguity is in the format. A trajectory with fixed atoms is declined
rather than parsed: only its first frame carries every atom, so the frame
stride is not uniform and a parse would give plausible wrong boxes instead of
an error.

**The processed trajectory is written with `nobox`, after imaging.** By then
the original per-frame boxes have done their work. What follows is a
Generalised Born calculation read against non-periodic topologies, so carrying
a box into it would carry the minimum-image convention into a calculation that
has no cutoff. `nobox` comes after `autoimage` and never before: before it,
the boxes imaging depends on would be gone.

Then the written file is checked against its own header: the frame count must
equal the input's, since imaging and stripping remove atoms and not frames; the
atom count must be *smaller* than the input's, or the solvent strip removed
nothing; and the per-frame unit-cell flag must be clear, because whether
cpptraj honoured `nobox` is the question and only the file answers it. Each of
the three is a hard failure.

The masks are generated from the exported topology itself, not from the
preparation stage's zero-based atom partition, so the one-based conversion is
made once and in one place.

### How the processed trajectory is verified

Three ways, because each catches what the others miss:

1. The **input** DCD's frame and atom counts are read from its own header by
   `mmgbsa_cost.dcd_frame_count`, using the standard library, rather than
   computed from the step count and save interval. A trajectory truncated by
   an interrupted run would pass the arithmetic and fail here.
2. The **processed** DCD's header gives its frame and atom counts
   independently of cpptraj's log. (This is why DCD is the default output
   format; NetCDF is available but its counts can then only be attested by the
   log and the PDB.)
3. The one-frame PDB cpptraj writes alongside is compared **atom name by atom
   name** against `complex_dry.pdb`, which was written from the same ParmEd
   structure as `complex_dry.prmtop`. The right atoms in the wrong order parse
   perfectly, hold the right count and give a wrong energy; only this
   comparison catches that.

A disagreement between the processed header's atom count and the first frame's
is fatal, as is any atom mismatch.

### Frame selection

20 frames are available. The two runs use:

| Run | Snapshots | `startframe` | `endframe` | `interval` | Frames |
| --- | --- | --- | --- | --- | --- |
| `snapshots_05` | 5 | 1 | 17 | 4 | 1, 5, 9, 13, 17 |
| `snapshots_20` | 20 | 1 | 20 | 1 | 1–20 |

The 5-frame set is a **subset** of the 20-frame set, which is checked rather
than assumed (`mmgbsa_cost.selections_are_nested`). That is what makes the two
durations comparable: they differ in how many of the same frames were used, so
the difference is attributable to the snapshot count and not to which
structures were chosen. A non-nested pair is recorded as a warning.

The realised frame count is computed from the three numbers and required to
equal the request. A selection that silently yielded a different number would
not fail — it would produce a cost per snapshot wrong by exactly that ratio.
After each run, the frames the calculation *actually* processed are counted
from the rows of its per-frame energy CSV, and a disagreement with the request
is recorded as a failure for that run.

### Serial CPU timing

Serial `MMPBSA.py`, never `MMPBSA.py.MPI`. The child environment sets
`OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and
`NUMEXPR_NUM_THREADS` to 1, because the serial driver calls into sander and
into numerical libraries that would otherwise take every core they can see —
which would make "serial CPU timing" untrue without changing anything visible
in the output.

The two runs execute one after another and **never concurrently**: concurrent
runs would measure contention. Recorded with the timings: the machine's core
count, the cores this process may actually use (`sched_getaffinity`, which an
affinity mask or a cgroup can make smaller than the machine's), the thread
variables set, and the load average read at the start of the stage — evidence
about the machine's state, not a guarantee that nothing else ran.

Each run gets a **fresh directory**. That is not tidiness: `MMPBSA.py` writes
temporary files with fixed names into its working directory, so two runs
sharing one would time the second reading the first's leavings.

### The cost model

A straight line through the measured (snapshots, seconds) points:

    seconds = fixed_overhead_seconds + marginal_seconds_per_snapshot × snapshots

The slope is the marginal cost of one more snapshot; the intercept is the work
done once per invocation — process start, topology reading, trajectory
indexing, writing outputs. The naive quotient `seconds / snapshots` is reported
for each run as well, because that is the number a reader computes if the model
is absent, and the two differ by exactly the overhead.

**Two points determine a line exactly and therefore cannot show that the cost
is linear in the snapshot count.** `linearity_checked` is `false` whenever
fewer than three distinct counts were measured, and the summary says so in
those words. A negative intercept is reported with a warning rather than
clipped: no fixed cost can be negative, so it means the measurements do not
support the model — most often CPU contention, or a snapshot count too small
for the timing to be stable. A failed run's duration is excluded from the fit,
because it is the duration of a failure.

Projections to 50, 100 and 500 snapshots are recorded, each marked when it
extrapolates beyond what was measured.

## Recorded for each run

Topology preparation time (from stage 3a's own record), trajectory processing
time, and each MM/GBSA run's wall-clock seconds; requested and actual snapshot
counts; CPU allocation; `MMPBSA.py`, cpptraj, ParmEd, OpenMM, Gemmi, NumPy and
Python versions; the complete input file text; the exact command; return codes;
every failure and warning; and SHA-256 digests of every input and output,
including the four prmtops, the cpptraj script, the processed trajectory and
the result files.

## Testing

Run on the Mac, with Gemmi and NumPy and no MD environment — **140 tests**:

- `tests/test_mmgbsa_cost.py` (102): the masks and their one-based refusals;
  frame selection, including that the realised count equals the request across
  every combination of up to 40 frames, the refusal to reuse a frame, and the
  nesting of the 5- and 20-snapshot sets; the GB model's refusal of mismatched
  radii; the generated MMPBSA and cpptraj input, including that imaging
  precedes stripping; DCD header reading against hand-built headers in both
  byte orders and with a variable-length title block, which is what stops a
  fixed-offset parser reading a plausible wrong number; atom-sequence
  comparison, including a reordering that preserves the count; per-frame CSV
  frame counting; and the cost model against values worked out by hand and
  stated in each test — 5 snapshots in 100 s and 20 in 280 s giving 12 s per
  snapshot and 40 s of overhead, with the naive 20 s and 14 s quotients
  reported beside them; the periodic box arithmetic, including the real
  system's cubic box at both precisions, nanometre-to-Angstrom conversion, a
  triclinic box's actual angles, the `acos` domain clamp, and the refusal of a
  degenerate, nonfinite or wrong-shaped box; box agreement, including that the
  `CRYST1` rounding is accepted and a difference ten times larger is not; the
  DCD per-frame unit-cell flag; the per-frame unit-cell reader, including that
  each frame's box is read back as written, that the frame stride is right
  across twenty frames of a 7,102-atom trajectory, that a varying box is
  distinguished from an unchanging one, that degrees and cosines are both
  handled, that fixed atoms and a stride that disagrees with the header are
  declined rather than mis-parsed, and that reading the boxes leaves the
  file's digest unchanged; and the generated cpptraj script, including that
  `nobox` follows imaging and that no box-setting command appears at all.
- `tests/test_mmgbsa_benchmark_inputs.py` (38): the guards that decide whether
  a timing run may start — refusal of topologies that failed validation, of a
  prmtop replaced after export, of a missing reference PDB, of a trajectory
  that is not the recorded one, of a trajectory carrying no per-frame periodic
  box, and of an existing output directory, plus the serial-thread environment
  and the CPU allocation record; the working-directory tests below; and the
  preflight, including that the generated input passes a parser modelled on
  MMPBSA.py 14's key set, that a rejected key stops the run before any timing,
  that every rejected key is named rather than only the first, and that a
  supported key is not reported as unsupported.

Requires the Epicac `murc-md` environment and skips without it — **101 tests**:

- `tests/test_amber_export.py`: chain contiguity; the constrained-hydrogen
  counts on hand-built systems, including that a constrained system carries
  zero bonded terms for its X-H bonds; per-atom parameter comparison,
  including compensating charge errors that a total would miss; the index
  bounds, including a subset running past the end of the reference, a negative
  offset, the largest offset that still fits, and an empty force; the force
  ownership guard; the 1–4 exception comparison, including a changed scale
  factor, a missing pair, unordered pair matching and two empty exception
  lists; the scale-factor check, including that a single wrong entry among
  many is caught and that AMBER's zero entries are not; signature comparison,
  including a HID/HIE tautomer difference; the digest binding to the prepared
  system; the overwrite refusals; the tleap proposal's contents; the periodic
  box record, including three agreeing sources, the `CRYST1` rounding, a
  missing box on each of the three sources in turn, an inconsistent box and a
  box of the wrong shape; and the six-parameter round trip, including that a
  triclinic box is not quietly orthogonalised.

### Force ownership: a constraint on anything added to this suite

`System.addForce` transfers ownership of the force to the C++ `System`, which
deletes it in its destructor. **A force taken out of a `System` is only valid
while that `System` is alive.** Reading a force whose system has been
garbage-collected does not raise: it returns whatever now occupies the memory,
which in practice is often the next force allocated — so two deliberately
different forces can read as identical, and a negative control then passes by
agreeing with itself.

This is not hypothetical. The first Epicac execution of this suite, under
Python 3.11, OpenMM 8.6.1 and ParmEd 4.3.1, reported 26 passed, 3 failed and
1 error, all four traced to fixtures that extracted a force from a `System`
returned into a temporary. The three failures were negative controls reporting
agreement; the error was an out-of-range assertion inside
`NonbondedForce.cpp`, raised because the freed reference force had been
reoccupied by a smaller one. Four of the 26 *passes* were also vacuous, for
the same reason: they assert agreement, and a force reoccupied by its own
counterpart agrees.

Two things follow, and both are now in place. Fixtures use `nonbonded_pair`,
which returns the system and its force together so the caller holds both. And
`nonbonded_force` checks the force's particle count against its system's: a
complete system has one nonbonded particle per system particle, so a
disagreement means the force does not describe that system, which is what a
freed force looks like.

### Working directories and path resolution

Both subprocesses are given a working directory of their own: cpptraj gets the
output directory, so that anything it writes without being told where lands
there, and `MMPBSA.py` gets a fresh run directory one level below, because it
writes temporary files under fixed names and two runs sharing a directory
would time the second one reading the first one's leavings.

That makes a relative path a trap. A path built from a relative command-line
argument is relative to the directory the benchmark was *launched* in, and the
child resolves it against the directory it was *given*. The parent can see the
file and the child cannot. It cost one failed run: cpptraj was handed
`runs/mmgbsa_cost_20261220/process_trajectory.cpptraj` while running inside
`runs/mmgbsa_cost_20261220`, and looked for that path again beneath it.

**Every path is made absolute in the parent, which is still in the directory
the relative path was written relative to.** `resolve_arguments` does it to the
three directory arguments at the command-line boundary, and `absolute` is
applied again at each subprocess boundary, so a function called directly is
correct too. Nothing about either machine's layout is written down: resolution
is against whatever directory the run was launched from.

This is tested with real temporary directories and the real script launched as
a real subprocess from a directory that is neither the repository root nor the
output directory, with relative arguments and again with absolute ones, against
stub executables that open exactly the paths they are given and resolve nothing
themselves. Reverting the fix makes five of those tests fail, with cpptraj
reporting the same message the failed run did.

Nothing in either suite runs cpptraj, `MMPBSA.py`, a simulation or a real
parameterisation. Exporting the real topologies and timing the real runs are
integration checks on Epicac, where the prepared system and the trajectory
actually are.

## Commands to run on Epicac

From the repository root, with `conda activate murc-md`. Both scripts refuse an
existing output directory, so use a fresh one each time. Everything under
`runs/` is Git-ignored and is not backed up.

First, the tests that need this environment:

    python -m unittest discover -s tests -t tests \
        -p test_amber_export.py -v

Then stage 3a, the topology export (CPU, minutes):

    python python/export_amber_topologies.py \
      --system-dir runs/md_benchmark_system_spec_0106_20261218_retry1 \
      --out-dir    runs/mmgbsa_topologies_20261220_retry4 \
      --protein-chain A \
      --peptide-chain P \
      --igb 2 \
      --radius-set mbondi2 \
      --salt-concentration-molar 0.15

The single-point energy comparison is on by default and runs last. It
evaluates the dry complex twice on the Reference platform with no cutoff, so
it is all-pairs over about 7,200 atoms and the script will sit there for some
minutes with nothing to print; `topology_manifest.json` records how long it
took, under `validation.single_point_energy.seconds`. Add
`--no-single-point-energy` to skip it, which is recorded as *not verified*
rather than as a pass.

Check `validated` in the printed summary before going on. If it is `false`,
read `runs/mmgbsa_topologies_20261220_retry4/tleap_alternative.txt` and the
`validation` section of `topology_manifest.json`, and **stop**: the discrepancy
is a decision for the project record, not something to work around.

Then stage 3b, the timed runs (CPU, serial):

First the preflight, which costs seconds and processes nothing:

    python python/benchmark_mmgbsa_cost.py \
      --topology-dir   runs/mmgbsa_topologies_20261220_retry4 \
      --throughput-dir runs/md_throughput_spec_0106_20261218_opencl \
      --out-dir        runs/mmgbsa_preflight_20261221 \
      --snapshot-counts 5 20 \
      --preflight-only

If it names any unsupported key, stop there: the fix is to the input
generator, and nothing has been spent. Then the benchmark itself, which runs
the same check again before its first timed calculation:

    python python/benchmark_mmgbsa_cost.py \
      --topology-dir   runs/mmgbsa_topologies_20261220_retry4 \
      --throughput-dir runs/md_throughput_spec_0106_20261218_opencl \
      --out-dir        runs/mmgbsa_cost_20261221_retry3 \
      --expected-throughput-result-sha256 \
        070faa420d686c73635f14333a99d0f2a25f261a9a86c60d3b58804858d67861 \
      --snapshot-counts 5 20 \
      --projection-counts 50 100 500 \
      --processed-trajectory-format dcd \
      --run-timeout-seconds 7200

Outputs: `mmgbsa_cost_result.json`, `mmgbsa_cost_summary.txt`, the cpptraj
script and log, the processed trajectory, and one directory per run holding its
input file, its stdout and stderr, and its result files.

### Duration is not known in advance

No comparable MM/GBSA run has been measured in this project, so the two-hour
per-subprocess default is a bound, not an estimate. Twenty snapshots of a
7,000-atom dry complex at igb=2 would conventionally be minutes rather than
hours, but that is a general expectation and not a measurement of this machine.
If a run hits the timeout it is recorded as a failure with its duration, and
the limit can be raised with `--run-timeout-seconds`.

### Before reading the output

The processing time is the result. The energies are not, and they are not in
the result file. If the project later wants an MM/GBSA estimate that means
something, it needs an equilibrated trajectory, far denser sampling, the
nucleotide and the metals present with agreed parameters, and controls — each
of which is a separate decision, and none of which this benchmark supplies.
