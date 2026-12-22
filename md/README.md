# MurC OpenMM pilot

Initial preparation performed on Epicac on 7 December 2026.

## Recorded preparation

- Source: 1P3D.cif.
- Source SHA256: dba58d35a1eeedf1440abe536c930422cedadd5763d799bfc996761710a05689
- Selected components: protein A, manganese C/D, UMA E, ANP F, waters K.
- Resolved protein segment: residues 11–473; 463 residues.
- Missing terminal residues were not rebuilt.
- Initial pilot choice: free termini on the resolved segment.
- Converted 14 MSE residues to MET.
- Rebuilt 14 SD atoms and the terminal OXT atom.
- Repaired protein: 3,548 atoms; retained-atom displacement 0.0 Å.
- Saved repair script reproduced these counts and passed its atom checks.
- UMA and ANP match their CCD heavy-atom names: 49 and 31 respectively.

## Current status

Crystal component extraction and protein heavy-atom repair are scripted.
UMA chemical preparation is scripted; see ligand_preparation.md.

A separate protein-and-peptide throughput benchmark is scripted; see
throughput_benchmark.md. It excludes UMA, ANP, manganese and the
crystallographic waters so that ff14SB alone covers the system, and it
measures computational cost only. Stages 1 and 2 have been run on Epicac for
design spec_0106: 61,593 atoms, 51.68 ns/day on the RTX A6000 through OpenCL
mixed precision, 200 ps of timed MD sampled every 10 ps, no integration
failures.

The MM/GBSA processing-cost benchmark that consumes that trajectory is
scripted; see mmgbsa_cost_benchmark.md. It exports AMBER topologies from the
OpenMM force-field assignment and times serial CPU MMPBSA.py runs over 5 and
20 snapshots. It has been run on Epicac: topology preparation 323.52 s, then
388.92 s for 5 snapshots and 1,313.11 s for 20, a marginal cost of 61.61 s per
snapshot. It measures processing time only, parses no energy, and the
trajectory it uses is too short and too coarsely sampled, and the system too
incomplete, for any energy from it to bear on binding.

Both benchmarks are additionally scripted for HX2, as two short independent
Slurm jobs reusing the same prepared system, topologies and trajectory; see
hx2_benchmarks.md. They have not been run. An H200 through CUDA against an
A6000 through OpenCL compares two complete hardware and software stacks, not
two GPUs.

The initial UMA model uses charge -3, annotated at pH 7.4. ANP
protonation, force-field parameters, manganese treatment and protein
protonation remain to be finalised. The only MD run so far is the throughput
benchmark above, which excludes all four and is a cost measurement; no MD of
the catalytic complex has been run.

Environment records and preparation manifests are under
uma_pilot_20261207/. Large simulation outputs will be stored separately.

## Reproduce crystal extraction

From the repository root, with the murc-md environment active:

    python python/extract_md_complex.py data/1P3D.cif \
      --chains A C D E F K \
      --expected-sha256 dba58d35a1eeedf1440abe536c930422cedadd5763d799bfc996761710a05689 \
      --out-dir runs/md_complex_extraction_reproduction

Use a new output directory. The checked example retained 4,026 atoms
with zero coordinate round-trip error. Its verification manifest is
uma_pilot_20261207/metadata/crystal_extraction_verification.json.
