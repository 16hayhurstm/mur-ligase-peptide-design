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
measures computational cost only. It has not been run.

The initial UMA model uses charge -3, annotated at pH 7.4. ANP
protonation, force-field parameters, manganese treatment and protein
protonation remain to be finalised. No MD has been run.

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
