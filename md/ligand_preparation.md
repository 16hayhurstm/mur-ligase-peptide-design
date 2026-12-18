# MD ligand chemical preparation

This stage uses `python/prepare_md_ligand.py`, which depends on OpenMM, RDKit
and NumPy. It does not require the docking project's ligand helper modules.
Run the recipe from the repository root in the `murc-md` environment:

```bash
bash scripts/prepare_md_uma_reference.sh \
  data/1P3D.cif \
  md/uma_pilot_20261207/inputs/ccd/UMA.cif \
  runs/md_uma_chemistry_20261208
```

Use a fresh output directory. The script verifies the structure and CCD
checksums recorded during the pilot; neither source file is modified.

## UMA pilot choice

- Model annotation: pH 7.4. The script does not predict pKa or bound-state
  protonation; the selected state is an explicit modelling assumption.
- Deprotonate O2A and O2B in the diphosphate and O20 in the alanine carboxyl
  group. The resulting net formal charge is -3.
- Select the crystallographic UMA copy in canonical chain E of 1P3D.
- Preserve all 49 crystal heavy-atom positions. Generate 33 hydrogen atoms
  in the selected state; their positions still need relaxation in the complex.
- Retain the CCD tautomer. No alternative tautomers are enumerated.

## Checks and outputs

The neutral CCD ideal geometry is checked against its carbon R/S assignments.
Carbon stereochemistry is then checked in the selected chemical state against
the crystal geometry, after hydrogen addition, and after SDF serialization.
Phosphorus R/S annotations are not treated as validated stable stereocentres.
The saved SDF must retain the atom-name mapping, formal charge and heavy-atom
positions, with a coordinate tolerance of 0.001 angstrom.

Outputs are `ligand.sdf`, `ligand.pdb` and `ligand_preparation.json`. The JSON
records source and code checksums, software versions, explicit protonation
changes, atom mapping, formula, stereochemical checks and output checksums.
Atom-name properties are preserved in the SDF. The PDB is a coordinate copy;
the SDF supplies the explicit chemical graph for subsequent preparation.

The UMA test with the recorded source files and OpenMM 8.6.1 / RDKit 2026.09.3
gave 49 heavy atoms, 33 hydrogens, charge -3 and formula C23H33N4O20P2-3.
All 11 carbon stereocentres passed. The SDF heavy-atom coordinate difference
was below 1e-12 angstrom. Chemical-state checks also retained the bridge N-H
when constructing ANP -3 and -4 test states; these tests do not select the
bound-state protonation of ANP for MD.

This stage does not assign force-field atom types or partial charges, perform
MD, calculate binding energies, or establish experimental binding affinity.
