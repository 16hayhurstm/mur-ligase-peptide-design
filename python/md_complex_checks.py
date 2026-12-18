"""Structural checks for a MurC-peptide molecular-dynamics benchmark system.

This module holds every check that can be made with Gemmi and NumPy alone,
before OpenMM, PDBFixer or a force field is involved. It is deliberately
separable from `prepare_md_peptide_system.py` so that the checks can be
exercised on a machine without the MD environment, on small hand-built
fixtures whose answers are arithmetic.

What this module establishes
----------------------------
That two explicitly supplied coordinate files -- a repaired MurC protein chain
and a placed peptide -- describe one simulatable complex:

1. the protein chain is a single, contiguous, standard-residue polymer with no
   missing heavy atoms and complete termini;
2. the peptide chain is one standard linear peptide whose sequence is the
   sequence the caller named, with intact connectivity, L alpha carbons and a
   complete C-terminal carboxyl;
3. the two files are in **one coordinate frame**, checked against the receptor
   structure the peptide was aligned to rather than assumed from provenance;
4. nothing but the components this benchmark deliberately excludes (UMA, ANP,
   manganese, crystallographic water) is present, and anything else is refused;
5. the peptide and the protein are in contact without being fused.

What it does not establish
--------------------------
Nothing here is evidence of binding, of a correct pose, or of a system that
will parameterise. Force-field coverage, protonation and charge are decided in
the OpenMM stage and checked there. A complex that passes every check here is
a complex that can be *attempted*, nothing more.

Units and conventions
---------------------
All distances are Angstroms. Residues are keyed on (author residue number,
insertion code), matching `peptide_geometry`. The first model of each
structure is used.

Failure conditions
------------------
`MdSystemError` is raised, rather than recorded, for every condition that
makes the system unsimulatable or its interpretation ambiguous: an absent or
duplicated chain, a non-standard residue, a missing heavy atom, an internal
chain break, an incomplete terminus, a sequence mismatch, a frame
disagreement, or an unexplained component. A benchmark is not a cohort screen,
so there is no value in continuing past a defect and reporting it.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import gemmi
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import peptide_contacts  # noqa: E402
import peptide_geometry  # noqa: E402
import prepare_peptide_pose  # noqa: E402

SCHEMA = "mur-ligase-md-complex-checks/1"

# Components this benchmark excludes, with the reason each is excluded. They
# are named rather than inferred: a component absent from this mapping is
# refused, so an unexpected ion or buffer molecule stops the run instead of
# being dropped silently.
#
# None of these exclusions is a scientific finding. UMA is the reaction product
# that defines the pocket; ANP is an ATP analogue whose bound-state protonation
# and force-field parameters this project records as unresolved; manganese is a
# catalytic metal whose omission is a documented approximation carried over
# from the docking stages; the crystallographic waters are replaced by the
# TIP3P bulk added at solvation. Excluding them makes a protein-and-peptide
# system that ff14SB covers without any non-standard parameterisation, which
# is what a throughput measurement needs and is not a model of the catalytic
# complex.
EXCLUDED_COMPONENTS: Dict[str, str] = {
    "UMA": "reaction product defining the pocket; excluded for this benchmark",
    "ANP": "ATP analogue; parameters and bound protonation unresolved",
    "MN": "catalytic manganese; omission is a documented approximation",
    "HOH": "crystallographic water; replaced by the TIP3P bulk",
    "WAT": "crystallographic water; replaced by the TIP3P bulk",
    "DOD": "crystallographic heavy water; replaced by the TIP3P bulk",
}

# Maximum CA deviation, under the identity transform, between the protein to
# be simulated and the receptor the peptide was aligned to. Both files are
# written from the same deposited coordinates at PDB's three decimals, so
# agreement should be exact to rounding; 0.01 A leaves room for that rounding
# and for nothing else. A real frame disagreement is tens of Angstroms.
FRAME_TOLERANCE_ANGSTROM = 0.01

# Minimum protein CA atoms that must correspond to the alignment reference
# before a frame agreement is believed. A handful of matching atoms could
# agree by construction; a whole chain cannot.
MINIMUM_FRAME_CA_ATOMS = 50

# Below this heavy-atom separation the two molecules are not merely clashing
# but overlapping to a degree no minimiser recovers from: atoms share a
# position and the first force evaluation is meaningless. A benchmark system
# in this state is refused rather than minimised.
FUSED_ATOM_ANGSTROM = 1.0

# Above this separation the peptide is not in contact with the protein at all.
# A benchmark may legitimately simulate a weakly placed peptide, but a peptide
# with no contact at all usually means the two files are in different frames,
# which is the error this exists to catch early.
MAXIMUM_INTERFACE_SEPARATION_ANGSTROM = 5.0

# Disulfide SG-SG separation. A pair closer than this is bonded and needs the
# CYX residue variant rather than CYS; the pair is recorded here so the
# force-field stage can state which variant it used rather than inherit one.
#
# 3.0 A is deliberately OpenMM's own criterion, used by
# `Topology.createDisulfideBonds`. Matching it is the point: the preparation
# stage compares the pairs found here against the bonds OpenMM perceived, and
# a different threshold would make that comparison disagree for reasons that
# have nothing to do with the structure.
DISULFIDE_SG_ANGSTROM = 3.0


class MdSystemError(ValueError):
    """A condition that makes the benchmark system unsimulatable or ambiguous."""


def file_sha256(path: Path) -> str:
    """Return a file's SHA-256 digest."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_revision(repository_root: Path) -> Dict[str, object]:
    """Read the checked-out revision from .git, without invoking git.

    Read directly from the repository's own files because every state-changing
    Git operation in this project belongs to the user, and because a subprocess
    call would fail differently on a machine without git on PATH. Worktrees are
    handled: a worktree's `.git` is a file pointing at a per-worktree directory
    whose `commondir` names where the refs actually live.

    A commit hash alone cannot identify modified working code. Callers record
    the revision as provenance, not as evidence that the tree was clean.
    """
    git_dir = Path(repository_root) / ".git"
    try:
        if git_dir.is_file():
            pointer = git_dir.read_text().strip()
            if not pointer.startswith("gitdir:"):
                return {"revision": None, "reason": "unrecognised .git pointer"}
            git_dir = Path(pointer.split("gitdir:", 1)[1].strip())
            if not git_dir.is_absolute():
                git_dir = (Path(repository_root) / git_dir).resolve()

        search_dirs = [git_dir]
        common = git_dir / "commondir"
        if common.is_file():
            resolved = Path(common.read_text().strip())
            if not resolved.is_absolute():
                resolved = (git_dir / resolved).resolve()
            search_dirs.append(resolved)

        head = (git_dir / "HEAD").read_text().strip()
        if not head.startswith("ref:"):
            return {"revision": head, "reference": "detached HEAD"}
        reference = head.split("ref:", 1)[1].strip()
        for directory in search_dirs:
            loose = directory / reference
            if loose.is_file():
                return {
                    "revision": loose.read_text().strip(),
                    "reference": reference,
                }
            packed = directory / "packed-refs"
            if packed.is_file():
                for line in packed.read_text().splitlines():
                    if line.endswith(" " + reference):
                        return {
                            "revision": line.split()[0],
                            "reference": reference,
                        }
        return {
            "revision": None,
            "reference": reference,
            "reason": "reference not found in the repository",
        }
    except (OSError, IndexError) as error:
        return {"revision": None, "reason": f"could not be read: {error}"}


def software_versions() -> Dict[str, str]:
    """Record the versions of the libraries these checks depend on."""
    return {
        "python": sys.version.split()[0],
        "gemmi": gemmi.__version__,
        "numpy": np.__version__,
    }


def _residue_key(residue: gemmi.Residue) -> Tuple[int, str]:
    return residue.seqid.num, residue.seqid.icode.strip()


def _label(residue: gemmi.Residue) -> str:
    return f"{residue.name}{residue.seqid.num}{residue.seqid.icode.strip()}"


def heavy_atoms(residue: gemmi.Residue) -> List[gemmi.Atom]:
    """Return a residue's non-hydrogen atoms, in file order."""
    return [
        atom
        for atom in residue
        if atom.element not in (gemmi.Element("H"), gemmi.Element("D"))
    ]


def component_census(model: gemmi.Model) -> Dict[str, object]:
    """Census every non-amino-acid component in a model, by name and chain.

    Classification is by residue name through Gemmi's tabulated residues, the
    same discriminator `peptide_contacts.partition_sites` uses, so a retained
    cofactor sharing an author chain with the protein is still separated from
    it.
    """
    excluded: Dict[str, int] = {}
    unexplained: Dict[str, int] = {}
    chains: Dict[str, List[str]] = {}
    for chain in model:
        for residue in chain:
            if peptide_contacts.is_amino_acid_residue(residue.name):
                continue
            name = residue.name.strip().upper()
            target = excluded if name in EXCLUDED_COMPONENTS else unexplained
            target[name] = target.get(name, 0) + 1
            chains.setdefault(name, [])
            if chain.name not in chains[name]:
                chains[name].append(chain.name)
    return {
        "excluded_components": dict(sorted(excluded.items())),
        "unexplained_components": dict(sorted(unexplained.items())),
        "component_chains": {k: sorted(v) for k, v in sorted(chains.items())},
        "exclusion_reasons": {
            name: EXCLUDED_COMPONENTS[name] for name in sorted(excluded)
        },
        "note": (
            "Classification is by residue name, not by chain letter. Excluded "
            "components are dropped from this benchmark system by explicit "
            "decision; an unexplained component is refused."
        ),
    }


def select_chain(model: gemmi.Model, chain_name: str, role: str) -> gemmi.Chain:
    """Return the single chain with this name, refusing zero or several.

    A duplicated chain identifier is fatal rather than resolved by taking the
    first: 1P3D holds two MurC copies, and picking one by file order is not a
    scientific choice.
    """
    matches = [chain for chain in model if chain.name == chain_name]
    if not matches:
        raise MdSystemError(
            f"{role} chain {chain_name!r} not found. Chains present: "
            f"{[chain.name for chain in model]}"
        )
    if len(matches) > 1:
        raise MdSystemError(
            f"{role} chain {chain_name!r} appears {len(matches)} times; the "
            "selection would be ambiguous."
        )
    return matches[0]


def chain_from_residues(name: str, residues: Sequence[gemmi.Residue]) -> gemmi.Chain:
    """Return a chain holding exactly these residues, under this chain name.

    Used wherever a check must see the protein alone: the prepared receptor
    carries ANP in the same author chain as the protein, so passing the chain
    as read would pool the two. Gemmi copies a residue on `add_residue`, so the
    caller's residues are untouched.
    """
    chain = gemmi.Chain(name)
    for residue in residues:
        chain.add_residue(residue)
    return chain


def check_standard_residues(
    residues: Sequence[gemmi.Residue], role: str
) -> Dict[str, object]:
    """Require every residue to be a standard amino acid with all heavy atoms.

    Reuses `peptide_geometry.inspect_peptide_residues`, which is the project's
    existing per-residue atom-completeness and alpha-carbon configuration
    check, so the protein and the peptide are judged by one implementation.

    Hydrogens are not expected and are not counted: every input to this stage
    is a heavy-atom structure, and hydrogens are assigned later at a stated pH.
    """
    findings = peptide_geometry.inspect_peptide_residues(
        chain_from_residues("X", residues)
    )

    nonstandard = [f.as_dict() for f in findings if f.note]
    if nonstandard:
        raise MdSystemError(
            f"{role}: non-standard residue(s) "
            f"{[f['name'] + f['author_seqid'] for f in nonstandard]}. ff14SB "
            "covers standard residues only; a non-standard residue needs "
            "parameters chosen and recorded, which this benchmark does not do."
        )
    incomplete = [f.as_dict() for f in findings if f.missing_atoms]
    if incomplete:
        missing_by_residue = [
            (f["name"] + f["author_seqid"], f["missing_atoms"])
            for f in incomplete
        ]
        raise MdSystemError(
            f"{role}: missing heavy atoms in {missing_by_residue}. "
            "This stage does not reconstruct them: an absent side-chain atom "
            "is a defect in the input, and rebuilding it silently would put an "
            "invented coordinate into the benchmark."
        )
    non_l = [f.as_dict() for f in findings if f.configuration == "D"]
    if non_l:
        raise MdSystemError(
            f"{role}: non-L alpha carbon(s) "
            f"{[f['name'] + f['author_seqid'] for f in non_l]}. ff14SB "
            "parameterises L-amino acids."
        )
    unexpected = {
        f.name + f.author_seqid: f.unexpected_atoms
        for f in findings
        if f.unexpected_atoms
    }
    if unexpected:
        raise MdSystemError(
            f"{role}: unexpected atom name(s) {unexpected}. An atom the "
            "residue template does not define will not be typed by the force "
            "field; its identity must be resolved, not ignored."
        )
    return {
        "residues": len(findings),
        "heavy_atoms": sum(len(heavy_atoms(r)) for r in residues),
        "residue_names": sorted({f.name for f in findings}),
        "glycine_residues": sum(1 for f in findings if f.name == "GLY"),
        "alpha_carbons_L": sum(1 for f in findings if f.configuration == "L"),
        "alpha_carbons_without_centre": sum(
            1 for f in findings if f.configuration is None
        ),
        "all_atoms_complete": True,
        "all_calpha_L_or_glycine": True,
    }


def numbering_continuity(
    residues: Sequence[gemmi.Residue], role: str
) -> Dict[str, object]:
    """Report gaps in author residue numbering, and refuse an internal gap.

    A gap in numbering is how an unresolved loop presents itself. Simulating
    across one means either rebuilding the loop, which invents coordinates, or
    leaving two fragments whose new termini carry formal charges in the middle
    of the protein. Both change the system being measured, so a gap stops the
    run and is reported for a decision.

    Insertion codes are treated as part of the numbering: a residue carrying
    one is not a gap, and a run of them is reported so it cannot be mistaken
    for consecutive numbering.
    """
    numbers = [residue.seqid.num for residue in residues]
    insertion_codes = [
        _label(residue) for residue in residues if residue.seqid.icode.strip()
    ]
    gaps = [
        {
            "after": _label(residues[index]),
            "before": _label(residues[index + 1]),
            "missing_numbers": numbers[index + 1] - numbers[index] - 1,
        }
        for index in range(len(residues) - 1)
        if numbers[index + 1] - numbers[index] > 1
    ]
    if gaps:
        raise MdSystemError(
            f"{role}: gap(s) in author residue numbering {gaps}. Missing "
            "residues are not reconstructed here; the gap is a structural "
            "defect that must be resolved as a recorded decision."
        )
    descending = [
        f"{numbers[i]} -> {numbers[i + 1]}"
        for i in range(len(numbers) - 1)
        if numbers[i + 1] < numbers[i]
    ]
    if descending:
        raise MdSystemError(
            f"{role}: author residue numbering is not ascending at "
            f"{descending}; the polymer order cannot be read from the file."
        )
    return {
        "first_residue": _label(residues[0]),
        "last_residue": _label(residues[-1]),
        "first_author_number": numbers[0],
        "last_author_number": numbers[-1],
        "residues": len(residues),
        "numbering_contiguous": True,
        "residues_with_insertion_codes": insertion_codes,
    }


def connectivity(residues: Sequence[gemmi.Residue], role: str) -> Dict[str, object]:
    """Measure consecutive C-N distances, refusing a break.

    Reuses `prepare_peptide_pose.peptide_bond_findings`, so the acceptance
    window and the break threshold are the project's existing ones rather than
    a second set of numbers. A bond outside the window is reported but not
    fatal: a structure predictor's output is not restrained to a
    crystallographic library, and minimisation under the force field is what
    resolves a strained bond. A break is fatal, because it means the chain is
    not one molecule and the force field would place charged termini mid-chain.
    """
    findings = prepare_peptide_pose.peptide_bond_findings(residues)
    if findings["unmeasurable_bonds"]:
        raise MdSystemError(
            f"{role}: unmeasurable peptide bond(s) "
            f"{findings['unmeasurable_bonds']}"
        )
    if findings["chain_breaks"]:
        raise MdSystemError(
            f"{role}: chain broken at {findings['chain_breaks']}. The polymer "
            "is not one molecule; simulating it would introduce new termini "
            "whose protonation nobody chose."
        )
    return findings


def termini(residues: Sequence[gemmi.Residue], role: str) -> Dict[str, object]:
    """Require both termini to be chemically complete.

    Reuses `prepare_peptide_pose.terminus_findings`. A C-terminal residue with
    no OXT is refused here, where `prepare_peptide_pose` only reports it: a
    ff14SB C-terminal residue is a carboxylate with two oxygens, so the atom is
    not optional, and placing it is a decision belonging to the peptide
    preparation stage that already implements it
    (`prepare_peptide_ligand.py --place-c-terminal-oxt`).
    """
    try:
        findings = prepare_peptide_pose.terminus_findings(residues)
    except prepare_peptide_pose.PoseError as error:
        raise MdSystemError(f"{role}: {error}") from error
    if findings["termini_require_a_decision"]:
        raise MdSystemError(
            f"{role}: C-terminal residue {findings['c_terminal_residue']} has "
            "no OXT, so the carboxyl group is incomplete. Supply the structure "
            "whose OXT was placed as a recorded decision; this stage does not "
            "place atoms."
        )
    if "N" not in findings["n_terminal_atoms"]:
        raise MdSystemError(
            f"{role}: N-terminal residue {findings['n_terminal_residue']} has "
            "no backbone nitrogen."
        )
    return findings


def protonation_sensitive_residues(
    residues: Sequence[gemmi.Residue],
) -> Dict[str, object]:
    """Name every residue whose protonation the hydrogen-assignment stage must choose.

    These are listed by residue, not merely counted, because the force-field
    stage has to state which variant it used for each one, and a count cannot
    be checked against a list of variants.
    """
    groups: Dict[str, List[str]] = {}
    for residue in residues:
        if residue.name in ("HIS", "ASP", "GLU", "LYS", "CYS", "TYR", "ARG"):
            groups.setdefault(residue.name, []).append(_label(residue))
    return {
        "residues_by_name": {k: groups[k] for k in sorted(groups)},
        "histidines": groups.get("HIS", []),
        "cysteines": groups.get("CYS", []),
        "note": (
            "Hydrogen assignment chooses a variant for each of these. The "
            "variant actually used is recorded by the force-field stage; this "
            "list exists so that record can be checked for completeness."
        ),
    }


def disulfide_candidates(
    residues: Sequence[gemmi.Residue],
    threshold_angstrom: float = DISULFIDE_SG_ANGSTROM,
) -> Dict[str, object]:
    """Report SG-SG pairs close enough to be disulfide bonded.

    A bonded pair needs the CYX variant and an explicit bond; a free thiol
    needs CYS. OpenMM perceives this from the same distance, so the pairs are
    reported here to be checked against what it perceived, rather than trusted
    to it.
    """
    thiols = []
    for residue in residues:
        if residue.name != "CYS":
            continue
        try:
            position = residue["SG"][0].pos
        except (IndexError, RuntimeError, KeyError):
            raise MdSystemError(
                f"Cysteine {_label(residue)} has no SG atom; its thiol state "
                "cannot be assessed."
            ) from None
        thiols.append((_label(residue), np.asarray(position.tolist(), float)))

    pairs = []
    for i in range(len(thiols)):
        for j in range(i + 1, len(thiols)):
            distance = float(np.linalg.norm(thiols[i][1] - thiols[j][1]))
            if distance <= threshold_angstrom:
                pairs.append(
                    {
                        "residues": [thiols[i][0], thiols[j][0]],
                        "sg_sg_angstrom": round(distance, 4),
                    }
                )
    return {
        "cysteines": [label for label, _ in thiols],
        "threshold_angstrom": threshold_angstrom,
        "disulfide_pairs": pairs,
        "free_thiols_expected": len(thiols) - 2 * len(pairs),
    }


def check_protein_chain(
    model: gemmi.Model, chain_name: str
) -> Tuple[gemmi.Chain, List[gemmi.Residue], Dict[str, object]]:
    """Run the protein-side checks, returning chain, residues and record."""
    chain = select_chain(model, chain_name, "Protein")
    residues = peptide_geometry.amino_acid_residues(chain)
    if not residues:
        raise MdSystemError(
            f"Protein chain {chain_name!r} holds no amino-acid residues."
        )
    record: Dict[str, object] = {
        "chain": chain_name,
        "composition": check_standard_residues(residues, "Protein"),
        "numbering": numbering_continuity(residues, "Protein"),
        "connectivity": connectivity(residues, "Protein"),
        "termini": termini(residues, "Protein"),
        "protonation_sensitive": protonation_sensitive_residues(residues),
        "disulfides": disulfide_candidates(residues),
        "sequence": peptide_geometry.one_letter_sequence(chain),
    }
    return chain, residues, record


def check_peptide_chain(
    model: gemmi.Model, designed_sequence: str, expected_chain: Optional[str] = None
) -> Tuple[gemmi.Chain, List[gemmi.Residue], Dict[str, object]]:
    """Run every peptide-side check and return the chain, its residues and the record.

    The peptide chain is identified by exact one-letter sequence match, never
    by chain length or order, reusing
    `peptide_geometry.identify_chain_by_sequence`. `expected_chain` is checked
    against the identified chain when given; it never selects it.
    """
    chain = peptide_geometry.identify_chain_by_sequence(model, designed_sequence)
    if expected_chain is not None and chain.name != expected_chain:
        raise MdSystemError(
            f"The designed sequence identifies chain {chain.name!r}, not the "
            f"expected chain {expected_chain!r}."
        )
    residues = peptide_geometry.amino_acid_residues(chain)
    if len(residues) != len(designed_sequence.strip()):
        raise MdSystemError(
            f"Peptide chain {chain.name!r} holds {len(residues)} residues but "
            f"the designed sequence has {len(designed_sequence.strip())}."
        )
    disulfides = disulfide_candidates(residues)
    if disulfides["disulfide_pairs"]:
        raise MdSystemError(
            "Peptide carries an intramolecular disulfide "
            f"{disulfides['disulfide_pairs']}. This stage prepares a standard "
            "linear peptide; a cyclised one needs its bond and the CYX "
            "variants declared as a recorded decision."
        )
    record: Dict[str, object] = {
        "chain": chain.name,
        "chain_selection": "exact one-letter sequence match",
        "designed_sequence": designed_sequence.strip().upper(),
        "observed_sequence": peptide_geometry.one_letter_sequence(chain),
        "composition": check_standard_residues(residues, "Peptide"),
        "numbering": numbering_continuity(residues, "Peptide"),
        "connectivity": connectivity(residues, "Peptide"),
        "termini": termini(residues, "Peptide"),
        "protonation_sensitive": protonation_sensitive_residues(residues),
        "disulfides": disulfides,
        "linear": True,
    }
    return chain, residues, record


def frame_agreement(
    protein_chain: gemmi.Chain,
    reference_chain: gemmi.Chain,
    tolerance_angstrom: float = FRAME_TOLERANCE_ANGSTROM,
    minimum_matched: int = MINIMUM_FRAME_CA_ATOMS,
) -> Dict[str, object]:
    """Check that the protein and the alignment reference share one frame.

    The peptide was carried into the frame of the **prepared receptor** by one
    rigid transform. The protein simulated here was repaired independently
    from the deposited coordinates. Whether those two frames coincide is a fact
    about the files, not something provenance can settle, so it is measured:
    corresponding CA atoms are compared **under the identity transform**, with
    no fitting of any kind. A fit would succeed whatever the frames were and so
    could not detect the error this exists to catch.

    Correspondence is `peptide_geometry.ca_correspondence`, on (author number,
    insertion code) with residue-name equality, so a renumbered or renamed
    residue is skipped and reported rather than silently paired.
    """
    mobile, reference, skipped = peptide_geometry.ca_correspondence(
        protein_chain, reference_chain
    )
    if len(mobile) < minimum_matched:
        raise MdSystemError(
            f"Only {len(mobile)} CA atoms correspond between protein chain "
            f"{protein_chain.name!r} and reference chain "
            f"{reference_chain.name!r}; at least {minimum_matched} are needed "
            "to establish that they are the same protein in the same "
            f"numbering. Skipped: {skipped[:10]}"
        )
    deviations = np.asarray(
        [a.dist(b) for a, b in zip(mobile, reference)], dtype=float
    )
    maximum = float(deviations.max())
    worst_index = int(np.argmax(deviations))
    record = {
        "matched_ca_atoms": len(mobile),
        "skipped_residues": skipped,
        "maximum_ca_deviation_angstrom": round(maximum, 6),
        "mean_ca_deviation_angstrom": round(float(deviations.mean()), 6),
        "worst_matched_index": worst_index,
        "tolerance_angstrom": tolerance_angstrom,
        "method": (
            "identity transform; corresponding CA atoms compared where they "
            "stand. Nothing is fitted, because a fit would hide a frame "
            "disagreement rather than reveal it."
        ),
        "frames_agree": bool(maximum <= tolerance_angstrom),
    }
    if not record["frames_agree"]:
        raise MdSystemError(
            f"Protein chain {protein_chain.name!r} and the peptide's alignment "
            f"reference differ by up to {maximum:.4f} A on CA atoms, above the "
            f"{tolerance_angstrom} A tolerance. The peptide's placement is "
            "expressed in the reference frame, so the two files cannot be "
            "merged into one complex until this is resolved."
        )
    return record


def interface_report(
    protein_chain: gemmi.Chain,
    peptide_chain: gemmi.Chain,
    contact_cutoff: float = peptide_contacts.DEFAULT_CONTACT_CUTOFF,
    clash_overlap_tolerance: float = peptide_contacts.DEFAULT_CLASH_OVERLAP_TOLERANCE,
    fused_angstrom: float = FUSED_ATOM_ANGSTROM,
    maximum_separation_angstrom: float = MAXIMUM_INTERFACE_SEPARATION_ANGSTROM,
) -> Dict[str, object]:
    """Measure the protein-peptide interface, refusing a fused or absent one.

    Reuses `peptide_contacts`, so the radii, the contact cutoff and the clash
    definition are the project's existing ones. Residual clashes are recorded
    and are **not** fatal: relieving them is what minimisation is for, and this
    benchmark measures the cost of simulating the system it was given. Two
    conditions are fatal, for different reasons. Atoms closer than
    `fused_angstrom` share a position, and no minimiser recovers a sensible
    geometry from that. A minimum separation above
    `maximum_separation_angstrom` means the peptide touches nothing, which in
    practice means the two files were not in one frame after all.
    """
    protein_sites = peptide_contacts.collect_sites(protein_chain)
    peptide_sites = peptide_contacts.collect_sites(peptide_chain)
    protein_protein, non_protein, census = peptide_contacts.partition_sites(
        protein_sites
    )
    if non_protein:
        raise MdSystemError(
            "The protein selection still carries non-amino-acid atoms: "
            f"{census.as_dict()['non_amino_acid_components']}"
        )
    report = peptide_contacts.contact_report(
        peptide_sites,
        protein_protein,
        target_description=(
            f"MurC protein, author chain {protein_chain.name}, amino-acid "
            "residues only"
        ),
        contact_cutoff=contact_cutoff,
        clash_overlap_tolerance=clash_overlap_tolerance,
    )
    minimum = report["minimum_distance_angstrom"]
    if minimum is None:
        raise MdSystemError(
            "No protein-peptide distance is defined; one atom set is empty."
        )
    if minimum < fused_angstrom:
        raise MdSystemError(
            f"Closest protein-peptide heavy atoms are {minimum} A apart "
            f"({report['closest_pair']['first']['label']} to "
            f"{report['closest_pair']['second']['label']}), below the "
            f"{fused_angstrom} A fusion threshold. The atoms share a position; "
            "minimisation cannot resolve this."
        )
    if minimum > maximum_separation_angstrom:
        raise MdSystemError(
            f"Closest protein-peptide heavy atoms are {minimum} A apart, above "
            f"the {maximum_separation_angstrom} A contact threshold. The "
            "peptide is not in contact with the protein; check that both files "
            "are in the same frame and that the intended pose was supplied."
        )
    return {
        "contacts": report,
        "clash_summary": peptide_contacts.clash_summary([report]),
        "fusion_threshold_angstrom": fused_angstrom,
        "maximum_separation_threshold_angstrom": maximum_separation_angstrom,
        "interpretation": (
            "Geometric contacts only. Residual clashes are recorded and are "
            "not treated as blocking: minimisation precedes the timed blocks, "
            "and this benchmark measures the cost of simulating the system "
            "supplied, not the quality of the pose."
        ),
    }


def check_protein_provenance(
    record: Dict[str, object], composition: Dict[str, object], chain_name: str
) -> Dict[str, object]:
    """Cross-check a `repair_md_protein.py` record against the structure read.

    `repair_md_protein.py` does not checksum its own output, so the record
    cannot be bound to these bytes by digest. The agreement established here is
    therefore on **counts and declarations**: the chain, residue count and
    heavy-atom count must match, hydrogens must not have been added, and no
    missing residue may have been rebuilt. That is weaker than a digest, and
    the record says so rather than implying a stronger link.
    """
    required = (
        "protein_chain",
        "protein_residues",
        "protein_atoms",
        "hydrogens_added",
        "missing_residues_rebuilt",
        "replacements",
        "added_atoms",
        "terminal_model",
    )
    absent = [key for key in required if key not in record]
    if absent:
        raise MdSystemError(
            f"Protein provenance record is missing {absent}. Supply the "
            "protein_repair.json written by repair_md_protein.py."
        )
    if record["protein_chain"] != chain_name:
        raise MdSystemError(
            f"Protein provenance records chain {record['protein_chain']!r} but "
            f"chain {chain_name!r} was selected."
        )
    if record["protein_residues"] != composition["residues"]:
        raise MdSystemError(
            f"Protein provenance records {record['protein_residues']} residues "
            f"but the structure holds {composition['residues']}."
        )
    if record["protein_atoms"] != composition["heavy_atoms"]:
        raise MdSystemError(
            f"Protein provenance records {record['protein_atoms']} atoms but "
            f"the structure holds {composition['heavy_atoms']} heavy atoms."
        )
    if record["hydrogens_added"]:
        raise MdSystemError(
            "Protein provenance states hydrogens were already added. This "
            "stage assigns hydrogens itself at a stated pH and must start from "
            "a heavy-atom structure."
        )
    if record["missing_residues_rebuilt"]:
        raise MdSystemError(
            "Protein provenance states missing residues were rebuilt. Rebuilt "
            "residues are invented coordinates; their use in this benchmark "
            "would have to be a separate recorded decision."
        )
    return {
        "agreement": "counts and declarations",
        "chain": record["protein_chain"],
        "residues": record["protein_residues"],
        "heavy_atoms": record["protein_atoms"],
        "residue_replacements": record["replacements"],
        "atoms_added_by_repair": record["added_atoms"],
        "terminal_model": record["terminal_model"],
        "limitation": (
            "repair_md_protein.py does not checksum its own output, so this "
            "record is tied to the structure by counts and declarations, not "
            "by digest. A different file with the same counts would pass."
        ),
    }


def check_peptide_provenance(
    pose_record: Dict[str, object],
    designed_sequence: str,
    design_id: str,
    reference_sha256: str,
) -> Dict[str, object]:
    """Cross-check a `prepare_peptide_pose.py` record and bind the frame reference.

    The pose record names the receptor structure the peptide was aligned to and
    records its digest. That digest is required to equal the digest of the
    reference file supplied here, which is what makes the frame check a check
    of the right reference rather than of whatever file was to hand.
    """
    required = (
        "designed_sequence",
        "design_id",
        "inputs",
        "structure_intact",
        "blocking_issues",
    )
    absent = [key for key in required if key not in pose_record]
    if absent:
        raise MdSystemError(
            f"Peptide pose record is missing {absent}. Supply the "
            "<design>_pose.json written by prepare_peptide_pose.py."
        )
    wanted = designed_sequence.strip().upper()
    if str(pose_record["designed_sequence"]).strip().upper() != wanted:
        raise MdSystemError(
            f"Pose record is for sequence {pose_record['designed_sequence']!r}, "
            f"not {wanted!r}."
        )
    if str(pose_record["design_id"]) != design_id:
        raise MdSystemError(
            f"Pose record is for design {pose_record['design_id']!r}, not "
            f"{design_id!r}."
        )
    if not pose_record["structure_intact"]:
        raise MdSystemError(
            "Pose record reports the peptide structure is not intact: "
            f"{pose_record['blocking_issues']}"
        )
    recorded = str(pose_record["inputs"].get("reference_structure_sha256", ""))
    if not recorded:
        raise MdSystemError(
            "Pose record does not record the alignment reference's checksum, "
            "so the frame check cannot be tied to the right reference."
        )
    if recorded != reference_sha256:
        raise MdSystemError(
            "The frame reference supplied is not the structure the peptide was "
            f"aligned to: record {recorded}, supplied {reference_sha256}."
        )
    return {
        "design_id": design_id,
        "designed_sequence": wanted,
        "pose_structure_intact": True,
        "pose_blocking_issues": pose_record["blocking_issues"],
        "alignment_reference": pose_record["inputs"].get("reference_structure"),
        "alignment_reference_sha256": recorded,
        "alignment_reference_chain": pose_record["inputs"].get("reference_chain"),
        "protein_superposition": pose_record.get("protein_superposition"),
        "limitation": (
            "The pose record describes the aligned peptide written by "
            "prepare_peptide_pose.py. Where OXT was placed afterwards, the "
            "simulated coordinates are that file plus one constructed atom; "
            "the ligand record supplied separately is what ties the two."
        ),
    }


def merged_complex_structure(
    protein_residues: Sequence[gemmi.Residue],
    peptide_residues: Sequence[gemmi.Residue],
    protein_chain_id: str,
    peptide_chain_id: str,
) -> gemmi.Structure:
    """Build the two-chain benchmark complex, protein first, peptide second.

    Only heavy atoms are carried across, because every input to this stage is a
    heavy-atom structure and hydrogens are assigned later at a stated pH; any
    hydrogen already present would be one nobody chose. Coordinates are copied
    unchanged: no transform is applied to either molecule anywhere in this
    stage, which is what keeps the peptide's placement relative to the protein
    exactly as the pose stage established it.

    The protein is written first so that the solvated topology's atom order
    begins with the receptor, which is what the MM/GBSA partitioning recorded
    by the preparation stage depends on.
    """
    if protein_chain_id == peptide_chain_id:
        raise MdSystemError(
            f"Protein and peptide would share chain identifier "
            f"{protein_chain_id!r}; the two molecules must be distinguishable "
            "in the topology."
        )
    structure = gemmi.Structure()
    structure.name = "murc_peptide_benchmark"
    structure.spacegroup_hm = "P 1"
    structure.cell = gemmi.UnitCell(1, 1, 1, 90, 90, 90)
    model = gemmi.Model("1")
    for chain_id, residues in (
        (protein_chain_id, protein_residues),
        (peptide_chain_id, peptide_residues),
    ):
        chain = gemmi.Chain(chain_id)
        for residue in residues:
            copied = gemmi.Residue()
            copied.name = residue.name
            copied.seqid = residue.seqid
            copied.het_flag = "A"
            for atom in heavy_atoms(residue):
                new_atom = gemmi.Atom()
                new_atom.name = atom.name
                new_atom.element = atom.element
                new_atom.occ = atom.occ
                new_atom.b_iso = atom.b_iso
                new_atom.pos = gemmi.Position(atom.pos.x, atom.pos.y, atom.pos.z)
                copied.add_atom(new_atom)
            chain.add_residue(copied)
        model.add_chain(chain)
    structure.add_model(model)
    structure.setup_entities()
    return structure


def check_oxt_provenance(
    ligand_record: Dict[str, object], aligned_pdb_sha256: Optional[str]
) -> Dict[str, object]:
    """Cross-check a `prepare_peptide_ligand.py` record for the placed OXT.

    The peptide simulated here carries an OXT that is constructed, not
    predicted. Its construction belongs to the ligand preparation stage, and
    this check requires that stage's record to say so explicitly, so the
    constructed atom is visible in the benchmark's own manifest rather than
    buried one file away.
    """
    if "c_terminal_oxt" not in ligand_record:
        raise MdSystemError(
            "Peptide ligand record is missing 'c_terminal_oxt'. Supply the "
            "<design>_ligand.json written by prepare_peptide_ligand.py."
        )
    oxt = ligand_record["c_terminal_oxt"]
    if not oxt.get("placed"):
        raise MdSystemError(
            "Peptide ligand record states no OXT was placed "
            f"({oxt.get('reason')}), but the structure supplied carries one. "
            "The constructed atom's provenance is unaccounted for."
        )
    recorded_input = str(
        ligand_record.get("inputs", {}).get("aligned_peptide_pdb_sha256", "")
    )
    if aligned_pdb_sha256 is not None and recorded_input != aligned_pdb_sha256:
        raise MdSystemError(
            "The ligand record was made from a different aligned peptide than "
            f"the pose record describes: {recorded_input} vs "
            f"{aligned_pdb_sha256}."
        )
    return {
        "oxt_placed": True,
        "oxt_geometry": oxt,
        "aligned_peptide_pdb_sha256": recorded_input,
        "limitation": (
            "OXT is idealised geometry, not predicted geometry. It is one "
            "constructed atom in the simulated peptide and is recorded as such."
        ),
    }
