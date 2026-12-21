"""Frame selection, input generation and cost arithmetic for the MM/GBSA benchmark.

Stage three of the MurC-peptide throughput benchmark measures how long
`MMPBSA.py` takes on an existing trajectory. This module holds the parts of
that stage which are arithmetic or text generation, and it imports nothing
beyond the standard library, so every one of them can be checked on a machine
with no AmberTools, no OpenMM and no ParmEd.

What is being measured, and what is not
---------------------------------------
Processing time. Nothing here computes, parses or reports an interaction
energy. The trajectory this stage consumes is 200 ps of unequilibrated
dynamics of a system that contains neither the nucleotide nor the catalytic
metals, sampled every 10 ps, so an MM/GBSA average over it is not a binding
free energy and must never be reported as one. Measuring the cost of a
calculation is a separate question from whether its result would mean
anything, and only the first is asked here.

Definitions used throughout
---------------------------
`snapshot`
    One trajectory frame passed to `MMPBSA.py`. The count requested and the
    count the calculation actually used are recorded separately: a selection
    that silently yielded a different number would make the per-snapshot cost
    wrong in proportion.

`fixed_overhead_seconds`
    The intercept of a straight line through the measured (snapshots, seconds)
    points. It stands for the work done once per invocation -- process start,
    topology reading, trajectory indexing, the writing of outputs -- as
    distinct from the marginal cost of one more snapshot. Two points determine
    a line exactly and therefore cannot show that the relationship is linear;
    `linearity_checked` records that it was not.
"""

from __future__ import annotations

import math
import re
import struct
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

SCHEMA = "mur-ligase-md-mmgbsa-cost/1"

ANGSTROMS_PER_NANOMETRE = 10.0

# Tolerances on a periodic box compared between two records of it. The length
# tolerance is PDB's own three-decimal resolution in Angstroms: a box read from
# a CRYST1 record is rounded to three decimals while the same box in a
# serialised OpenMM system is not, so they differ in the fourth decimal for
# that reason alone. Anything larger is a different box.
BOX_LENGTH_TOLERANCE_ANGSTROM = 0.002
BOX_ANGLE_TOLERANCE_DEGREES = 0.01

# Residue names stripped from the trajectory before MM/GBSA. TIP3P water is
# written as HOH by OpenMM's PDB writer and as WAT by AMBER's; both are listed
# so the mask does not depend on which tool wrote the topology being stripped.
# The counter-ions are the Na+ and Cl- that neutralised the solute and supplied
# the requested salt, and they are solvent for this purpose.
SOLVENT_RESIDUE_NAMES = ("WAT", "HOH", "NA", "Na+", "CL", "Cl-")

# The Generalised Born model this benchmark uses, and the radii that go with
# it. igb=2 is Onufriev-Bashford-Case GB-OBC model I (Onufriev, Bashford and
# Case 2004), one of the two conventional choices in AMBER for proteins, and
# mbondi2 is the radius set derived for it; using igb=2 with any other set is
# a documented mismatch rather than a free choice. Recorded in the result so
# the pairing is never left implicit.
DEFAULT_IGB = 2
DEFAULT_RADIUS_SET = "mbondi2"
IGB_RADIUS_SETS = {
    1: "mbondi",
    2: "mbondi2",
    5: "mbondi2",
    7: "bondi",
    8: "mbondi3",
}
IGB_DESCRIPTIONS = {
    1: "Hawkins-Cramer-Truhlar pairwise GB",
    2: "Onufriev-Bashford-Case GB-OBC model I",
    5: "Onufriev-Bashford-Case GB-OBC model II",
    7: "GBn",
    8: "GBn2",
}


class MmgbsaCostError(ValueError):
    """A quantity or selection from which a cost measurement cannot be made."""


def solvent_strip_mask(
    residue_names: Sequence[str] = SOLVENT_RESIDUE_NAMES,
) -> str:
    """Return the cpptraj residue mask that selects explicit solvent and ions.

    cpptraj residue masks are comma-separated names after a colon. The mask
    selects what is *removed*; everything else, which is the protein and the
    peptide, is kept. A residue name that is absent from the topology simply
    selects nothing, so listing both water-naming conventions is harmless.
    """
    if not residue_names:
        raise MmgbsaCostError("A strip mask needs at least one residue name.")
    return ":" + ",".join(residue_names)


def residue_range_mask(first_residue: int, last_residue: int) -> str:
    """Return a one-based cpptraj/AMBER residue-range mask.

    AMBER masks are one-based and inclusive at both ends, whereas the atom and
    residue indices recorded by the preparation stage are zero-based. The
    conversion is the caller's, and this function refuses a range that is not
    already one-based and ordered rather than guessing which convention it was
    handed.
    """
    if first_residue < 1:
        raise MmgbsaCostError(
            f"Residue masks are one-based; got first residue {first_residue}."
        )
    if last_residue < first_residue:
        raise MmgbsaCostError(
            f"Residue range {first_residue}-{last_residue} is empty or reversed."
        )
    return f":{first_residue}-{last_residue}"


def frame_selection(
    total_frames: int, requested_snapshots: int, start_frame: int = 1
) -> Dict[str, object]:
    """Choose evenly spaced frames, refusing a selection of the wrong size.

    `MMPBSA.py` selects frames by `startframe`, `endframe` and `interval`, all
    one-based and inclusive, so a requested snapshot count has to be turned
    into those three numbers. The interval is the largest that still fits the
    requested number of snapshots into the trajectory, which spreads them as
    widely as the frames allow.

    The realised count is computed from the three numbers and required to
    equal the request. A selection that yielded a different number would not
    fail: it would produce a cost per snapshot that is wrong by exactly the
    ratio, which is the error this refusal exists to prevent.

    Selections made with the same `start_frame` are nested: the 5-snapshot set
    is a subset of the 20-snapshot set when the intervals are multiples. Use
    `selections_are_nested` to check it rather than assuming it.
    """
    if total_frames < 1:
        raise MmgbsaCostError(
            f"The trajectory holds {total_frames} frames; there is nothing to "
            "process."
        )
    if requested_snapshots < 1:
        raise MmgbsaCostError(
            f"Requested snapshot count must be positive, got "
            f"{requested_snapshots}."
        )
    if start_frame < 1:
        raise MmgbsaCostError(
            f"Frame numbering is one-based; got start frame {start_frame}."
        )
    available = total_frames - start_frame + 1
    if requested_snapshots > available:
        raise MmgbsaCostError(
            f"{requested_snapshots} snapshots were requested but only "
            f"{available} frames are available from frame {start_frame} of "
            f"{total_frames}. Run the MD stage for longer or save more often; "
            "do not reuse a frame."
        )
    interval = available // requested_snapshots
    end_frame = start_frame + interval * (requested_snapshots - 1)
    frames = list(range(start_frame, end_frame + 1, interval))
    if len(frames) != requested_snapshots:
        raise MmgbsaCostError(
            f"Selection startframe={start_frame} endframe={end_frame} "
            f"interval={interval} yields {len(frames)} frames, not the "
            f"{requested_snapshots} requested."
        )
    return {
        "requested_snapshots": int(requested_snapshots),
        "total_frames_available": int(total_frames),
        "start_frame": int(start_frame),
        "end_frame": int(end_frame),
        "interval": int(interval),
        "frames": frames,
        "frames_are_one_based": True,
        "note": (
            "Frame numbers are one-based and inclusive, as MMPBSA.py's "
            "startframe, endframe and interval are. They index the processed "
            "trajectory, not the original DCD, which holds the same frames in "
            "the same order after stripping."
        ),
    }


def selections_are_nested(selections: Sequence[Dict[str, object]]) -> Dict[str, object]:
    """Report whether each smaller frame selection is a subset of the larger.

    Two timing runs over unrelated frame sets would measure two different
    calculations as well as two different sizes. Nesting is what makes the
    5-snapshot run a strict prefix-sampling of the 20-snapshot run, so the
    difference between their durations is attributable to the extra snapshots
    and not to which frames were chosen.
    """
    ordered = sorted(selections, key=lambda s: len(list(s["frames"])))
    nested = True
    for smaller, larger in zip(ordered, ordered[1:]):
        if not set(smaller["frames"]).issubset(set(larger["frames"])):
            nested = False
    return {
        "nested": nested,
        "frame_sets": {
            str(len(list(s["frames"]))): list(s["frames"]) for s in ordered
        },
        "note": (
            "Nested selections differ only in how many of the same frames were "
            "used, so the duration difference is attributable to the snapshot "
            "count. A non-nested pair measures two different calculations."
        ),
    }


# The dielectrics MM/GBSA is to use. They are not written into the `&gb`
# namelist: `intdiel` and `extdiel` were added to MMPBSA.py's `&gb` parser
# after the version installed on Epicac, which rejects them outright
# ("Unknown variable intdiel in &gb"). `epsin` and `epsout` are the
# Poisson-Boltzmann solver's variables and belong to `&pb`; writing them into
# `&gb` would either be rejected in turn or accepted and ignored, and an
# ignored dielectric is worse than a rejected one.
#
# So the values below are *not* set by this input file. They are what sander
# applies for a Generalised Born calculation when nothing sets them, and they
# are already the values this benchmark intends. What that means in practice:
# the intended model is obtained, but by the engine's defaults rather than by
# instruction, which is a weaker guarantee and is recorded as such. The
# preflight is what establishes the effective values on the installed
# AmberTools rather than asserting them from documentation; until it has run,
# `established_by` says they are unconfirmed.
GB_DIELECTRIC_NOTE = (
    "Not set in the input file. MMPBSA.py 14's &gb parser has no intdiel or "
    "extdiel, and epsin/epsout are &pb variables for the Poisson-Boltzmann "
    "solver, not GB. The calculation therefore takes sander's own GB "
    "dielectrics. These are the intended values, obtained by default rather "
    "than by instruction: a weaker guarantee, recorded rather than hidden. "
    "They are not confirmed here. To establish them, run one frame with "
    "keep_files=2 and read intdiel and extdiel out of the sander mdin "
    "MMPBSA.py generates; until that is done, dielectrics_established_by "
    "stays null and these values are the intent, not a measurement."
)


def gb_model_record(
    igb: int = DEFAULT_IGB,
    radius_set: str = DEFAULT_RADIUS_SET,
    salt_concentration_molar: float = 0.15,
    interior_dielectric: float = 1.0,
    exterior_dielectric: float = 78.5,
) -> Dict[str, object]:
    """Record the Generalised Born model and require its radii to match it.

    Each AMBER GB model was parameterised against a particular radius set, and
    a prmtop carrying a different set is not an alternative choice but a
    mismatch: the radii enter the Born integrals directly. The pairing is
    checked here, where it can be refused, rather than left to be noticed in
    the output.
    """
    if igb not in IGB_RADIUS_SETS:
        raise MmgbsaCostError(
            f"igb={igb} is not one of the conventional AMBER GB models "
            f"{sorted(IGB_RADIUS_SETS)}."
        )
    expected = IGB_RADIUS_SETS[igb]
    if radius_set != expected:
        raise MmgbsaCostError(
            f"igb={igb} ({IGB_DESCRIPTIONS[igb]}) was parameterised with the "
            f"{expected} radii, but {radius_set!r} was given. Change one of "
            "them deliberately; they are not independent settings."
        )
    if salt_concentration_molar < 0:
        raise MmgbsaCostError(
            f"Salt concentration must not be negative, got "
            f"{salt_concentration_molar}."
        )
    return {
        "igb": int(igb),
        "model": IGB_DESCRIPTIONS[igb],
        "radius_set": radius_set,
        "salt_concentration_molar": float(salt_concentration_molar),
        "interior_dielectric": float(interior_dielectric),
        "exterior_dielectric": float(exterior_dielectric),
        "dielectrics_set_in_input": False,
        "dielectric_source": "sander's Generalised Born defaults",
        "dielectrics_established_by": None,
        "dielectric_note": GB_DIELECTRIC_NOTE,
        "nonpolar_term": "LCPO solvent-accessible surface area",
        "entropy": False,
        "per_residue_decomposition": False,
        "exclusions_note": (
            "Entropy and per-residue decomposition are excluded from this "
            "computational benchmark. Both multiply the cost, and a normal "
            "mode or quasi-harmonic entropy over 20 frames of unequilibrated "
            "dynamics would not be meaningful in any case. Their cost is "
            "therefore not measured here and must not be inferred from it."
        ),
        "salt_note": (
            "The salt concentration matches the concentration requested of "
            "the preparation stage. It enters the GB screening analytically; "
            "the explicit ions themselves are stripped before this stage, so "
            "they are represented twice nowhere and once here."
        ),
    }


def mmpbsa_namelists(
    selection: Dict[str, object],
    gb_model: Dict[str, object],
) -> List[Tuple[str, List[Tuple[str, object]]]]:
    """The namelists to write, as ordered (name, [(key, value)]) pairs.

    Built as data rather than as text so that each key can be put to the
    installed parser on its own. One unsupported key in a rendered input file
    stops the parse at the first one it meets, which is how a sequence of
    overnight failures happens, one key at a time.
    """
    return [
        ("general", [
            ("startframe", selection["start_frame"]),
            ("endframe", selection["end_frame"]),
            ("interval", selection["interval"]),
            ("verbose", 1),
            ("keep_files", 0),
            ("entropy", 0),
        ]),
        ("gb", [
            ("igb", gb_model["igb"]),
            ("saltcon", gb_model["salt_concentration_molar"]),
            ("surften", 0.0072),
            ("surfoff", 0.0),
            ("molsurf", 0),
        ]),
    ]


def render_namelists(
    namelists: Sequence[Tuple[str, Sequence[Tuple[str, object]]]],
    title: str,
) -> str:
    """Render namelists in MMPBSA.py's input-file format."""
    lines = [title]
    for name, entries in namelists:
        lines.append(f"&{name}")
        for key, value in entries:
            lines.append(f"  {key}={value},")
        lines.append("/")
    return "\n".join(lines) + "\n"


def mmpbsa_input_text(
    selection: Dict[str, object],
    gb_model: Dict[str, object],
    description: str,
) -> str:
    """Render the `MMPBSA.py` input file for one timed run.

    Every setting the calculation depends on is written explicitly, including
    those that happen to equal the program's defaults, so the input file is a
    complete record of what was asked for -- with the one exception of the
    dielectrics, which this version's `&gb` parser will not accept and which
    are therefore taken from the engine. See `GB_DIELECTRIC_NOTE`.
    """
    return render_namelists(
        mmpbsa_namelists(selection, gb_model),
        f"MurC-peptide MM/GBSA computational cost benchmark -- {description}",
    )


def single_key_input_text(
    namelist: str, key: str, value: object, title: str = "key probe"
) -> str:
    """An input file carrying one key, for putting that key to the parser.

    `&general` is always present because MMPBSA.py requires it; when the key
    under test is a `&general` key it is the only one written.
    """
    if namelist == "general":
        namelists = [("general", [(key, value)])]
    else:
        namelists = [("general", []), (namelist, [(key, value)])]
    return render_namelists(namelists, title)


def unknown_variable(text: str) -> Optional[Tuple[str, str]]:
    """Find an MMPBSA.py unknown-variable complaint, as (key, namelist).

    The message is `Unknown variable <key> in &<namelist>`. Returning the pair
    rather than a boolean is what lets a probe say which key to drop, instead
    of only that something was wrong.
    """
    found = re.search(
        r"Unknown variable\s+(\S+)\s+in\s+&(\w+)", text
    )
    if found is None:
        return None
    return found.group(1), found.group(2)


def input_was_parsed(text: str) -> bool:
    """Whether the output shows the input file got past the parser.

    An unknown variable, a bad value and a missing namelist are all raised
    while reading the input file, before any topology is opened. Anything else
    -- a missing trajectory, a missing prmtop -- means the parse succeeded,
    which is what a parse preflight is asking.
    """
    return not any(
        marker in text for marker in (
            "Unknown variable", "InputError", "Input file error",
        )
    )


def cpptraj_script_text(
    solvated_topology: str,
    input_trajectory: str,
    output_trajectory: str,
    output_format: str,
    reference_pdb: str,
    receptor_mask: str,
    peptide_mask: str,
    strip_mask: str,
) -> str:
    """Render the cpptraj script that images and strips the trajectory.

    Imaging comes first and matters more than it looks. The trajectory was run
    under periodic boundary conditions, so the peptide can be wrapped into a
    neighbouring image and sit a box length away from the receptor it is bound
    to. MM/GBSA would then be computed on a separated pair and would report a
    near-zero interaction without failing. `autoimage` anchored on the
    receptor, with the peptide held fixed to it, reassembles the complex
    around the receptor.

    Stripping comes second, because imaging needs the box and the solvent that
    defines it. A one-frame PDB is written alongside so the atom identity and
    ordering of the processed trajectory can be checked against the topologies
    without a trajectory reader.

    The box each frame carries is what cpptraj images against; the topology's
    single box serves only where a frame supplies none. That matters because
    the trajectory ran under NPT, so the volume changed from frame to frame.
    Nothing in this script sets or alters a box before imaging: cpptraj's
    `box` command is an action that sets box information rather than a
    diagnostic, so the boxes are reported instead by `dcd_unit_cells`, which
    reads them out of the file and can modify nothing.

    The processed trajectory is written with `nobox`, after imaging. By then
    the original per-frame boxes have done their work, and what follows is a
    Generalised Born calculation read against non-periodic topologies, for
    which a box would be wrong.
    """
    return "\n".join([
        f"parm {solvated_topology}",
        f"trajin {input_trajectory}",
        # No box-setting action appears before autoimage. cpptraj's `box` is an
        # action that *sets* box information, not a report, so putting one here
        # could overwrite the per-frame boxes that imaging depends on. The box
        # is reported instead by reading the trajectory's own per-frame unit
        # cells directly; see `dcd_unit_cells`, which cannot modify anything.
        f"autoimage anchor {receptor_mask} fixed {peptide_mask}",
        f"strip {strip_mask}",
        # nobox, after imaging: the imaged, solvent-stripped complex is
        # evaluated by a Generalised Born calculation, which is a continuum
        # model with no periodic box, and the dry topologies it is read with
        # are non-periodic. Carrying a box into that would be carrying the
        # minimum-image convention into a calculation that has no cutoff.
        # Imaging has already used the original per-frame boxes by this point.
        f"trajout {output_trajectory} {output_format} nobox",
        f"trajout {reference_pdb} pdb onlyframes 1",
        "run",
        "quit",
    ]) + "\n"


def dcd_frame_count(path: Path) -> Dict[str, object]:
    """Read the frame and atom counts from a DCD file's header.

    The counts are read from the file itself rather than computed from the
    step count and the save interval, because that computation assumes the
    writer flushed every frame it was asked for. A trajectory truncated by an
    interrupted run would pass the arithmetic and fail here, which is the
    point.

    DCD is a Fortran unformatted file: each record is bracketed by a 4-byte
    length. The first record holds the 'CORD' magic and a 20-integer control
    array whose first element is the frame count; the second holds the title;
    the third holds the atom count. Both byte orders are accepted, and the
    leading record length of 84 is what identifies which.
    """
    path = Path(path)
    if not path.is_file():
        raise MmgbsaCostError(f"Trajectory not found: {path}")
    with path.open("rb") as handle:
        header = handle.read(4)
        if len(header) < 4:
            raise MmgbsaCostError(f"{path} is too short to be a DCD file.")
        byte_order = None
        for order, label in (("<", "little"), (">", "big")):
            if struct.unpack(order + "i", header)[0] == 84:
                byte_order = order
                byte_order_label = label
                break
        if byte_order is None:
            raise MmgbsaCostError(
                f"{path} does not begin with a DCD 84-byte header record; it "
                "is not a DCD trajectory."
            )
        magic = handle.read(4)
        if magic != b"CORD":
            raise MmgbsaCostError(
                f"{path} is missing the DCD 'CORD' magic; got {magic!r}."
            )
        control = struct.unpack(byte_order + "20i", handle.read(80))
        frames, first_step, save_interval = control[0], control[1], control[2]
        # Control word 10 is CHARMM's unit-cell flag. When it is set, each
        # frame is preceded by its own 48-byte unit cell, which is how an NPT
        # trajectory carries the box that changed under the barostat. When it
        # is clear, there is one box for the whole trajectory and it is the
        # topology's.
        has_unit_cell = bool(control[10])
        fixed_atoms = control[8]
        handle.seek(4 + 84 + 4)  # past the first record and its trailing length

        title_length = struct.unpack(byte_order + "i", handle.read(4))[0]
        handle.seek(title_length + 4, 1)  # past the title and its length

        atom_record_length = struct.unpack(byte_order + "i", handle.read(4))[0]
        if atom_record_length != 4:
            raise MmgbsaCostError(
                f"{path} has a {atom_record_length}-byte atom-count record; a "
                "DCD atom count is one 4-byte integer."
            )
        atoms = struct.unpack(byte_order + "i", handle.read(4))[0]
        header_bytes = handle.tell() + 4  # past the atom count's trailing length

    if frames < 1:
        raise MmgbsaCostError(f"{path} reports {frames} frames.")
    if atoms < 1:
        raise MmgbsaCostError(f"{path} reports {atoms} atoms.")
    return {
        "path": str(path),
        "frames": int(frames),
        "atoms": int(atoms),
        "first_step": int(first_step),
        "save_interval_steps": int(save_interval),
        "byte_order": byte_order_label,
        "bytes": path.stat().st_size,
        "has_per_frame_unit_cell": has_unit_cell,
        "fixed_atoms": int(fixed_atoms),
        "header_bytes": int(header_bytes),
        "byte_order_format": byte_order,
        "unit_cell_note": (
            "CHARMM control word 10. Set means every frame carries its own "
            "periodic box, which is what an NPT trajectory needs: the barostat "
            "changed the volume, so one box for the whole trajectory would be "
            "wrong for all but the frame it came from."
        ),
        "source": "DCD header, read directly",
    }


def dcd_unit_cells(
    path: Path, maximum_frames: Optional[int] = None
) -> Dict[str, object]:
    """Read each frame's periodic box out of a DCD, without modifying anything.

    This is the box diagnostic, and it is read-only by construction: it opens
    the file for reading and parses bytes. cpptraj's `box` command is an action
    that *sets* box information, so it is not a diagnostic and must not appear
    before imaging; this function is what replaces it.

    The boxes read here are the ones `autoimage` will use. Reporting them
    before cpptraj runs is how "imaging used the original per-frame boxes"
    becomes something on the record rather than an assumption.

    Layout, for a DCD with a per-frame unit cell and no fixed atoms: after the
    header, each frame is a 48-byte unit-cell record followed by three
    single-precision coordinate records, one per axis, each bracketed by its
    own 4-byte length. The unit cell holds six doubles in CHARMM's order --
    `a, cos(gamma), b, cos(beta), cos(alpha), c` -- with lengths in Angstroms,
    which is what OpenMM's `DCDFile` writes.

    Some writers store the angles in degrees rather than as cosines. A value
    outside [-1, 1] cannot be a cosine, so it is read as degrees; a value
    inside is read as a cosine. The interpretation used is recorded rather than
    assumed, because the ambiguity is in the format and not resolvable from it.

    A trajectory with fixed atoms is declined rather than parsed: only its
    first frame carries every atom, and mis-parsing would produce plausible
    wrong boxes instead of an error.
    """
    header = dcd_frame_count(path)
    if not header["has_per_frame_unit_cell"]:
        return {
            "unit_cells": None,
            "frames_read": 0,
            "reason": (
                "the trajectory carries no per-frame unit cell (CHARMM "
                "control word 10 is clear)"
            ),
        }
    if header["fixed_atoms"]:
        return {
            "unit_cells": None,
            "frames_read": 0,
            "reason": (
                f"the trajectory declares {header['fixed_atoms']} fixed atoms; "
                "only its first frame carries every atom, so the frame stride "
                "is not uniform and was not parsed"
            ),
        }

    order = str(header["byte_order_format"])
    atoms = int(header["atoms"])
    coordinate_record = 4 + 4 * atoms + 4
    frame_bytes = (4 + 48 + 4) + 3 * coordinate_record
    wanted = int(header["frames"])
    if maximum_frames is not None:
        wanted = min(wanted, maximum_frames)

    cells: List[Dict[str, object]] = []
    degrees_used = False
    with Path(path).open("rb") as handle:
        for index in range(wanted):
            offset = int(header["header_bytes"]) + index * frame_bytes
            handle.seek(offset)
            marker = handle.read(4)
            if len(marker) < 4:
                break
            length = struct.unpack(order + "i", marker)[0]
            if length != 48:
                raise MmgbsaCostError(
                    f"{path} frame {index + 1} has a {length}-byte unit-cell "
                    "record; a DCD unit cell is 48 bytes. The frame stride is "
                    "not what the header describes."
                )
            values = struct.unpack(order + "6d", handle.read(48))
            a, angle_gamma, b, angle_beta, angle_alpha, c = values

            def to_degrees(value: float) -> float:
                nonlocal degrees_used
                if -1.0 <= value <= 1.0:
                    return math.degrees(math.acos(value))
                degrees_used = True
                return float(value)

            cells.append({
                "frame": index + 1,
                "lengths_angstrom": [float(a), float(b), float(c)],
                "angles_degrees": [
                    to_degrees(angle_alpha),
                    to_degrees(angle_beta),
                    to_degrees(angle_gamma),
                ],
            })

    if not cells:
        raise MmgbsaCostError(
            f"{path} declares a per-frame unit cell but none could be read."
        )

    edges = [cell["lengths_angstrom"] for cell in cells]
    minimum = [min(edge[axis] for edge in edges) for axis in range(3)]
    maximum = [max(edge[axis] for edge in edges) for axis in range(3)]
    varies = any(
        maximum[axis] - minimum[axis] > BOX_LENGTH_TOLERANCE_ANGSTROM
        for axis in range(3)
    )
    return {
        "unit_cells": cells,
        "frames_read": len(cells),
        "frames_in_file": int(header["frames"]),
        "first": cells[0],
        "last": cells[-1],
        "minimum_edges_angstrom": minimum,
        "maximum_edges_angstrom": maximum,
        "edges_vary_between_frames": varies,
        "angle_interpretation": "degrees" if degrees_used else "cosines",
        "variation_note": (
            "An NPT trajectory's box changes with the barostat, so edges that "
            "vary between frames are expected. Edges that do not vary at all "
            "would mean either a very short run or a box that is not being "
            "carried per frame after all."
            if varies else
            "The edges do not vary beyond the comparison tolerance. For an NPT "
            "run that is worth a look: either the run was short enough that the "
            "volume barely moved, or the per-frame boxes are not what they "
            "appear to be."
        ),
        "source": "DCD per-frame unit-cell records, read directly",
        "read_only": True,
    }


def count_pdb_atom_records(path: Path) -> List[Dict[str, object]]:
    """Return the atom name, residue name and residue number of each PDB atom.

    Used to check that the processed trajectory holds the atoms the topologies
    describe, in the same order. Names and residues are compared rather than
    only counts: a file with the right number of the wrong atoms, or the right
    atoms in a different order, parses perfectly and gives a wrong energy.
    """
    atoms: List[Dict[str, object]] = []
    for line in Path(path).read_text().splitlines():
        if line.startswith(("ATOM  ", "HETATM")):
            atoms.append({
                "name": line[12:16].strip(),
                "residue_name": line[17:20].strip(),
                "residue_number": line[22:26].strip(),
            })
    if not atoms:
        raise MmgbsaCostError(f"{path} holds no ATOM or HETATM records.")
    return atoms


def compare_atom_sequences(
    expected: Sequence[Dict[str, object]],
    actual: Sequence[Dict[str, object]],
    expected_role: str,
    actual_role: str,
    maximum_reported: int = 10,
) -> Dict[str, object]:
    """Compare two atom sequences on count, name and residue, in order.

    Reports the first differing positions rather than only a boolean, because
    a mismatch at position zero means the files are unrelated while a mismatch
    at one position means one atom moved, and those call for different action.
    """
    mismatches: List[Dict[str, object]] = []
    for index, (left, right) in enumerate(zip(expected, actual)):
        if (
            left["name"] != right["name"]
            or left["residue_name"] != right["residue_name"]
        ):
            if len(mismatches) < maximum_reported:
                mismatches.append({
                    "index": index,
                    expected_role: f"{left['residue_name']} {left['name']}",
                    actual_role: f"{right['residue_name']} {right['name']}",
                })
    return {
        "expected_atoms": len(expected),
        "actual_atoms": len(actual),
        "counts_agree": len(expected) == len(actual),
        "mismatched_positions": len(mismatches),
        "first_mismatches": mismatches,
        "agree": len(expected) == len(actual) and not mismatches,
        "compared_on": "atom name and residue name, in file order",
    }


def box_lengths_and_angles(
    vectors_nanometres: Sequence[Sequence[float]],
) -> Dict[str, object]:
    """Convert three periodic box vectors to AMBER's six box parameters.

    OpenMM carries a periodic box as three vectors in nanometres. AMBER carries
    it as three edge lengths in Angstroms and the three angles between them, in
    degrees, and ParmEd's `Structure.box` takes that six-element form. The
    conversion is done from the vectors themselves, so a triclinic or truncated
    octahedral box converts correctly and no dimension is assumed:

        a = |v1|,  b = |v2|,  c = |v3|
        alpha = angle(v2, v3),  beta = angle(v1, v3),  gamma = angle(v1, v2)

    which for a cubic box gives three equal lengths and three right angles
    without that being a special case.

    The cosine is clamped to [-1, 1] before `acos`. Two unit vectors whose dot
    product rounds to 1.0000000000000002 are parallel, not a domain error, and
    an orthogonal box is exactly the case where that rounding happens.
    """
    if len(vectors_nanometres) != 3:
        raise MmgbsaCostError(
            f"A periodic box needs three vectors, got "
            f"{len(vectors_nanometres)}."
        )
    vectors: List[List[float]] = []
    for index, vector in enumerate(vectors_nanometres):
        components = [float(value) for value in vector]
        if len(components) != 3:
            raise MmgbsaCostError(
                f"Box vector {index} has {len(components)} components, not 3."
            )
        if not all(math.isfinite(value) for value in components):
            raise MmgbsaCostError(
                f"Box vector {index} is not finite: {components}."
            )
        vectors.append(components)

    def length(vector: Sequence[float]) -> float:
        return math.sqrt(sum(value * value for value in vector))

    lengths_nm = [length(vector) for vector in vectors]
    for index, value in enumerate(lengths_nm):
        if value <= 0:
            raise MmgbsaCostError(
                f"Box vector {index} has zero length; the box is degenerate "
                "and no periodic image could be built from it."
            )

    def angle_degrees(first: Sequence[float], second: Sequence[float]) -> float:
        dot = sum(a * b for a, b in zip(first, second))
        cosine = dot / (length(first) * length(second))
        return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))

    lengths_angstrom = [value * ANGSTROMS_PER_NANOMETRE for value in lengths_nm]
    angles = [
        angle_degrees(vectors[1], vectors[2]),
        angle_degrees(vectors[0], vectors[2]),
        angle_degrees(vectors[0], vectors[1]),
    ]
    return {
        "lengths_angstrom": lengths_angstrom,
        "angles_degrees": angles,
        "six": lengths_angstrom + angles,
        "lengths_nanometres": lengths_nm,
        "volume_cubic_angstroms": abs(
            vectors[0][0] * (vectors[1][1] * vectors[2][2]
                             - vectors[1][2] * vectors[2][1])
            - vectors[0][1] * (vectors[1][0] * vectors[2][2]
                               - vectors[1][2] * vectors[2][0])
            + vectors[0][2] * (vectors[1][0] * vectors[2][1]
                               - vectors[1][1] * vectors[2][0])
        ) * ANGSTROMS_PER_NANOMETRE ** 3,
        "note": (
            "Lengths in Angstroms and angles in degrees, as AMBER and ParmEd's "
            "Structure.box carry them. Derived from the vectors, so a "
            "non-orthogonal box converts correctly."
        ),
    }


def boxes_agree(
    first: Dict[str, object],
    second: Dict[str, object],
    length_tolerance_angstrom: float = BOX_LENGTH_TOLERANCE_ANGSTROM,
    angle_tolerance_degrees: float = BOX_ANGLE_TOLERANCE_DEGREES,
) -> Dict[str, object]:
    """Compare two six-parameter boxes, edge by edge and angle by angle.

    The default length tolerance is PDB's own three-decimal resolution in
    Angstroms, and nothing more. A box read back from a PDB `CRYST1` record has
    been rounded to three decimals, while the same box in a serialised OpenMM
    system carries full double precision, so the two legitimately differ in the
    fourth decimal and must not be required to match exactly. A difference
    larger than the rounding is a different box.
    """
    length_differences = [
        abs(float(a) - float(b))
        for a, b in zip(first["lengths_angstrom"], second["lengths_angstrom"])
    ]
    angle_differences = [
        abs(float(a) - float(b))
        for a, b in zip(first["angles_degrees"], second["angles_degrees"])
    ]
    return {
        "maximum_length_difference_angstrom": max(length_differences),
        "maximum_angle_difference_degrees": max(angle_differences),
        "length_differences_angstrom": length_differences,
        "angle_differences_degrees": angle_differences,
        "length_tolerance_angstrom": length_tolerance_angstrom,
        "angle_tolerance_degrees": angle_tolerance_degrees,
        "agree": (
            max(length_differences) <= length_tolerance_angstrom
            and max(angle_differences) <= angle_tolerance_degrees
        ),
        "tolerance_note": (
            "The length tolerance is PDB's three-decimal resolution in "
            "Angstroms: a box from a CRYST1 record is rounded, the same box in "
            "a serialised system is not, and they differ in the fourth decimal "
            "for that reason alone."
        ),
    }


def count_energy_csv_frames(text: str) -> Dict[str, object]:
    """Count the frames in an `MMPBSA.py` per-frame energy CSV.

    The count of frames the calculation *actually* processed is what the cost
    per snapshot must be divided by, and it is not necessarily the count that
    was requested: a selection off the end of the trajectory, or an interval
    the program rounded differently, would change it without any error.

    The file holds several tables -- one per species and one for the
    difference -- each introduced by a header row whose first field names the
    frame column, followed by one row per frame. Every such table is counted
    and the counts are required to agree, because a complex table and a
    receptor table of different lengths would mean the frames were not the
    same frames.
    """
    tables: List[int] = []
    counting = False
    rows = 0
    for raw_line in text.splitlines():
        line = raw_line.strip()
        first_field = line.split(",")[0].strip().strip('"')
        if first_field.lower().startswith("frame"):
            if counting:
                tables.append(rows)
            counting = True
            rows = 0
            continue
        if counting:
            if first_field.isdigit():
                rows += 1
            elif not line:
                continue
            else:
                tables.append(rows)
                counting = False
                rows = 0
    if counting:
        tables.append(rows)

    tables = [count for count in tables if count > 0]
    if not tables:
        raise MmgbsaCostError(
            "The per-frame energy file holds no frame rows; the calculation "
            "processed nothing it recorded."
        )
    distinct = sorted(set(tables))
    return {
        "frames": tables[0],
        "tables_found": len(tables),
        "rows_per_table": tables,
        "tables_agree": len(distinct) == 1,
        "frames_source": "row count of the per-frame energy tables",
    }


def cost_model(runs: Sequence[Dict[str, object]]) -> Dict[str, object]:
    """Separate per-snapshot cost from fixed invocation overhead.

    Each run contributes an actual snapshot count and a wall-clock duration.
    With two or more distinct counts a straight line is fitted by least
    squares; its slope is the marginal cost of one more snapshot and its
    intercept is the work done once per invocation. The naive quotient
    `seconds / snapshots` is reported for each run as well, because it is the
    number a reader will compute if the model is absent, and the two differ by
    exactly the overhead.

    Two points determine a line exactly, so a two-run fit cannot show that the
    cost is linear in the snapshot count. `linearity_checked` is False
    whenever fewer than three distinct counts were measured, and a negative
    intercept is reported rather than clipped: it means the measurements do not
    support the model, most often because the runs contended for the CPU.
    """
    # A run that failed has a duration, but it is the duration of a failure.
    # Fitting to it would report a cost for a calculation that did not happen.
    usable = [
        run for run in runs
        if run.get("actual_snapshots")
        and run.get("wall_clock_seconds")
        and not run.get("failure")
    ]
    per_run = [
        {
            "label": run.get("label"),
            "actual_snapshots": int(run["actual_snapshots"]),
            "wall_clock_seconds": float(run["wall_clock_seconds"]),
            "seconds_per_snapshot_including_overhead": (
                float(run["wall_clock_seconds"]) / int(run["actual_snapshots"])
            ),
        }
        for run in usable
    ]
    distinct = sorted({entry["actual_snapshots"] for entry in per_run})
    model: Dict[str, object] = {
        "runs": per_run,
        "distinct_snapshot_counts": distinct,
        "linearity_checked": len(distinct) >= 3,
        "method": (
            "Least-squares straight line through the (snapshots, seconds) "
            "points. Slope is the marginal cost of one more snapshot; "
            "intercept is the per-invocation overhead."
        ),
    }
    if len(distinct) < 2:
        model.update({
            "marginal_seconds_per_snapshot": None,
            "fixed_overhead_seconds": None,
            "reason": (
                "Fewer than two distinct snapshot counts were measured; the "
                "overhead cannot be separated from the per-snapshot cost."
            ),
        })
        return model

    points = [
        (entry["actual_snapshots"], entry["wall_clock_seconds"])
        for entry in per_run
    ]
    count = len(points)
    mean_n = sum(n for n, _ in points) / count
    mean_t = sum(t for _, t in points) / count
    covariance = sum((n - mean_n) * (t - mean_t) for n, t in points)
    variance = sum((n - mean_n) ** 2 for n, _ in points)
    if variance == 0:  # pragma: no cover - excluded by the distinct-count check
        raise MmgbsaCostError("All runs used the same snapshot count.")
    slope = covariance / variance
    intercept = mean_t - slope * mean_n
    model.update({
        "marginal_seconds_per_snapshot": slope,
        "fixed_overhead_seconds": intercept,
        "fixed_overhead_is_negative": intercept < 0,
    })
    if intercept < 0:
        model["warning"] = (
            f"The fitted overhead is negative ({intercept:.2f} s), which no "
            "fixed cost can be. The measurements do not support a linear "
            "model: the most likely causes are CPU contention between the "
            "runs and a snapshot count too small for the timing to be stable."
        )
    model["projection_note"] = (
        "Projecting a longer calculation from these numbers assumes the "
        "marginal cost per snapshot is constant, which two runs cannot "
        "establish, and that the machine is as idle as it was here."
    )
    return model


def project_cost(
    model: Dict[str, object], snapshot_counts: Sequence[int]
) -> Dict[str, object]:
    """Project wall-clock cost for snapshot counts that were not measured.

    An extrapolation of a fitted line and nothing more. It is reported so the
    decision about whether a production MM/GBSA calculation is affordable can
    be taken with a number in front of it, and it carries the same caveat as
    the fit: the linearity it assumes was not demonstrated.
    """
    slope = model.get("marginal_seconds_per_snapshot")
    intercept = model.get("fixed_overhead_seconds")
    if slope is None or intercept is None:
        return {
            "projections": None,
            "reason": "no cost model was fitted",
        }
    measured = set(model.get("distinct_snapshot_counts", []))
    projections = []
    for count in snapshot_counts:
        seconds = intercept + slope * count
        projections.append({
            "snapshots": int(count),
            "projected_seconds": seconds,
            "projected_minutes": seconds / 60.0,
            "extrapolated_beyond_measurements": count > max(measured, default=0),
        })
    return {
        "projections": projections,
        "basis": "the fitted line, extrapolated",
        "caveat": (
            "An extrapolation, not a measurement. It assumes a constant "
            "marginal cost per snapshot, which the two measured points cannot "
            "establish, and a comparably idle machine."
        ),
    }


def human_summary(result: Dict[str, object]) -> str:
    """Render a concise human-readable summary of an MM/GBSA cost measurement.

    The limits are stated beside the numbers, not in a footnote, because this
    is the file someone will read instead of the JSON.
    """
    lines: List[str] = []
    gb_model = result.get("gb_model", {})
    trajectory = result.get("trajectory", {})
    model = result.get("cost_model", {})
    software = result.get("software", {})

    lines.append("MurC-peptide MM/GBSA computational cost benchmark")
    lines.append("=" * 52)
    lines.append(f"Git revision:        {result.get('git_revision')}")
    lines.append(f"MMPBSA.py:           {software.get('mmpbsa_py')}")
    lines.append(f"cpptraj:             {software.get('cpptraj')}")
    lines.append(f"ParmEd:              {software.get('parmed')}")
    lines.append("")
    lines.append(
        f"GB model:            igb={gb_model.get('igb')} "
        f"({gb_model.get('model')}), {gb_model.get('radius_set')} radii"
    )
    lines.append(
        f"Salt:                {gb_model.get('salt_concentration_molar')} M "
        "analytic screening"
    )
    lines.append("Entropy:             excluded")
    lines.append("Decomposition:       excluded")
    lines.append("")
    lines.append(
        f"Frames available:    {trajectory.get('frames_available')} "
        f"(processed: {trajectory.get('frames_processed')})"
    )
    lines.append(f"Atoms after strip:   {trajectory.get('atoms_after_strip')}")

    cpu = result.get("cpu_allocation", {})
    lines.append(
        f"CPU:                 {cpu.get('cpus_available')} available, "
        f"{cpu.get('threads_requested')} thread requested, serial MMPBSA.py"
    )
    lines.append("")

    for stage, seconds in result.get("stage_seconds", {}).items():
        if seconds is not None:
            lines.append(f"{stage.replace('_', ' '):28s} {seconds:10.2f} s")
    lines.append("")

    for run in result.get("runs", []):
        actual = run.get("actual_snapshots")
        seconds = run.get("wall_clock_seconds")
        if actual and seconds:
            # A run that produced a snapshot count and a duration but also a
            # failure is shown as failed. Its duration is real, but it is the
            # duration of a calculation that did not do what was asked, and a
            # clean timing line would read as though it had.
            lines.append(
                f"{str(run.get('label')):20s} "
                f"{actual:>3} snapshots  {seconds:9.2f} s  "
                f"{seconds / actual:8.2f} s/snapshot including overhead"
                + (
                    f"  [FAILED: {run['failure']}]" if run.get("failure")
                    else ""
                )
            )
        else:
            lines.append(
                f"{str(run.get('label')):20s} did not complete: "
                f"{run.get('failure')}"
            )
    lines.append("")

    if model.get("marginal_seconds_per_snapshot") is None:
        lines.append(f"Cost model: not fitted ({model.get('reason')})")
    else:
        lines.append(
            f"Marginal cost:       "
            f"{model['marginal_seconds_per_snapshot']:.2f} s per snapshot"
        )
        lines.append(
            f"Fixed overhead:      "
            f"{model['fixed_overhead_seconds']:.2f} s per invocation"
        )
        if not model.get("linearity_checked"):
            lines.append(
                "                     (two points fit a line exactly; "
                "linearity was not demonstrated)"
            )
        if model.get("warning"):
            lines.append(f"WARNING: {model['warning']}")

    failures = result.get("failures", [])
    warnings = result.get("warnings", [])
    lines.append("")
    lines.append(f"Failures: {failures if failures else 'none'}")
    lines.append(f"Warnings: {warnings if warnings else 'none'}")
    lines.append("")
    lines.append(
        "This is a processing-time measurement. No interaction energy is "
        "parsed or reported here, and none should be read from the result "
        "files: the trajectory is 200 ps of unequilibrated dynamics of a "
        "system without its nucleotide or catalytic metals, sampled every "
        "10 ps. Nothing in it is evidence of binding."
    )
    return "\n".join(lines)
