"""Tests for the MM/GBSA cost arithmetic, frame selection and input generation.

These run anywhere: `mmgbsa_cost` imports nothing beyond the standard library,
so no AmberTools, OpenMM or ParmEd installation is needed. What cannot be
tested without them lives in `test_amber_export.py`, which skips.

Every expected value here is worked out by hand and stated in the test, so a
test that agrees with a wrong implementation would have to agree with the
wrong arithmetic too. Nothing here runs MMPBSA.py, cpptraj or a simulation.
"""

from __future__ import annotations

import struct
import sys
import tempfile
import unittest
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPOSITORY_ROOT / "python"))

import mmgbsa_cost  # noqa: E402


def write_dcd_header(
    path: Path,
    frames: int,
    atoms: int,
    first_step: int = 0,
    save_interval: int = 5000,
    titles: int = 2,
    byte_order: str = "<",
    unit_cell: bool = True,
) -> Path:
    """Write a DCD file's three header records, with no coordinate frames.

    `dcd_frame_count` reads only the header, so a file with no coordinates is
    enough to test it, and building one by hand is how the expected frame and
    atom counts are known independently of any trajectory writer.

    `unit_cell` sets CHARMM control word 10, which marks a trajectory whose
    frames each carry their own periodic box. It defaults to True because that
    is what OpenMM's DCDReporter writes for a periodic system, and an NPT
    trajectory without it could not be imaged correctly.
    """
    control = [frames, first_step, save_interval] + [0] * 17
    control[10] = 1 if unit_cell else 0
    payload = b"CORD" + struct.pack(byte_order + "20i", *control)
    assert len(payload) == 84
    title_block = struct.pack(byte_order + "i", titles) + b" " * (80 * titles)
    with path.open("wb") as handle:
        handle.write(struct.pack(byte_order + "i", 84))
        handle.write(payload)
        handle.write(struct.pack(byte_order + "i", 84))
        handle.write(struct.pack(byte_order + "i", len(title_block)))
        handle.write(title_block)
        handle.write(struct.pack(byte_order + "i", len(title_block)))
        handle.write(struct.pack(byte_order + "i", 4))
        handle.write(struct.pack(byte_order + "i", atoms))
        handle.write(struct.pack(byte_order + "i", 4))
    return path


def write_dcd_with_frames(
    path: Path,
    edges_angstrom,
    atoms: int = 4,
    byte_order: str = "<",
    unit_cell: bool = True,
    fixed_atoms: int = 0,
    angles_as_degrees: bool = False,
) -> Path:
    """Write a DCD with real frames, each carrying the given cubic box.

    `edges_angstrom` gives one (a, b, c) per frame, so the expected per-frame
    boxes are known by construction rather than from any trajectory writer.
    The angles are right angles, written as cosines -- which is zero -- unless
    `angles_as_degrees` is set, which writes 90.0 instead, as some writers do.
    """
    frames = len(edges_angstrom)
    control = [frames, 0, 5000] + [0] * 17
    control[8] = fixed_atoms
    control[10] = 1 if unit_cell else 0
    payload = b"CORD" + struct.pack(byte_order + "20i", *control)
    title_block = struct.pack(byte_order + "i", 2) + b" " * 160
    with path.open("wb") as handle:
        handle.write(struct.pack(byte_order + "i", 84))
        handle.write(payload)
        handle.write(struct.pack(byte_order + "i", 84))
        handle.write(struct.pack(byte_order + "i", len(title_block)))
        handle.write(title_block)
        handle.write(struct.pack(byte_order + "i", len(title_block)))
        handle.write(struct.pack(byte_order + "i", 4))
        handle.write(struct.pack(byte_order + "i", atoms))
        handle.write(struct.pack(byte_order + "i", 4))
        right_angle = 90.0 if angles_as_degrees else 0.0
        for a, b, c in edges_angstrom:
            if unit_cell:
                # CHARMM order: a, cos(gamma), b, cos(beta), cos(alpha), c.
                handle.write(struct.pack(byte_order + "i", 48))
                handle.write(struct.pack(
                    byte_order + "6d",
                    a, right_angle, b, right_angle, right_angle, c,
                ))
                handle.write(struct.pack(byte_order + "i", 48))
            for _ in range(3):
                handle.write(struct.pack(byte_order + "i", 4 * atoms))
                handle.write(struct.pack(
                    byte_order + f"{atoms}f", *([1.0] * atoms)
                ))
                handle.write(struct.pack(byte_order + "i", 4 * atoms))
    return path


class PerFrameUnitCellTests(unittest.TestCase):
    """Reading each frame's box out of a DCD, which must modify nothing.

    These boxes are the ones `autoimage` uses. cpptraj's `box` command sets box
    information rather than reporting it, so it cannot serve as a diagnostic
    here; this reader is what replaces it, and it only ever opens the file for
    reading.
    """

    def test_each_frame_box_is_read_back_as_written(self):
        with tempfile.TemporaryDirectory() as directory:
            path = write_dcd_with_frames(
                Path(directory) / "npt.dcd",
                [(86.751, 86.751, 86.751), (86.500, 86.500, 86.500)],
            )
            cells = mmgbsa_cost.dcd_unit_cells(path)
        self.assertEqual(cells["frames_read"], 2)
        self.assertAlmostEqual(
            cells["first"]["lengths_angstrom"][0], 86.751, places=9
        )
        self.assertAlmostEqual(
            cells["last"]["lengths_angstrom"][0], 86.500, places=9
        )
        for angle in cells["first"]["angles_degrees"]:
            self.assertAlmostEqual(angle, 90.0, places=9)

    def test_the_frame_stride_is_right_for_a_longer_trajectory(self):
        # Twenty frames of 7102 atoms: if the stride were wrong by a single
        # record, the later boxes would be read out of the coordinates and
        # would look like plausible nonsense rather than failing.
        edges = [(86.0 + index * 0.01,) * 3 for index in range(20)]
        with tempfile.TemporaryDirectory() as directory:
            path = write_dcd_with_frames(
                Path(directory) / "long.dcd", edges, atoms=7102
            )
            cells = mmgbsa_cost.dcd_unit_cells(path)
        self.assertEqual(cells["frames_read"], 20)
        for index, cell in enumerate(cells["unit_cells"]):
            self.assertAlmostEqual(
                cell["lengths_angstrom"][0], 86.0 + index * 0.01, places=9
            )

    def test_a_barostat_changing_the_volume_shows_as_varying_edges(self):
        with tempfile.TemporaryDirectory() as directory:
            path = write_dcd_with_frames(
                Path(directory) / "npt.dcd",
                [(86.751,) * 3, (86.300,) * 3, (86.900,) * 3],
            )
            cells = mmgbsa_cost.dcd_unit_cells(path)
        self.assertTrue(cells["edges_vary_between_frames"])
        self.assertAlmostEqual(cells["minimum_edges_angstrom"][0], 86.300)
        self.assertAlmostEqual(cells["maximum_edges_angstrom"][0], 86.900)

    def test_an_unchanging_box_is_reported_as_not_varying(self):
        with tempfile.TemporaryDirectory() as directory:
            path = write_dcd_with_frames(
                Path(directory) / "nvt.dcd", [(86.751,) * 3] * 3
            )
            cells = mmgbsa_cost.dcd_unit_cells(path)
        self.assertFalse(cells["edges_vary_between_frames"])
        self.assertIn("worth a look", cells["variation_note"])

    def test_angles_written_as_degrees_are_not_read_as_cosines(self):
        # 90.0 is not a cosine; reading it as one would be a domain error, and
        # clamping it would silently give 0 degrees.
        with tempfile.TemporaryDirectory() as directory:
            path = write_dcd_with_frames(
                Path(directory) / "degrees.dcd", [(86.751,) * 3],
                angles_as_degrees=True,
            )
            cells = mmgbsa_cost.dcd_unit_cells(path)
        self.assertEqual(cells["angle_interpretation"], "degrees")
        for angle in cells["first"]["angles_degrees"]:
            self.assertAlmostEqual(angle, 90.0, places=9)

    def test_cosine_angles_are_recorded_as_such(self):
        with tempfile.TemporaryDirectory() as directory:
            path = write_dcd_with_frames(
                Path(directory) / "cos.dcd", [(86.751,) * 3]
            )
            cells = mmgbsa_cost.dcd_unit_cells(path)
        self.assertEqual(cells["angle_interpretation"], "cosines")

    def test_only_the_requested_number_of_frames_is_read(self):
        with tempfile.TemporaryDirectory() as directory:
            path = write_dcd_with_frames(
                Path(directory) / "npt.dcd", [(86.0,) * 3] * 20
            )
            cells = mmgbsa_cost.dcd_unit_cells(path, maximum_frames=5)
        self.assertEqual(cells["frames_read"], 5)
        self.assertEqual(cells["frames_in_file"], 20)

    def test_a_trajectory_without_a_per_frame_box_is_declined(self):
        with tempfile.TemporaryDirectory() as directory:
            path = write_dcd_with_frames(
                Path(directory) / "nobox.dcd", [(86.0,) * 3],
                unit_cell=False,
            )
            cells = mmgbsa_cost.dcd_unit_cells(path)
        self.assertIsNone(cells["unit_cells"])
        self.assertIn("control word 10", cells["reason"])

    def test_a_trajectory_with_fixed_atoms_is_declined_not_mis_parsed(self):
        # Only the first frame of a fixed-atom DCD carries every atom, so the
        # stride is not uniform. Parsing it anyway would give plausible wrong
        # boxes instead of an error.
        with tempfile.TemporaryDirectory() as directory:
            path = write_dcd_with_frames(
                Path(directory) / "fixed.dcd", [(86.0,) * 3], fixed_atoms=12,
            )
            cells = mmgbsa_cost.dcd_unit_cells(path)
        self.assertIsNone(cells["unit_cells"])
        self.assertIn("fixed atoms", cells["reason"])

    def test_a_frame_stride_that_does_not_match_the_header_is_refused(self):
        # The header says 4 atoms, the frames were written for 8: the second
        # frame's unit-cell record then lands inside the first frame's
        # coordinates and is not 48 bytes.
        with tempfile.TemporaryDirectory() as directory:
            path = write_dcd_with_frames(
                Path(directory) / "mismatched.dcd",
                [(86.0,) * 3, (86.1,) * 3], atoms=8,
            )
            data = bytearray(path.read_bytes())
            # Rewrite the header's atom count to 4, leaving the frames alone.
            struct.pack_into("<i", data, 108 + 164 - 4, 4)
            path.write_bytes(bytes(data))
            with self.assertRaises(mmgbsa_cost.MmgbsaCostError) as caught:
                mmgbsa_cost.dcd_unit_cells(path)
        self.assertIn("unit-cell record", str(caught.exception))

    def test_reading_the_boxes_does_not_change_the_file(self):
        # The whole point of replacing cpptraj's `box` action: the diagnostic
        # must not be able to modify what it reports on.
        import hashlib
        with tempfile.TemporaryDirectory() as directory:
            path = write_dcd_with_frames(
                Path(directory) / "npt.dcd", [(86.751,) * 3, (86.5,) * 3]
            )
            before = hashlib.sha256(path.read_bytes()).hexdigest()
            mmgbsa_cost.dcd_unit_cells(path)
            after = hashlib.sha256(path.read_bytes()).hexdigest()
        self.assertEqual(before, after)


class MaskTests(unittest.TestCase):
    """The masks handed to cpptraj and to MMPBSA.py."""

    def test_the_strip_mask_names_both_water_conventions_and_the_ions(self):
        mask = mmgbsa_cost.solvent_strip_mask()
        self.assertTrue(mask.startswith(":"))
        for name in ("WAT", "HOH", "NA", "CL"):
            self.assertIn(name, mask)

    def test_an_empty_strip_mask_is_refused(self):
        with self.assertRaises(mmgbsa_cost.MmgbsaCostError):
            mmgbsa_cost.solvent_strip_mask([])

    def test_a_residue_range_mask_is_one_based_and_inclusive(self):
        self.assertEqual(mmgbsa_cost.residue_range_mask(1, 463), ":1-463")
        self.assertEqual(mmgbsa_cost.residue_range_mask(464, 471), ":464-471")

    def test_a_zero_based_first_residue_is_refused(self):
        # Zero is the commonest way the index convention goes wrong: the
        # preparation stage records zero-based atom indices, and a mask built
        # from one without adding one selects the wrong residue throughout.
        with self.assertRaises(mmgbsa_cost.MmgbsaCostError) as caught:
            mmgbsa_cost.residue_range_mask(0, 463)
        self.assertIn("one-based", str(caught.exception))

    def test_a_reversed_range_is_refused(self):
        with self.assertRaises(mmgbsa_cost.MmgbsaCostError):
            mmgbsa_cost.residue_range_mask(471, 464)


class FrameSelectionTests(unittest.TestCase):
    """Choosing frames from the 20 the trajectory holds."""

    def test_five_snapshots_from_twenty_frames_take_every_fourth(self):
        # 20 frames available, 5 wanted: interval 20 // 5 = 4, so frames
        # 1, 5, 9, 13 and 17, ending at 1 + 4 * 4 = 17.
        selection = mmgbsa_cost.frame_selection(20, 5)
        self.assertEqual(selection["interval"], 4)
        self.assertEqual(selection["start_frame"], 1)
        self.assertEqual(selection["end_frame"], 17)
        self.assertEqual(selection["frames"], [1, 5, 9, 13, 17])

    def test_twenty_snapshots_from_twenty_frames_take_every_frame(self):
        selection = mmgbsa_cost.frame_selection(20, 20)
        self.assertEqual(selection["interval"], 1)
        self.assertEqual(selection["end_frame"], 20)
        self.assertEqual(selection["frames"], list(range(1, 21)))

    def test_the_realised_count_always_equals_the_request(self):
        # The realised count is what the cost per snapshot is divided by, so
        # it is checked across a range rather than at the two sizes used.
        for total in range(1, 41):
            for requested in range(1, total + 1):
                selection = mmgbsa_cost.frame_selection(total, requested)
                self.assertEqual(len(selection["frames"]), requested)
                self.assertLessEqual(selection["end_frame"], total)

    def test_requesting_more_snapshots_than_frames_is_refused(self):
        with self.assertRaises(mmgbsa_cost.MmgbsaCostError) as caught:
            mmgbsa_cost.frame_selection(20, 21)
        self.assertIn("only 20 frames", str(caught.exception))

    def test_an_empty_trajectory_is_refused(self):
        with self.assertRaises(mmgbsa_cost.MmgbsaCostError):
            mmgbsa_cost.frame_selection(0, 5)

    def test_a_non_positive_snapshot_count_is_refused(self):
        with self.assertRaises(mmgbsa_cost.MmgbsaCostError):
            mmgbsa_cost.frame_selection(20, 0)

    def test_a_start_frame_accounts_for_the_frames_it_skips(self):
        # From frame 5 of 20 there are 16 frames, so 4 snapshots take every
        # fourth: 5, 9, 13, 17.
        selection = mmgbsa_cost.frame_selection(20, 4, start_frame=5)
        self.assertEqual(selection["frames"], [5, 9, 13, 17])

    def test_the_five_and_twenty_snapshot_selections_are_nested(self):
        # This is what makes the two durations comparable: the smaller run
        # processes a subset of the larger run's frames, so the difference is
        # the extra snapshots and not a different set of structures.
        nesting = mmgbsa_cost.selections_are_nested([
            mmgbsa_cost.frame_selection(20, 5),
            mmgbsa_cost.frame_selection(20, 20),
        ])
        self.assertTrue(nesting["nested"])

    def test_non_nested_selections_are_reported_as_such(self):
        nesting = mmgbsa_cost.selections_are_nested([
            {"frames": [2, 6]},
            {"frames": [1, 5, 9, 13]},
        ])
        self.assertFalse(nesting["nested"])


class GbModelTests(unittest.TestCase):
    """The Generalised Born model and the radii that belong to it."""

    def test_the_default_is_igb_two_with_mbondi_two_radii(self):
        model = mmgbsa_cost.gb_model_record()
        self.assertEqual(model["igb"], 2)
        self.assertEqual(model["radius_set"], "mbondi2")
        self.assertIn("Onufriev", model["model"])

    def test_entropy_and_decomposition_are_recorded_as_excluded(self):
        model = mmgbsa_cost.gb_model_record()
        self.assertFalse(model["entropy"])
        self.assertFalse(model["per_residue_decomposition"])

    def test_a_radius_set_that_does_not_match_the_model_is_refused(self):
        # The GB models were parameterised against particular radii; pairing
        # igb=2 with mbondi is a mismatch, not an alternative setting.
        with self.assertRaises(mmgbsa_cost.MmgbsaCostError) as caught:
            mmgbsa_cost.gb_model_record(igb=2, radius_set="mbondi")
        self.assertIn("mbondi2", str(caught.exception))

    def test_igb_five_also_takes_mbondi_two(self):
        model = mmgbsa_cost.gb_model_record(igb=5, radius_set="mbondi2")
        self.assertEqual(model["igb"], 5)

    def test_an_unknown_gb_model_is_refused(self):
        with self.assertRaises(mmgbsa_cost.MmgbsaCostError):
            mmgbsa_cost.gb_model_record(igb=3, radius_set="mbondi2")

    def test_a_negative_salt_concentration_is_refused(self):
        with self.assertRaises(mmgbsa_cost.MmgbsaCostError):
            mmgbsa_cost.gb_model_record(salt_concentration_molar=-0.15)


class InputGenerationTests(unittest.TestCase):
    """The text handed to MMPBSA.py and to cpptraj."""

    def test_the_mmpbsa_input_carries_the_selection_and_the_model(self):
        selection = mmgbsa_cost.frame_selection(20, 5)
        text = mmgbsa_cost.mmpbsa_input_text(
            selection, mmgbsa_cost.gb_model_record(), "five snapshots"
        )
        self.assertIn("startframe=1,", text)
        self.assertIn("endframe=17,", text)
        self.assertIn("interval=4,", text)
        self.assertIn("igb=2,", text)
        self.assertIn("saltcon=0.15,", text)

    def test_the_mmpbsa_input_switches_entropy_off_explicitly(self):
        # Explicitly, rather than by relying on the default: the input file is
        # the record of what was asked for, and a default can change between
        # AmberTools versions.
        text = mmgbsa_cost.mmpbsa_input_text(
            mmgbsa_cost.frame_selection(20, 5),
            mmgbsa_cost.gb_model_record(),
            "five snapshots",
        )
        self.assertIn("entropy=0,", text)

    def test_cpptraj_images_before_it_strips(self):
        # Imaging needs the solvent box, and the peptide must be reassembled
        # with the receptor before anything is removed. If strip came first
        # the complex could be evaluated across a periodic boundary.
        text = mmgbsa_cost.cpptraj_script_text(
            solvated_topology="complex_solvated.prmtop",
            input_trajectory="timed_blocks.dcd",
            output_trajectory="complex_dry_imaged.dcd",
            output_format="dcd",
            reference_pdb="processed_frame_1.pdb",
            receptor_mask=":1-463",
            peptide_mask=":464-471",
            strip_mask=":WAT,HOH,NA,CL",
        )
        lines = text.splitlines()
        autoimage = next(i for i, line in enumerate(lines) if "autoimage" in line)
        strip = next(i for i, line in enumerate(lines) if line.startswith("strip"))
        trajin = next(i for i, line in enumerate(lines) if line.startswith("trajin"))
        self.assertLess(trajin, autoimage)
        self.assertLess(autoimage, strip)

    def test_cpptraj_anchors_the_image_on_the_receptor(self):
        text = mmgbsa_cost.cpptraj_script_text(
            solvated_topology="t.prmtop",
            input_trajectory="in.dcd",
            output_trajectory="out.dcd",
            output_format="dcd",
            reference_pdb="frame.pdb",
            receptor_mask=":1-463",
            peptide_mask=":464-471",
            strip_mask=":WAT",
        )
        self.assertIn("autoimage anchor :1-463 fixed :464-471", text)

    def test_the_processed_trajectory_is_written_with_nobox(self):
        # After imaging. The imaged, stripped complex is evaluated by GB
        # against non-periodic topologies, so it must carry no box.
        text = mmgbsa_cost.cpptraj_script_text(
            solvated_topology="t.prmtop",
            input_trajectory="in.dcd",
            output_trajectory="out.dcd",
            output_format="dcd",
            reference_pdb="frame.pdb",
            receptor_mask=":1-463",
            peptide_mask=":464-471",
            strip_mask=":WAT",
        )
        self.assertIn("trajout out.dcd dcd nobox", text)

    def test_nobox_comes_after_imaging_not_before(self):
        # nobox before autoimage would throw away the per-frame boxes imaging
        # depends on, which is the whole error this ordering prevents.
        text = mmgbsa_cost.cpptraj_script_text(
            solvated_topology="t.prmtop",
            input_trajectory="in.dcd",
            output_trajectory="out.dcd",
            output_format="dcd",
            reference_pdb="frame.pdb",
            receptor_mask=":1-463",
            peptide_mask=":464-471",
            strip_mask=":WAT",
        )
        lines = text.splitlines()
        autoimage = next(i for i, line in enumerate(lines) if "autoimage" in line)
        nobox = next(i for i, line in enumerate(lines) if "nobox" in line)
        self.assertLess(autoimage, nobox)

    def test_no_box_setting_action_precedes_imaging(self):
        # cpptraj's `box` is an action that SETS box information, not a
        # report. One before autoimage could overwrite the per-frame boxes
        # that imaging must use, so no bare box command may appear at all.
        text = mmgbsa_cost.cpptraj_script_text(
            solvated_topology="t.prmtop",
            input_trajectory="in.dcd",
            output_trajectory="out.dcd",
            output_format="dcd",
            reference_pdb="frame.pdb",
            receptor_mask=":1-463",
            peptide_mask=":464-471",
            strip_mask=":WAT",
        )
        commands = [line.split()[0] for line in text.splitlines() if line.strip()]
        self.assertNotIn("box", commands)
        self.assertEqual(
            commands, ["parm", "trajin", "autoimage", "strip", "trajout",
                       "trajout", "run", "quit"],
        )

    def test_cpptraj_writes_a_one_frame_pdb_for_the_atom_check(self):
        text = mmgbsa_cost.cpptraj_script_text(
            solvated_topology="t.prmtop",
            input_trajectory="in.dcd",
            output_trajectory="out.dcd",
            output_format="dcd",
            reference_pdb="frame.pdb",
            receptor_mask=":1-463",
            peptide_mask=":464-471",
            strip_mask=":WAT",
        )
        self.assertIn("trajout frame.pdb pdb onlyframes 1", text)


class DcdHeaderTests(unittest.TestCase):
    """Reading frame and atom counts from a DCD file's own header."""

    def test_the_frame_and_atom_counts_are_read_from_the_header(self):
        with tempfile.TemporaryDirectory() as directory:
            path = write_dcd_header(
                Path(directory) / "timed_blocks.dcd", frames=20, atoms=61593
            )
            header = mmgbsa_cost.dcd_frame_count(path)
        self.assertEqual(header["frames"], 20)
        self.assertEqual(header["atoms"], 61593)
        self.assertEqual(header["byte_order"], "little")

    def test_a_big_endian_header_is_read_too(self):
        with tempfile.TemporaryDirectory() as directory:
            path = write_dcd_header(
                Path(directory) / "big.dcd", frames=7, atoms=11, byte_order=">"
            )
            header = mmgbsa_cost.dcd_frame_count(path)
        self.assertEqual(header["frames"], 7)
        self.assertEqual(header["atoms"], 11)
        self.assertEqual(header["byte_order"], "big")

    def test_a_longer_title_block_does_not_shift_the_atom_count(self):
        # The title block is variable length, so the atom count's position is
        # not fixed. A parser that assumed a fixed offset would read a
        # plausible wrong number rather than fail.
        with tempfile.TemporaryDirectory() as directory:
            path = write_dcd_header(
                Path(directory) / "titled.dcd", frames=20, atoms=7102, titles=6
            )
            header = mmgbsa_cost.dcd_frame_count(path)
        self.assertEqual(header["frames"], 20)
        self.assertEqual(header["atoms"], 7102)

    def test_a_per_frame_unit_cell_is_reported_when_the_flag_is_set(self):
        # CHARMM control word 10. An NPT trajectory must carry it: the barostat
        # changed the box, so one box for the whole trajectory is wrong for all
        # but the frame it came from.
        with tempfile.TemporaryDirectory() as directory:
            path = write_dcd_header(
                Path(directory) / "npt.dcd", frames=20, atoms=61593,
                unit_cell=True,
            )
            header = mmgbsa_cost.dcd_frame_count(path)
        self.assertTrue(header["has_per_frame_unit_cell"])

    def test_a_missing_per_frame_unit_cell_is_reported_as_absent(self):
        with tempfile.TemporaryDirectory() as directory:
            path = write_dcd_header(
                Path(directory) / "nobox.dcd", frames=20, atoms=61593,
                unit_cell=False,
            )
            header = mmgbsa_cost.dcd_frame_count(path)
        self.assertFalse(header["has_per_frame_unit_cell"])

    def test_the_unit_cell_flag_does_not_disturb_the_other_counts(self):
        # Control word 10 sits past the three words the counts come from, so
        # reading twenty words rather than nine must not shift them.
        with tempfile.TemporaryDirectory() as directory:
            with_cell = mmgbsa_cost.dcd_frame_count(write_dcd_header(
                Path(directory) / "a.dcd", frames=20, atoms=7102,
                unit_cell=True,
            ))
            without = mmgbsa_cost.dcd_frame_count(write_dcd_header(
                Path(directory) / "b.dcd", frames=20, atoms=7102,
                unit_cell=False,
            ))
        self.assertEqual(with_cell["frames"], without["frames"])
        self.assertEqual(with_cell["atoms"], without["atoms"])
        self.assertEqual(with_cell["atoms"], 7102)

    def test_a_file_that_is_not_a_dcd_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "not.dcd"
            path.write_bytes(b"this is not a trajectory at all")
            with self.assertRaises(mmgbsa_cost.MmgbsaCostError) as caught:
                mmgbsa_cost.dcd_frame_count(path)
        self.assertIn("84-byte header", str(caught.exception))

    def test_a_missing_trajectory_is_refused(self):
        with self.assertRaises(mmgbsa_cost.MmgbsaCostError):
            mmgbsa_cost.dcd_frame_count(Path("absent_trajectory.dcd"))

    def test_a_header_claiming_no_frames_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            path = write_dcd_header(
                Path(directory) / "empty.dcd", frames=0, atoms=10
            )
            with self.assertRaises(mmgbsa_cost.MmgbsaCostError):
                mmgbsa_cost.dcd_frame_count(path)


class PeriodicBoxTests(unittest.TestCase):
    """Converting OpenMM box vectors to AMBER's six box parameters.

    The real prepared system's box is cubic, 8.675072919400069 nm along each
    axis in the serialised system and 86.751 A in the PDB's CRYST1 record,
    which is the same box rounded to the format's three decimals. Both appear
    below, because the tolerance has to admit that rounding and nothing wider.
    """

    CUBIC_NANOMETRES = [
        [8.675072919400069, 0.0, 0.0],
        [0.0, 8.675072919400069, 0.0],
        [0.0, 0.0, 8.675072919400069],
    ]
    CRYST1_NANOMETRES = [
        [8.6751, 0.0, 0.0],
        [0.0, 8.6751, 0.0],
        [0.0, 0.0, 8.6751],
    ]

    def test_a_cubic_box_converts_to_equal_edges_and_right_angles(self):
        box = mmgbsa_cost.box_lengths_and_angles(self.CUBIC_NANOMETRES)
        for length in box["lengths_angstrom"]:
            self.assertAlmostEqual(length, 86.75072919400069, places=9)
        for angle in box["angles_degrees"]:
            self.assertAlmostEqual(angle, 90.0, places=10)

    def test_the_six_parameters_are_lengths_then_angles(self):
        # ParmEd's Structure.box takes exactly this order.
        box = mmgbsa_cost.box_lengths_and_angles(self.CRYST1_NANOMETRES)
        self.assertEqual(len(box["six"]), 6)
        self.assertEqual(box["six"][:3], box["lengths_angstrom"])
        self.assertEqual(box["six"][3:], box["angles_degrees"])
        self.assertAlmostEqual(box["six"][0], 86.751, places=9)

    def test_nanometres_become_angstroms(self):
        # The sources are in nanometres and Structure.box is in Angstroms;
        # getting that factor wrong would be a box ten times too small.
        box = mmgbsa_cost.box_lengths_and_angles(
            [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]]
        )
        self.assertEqual(
            [round(value, 9) for value in box["lengths_angstrom"]],
            [10.0, 20.0, 30.0],
        )

    def test_a_triclinic_box_gives_its_actual_angles(self):
        # A rhombic dodecahedron: the second vector at 60 degrees to the first
        # in the xy plane. gamma is the angle between vectors 1 and 2, so it
        # is 60; the third vector is along z, so alpha and beta stay at 90.
        import math
        box = mmgbsa_cost.box_lengths_and_angles([
            [1.0, 0.0, 0.0],
            [math.cos(math.radians(60.0)), math.sin(math.radians(60.0)), 0.0],
            [0.0, 0.0, 1.0],
        ])
        alpha, beta, gamma = box["angles_degrees"]
        self.assertAlmostEqual(alpha, 90.0, places=9)
        self.assertAlmostEqual(beta, 90.0, places=9)
        self.assertAlmostEqual(gamma, 60.0, places=9)

    def test_an_orthogonal_box_does_not_raise_on_the_acos_domain(self):
        # Two orthogonal unit vectors can give a dot product that rounds just
        # outside [-1, 1]; the cosine is clamped so that is not a domain error.
        for scale in (1.0, 1e3, 1e-3):
            box = mmgbsa_cost.box_lengths_and_angles(
                [[scale, 0.0, 0.0], [0.0, scale, 0.0], [0.0, 0.0, scale]]
            )
            for angle in box["angles_degrees"]:
                self.assertAlmostEqual(angle, 90.0, places=8)

    def test_the_volume_is_the_determinant(self):
        box = mmgbsa_cost.box_lengths_and_angles(
            [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]]
        )
        # 10 x 20 x 30 A.
        self.assertAlmostEqual(box["volume_cubic_angstroms"], 6000.0, places=6)

    def test_a_box_with_the_wrong_number_of_vectors_is_refused(self):
        with self.assertRaises(mmgbsa_cost.MmgbsaCostError):
            mmgbsa_cost.box_lengths_and_angles([[1.0, 0.0, 0.0]])

    def test_a_vector_with_the_wrong_number_of_components_is_refused(self):
        with self.assertRaises(mmgbsa_cost.MmgbsaCostError):
            mmgbsa_cost.box_lengths_and_angles(
                [[1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
            )

    def test_a_degenerate_box_is_refused(self):
        # A zero-length edge is not a small box; no periodic image could be
        # built from it, and the angle calculation would divide by zero.
        with self.assertRaises(mmgbsa_cost.MmgbsaCostError) as caught:
            mmgbsa_cost.box_lengths_and_angles(
                [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
            )
        self.assertIn("degenerate", str(caught.exception))

    def test_a_nonfinite_box_is_refused(self):
        with self.assertRaises(mmgbsa_cost.MmgbsaCostError):
            mmgbsa_cost.box_lengths_and_angles(
                [[float("nan"), 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
            )


class BoxAgreementTests(unittest.TestCase):
    """Comparing two records of the same box."""

    def box(self, edge_nanometres):
        return mmgbsa_cost.box_lengths_and_angles([
            [edge_nanometres, 0.0, 0.0],
            [0.0, edge_nanometres, 0.0],
            [0.0, 0.0, edge_nanometres],
        ])

    def test_a_cryst1_box_agrees_with_the_full_precision_box(self):
        # 86.751 A against 86.75072919400069 A: a difference of 0.00027 A,
        # which is PDB's three-decimal rounding and not a different box.
        agreement = mmgbsa_cost.boxes_agree(
            self.box(8.675072919400069), self.box(8.6751)
        )
        self.assertTrue(agreement["agree"])
        self.assertLess(
            agreement["maximum_length_difference_angstrom"], 0.001
        )

    def test_a_box_differing_by_more_than_the_rounding_is_caught(self):
        # 0.01 A is ten times PDB's resolution: a different box, not a
        # rounding of the same one.
        agreement = mmgbsa_cost.boxes_agree(
            self.box(8.6751), self.box(8.6761)
        )
        self.assertFalse(agreement["agree"])
        self.assertAlmostEqual(
            agreement["maximum_length_difference_angstrom"], 0.01, places=6
        )

    def test_a_box_of_the_wrong_shape_is_caught_on_its_angles(self):
        import math
        skewed = mmgbsa_cost.box_lengths_and_angles([
            [8.6751, 0.0, 0.0],
            [8.6751 * math.cos(math.radians(70.0)),
             8.6751 * math.sin(math.radians(70.0)), 0.0],
            [0.0, 0.0, 8.6751],
        ])
        agreement = mmgbsa_cost.boxes_agree(self.box(8.6751), skewed)
        self.assertFalse(agreement["agree"])
        self.assertAlmostEqual(
            agreement["maximum_angle_difference_degrees"], 20.0, places=6
        )

    def test_the_same_box_agrees_with_itself_exactly(self):
        agreement = mmgbsa_cost.boxes_agree(
            self.box(8.6751), self.box(8.6751)
        )
        self.assertTrue(agreement["agree"])
        self.assertEqual(agreement["maximum_length_difference_angstrom"], 0.0)
        self.assertEqual(agreement["maximum_angle_difference_degrees"], 0.0)


class AtomCorrespondenceTests(unittest.TestCase):
    """Checking the processed trajectory holds the topology's atoms."""

    PDB = (
        "ATOM      1  N   MET A   1      11.104  13.207   2.100  1.00  0.00\n"
        "ATOM      2  CA  MET A   1      11.804  13.907   2.800  1.00  0.00\n"
        "ATOM      3  HA  MET A   1      12.104  14.207   3.100  1.00  0.00\n"
        "TER\n"
        "END\n"
    )

    def test_atom_names_and_residues_are_read_in_file_order(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "frame.pdb"
            path.write_text(self.PDB)
            atoms = mmgbsa_cost.count_pdb_atom_records(path)
        self.assertEqual([atom["name"] for atom in atoms], ["N", "CA", "HA"])
        self.assertEqual(atoms[0]["residue_name"], "MET")

    def test_a_pdb_with_no_atoms_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "empty.pdb"
            path.write_text("REMARK nothing here\nEND\n")
            with self.assertRaises(mmgbsa_cost.MmgbsaCostError):
                mmgbsa_cost.count_pdb_atom_records(path)

    def test_identical_atom_sequences_agree(self):
        atoms = [
            {"name": "N", "residue_name": "MET", "residue_number": "1"},
            {"name": "CA", "residue_name": "MET", "residue_number": "1"},
        ]
        comparison = mmgbsa_cost.compare_atom_sequences(
            atoms, list(atoms), "topology", "trajectory"
        )
        self.assertTrue(comparison["agree"])

    def test_a_reordering_that_preserves_the_count_is_caught(self):
        # The error this exists to catch: the right atoms in the wrong order
        # parse perfectly, hold the right count, and give a wrong energy.
        expected = [
            {"name": "N", "residue_name": "MET", "residue_number": "1"},
            {"name": "CA", "residue_name": "MET", "residue_number": "1"},
        ]
        actual = list(reversed(expected))
        comparison = mmgbsa_cost.compare_atom_sequences(
            expected, actual, "topology", "trajectory"
        )
        self.assertFalse(comparison["agree"])
        self.assertTrue(comparison["counts_agree"])
        self.assertEqual(comparison["mismatched_positions"], 2)

    def test_a_differing_count_is_reported(self):
        expected = [{"name": "N", "residue_name": "MET", "residue_number": "1"}]
        comparison = mmgbsa_cost.compare_atom_sequences(
            expected, [], "topology", "trajectory"
        )
        self.assertFalse(comparison["agree"])
        self.assertFalse(comparison["counts_agree"])


class PerFrameCsvTests(unittest.TestCase):
    """Counting the frames a calculation actually processed."""

    def csv_text(self, frame_numbers, tables=2):
        lines = []
        for table in range(tables):
            lines.append(f"Complex Energy Terms table {table}")
            lines.append("Frame #,BOND,ANGLE,DIHED,VDWAALS,EEL,EGB,ESURF")
            for frame in frame_numbers:
                lines.append(
                    f"{frame},1.0,2.0,3.0,4.0,5.0,6.0,7.0"
                )
            lines.append("")
        return "\n".join(lines) + "\n"

    def test_the_frame_rows_of_each_table_are_counted(self):
        counted = mmgbsa_cost.count_energy_csv_frames(
            self.csv_text([1, 5, 9, 13, 17])
        )
        self.assertEqual(counted["frames"], 5)
        self.assertEqual(counted["tables_found"], 2)
        self.assertTrue(counted["tables_agree"])

    def test_twenty_frames_are_counted_as_twenty(self):
        counted = mmgbsa_cost.count_energy_csv_frames(
            self.csv_text(list(range(1, 21)))
        )
        self.assertEqual(counted["frames"], 20)

    def test_tables_of_different_lengths_are_reported_as_disagreeing(self):
        text = (
            "Complex\nFrame #,EEL\n1,1.0\n2,2.0\n\n"
            "Receptor\nFrame #,EEL\n1,1.0\n\n"
        )
        counted = mmgbsa_cost.count_energy_csv_frames(text)
        self.assertFalse(counted["tables_agree"])
        self.assertEqual(counted["rows_per_table"], [2, 1])

    def test_a_file_with_no_frame_rows_is_refused(self):
        with self.assertRaises(mmgbsa_cost.MmgbsaCostError):
            mmgbsa_cost.count_energy_csv_frames(
                "Complex Energy Terms\nFrame #,EEL\n\n"
            )


class CostModelTests(unittest.TestCase):
    """Separating fixed overhead from the marginal cost of a snapshot."""

    def runs(self, first_seconds, second_seconds, first=5, second=20):
        return [
            {
                "label": "snapshots_05",
                "actual_snapshots": first,
                "wall_clock_seconds": first_seconds,
                "failure": None,
            },
            {
                "label": "snapshots_20",
                "actual_snapshots": second,
                "wall_clock_seconds": second_seconds,
                "failure": None,
            },
        ]

    def test_two_points_give_the_line_through_them(self):
        # 5 snapshots in 100 s and 20 in 280 s: the slope is
        # (280 - 100) / (20 - 5) = 12 s per snapshot, and the intercept is
        # 100 - 5 * 12 = 40 s of fixed overhead.
        model = mmgbsa_cost.cost_model(self.runs(100.0, 280.0))
        self.assertAlmostEqual(model["marginal_seconds_per_snapshot"], 12.0)
        self.assertAlmostEqual(model["fixed_overhead_seconds"], 40.0)

    def test_the_naive_quotient_is_reported_beside_the_model(self):
        # 100 / 5 = 20 s and 280 / 20 = 14 s per snapshot including overhead,
        # neither of which is the 12 s marginal cost. Both are reported
        # because the difference between them is the overhead.
        model = mmgbsa_cost.cost_model(self.runs(100.0, 280.0))
        quotients = [
            run["seconds_per_snapshot_including_overhead"]
            for run in model["runs"]
        ]
        self.assertAlmostEqual(quotients[0], 20.0)
        self.assertAlmostEqual(quotients[1], 14.0)

    def test_two_points_do_not_establish_linearity(self):
        model = mmgbsa_cost.cost_model(self.runs(100.0, 280.0))
        self.assertFalse(model["linearity_checked"])

    def test_three_distinct_counts_allow_linearity_to_be_assessed(self):
        runs = self.runs(100.0, 280.0)
        runs.append({
            "label": "snapshots_10",
            "actual_snapshots": 10,
            "wall_clock_seconds": 160.0,
            "failure": None,
        })
        model = mmgbsa_cost.cost_model(runs)
        self.assertTrue(model["linearity_checked"])
        # The third point lies exactly on the line 40 + 12 n, so the fit is
        # unchanged: 40 + 12 * 10 = 160.
        self.assertAlmostEqual(model["marginal_seconds_per_snapshot"], 12.0)
        self.assertAlmostEqual(model["fixed_overhead_seconds"], 40.0)

    def test_a_negative_overhead_is_reported_and_not_clipped(self):
        # 5 snapshots in 50 s and 20 in 400 s implies an intercept of
        # 50 - 5 * (350 / 15) = -66.67 s, which no fixed cost can be. It is
        # reported as a warning rather than hidden, because it means the
        # measurements do not support the model.
        model = mmgbsa_cost.cost_model(self.runs(50.0, 400.0))
        self.assertLess(model["fixed_overhead_seconds"], 0)
        self.assertTrue(model["fixed_overhead_is_negative"])
        self.assertIn("negative", model["warning"])

    def test_a_single_run_cannot_separate_the_overhead(self):
        model = mmgbsa_cost.cost_model(self.runs(100.0, 280.0)[:1])
        self.assertIsNone(model["marginal_seconds_per_snapshot"])
        self.assertIsNone(model["fixed_overhead_seconds"])
        self.assertIn("Fewer than two", model["reason"])

    def test_a_failed_run_is_excluded_from_the_fit(self):
        # A failed run has a duration, but it is the duration of a failure.
        runs = self.runs(100.0, 280.0)
        runs[1]["failure"] = "MMPBSA.py exited 1"
        model = mmgbsa_cost.cost_model(runs)
        self.assertIsNone(model["marginal_seconds_per_snapshot"])
        self.assertEqual(model["distinct_snapshot_counts"], [5])


class ProjectionTests(unittest.TestCase):
    """Extrapolating the fitted line, with its caveat attached."""

    def test_a_projection_uses_the_fitted_line(self):
        model = mmgbsa_cost.cost_model([
            {"label": "a", "actual_snapshots": 5,
             "wall_clock_seconds": 100.0, "failure": None},
            {"label": "b", "actual_snapshots": 20,
             "wall_clock_seconds": 280.0, "failure": None},
        ])
        # 40 + 12 * 100 = 1240 s.
        projected = mmgbsa_cost.project_cost(model, [100])
        self.assertAlmostEqual(
            projected["projections"][0]["projected_seconds"], 1240.0
        )
        self.assertAlmostEqual(
            projected["projections"][0]["projected_minutes"], 1240.0 / 60.0
        )

    def test_a_projection_beyond_the_measurements_is_marked_as_such(self):
        model = mmgbsa_cost.cost_model([
            {"label": "a", "actual_snapshots": 5,
             "wall_clock_seconds": 100.0, "failure": None},
            {"label": "b", "actual_snapshots": 20,
             "wall_clock_seconds": 280.0, "failure": None},
        ])
        projected = mmgbsa_cost.project_cost(model, [20, 500])
        self.assertFalse(
            projected["projections"][0]["extrapolated_beyond_measurements"]
        )
        self.assertTrue(
            projected["projections"][1]["extrapolated_beyond_measurements"]
        )

    def test_no_model_gives_no_projection(self):
        projected = mmgbsa_cost.project_cost({}, [100])
        self.assertIsNone(projected["projections"])


class SummaryTests(unittest.TestCase):
    """The human-readable summary states the limits beside the numbers."""

    def result(self):
        model = mmgbsa_cost.cost_model([
            {"label": "snapshots_05", "actual_snapshots": 5,
             "wall_clock_seconds": 100.0, "failure": None},
            {"label": "snapshots_20", "actual_snapshots": 20,
             "wall_clock_seconds": 280.0, "failure": None},
        ])
        return {
            "git_revision": "abc123",
            "software": {"mmpbsa_py": "MMPBSA.py v16.0", "cpptraj": "V6.4.4",
                         "parmed": "4.2.2"},
            "gb_model": mmgbsa_cost.gb_model_record(),
            "trajectory": {
                "frames_available": 20, "frames_processed": 20,
                "atoms_after_strip": 7102,
            },
            "cpu_allocation": {"cpus_available": 32, "threads_requested": 1},
            "stage_seconds": {"trajectory_processing": 4.5},
            "runs": [
                {"label": "snapshots_05", "actual_snapshots": 5,
                 "wall_clock_seconds": 100.0},
                {"label": "snapshots_20", "actual_snapshots": 20,
                 "wall_clock_seconds": 280.0},
            ],
            "cost_model": model,
            "failures": [],
            "warnings": [],
        }

    def test_the_summary_reports_the_model_and_the_exclusions(self):
        text = mmgbsa_cost.human_summary(self.result())
        self.assertIn("12.00 s per snapshot", text)
        self.assertIn("40.00 s per invocation", text)
        self.assertIn("Entropy:             excluded", text)
        self.assertIn("Decomposition:       excluded", text)

    def test_the_summary_says_linearity_was_not_demonstrated(self):
        text = mmgbsa_cost.human_summary(self.result())
        self.assertIn("linearity was not demonstrated", text)

    def test_the_summary_refuses_to_imply_a_binding_result(self):
        text = mmgbsa_cost.human_summary(self.result())
        self.assertIn("No interaction energy is parsed", text)
        self.assertIn("Nothing in it is evidence of binding", text)

    def test_a_run_that_timed_but_failed_is_marked_failed(self):
        # The duration is real, but it is the duration of a calculation that
        # did not do what was asked; a clean timing line would read as though
        # it had.
        result = self.result()
        result["runs"][0] = {
            "label": "snapshots_05", "actual_snapshots": 4,
            "wall_clock_seconds": 90.0,
            "failure": "processed 4 frames but 5 were requested",
        }
        text = mmgbsa_cost.human_summary(result)
        self.assertIn("[FAILED: processed 4 frames but 5 were requested]", text)

    def test_a_failed_run_is_shown_as_a_failure_not_as_a_duration(self):
        result = self.result()
        result["runs"][1] = {
            "label": "snapshots_20", "actual_snapshots": None,
            "wall_clock_seconds": 280.0, "failure": "MMPBSA.py exited 1",
        }
        text = mmgbsa_cost.human_summary(result)
        self.assertIn("did not complete: MMPBSA.py exited 1", text)


if __name__ == "__main__":
    unittest.main()


class MmpbsaNamelistCompatibilityTests(unittest.TestCase):
    """The input file against the interface the installed MMPBSA.py offers.

    MMPBSA.py 14's `&gb` parser has no `intdiel` or `extdiel`; those were added
    later. `epsin` and `epsout` are the Poisson-Boltzmann solver's variables
    and belong to `&pb`, not to a Generalised Born calculation. A run was lost
    to the first of these, which is why the keys are now data the preflight can
    put to the real parser one at a time.
    """

    def setUp(self):
        self.selection = mmgbsa_cost.frame_selection(20, 5)
        self.gb_model = mmgbsa_cost.gb_model_record()
        self.text = mmgbsa_cost.mmpbsa_input_text(
            self.selection, self.gb_model, "test"
        )

    def test_no_dielectric_keys_are_written(self):
        for key in ("intdiel", "extdiel", "epsin", "epsout"):
            self.assertNotIn(key, self.text)

    def test_the_gb_model_is_unchanged(self):
        self.assertIn("igb=2,", self.text)
        self.assertIn("saltcon=0.15,", self.text)

    def test_the_nonpolar_settings_are_unchanged(self):
        self.assertIn("surften=0.0072,", self.text)
        self.assertIn("surfoff=0.0,", self.text)
        self.assertIn("molsurf=0,", self.text)

    def test_entropy_and_decomposition_stay_excluded(self):
        self.assertIn("entropy=0,", self.text)
        self.assertNotIn("&decomp", self.text)
        self.assertNotIn("idecomp", self.text)

    def test_the_intended_dielectrics_are_still_recorded(self):
        # Dropping the keys must not drop the intent. The values are the ones
        # the benchmark means to use; what changed is how they are obtained.
        self.assertEqual(self.gb_model["interior_dielectric"], 1.0)
        self.assertEqual(self.gb_model["exterior_dielectric"], 78.5)

    def test_the_record_says_they_are_not_set_in_the_input(self):
        # A default that happens to be right is a weaker guarantee than a
        # setting, and the record must not read as though it were a setting.
        self.assertFalse(self.gb_model["dielectrics_set_in_input"])
        self.assertIn("sander", self.gb_model["dielectric_source"])
        self.assertIsNone(self.gb_model["dielectrics_established_by"])
        self.assertIn("&pb", self.gb_model["dielectric_note"])

    def test_every_key_can_be_offered_to_the_parser_on_its_own(self):
        namelists = mmgbsa_cost.mmpbsa_namelists(
            self.selection, self.gb_model
        )
        offered = [
            (name, key) for name, entries in namelists for key, _ in entries
        ]
        self.assertGreater(len(offered), 0)
        for name, key in offered:
            probe = mmgbsa_cost.single_key_input_text(name, key, 1)
            self.assertIn(f"&{name}", probe)
            self.assertIn(f"  {key}=1,", probe)
            # A probe carries one key, so the parser's complaint names it.
            body = [
                line for line in probe.splitlines()
                if line.startswith("  ")
            ]
            self.assertEqual(len(body), 1)

    def test_a_general_key_probe_writes_only_the_general_namelist(self):
        probe = mmgbsa_cost.single_key_input_text("general", "startframe", 1)
        self.assertNotIn("&gb", probe)

    def test_a_gb_key_probe_still_writes_the_required_general_namelist(self):
        probe = mmgbsa_cost.single_key_input_text("gb", "igb", 2)
        self.assertIn("&general", probe)
        self.assertIn("&gb", probe)

    def test_the_rendered_namelists_match_the_data(self):
        namelists = mmgbsa_cost.mmpbsa_namelists(
            self.selection, self.gb_model
        )
        for name, entries in namelists:
            self.assertIn(f"&{name}", self.text)
            for key, value in entries:
                self.assertIn(f"  {key}={value},", self.text)

    def test_the_frame_selection_still_reaches_the_input(self):
        self.assertIn(f"startframe={self.selection['start_frame']},", self.text)
        self.assertIn(f"endframe={self.selection['end_frame']},", self.text)
        self.assertIn(f"interval={self.selection['interval']},", self.text)


class UnknownVariableTests(unittest.TestCase):
    """Reading MMPBSA.py's complaint, so a probe can name the key to drop."""

    def test_the_key_and_namelist_are_extracted(self):
        self.assertEqual(
            mmgbsa_cost.unknown_variable(
                "InputError: Unknown variable intdiel in &gb"
            ),
            ("intdiel", "gb"),
        )

    def test_a_different_key_is_extracted(self):
        self.assertEqual(
            mmgbsa_cost.unknown_variable("Unknown variable foo in &general"),
            ("foo", "general"),
        )

    def test_output_without_a_complaint_gives_nothing(self):
        self.assertIsNone(
            mmgbsa_cost.unknown_variable("Error: cannot open prmtop")
        )

    def test_a_parse_failure_is_distinguished_from_a_later_failure(self):
        self.assertFalse(
            mmgbsa_cost.input_was_parsed(
                "InputError: Unknown variable intdiel in &gb"
            )
        )
        self.assertFalse(mmgbsa_cost.input_was_parsed("Input file error"))

    def test_a_missing_file_means_the_input_parsed(self):
        # The expected outcome of a preflight: the keys were accepted and the
        # run stopped on what was deliberately not supplied.
        self.assertTrue(
            mmgbsa_cost.input_was_parsed(
                "Error: Could not open trajectory file 'missing.dcd'"
            )
        )
