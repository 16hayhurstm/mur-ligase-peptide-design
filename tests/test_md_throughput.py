"""Tests for the MD benchmark's throughput arithmetic and record assembly.

Every expected value here was worked out by hand and is stated in the test, so
a test that passes confirms the implementation against arithmetic rather than
against itself. These tests need nothing but the standard library and so run
anywhere, including on a machine with no MD environment.

The worked example throughout is the benchmark's own settings: 100 ps blocks at
a 2 fs timestep, which is 50,000 steps and 0.1 ns of simulated time.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPOSITORY_ROOT / "python"))

import md_throughput  # noqa: E402


class StepConversionTests(unittest.TestCase):
    def test_a_hundred_picoseconds_at_two_femtoseconds_is_fifty_thousand_steps(self):
        self.assertEqual(md_throughput.picoseconds_to_steps(100.0, 2.0), 50_000)

    def test_ten_picoseconds_at_two_femtoseconds_is_five_thousand_steps(self):
        self.assertEqual(md_throughput.picoseconds_to_steps(10.0, 2.0), 5_000)

    def test_a_duration_that_is_not_a_whole_number_of_steps_is_refused(self):
        # 0.003 ps is 1.5 steps at 2 fs. Rounding it would silently change the
        # duration, which is the error this refusal exists to prevent.
        with self.assertRaises(md_throughput.ThroughputError) as caught:
            md_throughput.picoseconds_to_steps(0.003, 2.0)
        self.assertIn("not a whole number of steps", str(caught.exception))

    def test_a_zero_duration_is_refused(self):
        with self.assertRaises(md_throughput.ThroughputError):
            md_throughput.picoseconds_to_steps(0.0, 2.0)

    def test_a_non_positive_timestep_is_refused(self):
        with self.assertRaises(md_throughput.ThroughputError):
            md_throughput.picoseconds_to_steps(100.0, 0.0)


class SimulatedTimeTests(unittest.TestCase):
    def test_fifty_thousand_steps_at_two_femtoseconds_is_a_tenth_of_a_nanosecond(self):
        self.assertAlmostEqual(
            md_throughput.simulated_nanoseconds(50_000, 2.0), 0.1, places=12
        )

    def test_simulated_time_scales_with_the_timestep(self):
        # The same step count at half the timestep is half the simulated time.
        self.assertAlmostEqual(
            md_throughput.simulated_nanoseconds(50_000, 1.0), 0.05, places=12
        )

    def test_zero_steps_is_zero_simulated_time(self):
        self.assertEqual(md_throughput.simulated_nanoseconds(0, 2.0), 0.0)

    def test_a_negative_step_count_is_refused(self):
        with self.assertRaises(md_throughput.ThroughputError):
            md_throughput.simulated_nanoseconds(-1, 2.0)


class ThroughputArithmeticTests(unittest.TestCase):
    """50,000 steps of 2 fs in 200 s: 250 steps/s and 43.2 ns/day.

    By hand: 0.1 ns in 200 s is 0.0005 ns/s, and 0.0005 x 86400 = 43.2.
    """

    def setUp(self):
        self.result = md_throughput.throughput_from_steps(50_000, 2.0, 200.0)

    def test_steps_per_second(self):
        self.assertAlmostEqual(self.result["steps_per_second"], 250.0, places=12)

    def test_nanoseconds_per_day(self):
        self.assertAlmostEqual(
            self.result["nanoseconds_per_day"], 43.2, places=10
        )

    def test_simulated_nanoseconds(self):
        self.assertAlmostEqual(
            self.result["simulated_nanoseconds"], 0.1, places=12
        )

    def test_the_inputs_are_echoed_so_the_quotient_can_be_rechecked(self):
        self.assertEqual(self.result["completed_steps"], 50_000)
        self.assertEqual(self.result["timestep_femtoseconds"], 2.0)
        self.assertEqual(self.result["elapsed_seconds"], 200.0)

    def test_a_zero_elapsed_time_is_refused_rather_than_giving_an_infinite_rate(self):
        with self.assertRaises(md_throughput.ThroughputError) as caught:
            md_throughput.throughput_from_steps(50_000, 2.0, 0.0)
        self.assertIn("did not bracket the work", str(caught.exception))

    def test_a_negative_elapsed_time_is_refused(self):
        with self.assertRaises(md_throughput.ThroughputError):
            md_throughput.throughput_from_steps(50_000, 2.0, -1.0)

    def test_halving_the_elapsed_time_doubles_the_rate(self):
        faster = md_throughput.throughput_from_steps(50_000, 2.0, 100.0)
        self.assertAlmostEqual(
            faster["nanoseconds_per_day"],
            2 * self.result["nanoseconds_per_day"],
            places=10,
        )


class BlockRecordTests(unittest.TestCase):
    def test_a_complete_block_is_marked_complete(self):
        record = md_throughput.block_record(
            name="timed block 1",
            requested_steps=50_000,
            completed_steps=50_000,
            timestep_femtoseconds=2.0,
            elapsed_seconds=200.0,
            synchronisation="energy read",
        )
        self.assertTrue(record["complete"])
        self.assertFalse(record["terminated_early"])
        self.assertAlmostEqual(record["nanoseconds_per_day"], 43.2, places=10)

    def test_a_block_stopped_early_reports_the_steps_it_completed(self):
        # Half the block in half the time: the rate is unchanged, and only the
        # simulated time and the step count fall.
        record = md_throughput.block_record(
            name="timed block 2",
            requested_steps=50_000,
            completed_steps=25_000,
            timestep_femtoseconds=2.0,
            elapsed_seconds=100.0,
            synchronisation="energy read",
            terminated_early=True,
            termination_reason="GPU-stage wall-clock limit reached",
        )
        self.assertFalse(record["complete"])
        self.assertTrue(record["terminated_early"])
        self.assertEqual(record["completed_steps"], 25_000)
        self.assertEqual(record["requested_steps"], 50_000)
        self.assertAlmostEqual(record["steps_per_second"], 250.0, places=12)
        self.assertAlmostEqual(record["nanoseconds_per_day"], 43.2, places=10)

    def test_a_full_length_block_flagged_early_is_not_called_complete(self):
        record = md_throughput.block_record(
            name="timed block 1",
            requested_steps=50_000,
            completed_steps=50_000,
            timestep_femtoseconds=2.0,
            elapsed_seconds=200.0,
            synchronisation="energy read",
            terminated_early=True,
            termination_reason="limit reached on the final chunk boundary",
        )
        self.assertFalse(record["complete"])

    def test_completing_more_steps_than_were_requested_is_refused(self):
        with self.assertRaises(md_throughput.ThroughputError):
            md_throughput.block_record(
                name="timed block 1",
                requested_steps=50_000,
                completed_steps=50_001,
                timestep_femtoseconds=2.0,
                elapsed_seconds=200.0,
                synchronisation="energy read",
            )


class AggregateTests(unittest.TestCase):
    """Two unequal blocks: 50,000 steps in 200 s and 50,000 in 300 s.

    By hand, the aggregate is 100,000 steps (0.2 ns) in 500 s:
    0.2 / 500 x 86400 = 34.56 ns/day. The mean of the two block rates is
    (43.2 + 28.8) / 2 = 36.0 ns/day, which is a different number, and the
    aggregate must not be that one.
    """

    def setUp(self):
        self.blocks = [
            md_throughput.block_record(
                "timed block 1", 50_000, 50_000, 2.0, 200.0, "energy read"
            ),
            md_throughput.block_record(
                "timed block 2", 50_000, 50_000, 2.0, 300.0, "energy read"
            ),
        ]

    def test_the_aggregate_is_total_steps_over_total_time(self):
        aggregate = md_throughput.aggregate_throughput(self.blocks, 2.0)
        self.assertEqual(aggregate["completed_steps"], 100_000)
        self.assertAlmostEqual(aggregate["elapsed_seconds"], 500.0, places=10)
        self.assertAlmostEqual(
            aggregate["nanoseconds_per_day"], 34.56, places=10
        )

    def test_the_aggregate_is_not_the_mean_of_the_block_rates(self):
        aggregate = md_throughput.aggregate_throughput(self.blocks, 2.0)
        mean_of_rates = sum(
            float(b["nanoseconds_per_day"]) for b in self.blocks
        ) / len(self.blocks)
        self.assertAlmostEqual(mean_of_rates, 36.0, places=10)
        self.assertNotAlmostEqual(
            aggregate["nanoseconds_per_day"], mean_of_rates, places=6
        )

    def test_per_block_rates_are_kept_alongside_the_aggregate(self):
        aggregate = md_throughput.aggregate_throughput(self.blocks, 2.0)
        rates = aggregate["per_block_nanoseconds_per_day"]
        self.assertEqual(len(rates), 2)
        self.assertAlmostEqual(rates[0], 43.2, places=10)
        self.assertAlmostEqual(rates[1], 28.8, places=10)

    def test_a_block_with_no_completed_steps_is_excluded_and_named(self):
        empty = md_throughput.block_record(
            "timed block 3", 50_000, 0, 2.0, 12.0, "energy read",
            terminated_early=True, termination_reason="limit reached",
        )
        aggregate = md_throughput.aggregate_throughput(
            self.blocks + [empty], 2.0
        )
        self.assertEqual(aggregate["blocks_measured"], 2)
        self.assertEqual(aggregate["blocks_without_steps"], ["timed block 3"])
        # The 12 s spent integrating nothing must not enter the elapsed total.
        self.assertAlmostEqual(aggregate["elapsed_seconds"], 500.0, places=10)

    def test_no_measured_block_gives_no_rate_rather_than_zero(self):
        aggregate = md_throughput.aggregate_throughput([], 2.0)
        self.assertEqual(aggregate["blocks_measured"], 0)
        self.assertIsNone(aggregate["nanoseconds_per_day"])
        self.assertIsNone(aggregate["steps_per_second"])


class StorageEstimateTests(unittest.TestCase):
    def test_one_mebibyte_over_a_fifth_of_a_nanosecond_is_five_mebibytes_per_nanosecond(self):
        estimate = md_throughput.storage_estimate(1024 * 1024, 0.2)
        self.assertAlmostEqual(
            estimate["mebibytes_per_nanosecond"], 5.0, places=10
        )
        self.assertAlmostEqual(
            estimate["bytes_per_nanosecond"], 5_242_880.0, places=6
        )

    def test_the_hundred_nanosecond_figure_follows_from_the_per_nanosecond_one(self):
        estimate = md_throughput.storage_estimate(1024 * 1024, 0.2)
        # 5 MiB/ns x 100 ns = 500 MiB = 0.48828125 GiB.
        self.assertAlmostEqual(
            estimate["gibibytes_per_100_nanoseconds"], 0.48828125, places=12
        )

    def test_no_recorded_simulated_time_gives_no_estimate_rather_than_zero(self):
        estimate = md_throughput.storage_estimate(1024, 0.0)
        self.assertIsNone(estimate["bytes_per_nanosecond"])
        self.assertIn("no simulated time", estimate["note"])


class StageTimingTests(unittest.TestCase):
    def test_stages_are_recorded_separately_and_totalled(self):
        timings = md_throughput.stage_timings({
            "system_preparation": 60.0,
            "context_initialisation": 12.5,
            "minimisation": 30.25,
            "warm_up": 100.0,
        })
        self.assertEqual(timings["seconds"]["minimisation"], 30.25)
        self.assertAlmostEqual(timings["total_seconds"], 202.75, places=10)

    def test_a_negative_duration_is_refused(self):
        with self.assertRaises(md_throughput.ThroughputError):
            md_throughput.stage_timings({"minimisation": -1.0})

    def test_an_empty_ledger_totals_zero(self):
        self.assertEqual(md_throughput.stage_timings({})["total_seconds"], 0.0)


class HumanSummaryTests(unittest.TestCase):
    """The summary must state the measurement and its limits together."""

    def setUp(self):
        blocks = [
            md_throughput.block_record(
                "timed block 1", 50_000, 50_000, 2.0, 200.0, "energy read"
            ),
            md_throughput.block_record(
                "timed block 2", 50_000, 25_000, 2.0, 100.0, "energy read",
                terminated_early=True, termination_reason="limit reached",
            ),
        ]
        self.result = {
            "git_revision": "0f143db",
            "platform": {
                "openmm_version": "8.6.1",
                "platform": "CUDA",
                "precision": "mixed",
                "gpu_name": "NVIDIA RTX A6000",
            },
            "system": {
                "total_atoms": 57_000,
                "water_molecules": 16_500,
                "ions": {"NA": 48, "CL": 45},
            },
            "settings": {
                "timestep_femtoseconds": 2.0,
                "ensemble": "NPT throughout, minimisation aside",
                "trajectory_interval_picoseconds": 10.0,
            },
            "stage_timings": md_throughput.stage_timings({
                "system_preparation": 60.0,
                "context_initialisation": 12.5,
                "minimisation": 30.25,
                "warm_up": 100.0,
            }),
            "blocks": blocks,
            "aggregate_throughput": md_throughput.aggregate_throughput(
                blocks, 2.0
            ),
            "storage": md_throughput.storage_estimate(1024 * 1024, 0.15),
            "failures": ["timed block 2 stopped early"],
            "warnings": [],
        }
        self.summary = md_throughput.human_summary(self.result)

    def test_the_summary_names_the_hardware_and_the_system(self):
        self.assertIn("NVIDIA RTX A6000", self.summary)
        self.assertIn("57000", self.summary)
        self.assertIn("CUDA", self.summary)
        self.assertIn("mixed", self.summary)

    def test_an_early_block_is_marked_in_the_summary(self):
        self.assertIn("[EARLY]", self.summary)

    def test_failures_are_shown_rather_than_omitted(self):
        self.assertIn("timed block 2 stopped early", self.summary)

    def test_the_summary_says_the_warm_up_is_not_equilibration(self):
        self.assertIn("not scientific equilibration", self.summary)

    def test_an_unmeasured_aggregate_is_stated_as_unmeasured(self):
        self.result["aggregate_throughput"] = (
            md_throughput.aggregate_throughput([], 2.0)
        )
        self.result["blocks"] = []
        summary = md_throughput.human_summary(self.result)
        self.assertIn("not measured", summary)


if __name__ == "__main__":
    unittest.main()
