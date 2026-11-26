from contextlib import ExitStack
from dataclasses import replace
import io
import types
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from scripts.hug_evidence import CueEvidence, EvidenceResult, HugEvidenceCalculator, PairEvidence
from scripts.interaction import InteractionConfig, InteractionMachine, InteractionState
from scripts.perception import FrameMetadata, ParticipantTracker, adapt_result
from scripts.pose_diagnostic import _append_interaction_panel, main, run_diagnostic
from tests.test_hug_evidence import observation, tracked


def evidence_for(tracking, pairs=None):
    if pairs is None:
        pairs = [((1, 2), "pass")]
    results = []
    for pair, status in pairs:
        passing = CueEvidence("pass", 0.1, "synthetic passing cue")
        other = CueEvidence(status, None if status == "unavailable" else 2.0, "synthetic cue")
        # "fail" means the pair separated (proximity fails); "touch-fail" is a momentary arm/contact miss.
        proximity = other if status == "fail" else passing
        arm = passing if status == "pass" else (CueEvidence("fail", 2.0, "synthetic arm miss")
                                                if status == "touch-fail" else other)
        results.append(PairEvidence(pair, proximity, arm, passing,
                                    "fail" if status == "touch-fail" else status))
    return EvidenceResult(tracking.metadata, tuple(results), ())


# Mechanism tests keep the original timings; the new defaults are checked separately below.
LEGACY_TIMING = InteractionConfig(confirmation_duration=1.5, unavailable_tolerance=0.2, release_delay=0.5)


class MachineTest(unittest.TestCase):
    def setUp(self):
        self.machine = InteractionMachine(LEGACY_TIMING)
        self.sequence = 0

    def step(self, time, pairs=None, observations=None, enabled=True, reset=False, **metadata):
        self.sequence += 1
        tracking = tracked(self.sequence, time, observations, **metadata)
        return self.machine.update(tracking, evidence_for(tracking, pairs), enabled=enabled, reset=reset)

    def confirm(self):
        events = []
        for index in range(16):
            result = self.step(index / 10)
            if result.confirmation_event:
                events.append(result.confirmation_event)
        self.assertEqual(result.state, InteractionState.CONFIRMED)
        self.assertEqual(len(events), 1)
        return result

    def test_confirmed_pair_releases_after_sustained_weak_contact_and_does_not_reconfirm(self):
        def sample(time, contact, raised):
            self.sequence += 1
            tracking = tracked(self.sequence, time)
            base = evidence_for(tracking)
            pair = replace(base.pairs[0], contact=CueEvidence('pass', contact, 'sample'), raised_only=raised)
            return self.machine.update(tracking, replace(base, pairs=(pair,)), enabled=True)
        for tick in range(16):
            result = sample(tick / 10, .5, False)
        self.assertEqual(result.state, InteractionState.CONFIRMED)
        for tick in range(16, 23):
            result = sample(tick / 10, .05, True)
        self.assertEqual(result.state, InteractionState.IDLE)
        for tick in range(23, 35):
            result = sample(tick / 10, .05, True)
            self.assertEqual(result.state, InteractionState.IDLE)
        self.assertEqual(sample(3.5, .5, False).state, InteractionState.CANDIDATE)

    def test_initial_disabled_enabling_and_idle_selection(self):
        result = self.step(0, enabled=False)
        self.assertEqual(result.state, InteractionState.DISABLED)
        self.assertEqual(result.interaction_generation, 0)
        result = self.step(0.1, pairs=[])
        self.assertEqual(result.state, InteractionState.IDLE)
        result = self.step(0.2)
        self.assertEqual(result.state, InteractionState.CANDIDATE)
        self.assertEqual(result.active_pair, (1, 2))
        self.assertEqual(result.qualifying_duration, 0)
        self.assertEqual(result.progress, 0)
        self.assertTrue(result.identity_trusted)

    def test_confirmed_pair_holds_one_nearby_outline_but_only_for_bounded_time(self):
        self.confirm()
        merged = [observation(None, 250, status="ambiguous")]
        held = self.step(1.6, pairs=[], observations=merged)
        self.assertEqual(held.blended_index, 0)
        self.assertFalse(held.identity_trusted)
        for tick in range(17, 97):
            held = self.step(tick / 10, pairs=[], observations=merged)
        held = self.step(9.7, pairs=[], observations=merged)
        self.assertIsNone(held.blended_index)
        self.assertEqual(held.state, InteractionState.RELEASING)

    def test_blend_hold_rejects_far_outline_and_multiple_observations(self):
        self.confirm()
        far = self.step(1.6, pairs=[], observations=[observation(None, 600, status="ambiguous")])
        self.assertIsNone(far.blended_index)
        others = self.step(1.7, pairs=[], observations=[observation(None, 250, status="ambiguous"),
                                                          observation(3, 450)])
        self.assertIsNone(others.blended_index)

    def test_multiple_passing_pairs_wait_but_existing_candidate_is_retained(self):
        people = [observation(), observation(2, 300), observation(3, 400)]
        pairs = [((1, 2), "pass"), ((2, 3), "pass")]
        result = self.step(0, pairs, people)
        self.assertEqual(result.state, InteractionState.IDLE)
        self.assertIn("Multiple", result.reason)
        self.step(0.1, [((1, 2), "pass")], people)
        result = self.step(0.2, pairs, people)
        self.assertEqual(result.active_pair, (1, 2))
        self.assertAlmostEqual(result.qualifying_duration, 0.1)

    def test_confirmation_boundary_and_one_shot_event(self):
        result = self.confirm()
        event = result.confirmation_event
        self.assertEqual(event.pair, (1, 2))
        self.assertEqual(event.metadata, result.metadata)
        self.assertEqual(event.interaction_generation, result.interaction_generation)
        self.assertEqual(result.qualifying_duration, 1.5)
        self.assertEqual(result.progress, 1)
        for time in (1.6, 1.7, 1.8):
            result = self.step(time)
            self.assertEqual(result.state, InteractionState.CONFIRMED)
            self.assertIsNone(result.confirmation_event)

    def test_irregular_timestamps_accumulate_observed_time(self):
        self.machine = InteractionMachine(InteractionConfig(confirmation_duration=0.5))
        for time in (0, 0.07, 0.2, 0.39):
            result = self.step(time)
            self.assertEqual(result.state, InteractionState.CANDIDATE)
        result = self.step(0.5)
        self.assertEqual(result.state, InteractionState.CONFIRMED)

    def test_gap_boundary_is_inclusive_but_larger_gap_restarts(self):
        first = self.step(0)
        result = self.step(0.2)
        self.assertAlmostEqual(result.qualifying_duration, 0.2)
        result = self.step(0.40001)
        self.assertEqual(result.qualifying_duration, 0)
        self.assertGreater(result.interaction_generation, first.interaction_generation)
        self.assertIsNone(result.confirmation_event)

    def test_single_long_observation_gap_never_confirms(self):
        self.step(0)
        result = self.step(1.5)
        self.assertEqual(result.state, InteractionState.CANDIDATE)
        self.assertEqual(result.qualifying_duration, 0)

    def test_unavailable_frames_add_no_time_and_each_passing_frame_adds_its_own_interval(self):
        self.step(0)
        self.step(0.1)
        paused = self.step(0.2, [((1, 2), "unavailable")])
        self.assertAlmostEqual(paused.qualifying_duration, 0.1)
        recovered = self.step(0.3)
        self.assertAlmostEqual(recovered.qualifying_duration, 0.2)
        result = self.step(0.4)
        self.assertAlmostEqual(result.qualifying_duration, 0.3)

    def test_momentary_arm_or_contact_miss_pauses_but_separation_resets(self):
        self.step(0)
        self.step(0.1)
        missed = self.step(0.2, [((1, 2), "touch-fail")])
        self.assertEqual(missed.state, InteractionState.CANDIDATE)
        self.assertAlmostEqual(missed.qualifying_duration, 0.1)
        self.assertAlmostEqual(self.step(0.3).qualifying_duration, 0.2)
        separated = self.step(0.4, [((1, 2), "fail")])
        self.assertEqual(separated.state, InteractionState.IDLE)
        self.assertIn("separated", separated.reason)

    def test_long_unavailable_pause_restarts_on_recovery(self):
        self.step(0)
        self.step(0.1)
        self.step(0.2, [((1, 2), "unavailable")])
        self.step(0.35, [((1, 2), "unavailable")])
        result = self.step(0.45)
        self.assertEqual(result.state, InteractionState.CANDIDATE)
        self.assertEqual(result.qualifying_duration, 0)

    def test_failed_candidate_resets_and_new_pair_starts_from_zero(self):
        people = [observation(), observation(2, 300), observation(3, 400)]
        first = self.step(0, observations=people)
        self.step(0.1, observations=people)
        result = self.step(0.2, [((1, 2), "fail"), ((2, 3), "pass")], people)
        self.assertEqual(result.active_pair, (2, 3))
        self.assertEqual(result.qualifying_duration, 0)
        self.assertGreater(result.interaction_generation, first.interaction_generation)

    def test_ambiguous_missing_new_or_low_confidence_identity_pauses_then_resets(self):
        person = observation()
        points = list(person.landmarks)
        points[11] = replace(points[11], visibility=0.1)
        variants = [[], [observation(status="ambiguous"), observation(2, 300)],
                    [observation(status="new"), observation(2, 300)],
                    [replace(person, landmarks=tuple(points)), observation(2, 300)]]
        for index, people in enumerate(variants):
            with self.subTest(variant=index):
                self.setUp()
                self.step(0)
                self.step(0.1)
                paused = self.step(0.2, observations=people)
                self.assertEqual(paused.state, InteractionState.CANDIDATE)
                self.assertAlmostEqual(paused.qualifying_duration, 0.1)  # missing identity adds no time
                self.assertFalse(paused.identity_trusted)
                self.step(0.3, observations=people)
                result = self.step(0.45, observations=people)  # beyond the 0.2 s pause tolerance
                self.assertEqual(result.state, InteractionState.IDLE)
                self.assertIsNone(result.active_pair)

    def test_untrusted_pair_cannot_start_even_with_passing_evidence(self):
        result = self.step(0, observations=[observation(status="new"), observation(2, 300)])
        self.assertEqual(result.state, InteractionState.IDLE)

    def test_confirmed_pair_is_locked_against_other_passing_pairs(self):
        self.confirm()
        people = [observation(), observation(2, 300), observation(3, 400)]
        result = self.step(1.6, [((2, 3), "pass")], people)
        self.assertEqual(result.active_pair, (1, 2))
        self.assertEqual(result.state, InteractionState.CONFIRMED)
        result = self.step(1.7, [((1, 2), "fail"), ((2, 3), "pass")], people)
        self.assertEqual(result.active_pair, (1, 2))
        self.assertEqual(result.state, InteractionState.RELEASING)

    def test_failed_evidence_enters_releasing_and_recovers_without_event(self):
        original = self.confirm()
        result = self.step(1.6, [((1, 2), "fail")])
        self.assertEqual(result.state, InteractionState.RELEASING)
        self.assertTrue(result.identity_trusted)
        result = self.step(1.7)
        self.assertEqual(result.state, InteractionState.CONFIRMED)
        self.assertEqual(result.interaction_generation, original.interaction_generation)
        self.assertIsNone(result.confirmation_event)

    def test_unavailable_hold_and_release_share_one_clock(self):
        self.confirm()
        for time in (1.6, 1.7, 1.8):
            result = self.step(time, [((1, 2), "unavailable")])
            self.assertEqual(result.state, InteractionState.CONFIRMED)
        result = self.step(1.9, [((1, 2), "unavailable")])
        self.assertEqual(result.state, InteractionState.RELEASING)
        self.step(2.0, [((1, 2), "unavailable")])
        result = self.step(2.1, [((1, 2), "unavailable")])
        self.assertEqual(result.state, InteractionState.IDLE)
        self.assertIsNone(result.active_pair)
        self.assertEqual(result.qualifying_duration, 0)

    def test_missing_identity_releases_immediately_and_never_transfers_pair(self):
        self.confirm()
        result = self.step(1.6, pairs=[], observations=[])
        self.assertEqual(result.state, InteractionState.RELEASING)
        self.assertFalse(result.identity_trusted)
        self.assertEqual(result.active_pair, (1, 2))

    def test_unavailable_does_not_promote_releasing_to_confirmed(self):
        self.confirm()
        self.step(1.6, [((1, 2), "fail")])
        result = self.step(1.7, [((1, 2), "unavailable")])
        self.assertEqual(result.state, InteractionState.RELEASING)

    def test_release_expiry_precedes_current_passing_recovery(self):
        original = self.confirm()
        self.step(1.6, [((1, 2), "fail")])
        for time in (1.7, 1.8, 1.9, 2.0):
            self.step(time, [((1, 2), "fail")])
        result = self.step(2.1)
        self.assertEqual(result.state, InteractionState.IDLE)
        self.assertGreater(result.interaction_generation, original.interaction_generation)
        result = self.step(2.2)
        self.assertEqual(result.state, InteractionState.CANDIDATE)
        self.assertEqual(result.qualifying_duration, 0)

    def test_confirmed_gap_can_recover_but_expired_gap_ends_interaction(self):
        original = self.confirm()
        result = self.step(1.8)
        self.assertEqual(result.state, InteractionState.CONFIRMED)
        self.assertEqual(result.interaction_generation, original.interaction_generation)
        result = self.step(2.3)
        self.assertEqual(result.state, InteractionState.IDLE)
        self.assertIsNone(result.confirmation_event)

    def test_confirmed_gap_counts_uncertainty_from_previous_update(self):
        self.confirm()
        result = self.step(1.8, [((1, 2), "unavailable")])
        self.assertEqual(result.state, InteractionState.RELEASING)
        self.step(1.9, [((1, 2), "unavailable")])
        self.assertEqual(self.step(2.0).state, InteractionState.IDLE)

    def test_mode_off_invalidates_once_then_on_starts_fresh(self):
        original = self.confirm()
        disabled = self.step(1.6, enabled=False)
        self.assertEqual(disabled.state, InteractionState.DISABLED)
        self.assertIsNone(disabled.active_pair)
        self.assertGreater(disabled.interaction_generation, original.interaction_generation)
        again = self.step(1.7, enabled=False)
        self.assertEqual(again.interaction_generation, disabled.interaction_generation)
        result = self.step(1.8)
        self.assertEqual(result.state, InteractionState.CANDIDATE)
        self.assertEqual(result.qualifying_duration, 0)

    def test_explicit_reset_skips_selection_and_preserves_disabled_mode(self):
        self.step(0)
        result = self.step(0.1, reset=True)
        self.assertEqual(result.state, InteractionState.IDLE)
        self.assertIsNone(result.active_pair)
        result = self.step(0.2, enabled=False, reset=True)
        self.assertEqual(result.state, InteractionState.DISABLED)

    def test_reset_method_clears_ordering_but_never_reuses_generation(self):
        original = self.step(1)
        self.machine.reset()
        self.sequence = 0
        result = self.step(0)
        self.assertGreater(result.interaction_generation, original.interaction_generation)
        self.assertEqual(result.qualifying_duration, 0)

    def test_scene_and_dimension_changes_invalidate_and_skip_selection(self):
        for change in ({"scene_generation": 1}, {"width": 1280}, {"height": 720}):
            self.setUp()
            original = self.step(0)
            result = self.step(0.1, **change)
            self.assertEqual(result.state, InteractionState.IDLE)
            self.assertGreater(result.interaction_generation, original.interaction_generation)

    def test_invalid_input_rejection_does_not_mutate_candidate(self):
        self.step(0)
        current = tracked(2, 0.1)
        good = evidence_for(current)
        pair = good.pairs[0]
        bad_evidence = [replace(good, metadata=replace(current.metadata, width=1280)),
                        replace(good, pairs=(pair, pair)),
                        replace(good, pairs=(replace(pair, pair=(2, 1)),)),
                        replace(good, pairs=(replace(pair, pair=(1, 1)),)),
                        replace(good, pairs=(replace(pair, status="unknown"),)),
                        replace(good, pairs=(replace(pair, arm=CueEvidence("unavailable", None, "missing")),)),
                        replace(good, pairs=(replace(pair, arm=CueEvidence("pass", float("nan"), "invalid")),))]
        for bad in bad_evidence:
            with self.assertRaises(ValueError):
                self.machine.update(current, bad, enabled=False, reset=True)
        for bad in (tracked(1, 0.1), tracked(2, 0),
                    tracked(2, 0.1, [observation(), observation()])):
            with self.assertRaises(ValueError):
                self.machine.update(bad, evidence_for(bad), enabled=False, reset=True)
        result = self.step(0.1)
        self.assertAlmostEqual(result.qualifying_duration, 0.1)
        self.assertEqual(result.interaction_generation, 1)

    def test_configuration_validation(self):
        for values in ({"confirmation_duration": 0}, {"release_delay": -1},
                       {"max_observation_gap": float("nan")}, {"unavailable_tolerance": float("inf")}):
            with self.assertRaises(ValueError):
                InteractionConfig(**values)


def synthetic_pose_result():
    people = (observation(), observation(2, 330))
    poses = [[types.SimpleNamespace(x=p.x / 640, y=p.y / 480, z=0,
                                   visibility=p.visibility, presence=p.presence)
              for p in person.landmarks] for person in people]
    # Touching silhouettes, as in a real embrace; contact is part of the hug evidence.
    return types.SimpleNamespace(pose_landmarks=poses, segmentation_masks=[person.mask for person in people])


class PipelineTest(unittest.TestCase):
    def test_real_tracking_evidence_machine_confirms_after_observed_hugging_time(self):
        tracker, calculator, machine = ParticipantTracker(), HugEvidenceCalculator(), InteractionMachine()
        events = []
        for index in range(26):
            metadata = FrameMetadata(index + 1, index / 10, 640, 480)
            tracking = tracker.update(adapt_result(metadata, synthetic_pose_result()))
            evidence = calculator.update(tracking)
            result = machine.update(tracking, evidence, enabled=True)
            if index == 0:  # brand-new identities never start a candidate
                self.assertEqual(result.state, InteractionState.IDLE)
            if result.confirmation_event:
                events.append(result.confirmation_event)
        self.assertEqual(len(events), 1)
        # Candidate starts at 0.1 s (first matched frame); 1.2 s of observed hugging confirms at 1.3 s.
        self.assertAlmostEqual(events[0].metadata.timestamp, 0.9)
        self.assertEqual(result.state, InteractionState.CONFIRMED)

    def test_new_defaults_hold_through_a_one_second_blend_but_not_longer(self):
        machine, sequence = InteractionMachine(), 0

        def step(time, pairs=None, people=None):
            nonlocal sequence
            sequence += 1
            tracking = tracked(sequence, time, people)
            return machine.update(tracking, evidence_for(tracking, pairs), enabled=True)

        for index in range(6):
            step(index / 10)
        for index in range(6, 16):  # 1.0 s of one blended skeleton: no identities, no time
            paused = step(index / 10, [], [])
        self.assertEqual(paused.state, InteractionState.CANDIDATE)
        self.assertAlmostEqual(paused.qualifying_duration, 0.5)
        self.assertAlmostEqual(step(1.6).qualifying_duration, 0.6)
        for index in range(17, 29):  # 1.1 s blend exceeds the 1.0 s pause tolerance
            gone = step(index / 10, [], [])
        self.assertEqual(gone.state, InteractionState.IDLE)


class DiagnosticTest(unittest.TestCase):
    def test_flag_propagation_and_saving_default(self):
        with patch.dict("sys.modules", {"mediapipe": Mock()}), patch(
            "scripts.pose_diagnostic.run_diagnostic", return_value=0
        ) as runner:
            self.assertEqual(main(["--interaction"]), 0)
        self.assertTrue(runner.call_args.kwargs["interaction"])
        self.assertFalse(runner.call_args.args[2])

    def test_bounded_panel_contains_state_and_controls_and_rejects_stale_metadata(self):
        tracking = tracked()
        result = InteractionMachine().update(tracking, evidence_for(tracking), enabled=True)
        dashboard = np.full((960, 1280, 3), 41, dtype=np.uint8)
        with patch.object(cv2, "putText", wraps=cv2.putText) as draw:
            shown = _append_interaction_panel(cv2, np, dashboard, result, tracking)
        labels = [call.args[1] for call in draw.call_args_list]
        self.assertTrue(any("CANDIDATE" in line and "1/2" in line for line in labels))
        self.assertTrue(any("generation=" in line and "progress=" in line for line in labels))
        self.assertTrue(any("d toggles" in line and "r resets" in line for line in labels))
        np.testing.assert_array_equal(shown[:960], dashboard)
        self.assertEqual(shown.shape, (1036, 1280, 3))
        with self.assertRaises(ValueError):
            _append_interaction_panel(cv2, np, dashboard, result, tracked(2, 0.1))

    def run_mocked(self, keys, save_stills=False):
        with ExitStack() as stack:
            model, capture = Mock(), Mock()
            model.detect_for_video.return_value = synthetic_pose_result()
            capture.read.return_value = (True, np.zeros((480, 640, 3), dtype=np.uint8))
            stack.enter_context(patch("scripts.pose_diagnostic._sha256", return_value="checksum"))
            stack.enter_context(patch("scripts.pose_diagnostic.MODEL_PATHS", {"full": Mock()}))
            stack.enter_context(patch("scripts.pose_diagnostic._make_landmarker", return_value=model))
            stack.enter_context(patch("scripts.pose_diagnostic._open_camera", return_value=capture))
            for name in ("namedWindow", "imshow", "destroyWindow"):
                stack.enter_context(patch.object(cv2, name))
            stack.enter_context(patch.object(cv2, "waitKey", side_effect=keys))
            stack.enter_context(patch.object(cv2, "getWindowProperty", return_value=1))
            append = stack.enter_context(patch("scripts.pose_diagnostic._append_interaction_panel", wraps=_append_interaction_panel))
            save = stack.enter_context(patch("scripts.pose_diagnostic._save_still"))
            report = stack.enter_context(patch("scripts.pose_diagnostic._Interval.report"))
            output = stack.enter_context(patch("sys.stdout", new_callable=io.StringIO))
            # Five clock reads per frame yield .1 seconds between camera reads.
            counter = iter(range(10000))
            clock = lambda: 1_000_000_000 + next(counter) * 20_000_000
            mp = types.SimpleNamespace(Image=lambda **kwargs: kwargs, ImageFormat=types.SimpleNamespace(SRGB="rgb"))
            status = run_diagnostic(0, "full", save_stills, cv2, mp, np,
                                    clock_ns=clock, interaction=True)
            self.assertEqual(status, 0)
            capture.release.assert_called_once()
            model.close.assert_called_once()
            return [call.args[3] for call in append.call_args_list], save.call_count, report.call_count, output.getvalue()

    def test_mocked_controls_apply_next_frame_reset_history_and_preserve_intervals(self):
        results, saves, reports, output = self.run_mocked(
            [-1] * 23 + [ord("d"), ord("d"), ord("r"), ord("3"), ord("s"), ord("q")])
        self.assertEqual(sum(result.confirmation_event is not None for result in results), 1)
        self.assertEqual(output.count("CONFIRMATION pair="), 1)
        self.assertIn("frame=", output)
        self.assertIn("generation=", output)
        self.assertEqual(results[23].state, InteractionState.CONFIRMED)
        self.assertEqual(results[24].state, InteractionState.DISABLED)
        # Re-enabled mode starts over: a fresh candidate with zero time (no movement warm-up is required).
        self.assertEqual(results[25].state, InteractionState.CANDIDATE)
        self.assertEqual(results[25].qualifying_duration, 0)
        self.assertGreater(results[25].interaction_generation, results[23].interaction_generation)
        self.assertEqual(results[26].state, InteractionState.IDLE)
        self.assertIn("reset", results[26].reason.lower())
        self.assertGreater(results[26].interaction_generation, results[23].interaction_generation)
        self.assertEqual(saves, 0)
        self.assertEqual(reports, 1)

    def test_existing_consent_flag_allows_only_explicit_still_key(self):
        _, saves, _, _ = self.run_mocked([ord("s"), ord("q")], save_stills=True)
        self.assertEqual(saves, 1)


if __name__ == "__main__":
    unittest.main()
