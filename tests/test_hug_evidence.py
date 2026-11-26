from contextlib import ExitStack
from dataclasses import replace
import types
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from scripts.hug_evidence import HugEvidenceCalculator, HugEvidenceConfig
from scripts.perception import (
    FrameMetadata, Landmark, LostTrack, Observation, ParticipantTracker,
    TrackingResult, adapt_result,
)
from scripts.pose_diagnostic import _append_evidence_panel, run_diagnostic, main


def body_mask(x, y=220, length=100, half_width=70):
    """Box silhouette; people 100 px apart touch, people 300 px apart do not."""
    mask = np.zeros((480, 640), dtype=np.float32)
    mask[max(0, int(y - length)):int(y + 1.3 * length), max(0, int(x - half_width)):int(x + half_width)] = 1
    mask.setflags(write=False)
    return mask


def observation(identity=1, x=200, y=220, length=100, status="matched", arms=None, mask="body"):
    points = [Landmark(x, y, 0, 0, None) for _ in range(33)]
    for index in (11, 12):
        points[index] = Landmark(x, y - length / 2, 0, 1, 1)
    for index in (23, 24):
        points[index] = Landmark(x, y + length / 2, 0, 1, 1)
    arms = {15: (x + 100, y, 1, 1)} if arms is None else arms
    for index, values in arms.items():
        px, py, visibility, presence = values
        points[index] = Landmark(px, py, 0, visibility, presence)
    mask = body_mask(x, y, length) if isinstance(mask, str) else mask
    return Observation(identity - 1 if identity is not None else 0, tuple(points), mask,
                       (x, y), length, track_id=identity, status=status)


def tracked(sequence=1, timestamp=0.0, observations=None, **metadata):
    values = dict(frame_id=sequence, timestamp=timestamp, width=640, height=480)
    values.update(metadata)
    if observations is None:
        observations = [observation(), observation(2, 300)]
    return TrackingResult(FrameMetadata(**values), tuple(observations), ())


class GeometryTest(unittest.TestCase):
    def evaluate(self, *observations, config=None):
        return HugEvidenceCalculator(config).update(tracked(observations=observations)).pairs[0]

    def test_extreme_apparent_scale_difference_does_not_confirm_overlap(self):
        first = observation(x=200, length=240, arms={15: (420, 200, 1, 1)})
        second = observation(2, x=300, length=100, arms={})
        pair = self.evaluate(first, second)
        self.assertEqual(pair.proximity.status, "unavailable")
        self.assertIn("scale ratio", pair.proximity.reason)
        self.assertEqual(pair.status, "unavailable")
        direct = self.evaluate(observation(x=200, length=240), second)
        self.assertEqual(direct.proximity.status, "pass")

    def test_raised_arm_alone_cannot_confirm_on_weak_outline_contact(self):
        first = observation(x=200, arms={15: (480, 200, 1, 1)})
        second = observation(2, x=330, arms={})
        pair = self.evaluate(first, second)
        self.assertTrue(pair.raised_only)
        self.assertGreaterEqual(pair.contact.value, .01)
        self.assertLess(pair.contact.value, .2)
        self.assertEqual(pair.contact.status, "unavailable")
        self.assertEqual(pair.status, "unavailable")

    def test_non_square_adapter_geometry_is_not_converted_twice(self):
        poses = []
        for person in (observation(), observation(2, 320, length=140)):
            poses.append([types.SimpleNamespace(x=p.x / 640, y=p.y / 480, z=0,
                                                visibility=p.visibility, presence=p.presence)
                          for p in person.landmarks])
        frame = adapt_result(FrameMetadata(1, 1, 640, 480), types.SimpleNamespace(pose_landmarks=poses))
        result = ParticipantTracker().update(frame)
        evidence = HugEvidenceCalculator().update(result).pairs[0]
        self.assertAlmostEqual(evidence.proximity.value, 1.0)  # 120 / mean(100,140)
        self.assertEqual(evidence.proximity.status, "pass")

    def test_inclusive_proximity_and_arm_boundaries_with_unequal_scale(self):
        first = observation(length=80, arms={15: (300, 220, 0.5, 0.5)})
        second = observation(2, 350, length=120, arms={})
        result = self.evaluate(first, second)
        self.assertEqual(result.proximity.value, 1.5)
        self.assertEqual(result.arm.value, 0.5)
        self.assertEqual(result.proximity.status, "pass")
        self.assertEqual(result.arm.status, "pass")
        self.assertEqual(result.arm_features, ("ID 1 left wrist -> ID 2 torso",))
        # Disable the raised-arm alternative to check the reach boundary alone.
        beyond = self.evaluate(first, replace(second, torso_center=(350.01, 220)),
                               config=HugEvidenceConfig(raised_wrist=1e-6))
        self.assertEqual(beyond.proximity.status, "fail")
        self.assertEqual(beyond.arm.status, "fail")

    def test_contact_requires_touching_outlines_and_masks(self):
        touching = self.evaluate(observation(), observation(2, 300))
        self.assertEqual(touching.contact.status, "pass")
        self.assertEqual(touching.status, "pass")  # movement history not needed
        apart = self.evaluate(observation(), observation(2, 300, mask=body_mask(500)))
        self.assertEqual(apart.contact.status, "fail")
        self.assertEqual(apart.status, "fail")
        missing = self.evaluate(observation(), observation(2, 300, mask=None))
        self.assertEqual(missing.contact.status, "unavailable")
        self.assertEqual(missing.status, "unavailable")

    def test_arms_wrapped_behind_partner_pass_when_raised_but_not_when_hanging(self):
        wrapped = self.evaluate(observation(arms={15: (420, 200, 1, 1)}), observation(2, 300, arms={}))
        self.assertEqual(wrapped.arm.status, "pass")
        self.assertIn("raised", wrapped.arm.reason)
        hanging = self.evaluate(observation(arms={15: (420, 400, 1, 1)}), observation(2, 300, arms={}))
        self.assertEqual(hanging.arm.status, "fail")

    def test_each_arm_and_both_directions_can_supply_evidence(self):
        for identity in (1, 2):
            for elbow, wrist, side in ((13, 15, "left"), (14, 16, "right")):
                with self.subTest(identity=identity, side=side):
                    first, second = observation(arms={}), observation(2, 300, arms={})
                    source, target = (first, second) if identity == 1 else (second, first)
                    source = observation(identity, source.torso_center[0], arms={
                        elbow: (target.torso_center[0] - 80, 220, 1, None),
                        wrist: (target.torso_center[0] + 80, 220, 1, None),
                    })
                    result = self.evaluate(source, target)
                    self.assertEqual(result.arm.value, 0)
                    self.assertEqual(result.arm.status, "pass")
                    self.assertIn(f"ID {identity} {side} forearm", result.arm_features[0])

    def test_segment_clamps_to_endpoints_and_handles_zero_length(self):
        for elbow, wrist, expected in (((400, 220), (500, 220), 1.0),
                                       ((100, 220), (200, 220), 1.0),
                                       ((330, 220), (330, 220), 0.3)):
            result = self.evaluate(observation(arms={13: (*elbow, 1, 1), 15: (*wrist, 1, 1)}),
                                   observation(2, 300, arms={}))
            self.assertAlmostEqual(result.arm.value, expected)

    def test_missing_low_confidence_and_nonfinite_arm_joints_are_unavailable(self):
        for visibility, presence, x in ((0.49, 1, 300), (1, 0.49, 300),
                                       (float("nan"), 1, 300), (1, 1, float("inf"))):
            result = self.evaluate(observation(arms={15: (x, 220, visibility, presence)}),
                                   observation(2, 300, arms={}))
            self.assertEqual(result.arm.status, "unavailable")
            self.assertIsNone(result.arm.value)
            self.assertEqual(result.status, "unavailable")

    def test_invalid_elbow_does_not_discard_usable_wrist(self):
        result = self.evaluate(observation(arms={13: (100, 220, 0.1, 1), 15: (300, 220, 1, None)}),
                               observation(2, 300, arms={}))
        self.assertEqual(result.arm.status, "pass")
        self.assertTrue(all("wrist" in feature for feature in result.arm_features))

    def test_close_people_with_distant_arms_fail_even_without_movement_history(self):
        # Hanging, far-away hands: neither reaching the partner nor raised as in an embrace.
        result = self.evaluate(observation(arms={15: (10, 450, 1, 1)}),
                               observation(2, 300, arms={15: (600, 450, 1, 1)}))
        self.assertEqual(result.proximity.status, "pass")
        self.assertEqual(result.arm.status, "fail")
        self.assertEqual(result.movement.status, "unavailable")
        self.assertEqual(result.status, "fail")

    def test_fail_takes_precedence_over_unavailable_or_new_identity(self):
        result = self.evaluate(observation(status="new", arms={}), observation(2, 500, arms={}))
        self.assertEqual(result.proximity.status, "fail")
        self.assertEqual(result.arm.status, "unavailable")
        self.assertEqual(result.status, "fail")

    def test_config_validation(self):
        for values in ({"visibility": 1.1}, {"arm_distance": 0}, {"movement_window": float("nan")},
                       {"max_pair_gap": -1}, {"proximity": float("inf")}):
            with self.assertRaises(ValueError):
                HugEvidenceConfig(**values)
        self.assertEqual(HugEvidenceConfig(proximity=2).proximity, 2)

    def test_low_confidence_torso_is_excluded_even_with_cached_geometry(self):
        person = observation()
        points = list(person.landmarks)
        points[11] = replace(points[11], visibility=0.49)
        result = HugEvidenceCalculator().update(tracked(observations=[
            replace(person, landmarks=tuple(points)), observation(2, 300)]))
        self.assertEqual(result.pairs, ())
        self.assertIn("confidence", result.excluded_reasons[0])


class HistoryTest(unittest.TestCase):
    def setUp(self):
        self.calculator = HugEvidenceCalculator()
        self.sequence = 0

    def step(self, timestamp, observations=None, **metadata):
        self.sequence += 1
        return self.calculator.update(tracked(self.sequence, timestamp, observations, **metadata))

    def warm(self, end_x=300):
        result = None
        for index in range(6):
            x = 300 + (end_x - 300) * index / 5
            result = self.step(index / 10, [observation(), observation(2, x)])
        return result.pairs[0]

    def test_stable_approaching_and_separating_movement(self):
        for end_x, status in ((300, "pass"), (280, "pass"), (325, "pass"), (326, "fail")):
            with self.subTest(end_x=end_x):
                self.setUp()
                result = self.warm(end_x)
                self.assertEqual(result.movement.status, status)
                self.assertAlmostEqual(result.movement.value, (end_x - 300) / 100)
                self.assertEqual(result.status, status)

    def test_warmup_and_new_tracks_cannot_pass_combined_evidence(self):
        result = self.step(0, [observation(status="new"), observation(2, 300, status="new")]).pairs[0]
        self.assertEqual(result.proximity.status, "pass")
        self.assertEqual(result.arm.status, "pass")
        self.assertEqual(result.status, "unavailable")
        for time in (0.1, 0.2, 0.3, 0.4):
            self.assertEqual(self.step(time).pairs[0].movement.status, "unavailable")
        self.assertEqual(self.step(0.5).pairs[0].status, "pass")
        restarted = self.step(0.6, [observation(status="new"), observation(2, 300)]).pairs[0]
        self.assertEqual(restarted.status, "unavailable")

    def test_unavailable_arms_do_not_pass_when_movement_and_proximity_pass(self):
        for time in (0, 0.1, 0.2, 0.3, 0.4, 0.5):
            result = self.step(time, [observation(arms={}), observation(2, 300, arms={})]).pairs[0]
        self.assertEqual(result.movement.status, "pass")
        self.assertEqual(result.proximity.status, "pass")
        self.assertEqual(result.arm.status, "unavailable")
        self.assertEqual(result.status, "unavailable")

    def test_irregular_timestamps_choose_latest_reference_before_target(self):
        for time, x in ((0, 310), (0.13, 300), (0.28, 300), (0.43, 300), (0.63, 325)):
            result = self.step(time, [observation(), observation(2, x)])
        self.assertEqual(result.pairs[0].movement.value, 0.25)
        self.assertEqual(result.pairs[0].movement.status, "pass")

    def test_reference_tolerance_is_inclusive_and_rejects_stale_samples(self):
        self.calculator = HugEvidenceCalculator(HugEvidenceConfig(max_pair_gap=0.5))
        for time in (0, 0.4, 0.7):
            result = self.step(time)
        self.assertEqual(result.pairs[0].movement.status, "pass")  # reference .0 at target .2
        self.setUp()
        self.calculator = HugEvidenceCalculator(HugEvidenceConfig(max_pair_gap=0.5))
        for time in (0, 0.4, 0.8):
            result = self.step(time)
        self.assertEqual(result.pairs[0].movement.status, "unavailable")

    def test_long_gap_clears_history_but_seeds_fresh_samples(self):
        self.assertEqual(self.warm().status, "pass")
        result = self.step(0.71).pairs[0]
        self.assertEqual(result.movement.status, "unavailable")
        self.assertIn("gap", result.movement.reason)
        for time in (0.81, 0.91, 1.01, 1.11, 1.21):
            result = self.step(time).pairs[0]
        self.assertEqual(result.status, "pass")

    def test_absence_ambiguity_invalid_geometry_and_new_ids_clear_pair_history(self):
        for missing in ([], [observation()],
                        [observation(status="ambiguous"), observation(2, 300)],
                        [replace(observation(), torso_center=None), observation(2, 300)],
                        [observation(3), observation(2, 300)]):
            with self.subTest(missing=missing):
                self.setUp()
                self.warm()
                self.step(0.6, missing)
                self.assertEqual(self.step(0.7).pairs[0].movement.status, "unavailable")

    def test_lost_track_summaries_never_supply_pair_evidence(self):
        self.warm()
        self.sequence += 1
        current = tracked(self.sequence, 0.6, [observation()])
        current = replace(current, lost_tracks=(LostTrack(2, 0.5, 0.1),))
        self.assertEqual(self.calculator.update(current).pairs, ())
        self.assertEqual(self.step(0.7).pairs[0].movement.status, "unavailable")

    def test_reordering_preserves_canonical_pair_and_history(self):
        self.warm()
        result = self.step(0.6, [observation(2, 300), observation()]).pairs[0]
        self.assertEqual(result.pair, (1, 2))
        self.assertEqual(result.status, "pass")

    def test_three_people_have_three_independent_histories(self):
        for time in (0, 0.1, 0.2, 0.3, 0.4, 0.5):
            result = self.step(time, [observation(3, 450), observation(), observation(2, 300)])
        self.assertEqual([pair.pair for pair in result.pairs], [(1, 2), (1, 3), (2, 3)])
        self.assertTrue(all(pair.movement.status == "pass" for pair in result.pairs))
        result = self.step(0.6, [observation(), observation(2, 300)])
        self.assertEqual(result.pairs[0].status, "pass")
        result = self.step(0.7, [observation(), observation(2, 300), observation(3, 450)])
        self.assertEqual([pair.movement.status for pair in result.pairs], ["pass", "unavailable", "unavailable"])

    def test_scene_dimensions_and_reset_clear_history(self):
        for change in ({"scene_generation": 1}, {"width": 1280}, {"height": 720}):
            self.setUp()
            self.warm()
            self.assertEqual(self.step(0.6, **change).pairs[0].movement.status, "unavailable")
        self.calculator.reset()
        self.assertEqual(self.calculator.update(tracked()).pairs[0].movement.status, "unavailable")

    def test_order_and_duplicate_ids_are_rejected_without_mutating_history(self):
        self.warm()
        for bad in (tracked(6, 0.6), tracked(7, 0.5),
                    tracked(7, 0.6, [observation(), observation()], scene_generation=99)):
            with self.assertRaises(ValueError):
                self.calculator.update(bad)
        self.assertEqual(self.step(0.6).pairs[0].status, "pass")

    def test_missing_or_unavailable_observations_explain_exclusion(self):
        result = self.step(0, [observation(None, status="unavailable"),
                               replace(observation(2), landmarks=())])
        self.assertEqual(result.pairs, ())
        self.assertEqual(len(result.excluded_reasons), 2)

    def test_history_is_bounded_and_tracking_input_is_unchanged(self):
        original = tracked()
        points = original.observations[0].landmarks
        result = self.calculator.update(original)
        self.assertIs(result.metadata, original.metadata)
        self.assertIs(original.observations[0].landmarks, points)
        self.assertEqual(original.observations[0].status, "matched")
        for index in range(1, 101):
            self.calculator.update(tracked(index + 1, index / 10))
        self.assertTrue(all(stamp >= 9.3 - 1e-9 for stamp, _ in self.calculator._history[(1, 2)]))
        self.assertLessEqual(len(self.calculator._history[(1, 2)]), 8)


class EvidenceDiagnosticTest(unittest.TestCase):
    def test_panel_shows_all_pairs_values_reasons_and_keeps_dashboard_pixels(self):
        tracking = tracked(observations=[observation(), observation(2, 300), observation(3, 450)])
        evidence = HugEvidenceCalculator().update(tracking)
        dashboard = np.full((960, 1280, 3), 37, dtype=np.uint8)
        with patch.object(cv2, "putText", wraps=cv2.putText) as draw:
            display = _append_evidence_panel(cv2, np, dashboard, evidence, tracking)
        labels = [call.args[1] for call in draw.call_args_list]
        for pair in ("1/2", "1/3", "2/3"):
            self.assertTrue(any(f"IDs {pair}" in label for label in labels))
        self.assertTrue(any("warming up" in label for label in labels))
        self.assertTrue(any("Arm features:" in label for label in labels))
        np.testing.assert_array_equal(display[:960], dashboard)
        self.assertLessEqual(display.shape[0] - 960, 372)
        with self.assertRaises(ValueError):
            _append_evidence_panel(cv2, np, dashboard, evidence, tracked(2, 0.1))

    def test_empty_panel_explains_exclusions_and_is_bounded(self):
        tracking = tracked(observations=[observation(None, status="ambiguous")])
        evidence = HugEvidenceCalculator().update(tracking)
        with patch.object(cv2, "putText", wraps=cv2.putText) as draw:
            panel = _append_evidence_panel(cv2, np, np.zeros((480, 640, 3), dtype=np.uint8), evidence, tracking)
        labels = [call.args[1] for call in draw.call_args_list]
        self.assertTrue(any("Fewer than two eligible" in text for text in labels))
        self.assertTrue(any("ambiguous" in text for text in labels))
        self.assertEqual(panel.shape[1], 640)

    def test_flag_reaches_runner_without_enabling_saving(self):
        with ExitStack() as stack:
            stack.enter_context(patch.dict("sys.modules", {"mediapipe": Mock()}))
            runner = stack.enter_context(patch("scripts.pose_diagnostic.run_diagnostic", return_value=0))
            self.assertEqual(main(["--hug-evidence"]), 0)
        self.assertTrue(runner.call_args.kwargs["hug_evidence"])
        self.assertFalse(runner.call_args.args[2])

    def test_runner_enables_tracking_preserves_intervals_and_cleanup(self):
        # Actual tracker/evidence/display code with synthetic MediaPipe poses and capture.
        poses = [[types.SimpleNamespace(x=p.x / 640, y=p.y / 480, z=0,
                                       visibility=p.visibility, presence=p.presence)
                  for p in person.landmarks] for person in (observation(), observation(2, 330))]
        with ExitStack() as stack:
            model, capture = Mock(), Mock()
            model.detect_for_video.return_value = types.SimpleNamespace(pose_landmarks=poses, segmentation_masks=[])
            capture.read.return_value = (True, np.zeros((480, 640, 3), dtype=np.uint8))
            stack.enter_context(patch("scripts.pose_diagnostic._sha256", return_value="checksum"))
            stack.enter_context(patch("scripts.pose_diagnostic.MODEL_PATHS", {"full": Mock()}))
            stack.enter_context(patch("scripts.pose_diagnostic._make_landmarker", return_value=model))
            stack.enter_context(patch("scripts.pose_diagnostic._open_camera", return_value=capture))
            for name in ("namedWindow", "imshow", "destroyWindow"):
                stack.enter_context(patch.object(cv2, name))
            stack.enter_context(patch.object(cv2, "waitKey", side_effect=[ord("3"), ord("s"), ord("q")]))
            stack.enter_context(patch.object(cv2, "getWindowProperty", return_value=1))
            save = stack.enter_context(patch("scripts.pose_diagnostic._save_still"))
            report = stack.enter_context(patch("scripts.pose_diagnostic._Interval.report"))
            append = stack.enter_context(patch("scripts.pose_diagnostic._append_evidence_panel", wraps=_append_evidence_panel))
            mp = types.SimpleNamespace(Image=lambda **kwargs: kwargs, ImageFormat=types.SimpleNamespace(SRGB="rgb"))
            clock = iter(range(1_000_000_000, 3_000_000_000, 10_000_000))
            self.assertEqual(run_diagnostic(0, "full", False, cv2, mp, np,
                                           clock_ns=lambda: next(clock), hug_evidence=True), 0)
            self.assertEqual(len(append.call_args.args[3].pairs), 1)
            self.assertEqual(append.call_args.args[4].observations[0].status, "matched")
            save.assert_not_called()
            report.assert_called_once()
            capture.release.assert_called_once()
            model.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
