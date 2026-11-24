import types
import unittest
from contextlib import ExitStack
from unittest.mock import Mock, patch

import cv2
import numpy as np

from scripts.perception import (
    FrameMetadata, ParticipantTracker, TrackerConfig, Transform, adapt_result,
)
from scripts.pose_diagnostic import TRACK_COLORS, _build_dashboard, _tracking_label, run_diagnostic


def pose(x=200, y=220, length=100, visibility=1.0, presence=1.0):
    points = [types.SimpleNamespace(x=x / 640, y=y / 480, z=0.0,
                                   visibility=visibility, presence=presence) for _ in range(33)]
    for index in (11, 12):
        points[index].y = (y - length / 2) / 480
    for index in (23, 24):
        points[index].y = (y + length / 2) / 480
    return points


def frame(sequence=1, timestamp=1.0, poses=None, masks=None, **metadata):
    result = types.SimpleNamespace(pose_landmarks=[] if poses is None else poses,
                                   segmentation_masks=[] if masks is None else masks)
    return adapt_result(FrameMetadata(sequence, timestamp, 640, 480, **metadata), result)


class AdapterTest(unittest.TestCase):
    def test_pixel_geometry_and_optional_presence(self):
        points = pose()
        points[0].x, points[0].y = 0.5, 0.25
        points[1].x = -0.1
        for point in points:
            del point.presence
        observation = frame(poses=[points]).observations[0]
        self.assertEqual((observation.landmarks[0].x, observation.landmarks[0].y), (320, 120))
        self.assertEqual(observation.landmarks[1].x, -64)
        self.assertEqual(observation.torso_center, (200, 220))
        self.assertAlmostEqual(observation.torso_length, 100)
        self.assertIsNone(observation.landmarks[0].presence)

    def test_low_confidence_is_preserved_but_not_usable(self):
        for attribute in ("visibility", "presence"):
            for confidence, usable in ((0.49, False), (0.5, True)):
                with self.subTest(attribute=attribute, confidence=confidence):
                    points = pose()
                    setattr(points[11], attribute, confidence)
                    observation = frame(poses=[points]).observations[0]
                    self.assertEqual(len(observation.landmarks), 33)
                    self.assertEqual(observation.torso_center is not None, usable)

    def test_malformed_poses_do_not_shift_slots(self):
        bad_cases = [None, [], pose()[:32]]
        for attribute, value in (("x", float("nan")), ("y", float("inf")),
                                 ("z", float("nan")), ("visibility", -0.1),
                                 ("presence", float("nan")), ("visibility", None)):
            points = pose()
            setattr(points[0], attribute, value)
            bad_cases.append(points)
        for bad in bad_cases:
            with self.subTest(bad=bad):
                result = ParticipantTracker().update(frame(poses=[bad, pose()]))
                self.assertEqual(result.observations[0].status, "unavailable")
                self.assertEqual(result.observations[1].result_index, 1)
                self.assertEqual(result.observations[1].track_id, 1)

    def test_torso_requires_nonzero_scale(self):
        observation = frame(poses=[pose(length=0)]).observations[0]
        self.assertIsNone(observation.torso_length)
        self.assertEqual(len(observation.landmarks), 33)

    def test_mask_is_owned_readonly_float32_and_accepts_singleton_channel(self):
        mask = np.ones((480, 640, 1), dtype=np.float64)
        wrapper = types.SimpleNamespace(numpy_view=lambda: mask)
        observation = frame(poses=[pose()], masks=[wrapper]).observations[0]
        mask[:] = 0
        self.assertEqual(observation.mask.shape, (480, 640))
        self.assertEqual(observation.mask.dtype, np.float32)
        self.assertTrue(observation.mask.flags.owndata)
        self.assertFalse(observation.mask.flags.writeable)
        self.assertTrue((observation.mask == 1).all())

    def test_bad_masks_do_not_discard_valid_pose(self):
        for bad in (None, "bad", np.zeros((240, 320)), np.zeros((480, 640, 2)),
                    np.full((480, 640), np.nan), np.full((480, 640), -0.1),
                    np.full((480, 640), 1.1)):
            observation = frame(poses=[pose()], masks=[bad]).observations[0]
            self.assertIsNone(observation.mask)
            self.assertIsNotNone(observation.torso_center)
            self.assertTrue(observation.reasons)

    def test_count_mismatch_suppresses_all_masks(self):
        result = frame(poses=[pose(), pose(450)], masks=[np.ones((480, 640))])
        self.assertTrue(all(o.mask is None for o in result.observations))

    def test_metadata_and_config_validation(self):
        for kwargs in ({"width": 0}, {"timestamp": float("nan")}, {"transform": Transform(mirrored=True)}):
            values = dict(frame_id=1, timestamp=1, width=640, height=480)
            values.update(kwargs)
            with self.assertRaises(ValueError):
                FrameMetadata(**values)
        with self.assertRaises(ValueError):
            TrackerConfig(match_margin=0)


class TrackerTest(unittest.TestCase):
    def setUp(self):
        self.tracker = ParticipantTracker()

    def update(self, sequence, timestamp, *poses, masks=None):
        return self.tracker.update(frame(sequence, timestamp, list(poses), masks))

    def test_reordering_preserves_ids_and_current_mask_ownership(self):
        first = self.update(1, 1, pose(150), pose(450))
        masks = [np.full((480, 640), 0.2), np.full((480, 640), 0.8)]
        second = self.update(2, 1.1, pose(445), pose(155), masks=masks)
        self.assertEqual([o.track_id for o in first.observations], [1, 2])
        self.assertEqual([o.track_id for o in second.observations], [2, 1])
        self.assertTrue(all(o.status == "matched" for o in second.observations))
        self.assertAlmostEqual(float(second.observations[0].mask[0, 0]), 0.2)
        self.assertAlmostEqual(float(second.observations[1].mask[0, 0]), 0.8)

    def test_new_arrival_and_implausible_jump_get_distinct_ids(self):
        self.update(1, 1, pose(100))
        result = self.update(2, 1.1, pose(105), pose(500))
        self.assertEqual([o.track_id for o in result.observations], [1, 2])
        result = self.update(3, 1.2, pose(300))
        self.assertEqual(result.observations[0].track_id, 3)
        self.assertEqual(len(result.lost_tracks), 2)

    def test_scale_gate(self):
        self.update(1, 1, pose())
        result = self.update(2, 1.1, pose(length=250))
        self.assertEqual(result.observations[0].status, "new")
        self.assertEqual(result.observations[0].track_id, 2)

    def test_bystander_competition_is_ambiguous_and_does_not_allocate_ids(self):
        self.update(1, 1, pose(200))
        result = self.update(2, 1.1, pose(195), pose(205))
        self.assertTrue(all(o.status == "ambiguous" and o.track_id is None for o in result.observations))
        self.assertEqual(result.lost_tracks[0].last_seen, 1)
        recovered = self.update(3, 1.2, pose(200), pose(500))
        self.assertEqual([o.track_id for o in recovered.observations], [1, 2])

    def test_crossing_does_not_force_identity_or_duplicate_matches(self):
        self.update(1, 1, pose(180), pose(300))
        result = self.update(2, 1.1, pose(235), pose(245))
        self.assertTrue(all(o.status == "ambiguous" for o in result.observations))
        self.assertEqual(len(result.lost_tracks), 2)

    def test_one_to_one_even_when_only_one_match_is_confident(self):
        self.update(1, 1, pose(200))
        result = self.update(2, 1.1, pose(200), pose(260))
        self.assertEqual(result.observations[0].track_id, 1)
        self.assertEqual(result.observations[1].status, "ambiguous")

    def test_empty_invalid_and_brief_disappearance_never_reuse_masks(self):
        self.update(1, 1, pose(), masks=[np.ones((480, 640))])
        missing = self.update(2, 1.1)
        self.assertEqual(missing.observations, ())
        self.assertFalse(hasattr(missing.lost_tracks[0], "mask"))
        invalid = self.update(3, 1.2, pose(visibility=0.1))
        self.assertEqual(invalid.observations[0].status, "unavailable")
        recovered = self.update(4, 1.3, pose())
        self.assertEqual(recovered.observations[0].track_id, 1)
        self.assertIsNone(recovered.observations[0].mask)

    def test_timeout_and_reset_never_reuse_ids(self):
        self.update(1, 1, pose())
        self.assertEqual(self.update(2, 1.6, pose()).observations[0].track_id, 2)
        self.tracker.reset()
        self.assertEqual(self.update(1, 0.1, pose()).observations[0].track_id, 3)

    def test_rejected_order_does_not_mutate_state_or_clear_scene(self):
        self.update(1, 1, pose())
        for sequence, timestamp in ((1, 1.1), (2, 1), (0, 0.5)):
            with self.assertRaises(ValueError):
                self.tracker.update(frame(sequence, timestamp, [pose()], scene_generation=2))
        self.assertEqual(self.update(2, 1.1, pose()).observations[0].track_id, 1)

    def test_scene_and_dimensions_reset_tracks(self):
        self.update(1, 1, pose())
        result = self.tracker.update(frame(2, 1.1, [pose()], scene_generation=1))
        self.assertEqual(result.observations[0].track_id, 2)
        metadata = FrameMetadata(3, 1.2, 1280, 720, 1)
        result = self.tracker.update(adapt_result(metadata, types.SimpleNamespace(pose_landmarks=[pose()])))
        self.assertEqual(result.observations[0].track_id, 3)
        self.assertEqual(result.lost_tracks, ())

    def test_weak_hip_presence_is_unavailable_without_affecting_partner(self):
        weak = pose(450)
        for index in (23, 24):
            weak[index].presence = 0.2
        result = self.update(1, 1, pose(150), weak)
        self.assertEqual((result.observations[0].track_id, result.observations[0].status), (1, "new"))
        self.assertEqual((result.observations[1].track_id, result.observations[1].status), (None, "unavailable"))
        self.assertTrue(any("torso confidence" in reason for reason in result.observations[1].reasons))

    def test_two_one_two_recovers_ids_with_only_current_masks(self):
        masks = [np.full((480, 640), 0.1), np.full((480, 640), 0.9)]
        self.update(1, 1, pose(150), pose(450), masks=masks)
        single = self.update(2, 1.1, pose(152), masks=[np.full((480, 640), 0.3)])
        self.assertEqual(single.observations[0].track_id, 1)
        self.assertEqual([track.track_id for track in single.lost_tracks], [2])
        self.assertFalse(hasattr(single.lost_tracks[0], "mask"))
        back = self.update(3, 1.3, pose(455), pose(150), masks=[np.full((480, 640), 0.6), np.full((480, 640), 0.4)])
        self.assertEqual([o.track_id for o in back.observations], [2, 1])
        self.assertTrue(all(o.status == "matched" for o in back.observations))
        self.assertAlmostEqual(float(back.observations[0].mask[0, 0]), 0.6)
        self.assertAlmostEqual(float(back.observations[1].mask[0, 0]), 0.4)

    def test_bystander_near_partner_is_ambiguous_without_swap_or_new_ids(self):
        self.update(1, 1, pose(200), pose(450))
        crowded = self.update(2, 1.1, pose(195), pose(450), pose(205))
        self.assertEqual([o.track_id for o in crowded.observations], [None, 2, None])
        self.assertEqual([o.status for o in crowded.observations], ["ambiguous", "matched", "ambiguous"])
        resolved = self.update(3, 1.2, pose(450), pose(200))
        self.assertEqual([o.track_id for o in resolved.observations], [2, 1])

    def test_irregular_timestamps_and_bounded_prediction(self):
        self.update(1, 1, pose(100))
        self.assertEqual(self.update(2, 1.01, pose(110)).observations[0].track_id, 1)
        # Measured speed is 1000px/s, capped to 200px/s and prediction to .2s.
        result = self.update(3, 1.41, pose(150))
        self.assertEqual(result.observations[0].track_id, 1)
        self.assertEqual(result.observations[0].status, "matched")


RED, BLUE, GREEN = (0, 0, 255), (255, 0, 0), (0, 255, 0)


def scene(sequence, timestamp, *people):
    """people: (x, color) or (x, (left_color, right_color)) for a merged two-tone body."""
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    poses, masks = [], []
    for x, color in people:
        mask = np.zeros((480, 640), dtype=np.float32)
        mask[150:300, x - 40:x + 40] = 1
        if isinstance(color[0], tuple):
            image[150:300, x - 40:x] = color[0]
            image[150:300, x:x + 40] = color[1]
        else:
            image[150:300, x - 40:x + 40] = color
        body = pose(x)
        for left, right in ((11, 12), (23, 24)):  # give the torso a real width for the color box
            body[left].x, body[right].x = (x - 30) / 640, (x + 30) / 640
        poses.append(body)
        masks.append(mask)
    result = types.SimpleNamespace(pose_landmarks=poses, segmentation_masks=masks)
    return adapt_result(FrameMetadata(sequence, timestamp, 640, 480), result, image)


class AppearanceTrackerTest(unittest.TestCase):
    def setUp(self):
        self.tracker = ParticipantTracker()
        # Two well-separated people: fingerprints are learned on these clean frames.
        for index in range(3):
            self.tracker.update(scene(index + 1, 1 + index / 10, (200, RED), (450, BLUE)))

    def ids(self, result):
        return [(o.track_id, o.status) for o in result.observations]

    def test_fingerprint_needs_image_mask_and_torso(self):
        observation = scene(1, 1, (200, RED)).observations[0]
        self.assertIsNotNone(observation.appearance)
        self.assertFalse(observation.appearance.flags.writeable)
        self.assertIsNone(frame(poses=[pose()], masks=[np.ones((480, 640))]).observations[0].appearance)
        no_mask = adapt_result(FrameMetadata(1, 1, 640, 480),
                               types.SimpleNamespace(pose_landmarks=[pose()], segmentation_masks=[]),
                               np.zeros((480, 640, 3), dtype=np.uint8))
        self.assertIsNone(no_mask.observations[0].appearance)

    def test_right_place_wrong_clothes_never_takes_the_id(self):
        result = self.tracker.update(scene(4, 1.3, (205, BLUE)))
        self.assertNotEqual(result.observations[0].track_id, 1)

    def test_returning_person_gets_old_id_but_stranger_does_not(self):
        back = self.tracker.update(scene(4, 2.5, (210, RED), (470, GREEN)))
        self.assertEqual(self.ids(back)[0], (1, "matched"))
        stranger_id, stranger_status = self.ids(back)[1]
        self.assertEqual(stranger_status, "new")
        self.assertNotIn(stranger_id, (1, 2))  # the stranger never inherits a known ID

    def test_merged_two_tone_skeleton_is_uncertain_but_clear_colors_keep_id(self):
        self.tracker.update(scene(4, 1.3, (260, RED), (390, BLUE)))
        merged = self.tracker.update(scene(5, 1.4, (300, (RED, BLUE))))
        self.assertEqual(self.ids(merged), [(None, "ambiguous")])
        self.assertEqual({track.track_id for track in merged.lost_tracks}, {1, 2})
        clear = self.tracker.update(scene(6, 1.5, (270, RED)))
        self.assertEqual(self.ids(clear), [(1, "matched")])

    def test_similar_clothes_fall_back_to_uncertain_after_a_merge(self):
        tracker = ParticipantTracker()
        for index in range(3):
            tracker.update(scene(index + 1, 1 + index / 10, (200, RED), (450, RED)))
        tracker.update(scene(4, 1.3, (260, RED), (390, RED)))
        merged = tracker.update(scene(5, 1.4, (300, RED)))
        self.assertEqual(self.ids(merged), [(None, "ambiguous")])

    def test_reset_and_scene_change_forget_fingerprints(self):
        self.tracker.reset()
        self.assertEqual(self.ids(self.tracker.update(scene(1, 5, (200, RED)))), [(3, "new")])
        changed = self.tracker.update(adapt_result(
            FrameMetadata(2, 7, 640, 480, scene_generation=1),
            types.SimpleNamespace(pose_landmarks=[pose(200)], segmentation_masks=[])))
        self.assertEqual(changed.observations[0].track_id, 4)


class TrackingDashboardTest(unittest.TestCase):
    def test_valid_tracking_mask_is_drawn_at_source_coordinates(self):
        mask = np.zeros((480, 640), dtype=np.float32)
        mask[350, 500] = 1
        tracked = ParticipantTracker().update(frame(1, 1, [pose()], [mask]))
        dashboard = _build_dashboard(cv2, np, np.zeros((480, 640, 3), dtype=np.uint8),
                                     types.SimpleNamespace(), 1, 1_000_000_000, 0, None, False, tracked)
        self.assertTrue(dashboard[350, 640 + 500].any())
        self.assertFalse(dashboard[350, 640 + 100].any())

    @staticmethod
    def draw(tracked, sequence, timestamp):
        return _build_dashboard(cv2, np, np.zeros((480, 640, 3), dtype=np.uint8), types.SimpleNamespace(),
                                sequence, int(timestamp * 1e9), 0, None, False, tracked)

    def test_skeleton_color_follows_track_id_across_slot_reordering(self):
        tracker = ParticipantTracker()
        first = self.draw(tracker.update(frame(1, 1, [pose(150), pose(450)])), 1, 1)
        second = self.draw(tracker.update(frame(2, 1.1, [pose(450), pose(150)])), 2, 1.1)
        # y=245 lies on the shoulder-hip segment below the label baseline.
        np.testing.assert_array_equal(first[245, 150], TRACK_COLORS[0])
        np.testing.assert_array_equal(second[245, 150], TRACK_COLORS[0])
        np.testing.assert_array_equal(first[245, 450], TRACK_COLORS[1])
        np.testing.assert_array_equal(second[245, 450], TRACK_COLORS[1])

    def test_uncertain_skeletons_are_gray_and_explain_rejected_torso(self):
        weak = pose(450)
        for index in (23, 24):
            weak[index].presence = 0.2
        tracker = ParticipantTracker()
        tracker.update(frame(1, 1, [pose(200)]))
        tracked = tracker.update(frame(2, 1.1, [pose(195), pose(205), weak]))
        with patch.object(cv2, "putText", wraps=cv2.putText) as text:
            dashboard = self.draw(tracked, 2, 1.1)
        labels = [call.args[1] for call in text.call_args_list]
        self.assertIn("ID ? unavailable", labels)
        self.assertIn("torso unconfirmed", labels)
        self.assertNotIn(tuple(dashboard[245, 450]), {tuple(color) for color in TRACK_COLORS})
        self.assertTrue((dashboard[245, 450] > 0).any())
        self.assertTrue(all(abs(int(c) - 150) < 60 for c in dashboard[245, 450]))

    def test_runner_opt_in_uses_read_clock_and_cleans_up(self):
        for enabled in (False, True):
            with self.subTest(tracking=enabled), ExitStack() as stack:
                model = Mock()
                model.detect_for_video.return_value = types.SimpleNamespace(
                    pose_landmarks=[pose()], segmentation_masks=[])
                capture = Mock()
                capture.read.return_value = (True, np.zeros((480, 640, 3), dtype=np.uint8))
                stack.enter_context(patch("scripts.pose_diagnostic._sha256", return_value="checksum"))
                stack.enter_context(patch("scripts.pose_diagnostic.MODEL_PATHS", {"full": Mock()}))
                stack.enter_context(patch("scripts.pose_diagnostic._make_landmarker", return_value=model))
                stack.enter_context(patch("scripts.pose_diagnostic._open_camera", return_value=capture))
                for name in ("namedWindow", "imshow", "destroyWindow"):
                    stack.enter_context(patch.object(cv2, name))
                stack.enter_context(patch.object(cv2, "waitKey", side_effect=[-1, ord("q")]))
                stack.enter_context(patch.object(cv2, "getWindowProperty", return_value=1))
                build = stack.enter_context(patch("scripts.pose_diagnostic._build_dashboard", wraps=_build_dashboard))
                mp = types.SimpleNamespace(Image=lambda **kwargs: kwargs,
                                           ImageFormat=types.SimpleNamespace(SRGB="rgb"))
                clock = iter(range(1_000_000_000, 2_000_000_000, 10_000_000))
                status = run_diagnostic(0, "full", False, cv2, mp, np,
                                        clock_ns=lambda: next(clock), tracking=enabled)
                self.assertEqual(status, 0)
                capture.release.assert_called_once()
                model.close.assert_called_once()
                tracked = build.call_args.args[-1]
                if enabled:
                    self.assertEqual(tracked.observations[0].track_id, 1)
                    self.assertEqual(tracked.observations[0].status, "matched")
                    self.assertEqual(tracked.metadata.timestamp, build.call_args.args[5] / 1e9)
                    self.assertEqual(tracked.metadata.transform, Transform())
                else:
                    self.assertIsNone(tracked)

    def test_labels_counts_and_invalid_slots_are_safe(self):
        tracker = ParticipantTracker()
        tracked = tracker.update(frame(1, 1, [pose()], [np.ones((480, 640))]))
        self.assertEqual(_tracking_label(tracked.observations[0]), "ID 1 new")
        bad = pose()
        bad[0].x = float("nan")
        tracked = tracker.update(frame(2, 1.1, [pose(195), pose(205), bad]))
        source = np.zeros((480, 640, 3), dtype=np.uint8)
        source[420, 580] = (0, 0, 255)
        with patch.object(cv2, "putText", wraps=cv2.putText) as draw:
            dashboard = _build_dashboard(cv2, np, source, types.SimpleNamespace(), 2,
                                         1_100_000_000, 1_000_000_000, None, True, tracked)
        labels = [call.args[1] for call in draw.call_args_list]
        self.assertTrue(any("ambiguous=2 unavailable=1 lost=1" in text for text in labels))
        self.assertTrue(any("ID ? ambiguous" in text for text in labels))
        self.assertTrue(any("ID ? unavailable" in text for text in labels))
        np.testing.assert_array_equal(dashboard[420, 580], [0, 0, 255])
        np.testing.assert_array_equal(dashboard[420, 640 + 580], [0, 0, 0])
        with self.assertRaises(ValueError):
            _build_dashboard(cv2, np, source, types.SimpleNamespace(), 3, 0, 0, None, False, tracked)


if __name__ == "__main__":
    unittest.main()
