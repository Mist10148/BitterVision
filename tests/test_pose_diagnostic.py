import contextlib
import io
import types
import unittest

import cv2
import numpy as np

from unittest.mock import Mock

from scripts.pose_diagnostic import (
    SecondPassLandmarker,
    _bgr_to_rgb,
    _build_dashboard,
    _fit_dashboard,
    _Interval,
    _timestamp_ms,
)
from tests.test_perception import pose


class FakeImage:
    def __init__(self, data):
        self.data = data

    def numpy_view(self):
        return self.data


FAKE_MP = types.SimpleNamespace(Image=lambda image_format, data: FakeImage(data),
                                ImageFormat=types.SimpleNamespace(SRGB="rgb"))


def person_mask(left, right):
    mask = np.zeros((480, 640), dtype=np.float32)
    mask[100:400, left:right] = 1.0
    return mask


class SecondPassTest(unittest.TestCase):
    def test_pass_timings_distinguish_inference_from_skipped_second_pass(self):
        video, image = Mock(), Mock()
        video.detect_for_video.return_value = types.SimpleNamespace(
            pose_landmarks=[pose(200)], segmentation_masks=[person_mask(150, 250)])
        image.detect.return_value = types.SimpleNamespace(pose_landmarks=[], segmentation_masks=[])
        model = SecondPassLandmarker(FAKE_MP, video, image)
        frame = FakeImage(np.full((480, 640, 3), 30, dtype=np.uint8))
        model.detect_for_video(frame, 7)
        self.assertGreaterEqual(model.last_primary_ms, 0)
        self.assertGreaterEqual(model.last_second_ms, 0)
        video.detect_for_video.return_value = types.SimpleNamespace(pose_landmarks=[], segmentation_masks=[])
        model.detect_for_video(frame, 8)
        self.assertGreaterEqual(model.last_primary_ms, 0)
        self.assertIsNone(model.last_second_ms)

    def run_pass(self, first_poses, first_masks, extra_poses, extra_masks):
        video, image = Mock(), Mock()
        video.detect_for_video.return_value = types.SimpleNamespace(
            pose_landmarks=first_poses, segmentation_masks=first_masks)
        image.detect.return_value = types.SimpleNamespace(
            pose_landmarks=extra_poses, segmentation_masks=extra_masks)
        frame = FakeImage(np.full((480, 640, 3), 30, dtype=np.uint8))
        result = SecondPassLandmarker(FAKE_MP, video, image).detect_for_video(frame, 7)
        video.detect_for_video.assert_called_once_with(frame, 7)
        return result, image

    def test_partner_hidden_by_first_person_is_added_with_its_own_mask(self):
        partner_mask = person_mask(400, 500)
        result, image = self.run_pass([pose(200)], [person_mask(150, 250)], [pose(450)], [partner_mask])
        self.assertEqual(len(result.pose_landmarks), 2)
        self.assertIs(result.segmentation_masks[1], partner_mask)
        doctored = image.detect.call_args.args[0].data
        self.assertEqual(doctored[200, 200].tolist(), [127, 127, 127])  # first person blanked
        self.assertEqual(doctored[200, 450].tolist(), [30, 30, 30])  # rest of the frame unchanged

    def test_duplicates_of_the_first_person_are_rejected(self):
        # Narrow first mask: the second candidate is outside it but only 45 px from its torso.
        for name, first_mask, extra in (("inside blanked mask", person_mask(150, 250), pose(170)),
                                        ("near first torso", person_mask(180, 220), pose(245))):
            with self.subTest(name):
                result, _ = self.run_pass([pose(200)], [first_mask], [extra], [person_mask(0, 10)])
                self.assertEqual(len(result.pose_landmarks), 1)

    def test_second_pass_runs_only_for_exactly_one_pose_with_a_mask(self):
        for poses, masks in (([], []), ([pose(200), pose(450)], [person_mask(150, 250), person_mask(400, 500)]),
                             ([pose(200)], [])):
            with self.subTest(poses=len(poses), masks=len(masks)):
                result, image = self.run_pass(poses, masks, [pose(450)], [person_mask(400, 500)])
                image.detect.assert_not_called()
                self.assertEqual(len(result.pose_landmarks), len(poses))

    def test_close_releases_both_models(self):
        video, image = Mock(), Mock()
        video.close.side_effect = RuntimeError("boom")
        with self.assertRaises(RuntimeError):
            SecondPassLandmarker(FAKE_MP, video, image).close()
        image.close.assert_called_once()


class PoseDiagnosticDisplayTest(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((480, 640, 3), dtype=np.uint8)
        self.frame[420, 580] = (0, 0, 255)
        self.read_ns = 2_000_000_000
        self.start_ns = 1_000_000_000

    def dashboard(self, poses, masks, sequence=31):
        result = types.SimpleNamespace(pose_landmarks=poses, segmentation_masks=masks)
        return _build_dashboard(
            cv2, np, self.frame, result, sequence, self.read_ns, self.start_ns, None, False
        )

    def test_asymmetric_non_square_frame_and_mask_stay_at_source_coordinates(self):
        mask = np.zeros((480, 640), dtype=np.float32)
        mask[321, 520] = 1.0
        landmark = types.SimpleNamespace(x=0.82, y=0.875, visibility=0.2)
        dashboard = self.dashboard([[landmark]], [mask])

        self.assertEqual(dashboard.shape, (960, 1280, 3))
        np.testing.assert_array_equal(dashboard[420, 580], [0, 0, 255])
        np.testing.assert_array_equal(dashboard[420, 525], [0, 0, 255])
        self.assertFalse(np.array_equal(dashboard[321, 640 + 520], self.frame[321, 520]))
        np.testing.assert_array_equal(dashboard[158, 640 + 119], self.frame[158, 119])

    def test_unused_slots_are_cleared_across_two_one_zero_results(self):
        first = np.zeros((480, 640), dtype=np.float32)
        first[100, 200] = 1.0
        second = np.zeros((480, 640), dtype=np.float32)
        second[300, 500] = 1.0

        two = self.dashboard([[], []], [first, second], 31)
        one = self.dashboard([[]], [first], 32)
        zero = self.dashboard([], [], 33)

        self.assertFalse(np.array_equal(two[480 + 300, 500], self.frame[300, 500]))
        np.testing.assert_array_equal(one[480 + 300, 500], [0, 0, 0])
        np.testing.assert_array_equal(zero[100, 640 + 200], [0, 0, 0])
        np.testing.assert_array_equal(zero[480 + 300, 500], [0, 0, 0])

    def test_missing_mismatched_and_unaligned_masks_show_placeholders(self):
        missing = self.dashboard([[]], [])
        mismatch = self.dashboard([[], []], [np.ones((480, 640), dtype=np.float32)])
        unaligned = self.dashboard([[]], [np.ones((240, 320), dtype=np.float32)])

        for dashboard in (missing, mismatch, unaligned):
            np.testing.assert_array_equal(dashboard[200, 640 + 200], [0, 0, 0])

    def test_bgr_is_converted_to_contiguous_rgb(self):
        frame = np.zeros((4, 6, 3), dtype=np.uint8)
        frame[2, 4] = (5, 20, 240)

        rgb = _bgr_to_rgb(frame, cv2, np)

        self.assertTrue(rgb.flags.c_contiguous)
        self.assertEqual(rgb[2, 4].tolist(), [240, 20, 5])

    def test_display_fit_is_uniform_and_bounded(self):
        dashboard = self.dashboard([], [])

        display = _fit_dashboard(cv2, dashboard)

        self.assertEqual(display.shape, (760, 1013, 3))
        self.assertLessEqual(display.shape[1], 1200)
        self.assertLessEqual(display.shape[0], 760)
        self.assertAlmostEqual(display.shape[1] / display.shape[0], 4 / 3, places=2)

    def test_video_timestamps_are_strictly_increasing(self):
        first = _timestamp_ms(1_000_100_000, 1_000_000_000, None)
        same_millisecond = _timestamp_ms(1_000_200_000, 1_000_000_000, first)
        later = _timestamp_ms(1_002_100_000, 1_000_000_000, same_millisecond)

        self.assertEqual((first, same_millisecond, later), (0, 1, 2))

    def test_interval_counts_results_and_excludes_warmup_timings(self):
        interval = _Interval("hugging", 2)
        interval.add(1, 1_100_000_000, 2, 2, 40.0, 80.0, True)
        interval.add(31, 2_100_000_000, 2, 2, 20.0, 50.0, False)
        interval.add(32, 2_133_000_000, 1, 1, 30.0, 60.0, False)

        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            interval.report(1_000_000_000)

        report = output.getvalue()
        self.assertIn("samples=3 expected_poses=2 expected_count_frames=2 miss_frames=1", report)
        self.assertIn("inference_ms[n=2 p50=25.00 p95=30.00", report)
        self.assertIn("diagnostic_loop_ms[n=2 p50=55.00 p95=60.00", report)

        marked = _Interval("hugging", 2, min_sequence=10)
        marked.add(9, 3_000_000_000, 2, 2, 20.0, 30.0, False)
        self.assertEqual(marked.samples, 0)
        marked.add(10, 3_100_000_000, 2, 2, 20.0, 30.0, False)
        self.assertEqual(marked.samples, 1)
        self.assertEqual(marked.first_sequence, 10)


if __name__ == "__main__":
    unittest.main()
