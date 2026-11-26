from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from scripts.partner_recovery import PartnerRecovery
from scripts.perception import FrameMetadata, Landmark, PerceptionFrame
from tests.test_hug_evidence import observation
from tests.test_pose_diagnostic import FAKE_MP, FakeImage
from tests.test_perception import pose


class PartnerRecoveryTest(unittest.TestCase):
    def setUp(self):
        self.recovery = PartnerRecovery()
        self.a = np.array([1, 0], np.float32)
        self.b = np.array([0, 1], np.float32)
        self.recovery.anchors = {1: ((200, 220), 100, self.a), 2: ((320, 220), 100, self.b)}
        self.recovery.anchor_time = 1.0
        self.metadata = FrameMetadata(1, 2.0, 640, 480)
        self.frame = np.zeros((480, 640, 3), np.uint8)
        self.result = SimpleNamespace(pose_landmarks=[pose(200)], segmentation_masks=[np.ones((480, 640))])
        self.detector = Mock()
        self.detector.detect.return_value = SimpleNamespace(
            pose_landmarks=[pose(320)], segmentation_masks=[FakeImage(np.ones((100, 100), np.float32))])
        def person(identity, x, appearance):
            obj = observation(identity, x)
            points = list(obj.landmarks)
            points[0] = Landmark(x, 120, 0, 1, 1)
            return replace(obj, landmarks=tuple(points), appearance=appearance)
        self.first, self.second = person(1, 200, self.a), person(2, 320, self.b)

    def run_candidate(self, first=None, second=None):
        first, second = first or self.first, second or self.second
        with patch('scripts.partner_recovery.adapt_result', side_effect=[
                SimpleNamespace(observations=[first]), SimpleNamespace(observations=[second])]):
            return self.recovery.recover(self.result, self.frame, self.metadata, self.detector, FAKE_MP)

    def test_current_partner_recovered_from_unstretched_crop(self):
        attempted, result = self.run_candidate()
        self.assertTrue(attempted)
        self.assertEqual(len(result.pose_landmarks), 2)
        self.assertEqual(self.detector.detect.call_args.args[0].data.shape[:2], (420, 260))
        self.assertEqual(result.segmentation_masks[1].shape, (480, 640))

    def test_duplicate_head_and_wrong_color_are_rejected(self):
        points = list(self.second.landmarks)
        points[0] = self.first.landmarks[0]
        for candidate in (replace(self.second, landmarks=tuple(points)), replace(self.second, appearance=self.a)):
            with self.subTest(candidate=candidate):
                attempted, result = self.run_candidate(second=candidate)
                self.assertTrue(attempted)
                self.assertEqual(len(result.pose_landmarks), 1)

    def test_bystander_color_and_expired_anchor_do_not_trigger_crop(self):
        attempted, _ = self.run_candidate(first=replace(self.first, appearance=self.b))
        self.assertFalse(attempted)
        self.detector.detect.assert_not_called()
        self.metadata = replace(self.metadata, timestamp=8.0)
        attempted, _ = self.recovery.recover(self.result, self.frame, self.metadata, self.detector, FAKE_MP)
        self.assertFalse(attempted)

    def test_similar_appearances_do_not_invent_identity(self):
        self.recovery.anchors[2] = ((320, 220), 100, self.a.copy())
        attempted, _ = self.run_candidate()
        self.assertFalse(attempted)
        self.detector.detect.assert_not_called()

    def test_scene_change_clears_anchors(self):
        self.recovery.observe(PerceptionFrame(self.metadata, ()), allow_anchor=True)
        self.assertEqual(self.recovery.anchors, {})

    def test_additional_visible_person_clears_search_hints(self):
        self.recovery.scene = (0, 640, 480, self.metadata.transform)
        tracking = SimpleNamespace(observations=(self.first, self.second, observation(3, 450)))
        with patch.object(self.recovery.tracker, 'update', return_value=tracking):
            self.recovery.observe(PerceptionFrame(self.metadata, ()), allow_anchor=True)
        self.assertEqual(self.recovery.anchors, {})


if __name__ == '__main__':
    unittest.main()
