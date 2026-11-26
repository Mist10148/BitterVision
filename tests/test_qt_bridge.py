from contextlib import ExitStack
import io
import threading
import types
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from scripts.operator_ui import OperatorControls, OperatorTiming, render_operator
from scripts.pose_diagnostic import SCENARIOS, main, run_diagnostic
from scripts.qt_bridge import NO_KEY, OperatorBridge, tee_output
from tests.test_cover import rectangle
from tests.test_interaction import synthetic_pose_result
from tests.test_operator_ui import scene


class BridgeUnitTest(unittest.TestCase):
    def test_keys_reach_the_loop_in_order_and_scenarios_mirror_the_loop_rules(self):
        bridge = OperatorBridge(SCENARIOS)
        self.assertEqual(bridge.control_source(0, None), NO_KEY)
        for key in (ord("3"), ord("5"), ord("0")):
            bridge.press(key)
        self.assertEqual(bridge.control_source(0, None), ord("3"))
        self.assertEqual(bridge.view().scenario, "hugging")
        self.assertEqual(bridge.control_source(0, None), ord("5"))
        self.assertEqual(bridge.view().scenario, "crossing")
        self.assertEqual(bridge.control_source(0, None), ord("0"))
        self.assertIsNone(bridge.view().scenario)
        self.assertEqual(bridge.control_source(0, None), NO_KEY)

    def test_renderer_keeps_classic_image_and_publishes_only_backend_values(self):
        now = [100.0]
        bridge = OperatorBridge(SCENARIOS, clock=lambda: now[0])
        frame, tracking, interaction, cover = scene()
        controls, timing = OperatorControls(), OperatorTiming()
        image = bridge.renderer(frame, tracking, interaction, cover, controls, timing)
        np.testing.assert_array_equal(image, render_operator(frame, tracking, interaction, cover, controls, timing))
        snapshot = bridge.view().snapshot
        np.testing.assert_array_equal(snapshot.original, frame)
        np.testing.assert_array_equal(snapshot.filtered, cover.frame)
        self.assertIsNot(snapshot.original, frame)
        self.assertEqual((snapshot.tone, snapshot.defense_on, snapshot.sensitivity_name), ("threat", True, "Standard"))
        self.assertIn("EMOTIONAL THREAT DETECTED", snapshot.status)
        # No samples yet: the snapshot says unknown instead of inventing numbers.
        self.assertIsNone(snapshot.processed_rate)
        self.assertIsNone(snapshot.read_to_submit_ms)
        self.assertIsNone(snapshot.confirmation_to_cover_ms)
        self.assertIsNone(snapshot.reconstruction_state)
        self.assertEqual(sum(count for _, count in snapshot.track_counts), len(tracking.observations))
        self.assertFalse(bridge.is_stale(snapshot))
        now[0] += 1.5
        self.assertTrue(bridge.is_stale(snapshot))
        self.assertTrue(bridge.is_stale(None))

    def test_headless_highgui_routes_windows_and_forwards_processing_calls(self):
        bridge = OperatorBridge(SCENARIOS)
        gui = bridge.highgui(cv2)
        image = np.zeros((4, 4, 3), np.uint8)
        main_window = "BitterVision operator - camera 0"
        snapshot_window = "BitterVision reconstruction snapshot - camera 0"
        self.assertIs(gui.resize, cv2.resize)
        self.assertEqual(gui.waitKey(1) & 0xFF, NO_KEY)
        gui.imshow(main_window, image)
        gui.imshow("BitterVision debug - camera 0", image + 1)
        gui.imshow(snapshot_window, image + 2)
        view = bridge.view()
        self.assertEqual((view.fallback[0, 0, 0], view.debug_image[0, 0, 0], view.reconstruction_image[0, 0, 0]),
                         (0, 1, 2))
        bridge.dismiss_reconstruction()
        self.assertEqual(gui.getWindowProperty(snapshot_window, 0), 0)
        self.assertIsNone(bridge.view().reconstruction_image)
        # Later results do not reopen a dismissed inspector.
        gui.imshow(snapshot_window, image + 3)
        gui.imshow(snapshot_window, image + 4)
        self.assertIsNone(bridge.view().reconstruction_image)
        # A new explicit open re-enables delivery.
        gui.namedWindow(snapshot_window)
        self.assertEqual(gui.getWindowProperty(snapshot_window, 0), 1)
        gui.imshow(snapshot_window, image + 5)
        self.assertEqual(bridge.view().reconstruction_image[0, 0, 0], 5)
        gui.destroyWindow("BitterVision debug - camera 0")
        self.assertIsNone(bridge.view().debug_image)
        self.assertEqual(gui.getWindowProperty(main_window, 0), 1)
        bridge.closed.set()  # closing the dashboard makes the loop see its window as closed
        self.assertEqual(gui.getWindowProperty(main_window, 0), 0)

    def test_log_tee_keeps_printing_and_collects_complete_lines(self):
        bridge = OperatorBridge(SCENARIOS)
        with patch("sys.stdout", new_callable=io.StringIO) as out, patch("sys.stderr", new_callable=io.StringIO):
            restore = tee_output(bridge)
            print("first", end="")
            print(" line")
            print("second")
            restore()
            self.assertEqual(out.getvalue(), "first line\nsecond\n")
        self.assertEqual(list(bridge.logs), ["first line", "second"])


class BridgeLoopTest(unittest.TestCase):
    """The unchanged loop runs on a worker thread, driven only by bridge keys."""

    def wait_for(self, worker, condition):
        for _ in range(1000):
            if condition():
                return True
            worker.join(0.01)
        return condition()

    def test_loop_on_worker_thread_publishes_snapshots_and_obeys_keys(self):
        bridge = OperatorBridge(SCENARIOS)
        with ExitStack() as stack:
            model, capture = Mock(), Mock()

            def detect(*_):
                value = synthetic_pose_result()
                value.segmentation_masks = [rectangle(), rectangle(280)]
                return value
            model.detect_for_video.side_effect = detect
            capture.read.return_value = (True, np.full((480, 640, 3), 123, np.uint8))
            for name, value in (("_sha256", "checksum"), ("_make_landmarker", model), ("_open_camera", capture)):
                stack.enter_context(patch("scripts.pose_diagnostic." + name, return_value=value))
            stack.enter_context(patch("scripts.pose_diagnostic.MODEL_PATHS", {"full": Mock()}))
            stack.enter_context(patch("sys.stdout", new_callable=io.StringIO))
            mp = types.SimpleNamespace(Image=lambda **kw: kw, ImageFormat=types.SimpleNamespace(SRGB="rgb"))
            result = []
            worker = threading.Thread(target=lambda: result.append(run_diagnostic(
                0, "full", False, bridge.highgui(cv2), mp, np, operator=True,
                control_source=bridge.control_source, operator_renderer=bridge.renderer)))
            worker.start()
            self.assertTrue(self.wait_for(worker, lambda: bridge.view().snapshot is not None))
            bridge.press(ord("d"))
            bridge.press(ord("]"))
            self.assertTrue(self.wait_for(worker, lambda: not bridge.view().snapshot.defense_on
                                          and bridge.view().snapshot.sensitivity_name == "High"))
            bridge.press(ord("q"))
            worker.join(10)
        self.assertFalse(worker.is_alive())
        self.assertEqual(result, [0])
        capture.release.assert_called_once()
        model.close.assert_called_once()


class CliTest(unittest.TestCase):
    def test_qt_flag_routes_to_dashboard_and_default_stays_opencv(self):
        with patch.dict("sys.modules", {"mediapipe": Mock()}), patch(
                "scripts.pose_diagnostic._run_qt", return_value=0) as qt, patch(
                "scripts.pose_diagnostic.run_diagnostic", return_value=0) as classic:
            self.assertEqual(main(["--operator", "--ui", "qt"]), 0)
            self.assertEqual(main(["--operator"]), 0)
        qt.assert_called_once()
        classic.assert_called_once()

    def test_qt_flag_requires_operator(self):
        with patch("sys.stderr", new_callable=io.StringIO), self.assertRaises(SystemExit):
            main(["--ui", "qt"])
