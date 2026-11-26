import contextlib
import io
import unittest
from unittest.mock import MagicMock

import cv2
import numpy as np

from scripts.preview import _draw_diagnostics, run_preview


def fake_cv2(capture):
    cv2 = MagicMock()
    cv2.CAP_DSHOW = 700
    cv2.CAP_MSMF = 1400
    cv2.WINDOW_AUTOSIZE = 1
    cv2.WND_PROP_VISIBLE = 2
    cv2.FONT_HERSHEY_SIMPLEX = 0
    cv2.LINE_AA = 16
    cv2.VideoCapture.return_value = capture
    cv2.getTextSize.return_value = ((10, 10), 2)
    cv2.getWindowProperty.return_value = 1
    return cv2


def opened_capture(frame):
    capture = MagicMock()
    capture.isOpened.return_value = True
    capture.getBackendName.return_value = "DirectShow"
    capture.read.return_value = (True, frame)
    return capture


class EmptyFrameAfterSuccessTest(unittest.TestCase):
    def test_empty_frame_fails_and_releases_camera_and_window(self):
        capture = MagicMock()
        capture.isOpened.return_value = True
        capture.getBackendName.return_value = "DirectShow"
        capture.read.side_effect = [
            (True, MagicMock(size=12, shape=(2, 2, 3))),
            (True, MagicMock(size=0, shape=(0, 0, 3))),
        ]

        cv2 = fake_cv2(capture)

        errors = io.StringIO()
        with contextlib.redirect_stderr(errors):
            status = run_preview(0, cv2)

        self.assertEqual(status, 1)
        self.assertIn("camera index 0", errors.getvalue())
        self.assertIn("empty frame", errors.getvalue())
        self.assertIn("close other camera apps", errors.getvalue())
        capture.release.assert_called_once_with()
        cv2.destroyWindow.assert_called_once()
        self.assertEqual(cv2.imshow.call_count, 1)


class PreviewExitTest(unittest.TestCase):
    def setUp(self):
        self.frame = MagicMock(size=12, shape=(2, 2, 3))
        self.capture = opened_capture(self.frame)
        self.cv2 = fake_cv2(self.capture)

    def assert_clean_exit(self, window_already_closed=False):
        self.capture.release.assert_called_once_with()
        if window_already_closed:
            self.cv2.destroyWindow.assert_not_called()
        else:
            self.cv2.destroyWindow.assert_called_once()

    def test_q_key_exits_cleanly(self):
        self.cv2.waitKey.return_value = ord("q")

        self.assertEqual(run_preview(0, self.cv2), 0)

        self.assert_clean_exit()

    def test_closed_window_exits_cleanly(self):
        self.cv2.waitKey.return_value = -1
        self.cv2.getWindowProperty.return_value = 0

        self.assertEqual(run_preview(0, self.cv2), 0)

        self.assert_clean_exit(window_already_closed=True)

    def test_keyboard_interrupt_exits_cleanly(self):
        self.cv2.waitKey.side_effect = KeyboardInterrupt

        self.assertEqual(run_preview(0, self.cv2), 0)

        self.assert_clean_exit()


class BackendOrderTest(unittest.TestCase):
    def test_media_foundation_first_with_directshow_fallback(self):
        from scripts.preview import _open_camera
        closed, opened = MagicMock(), opened_capture(MagicMock())
        closed.isOpened.return_value = False
        cv2 = fake_cv2(None)
        cv2.VideoCapture.side_effect = [closed, opened]
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertIs(_open_camera(cv2, 0), opened)
        self.assertEqual([c.args[1] for c in cv2.VideoCapture.call_args_list], [cv2.CAP_MSMF, cv2.CAP_DSHOW])
        closed.release.assert_called_once_with()


class CoordinateConventionTest(unittest.TestCase):
    def test_asymmetric_marker_keeps_its_source_coordinates(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        frame[420, 580] = (0, 0, 255)
        original = frame.copy()

        display = _draw_diagnostics(cv2, frame, 1, 640, 480, 10, 10)

        self.assertEqual(display.shape, frame.shape)
        self.assertEqual(display[420, 580].tolist(), [0, 0, 255])
        np.testing.assert_array_equal(frame, original)


if __name__ == "__main__":
    unittest.main()
