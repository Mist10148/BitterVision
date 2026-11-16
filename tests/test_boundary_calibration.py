from dataclasses import replace
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from scripts import boundary_calibration as calibration
from scripts.cover import CoverConfig
from scripts.reconstruction import ReconstructionController, ReconstructionWorker
from tests.test_operator_ui import scene
from tests.test_reconstruction import SyntheticEngine
from tests.test_reconstruction import ImmediatePerception
from tests.test_interaction import synthetic_pose_result
from tests.test_cover import rectangle


class CalibrationTest(unittest.TestCase):
    def recording(self, directory, count=3):
        frame, tracking, _interaction, _cover = scene()
        records = []
        for index in range(count):
            metadata = replace(tracking.metadata, frame_id=index + 1, timestamp=index * .1)
            records.append(calibration.save_frame(directory, frame, replace(tracking, metadata=metadata), index))
        calibration.write_json(directory / 'session.json', dict(
            version=1, mode='manual-pair calibration', pair=[1, 2], frames=records))
        return frame, tracking

    def test_recording_round_trip_owns_probability_masks(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            frame, tracking = self.recording(directory, 1)
            manifest = json.loads((directory / 'session.json').read_text(encoding='utf-8'))
            restored, observed = calibration.load_frame(directory, manifest['frames'][0])
            np.testing.assert_array_equal(restored, frame)
            self.assertEqual(observed.metadata, tracking.metadata)
            for original, loaded in zip(tracking.observations, observed.observations):
                np.testing.assert_array_equal(original.mask, loaded.mask)
                self.assertFalse(loaded.mask.flags.writeable)
                self.assertEqual(loaded.landmarks, original.landmarks)
            manifest['frames'][0]['source'] = '../outside.png'
            with self.assertRaises(ValueError):
                calibration.load_frame(directory, manifest['frames'][0])

    def test_manual_pair_preserves_identity_suppression(self):
        frame, tracking, _interaction, _cover = scene()
        interaction = calibration.manual_interaction(tracking, (1, 2))
        self.assertTrue(interaction.identity_trusted)
        uncertain = replace(tracking.observations[0], status='ambiguous')
        tracking = replace(tracking, observations=(uncertain, tracking.observations[1]))
        interaction = calibration.manual_interaction(tracking, (1, 2))
        self.assertFalse(interaction.identity_trusted)
        covered = calibration.apply_cover(frame, tracking.metadata, tracking, interaction)
        self.assertEqual(covered.status, 'unavailable')
        np.testing.assert_array_equal(covered.frame, frame)

    def test_replay_shares_exact_inputs_and_counts_independent_requests(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            self.recording(directory)
            worker_factory = lambda **kwargs: ReconstructionWorker(engine_factory=SyntheticEngine)
            with patch.object(calibration, 'ReconstructionWorker', side_effect=worker_factory), patch.object(calibration, 'GpuSampler') as memory:
                memory.return_value.summary.return_value = 'synthetic memory sampler'
                memory.return_value.error = None
                args = SimpleNamespace(session=directory, stage='compare', dilation=2, feather=2,
                                       max_frames=20, budget_seconds=30)
                self.assertEqual(calibration.replay(args), 0)
            report_path = next((directory / 'replays').glob('*/report.json'))
            report = json.loads(report_path.read_text(encoding='utf-8'))
            self.assertTrue(report['completed'])
            cached, regenerated = report['variants']
            self.assertEqual(len(cached['requests']), 1)
            self.assertEqual(len(regenerated['requests']), 3)
            self.assertEqual([entry['source_index'] for entry in cached['frames']],
                             [entry['source_index'] for entry in regenerated['frames']])
            self.assertTrue(all(item['mae'] == 0 for item in cached['shared_interior_mae']))

    def test_expired_deadline_preserves_cover_without_submitting_work(self):
        frame, tracking, _interaction, _cover = scene()
        worker = Mock()
        worker.poll.return_value = None
        worker.submit.return_value = True
        controller = ReconstructionController(worker)
        previous = calibration.apply_cover(frame, tracking.metadata, tracking,
                                           calibration.manual_interaction(tracking, (1, 2)))
        controller.covered = previous
        with self.assertRaises(TimeoutError):
            calibration.run_frame(controller, frame, tracking, (1, 2), CoverConfig(), deadline=0)
        worker.submit.assert_not_called()
        self.assertIsNone(controller.active)
        self.assertIs(controller.covered, previous)

    def test_cli_preserves_explicit_capture_and_bounded_replay(self):
        with patch.object(calibration, 'capture', return_value=0) as capture:
            self.assertEqual(calibration.main(['capture']), 0)
            self.assertEqual(capture.call_args.args[0].width, 640)
        with self.assertRaises(SystemExit):
            calibration.main(['replay', '--session', '.', '--stage', 'compare', '--budget-seconds', '901'])

    def test_deadline_checked_after_mask_preparation(self):
        frame, tracking, _interaction, _cover = scene()
        worker = Mock()
        controller = ReconstructionController(worker)
        prepare = calibration.apply_cover
        with patch.object(calibration.time, 'monotonic', return_value=0) as clock:
            def prepare_then_expire(*args):
                covered = prepare(*args)
                clock.return_value = 2
                return covered
            with patch.object(calibration, 'apply_cover', side_effect=prepare_then_expire):
                with self.assertRaises(TimeoutError):
                    calibration.run_frame(controller, frame, tracking, (1, 2), CoverConfig(), deadline=1)
        worker.submit.assert_not_called()

    def test_capture_saves_only_after_manual_start_and_releases_resources(self):
        from contextlib import ExitStack
        for keys, expected in (([ord('q')], 0), ([-1, ord('c'), -1], 1)):
            with self.subTest(expected=expected), tempfile.TemporaryDirectory() as temporary, ExitStack() as stack:
                directory = Path(temporary)
                camera, model = Mock(), Mock()
                camera.read.return_value = True, np.full((480, 640, 3), 123, np.uint8)
                pose = synthetic_pose_result()
                pose.segmentation_masks = [rectangle(), rectangle(280)]
                model.detect_for_video.return_value = pose
                stack.enter_context(patch.object(calibration, '_sha256', return_value=calibration.LITE_SHA256))
                stack.enter_context(patch.object(calibration, '_open_camera', return_value=camera))
                stack.enter_context(patch.object(calibration, 'PerceptionWorker', return_value=ImmediatePerception(model)))
                for name in ('namedWindow', 'imshow', 'destroyWindow'):
                    stack.enter_context(patch.object(calibration.cv2, name))
                stack.enter_context(patch.object(calibration.cv2, 'waitKey', side_effect=keys))
                stack.enter_context(patch.object(calibration.cv2, 'getWindowProperty', return_value=1))
                args = SimpleNamespace(index=0, width=640, height=480, seconds=.001, sample_hz=10, output=directory)
                self.assertEqual(calibration.capture(args), 0)
                records = list(directory.glob('*/session.json'))
                self.assertEqual(len(records), expected)
                if expected:
                    manifest = json.loads(records[0].read_text(encoding='utf-8'))
                    self.assertTrue(manifest['completed'])
                    self.assertEqual(len(manifest['frames']), 1)
                    source, _tracking = calibration.load_frame(records[0].parent, manifest['frames'][0])
                    self.assertTrue(np.all(source == 123))
                camera.release.assert_called_once()
                model.close.assert_called_once()

    def test_local_review_records_selection_without_changing_source(self):
        from contextlib import ExitStack
        with tempfile.TemporaryDirectory() as temporary, ExitStack() as stack:
            directory = Path(temporary)
            self.recording(directory, 1)
            variants = []
            source = np.full((480, 640, 3), 123, np.uint8)
            for index in range(3):
                calibration.write_image(directory / f'{index}.png', source)
                variants.append(dict(label=f'd{index + 1}-f2-cached', frames=[dict(
                    image=f'{index}.png', cover=f'{index}.png', fallback_pixels=0)]))
            path = directory / 'report.json'
            calibration.write_json(path, dict(version=1, completed=True, session=str(directory),
                                              indices=[0], variants=variants))
            for name in ('namedWindow', 'destroyWindow'):
                stack.enter_context(patch.object(calibration.cv2, name))
            shown = stack.enter_context(patch.object(calibration.cv2, 'imshow'))
            stack.enter_context(patch.object(calibration.cv2, 'getWindowProperty', return_value=1))
            stack.enter_context(patch.object(calibration.cv2, 'waitKey', side_effect=[ord(' '), ord('t'), ord('2'), ord('q')]))
            self.assertEqual(calibration.review(SimpleNamespace(report=path)), 0)
            report = json.loads(path.read_text(encoding='utf-8'))
            self.assertEqual(report['review']['selected_variant'], 'd2-f2-cached')
            self.assertEqual(shown.call_args.args[1].shape, (690, 1040, 3))

    def test_native_close_allows_already_destroyed_window(self):
        with patch.object(calibration.cv2, 'getWindowProperty', return_value=0), patch.object(
                calibration.cv2, 'destroyWindow', side_effect=calibration.cv2.error('NULL window')):
            self.assertFalse(calibration.window_open('closed window'))
            calibration.close_window('closed window')
        with patch.object(calibration.cv2, 'getWindowProperty', side_effect=calibration.cv2.error('closed')):
            self.assertFalse(calibration.window_open('closed window'))


if __name__ == '__main__':
    unittest.main()
