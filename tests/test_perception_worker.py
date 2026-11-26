from dataclasses import replace
from functools import partial
import multiprocessing as mp
import time
import unittest

import numpy as np

from scripts.perception import FrameMetadata, PerceptionFrame
from scripts.perception_worker import PerceptionRequest, PerceptionWorker


def request(sequence=1, generation=0):
    read_ns = time.perf_counter_ns()
    return PerceptionRequest(FrameMetadata(sequence, read_ns / 1e9, 80, 64, generation),
                             read_ns, np.full((64, 80, 3), sequence, np.uint8))


class EchoEngine:
    def __call__(self, source):
        return PerceptionFrame(source.metadata, ()), 1.0, time.perf_counter_ns()


class TimedEngine:
    def __call__(self, source):
        return PerceptionFrame(source.metadata, ()), 12.0, time.perf_counter_ns(), (8.0, 3.0)


class TokenEngine:
    def __call__(self, source):
        return PerceptionFrame(source.metadata, ()), float(source.reset_token), time.perf_counter_ns()


class BlockedEngine(EchoEngine):
    def __init__(self, started, release):
        self.started, self.release = started, release

    def __call__(self, source):
        if source.metadata.frame_id == 1:
            self.started.set()
            self.release.wait(30)
        return super().__call__(source)


class InvalidEngine:
    def __call__(self, source):
        return PerceptionFrame(replace(source.metadata, width=1), ()), 1.0, time.perf_counter_ns()


class FailedEngine:
    def __init__(self):
        raise RuntimeError("synthetic model failure")


def wait_result(worker):
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        result = worker.poll()
        if result is not None:
            return result
        time.sleep(.01)
    raise AssertionError("No perception completion")


class PerceptionWorkerTest(unittest.TestCase):
    def worker(self, **kwargs):
        worker = PerceptionWorker(**kwargs)
        self.addCleanup(lambda: self.assertIsNone(worker.close()))
        return worker

    def test_worker_transports_separate_detector_pass_timings(self):
        worker = self.worker(engine_factory=TimedEngine)
        worker.submit(request())
        result = wait_result(worker)
        self.assertIsNone(result.error)
        self.assertEqual((result.primary_ms, result.second_ms), (8.0, 3.0))

    def test_invalidation_advances_recovery_reset_token(self):
        worker = self.worker(engine_factory=TokenEngine)
        worker.submit(request())
        self.assertEqual(wait_result(worker).inference_ms, 0)
        worker.invalidate()
        worker.submit(request(2))
        self.assertEqual(wait_result(worker).inference_ms, 1)

    def test_source_ownership_and_ordering(self):
        source = request()
        pixels = source.frame.copy()
        owned = PerceptionRequest(source.metadata, source.read_ns, pixels)
        pixels[:] = 99
        self.assertTrue(np.all(owned.frame == 1))
        self.assertFalse(owned.frame.flags.writeable)
        with self.assertRaises(ValueError):
            PerceptionRequest(source.metadata, source.read_ns + 1000, pixels)
        worker = self.worker(engine_factory=EchoEngine)
        worker.submit(owned)
        result = wait_result(worker)
        self.assertIsNone(result.error)
        self.assertEqual(result.perception.metadata, owned.metadata)
        np.testing.assert_array_equal(result.request.frame, owned.frame)
        with self.assertRaises(ValueError):
            worker.submit(owned)
        worker.submit(request(2))
        self.assertEqual(wait_result(worker).request.metadata.frame_id, 2)

    def test_newest_pending_and_epoch_rejection(self):
        ctx = mp.get_context('spawn')
        started, release = ctx.Event(), ctx.Event()
        worker = self.worker(engine_factory=partial(BlockedEngine, started, release))
        worker.submit(request())
        self.assertTrue(started.wait(15))
        worker.submit(request(2))
        worker.submit(request(3))
        self.assertEqual(worker.replaced, 1)
        worker.invalidate()
        worker.submit(request(4, 1))
        release.set()
        result = wait_result(worker)
        self.assertEqual(result.request.metadata.frame_id, 4)
        self.assertEqual(worker.discarded, 1)
        self.assertIsNone(worker.poll())

    def test_failures_latch_and_reset_allows_retry(self):
        for factory in (FailedEngine, InvalidEngine):
            with self.subTest(factory=factory):
                worker = self.worker(engine_factory=factory)
                worker.submit(request())
                result = wait_result(worker)
                self.assertIsNotNone(result.error)
                self.assertFalse(worker.submit(request(2)))
                worker._factory = EchoEngine
                worker.invalidate(retry=True)
                self.assertTrue(worker.submit(request(3)))
                self.assertIsNone(wait_result(worker).error)

    def test_timeout_and_blocked_shutdown(self):
        ctx = mp.get_context('spawn')
        started, release = ctx.Event(), ctx.Event()
        worker = self.worker(timeout=2, engine_factory=partial(BlockedEngine, started, release))
        worker.submit(request())
        self.assertTrue(started.wait(15))
        self.assertIn('timed out', wait_result(worker).error)
        started, release = ctx.Event(), ctx.Event()
        worker = self.worker(engine_factory=partial(BlockedEngine, started, release))
        worker.submit(request())
        self.assertTrue(started.wait(15))
        began = time.monotonic()
        self.assertIsNone(worker.close())
        self.assertLess(time.monotonic() - began, 2)
        self.assertEqual(worker.statistics['active'], 0)

    def test_quarantined_worker_recovers_after_confirmed_exit(self):
        from unittest.mock import patch
        ctx = mp.get_context('spawn')
        started, release = ctx.Event(), ctx.Event()
        worker = self.worker(timeout=60, engine_factory=partial(BlockedEngine, started, release))
        worker.submit(request())
        self.assertTrue(started.wait(15))
        with patch('scripts.perception_worker.stop_process', return_value=False):
            worker.timeout = .01
            result = wait_result(worker)
            self.assertIn('replacement blocked', result.error)
            worker.invalidate(retry=True)
            self.assertFalse(worker.submit(request(2)))
        process = worker._process
        process.terminate()
        process.join(timeout=2)
        self.assertFalse(process.is_alive())
        worker.timeout = 60
        worker.invalidate(retry=True)
        self.assertTrue(worker.submit(request(2)))
        self.assertIsNone(wait_result(worker).error)

    def test_spawn_failure_has_completion_and_clean_shutdown(self):
        from unittest.mock import patch
        with patch('multiprocessing.context.SpawnProcess.start', side_effect=OSError('synthetic spawn failure')):
            worker = self.worker(engine_factory=EchoEngine)
            worker.submit(request())
            self.assertIn('synthetic spawn failure', wait_result(worker).error)


class DelayedPerception:
    def __init__(self):
        self.active = self.pending = None
        self.error = None
        self.replaced = self.discarded = self.polls = self.invalidations = 0
        self.submitted = []
        self.closed = False

    def submit(self, source):
        self.submitted.append(source)
        if self.active is None:
            self.active = source
        else:
            self.replaced += self.pending is not None
            self.pending = source
        return True

    def poll(self):
        from scripts.perception import adapt_result
        from scripts.perception_worker import PerceptionResult
        from tests.test_interaction import synthetic_pose_result
        from tests.test_cover import rectangle
        self.polls += 1
        if self.polls % 2 or self.active is None:
            return None
        source = self.active
        self.active, self.pending = self.pending, None
        result = synthetic_pose_result()
        result.segmentation_masks = [rectangle(150, width=80), rectangle(225, width=80)]  # touching
        return PerceptionResult(source, adapt_result(source.metadata, result), 1.0, source.read_ns)

    def invalidate(self, **kwargs):
        self.active = self.pending = None
        self.invalidations += 1

    def close(self):
        self.closed = True


class AsyncDiagnosticTest(unittest.TestCase):
    def run_ui(self, worker, keys, *, clock_step=10_000_000, open_results=None, camera_frames=None, on_key=None):
        from contextlib import ExitStack
        import io
        import types
        from unittest.mock import Mock, patch
        import cv2
        from scripts.operator_ui import render_operator
        from scripts.pose_diagnostic import run_diagnostic
        from scripts.reconstruction import ReconstructionController

        with ExitStack() as stack:
            gpu = Mock()
            gpu.poll.return_value = None
            gpu.submit.return_value = True
            gpu.close.return_value = None
            controller = ReconstructionController(gpu)
            capture = Mock()
            markers = iter(range(1, 200))
            capture.read.side_effect = lambda: (True, np.full((480, 640, 3), next(markers), np.uint8))
            if camera_frames is not None:
                capture.read.side_effect = camera_frames
            for name, value in (("_sha256", "checksum"), ("_open_camera", capture),
                                ("PerceptionWorker", worker), ("ReconstructionController", controller)):
                mocked = stack.enter_context(patch("scripts.pose_diagnostic." + name, return_value=value))
                if name == '_open_camera' and open_results is not None:
                    mocked.side_effect = [capture if available else None for available in open_results]
            stack.enter_context(patch("scripts.pose_diagnostic.MODEL_PATHS", {"full": Mock()}))
            for name in ("namedWindow", "destroyWindow", "createTrackbar", "setTrackbarPos"):
                stack.enter_context(patch.object(cv2, name))
            stack.enter_context(patch.object(cv2, "getWindowProperty", return_value=1))
            key_sequence = iter(keys)
            def wait_key(delay):
                key = next(key_sequence)
                if on_key is not None:
                    on_key(key, controller, gpu)
                return key
            stack.enter_context(patch.object(cv2, "waitKey", side_effect=wait_key))
            shown = stack.enter_context(patch.object(cv2, "imshow"))
            rendered = stack.enter_context(patch("scripts.pose_diagnostic.render_operator", wraps=render_operator))
            from scripts.perception import ParticipantTracker
            tracker = ParticipantTracker()
            tracked = stack.enter_context(patch.object(tracker, "update", wraps=tracker.update))
            stack.enter_context(patch("scripts.pose_diagnostic.ParticipantTracker", return_value=tracker))
            output = stack.enter_context(patch("sys.stdout", new_callable=io.StringIO))
            ticks = iter(range(10000))
            clock = lambda: 1_000_000_000 + next(ticks) * clock_step
            status = run_diagnostic(0, 'full', False, cv2, types.SimpleNamespace(), np,
                                    clock_ns=clock, reconstruct=True)
            self.assertEqual(status, 0)
            self.assertTrue(worker.closed)
            if open_results is None:
                capture.release.assert_called_once()
            else:
                self.assertEqual(capture.release.call_count, sum(open_results))
            gpu.close.assert_called_once()
            return rendered.call_args_list, tracked.call_args_list, shown.call_args_list, output.getvalue()

    def test_delayed_sources_align_and_controls_work_without_results(self):
        worker = DelayedPerception()
        rendered, tracked, shown, output = self.run_ui(worker,
            [-1] * 4 + [ord('d')] + [-1] * 4 + [ord('r'), ord(']')] + [-1] * 4 + [ord('q')])
        self.assertGreater(len(shown), len(rendered))
        self.assertGreaterEqual(worker.invalidations, 3)
        self.assertTrue(any(source.metadata.scene_generation == 1 for source in worker.submitted))
        self.assertTrue(any(call.args[2].state.value == 'DISABLED' for call in rendered))
        ids = []
        for call in rendered:
            frame, tracking, interaction, covered = call.args[:4]
            ids.append(tracking.metadata.frame_id)
            self.assertTrue(np.all(frame == tracking.metadata.frame_id))
            self.assertEqual(tracking.metadata, interaction.metadata)
            self.assertEqual(tracking.metadata, covered.metadata)
        self.assertEqual(ids, sorted(set(ids)))
        self.assertIn('processed=', output)

    def test_stale_delayed_sources_never_reach_tracking(self):
        worker = DelayedPerception()
        rendered, tracked, shown, output = self.run_ui(worker, [-1] * 3 + [ord('q')], clock_step=600_000_000)
        self.assertFalse(rendered)
        self.assertFalse(tracked)
        self.assertGreater(worker.invalidations, 0)
        self.assertIn('stale=2', output)

    def test_duplicate_completion_is_rejected_before_tracking(self):
        class ReplayedPerception(DelayedPerception):
            def poll(self):
                result = super().poll()
                if self.polls == 2:
                    self.saved = result
                if self.polls == 3:
                    return self.saved
                return result

        worker = ReplayedPerception()
        rendered, tracked, shown, output = self.run_ui(worker, [-1] * 5 + [ord('q')])
        ids = [call.args[0].metadata.frame_id for call in tracked]
        self.assertEqual(ids, sorted(set(ids)))
        self.assertEqual(worker.invalidations, 1)
        self.assertIn('stale=1', output)

    def test_held_comparison_expires_while_worker_has_no_result(self):
        class StalledPerception(DelayedPerception):
            def poll(self):
                if self.polls >= 2:
                    return None
                return super().poll()

        worker = StalledPerception()
        rendered, tracked, shown, output = self.run_ui(worker, [-1] * 8 + [ord('q')], clock_step=100_000_000)
        self.assertEqual(len(rendered), 1)
        self.assertEqual(shown[-1].args[1].shape, (204, 1100, 3))
        self.assertIn('stale=1', output)

    def test_mismatched_scene_is_rejected_before_tracking(self):
        class WrongScenePerception(DelayedPerception):
            def poll(self):
                result = super().poll()
                if result is not None and self.polls == 2:
                    metadata = replace(result.request.metadata, scene_generation=99)
                    return replace(result, request=replace(result.request, metadata=metadata),
                                   perception=replace(result.perception, metadata=metadata))
                return result

        worker = WrongScenePerception()
        rendered, tracked, shown, output = self.run_ui(worker, [-1] * 5 + [ord('q')])
        self.assertTrue(tracked)
        self.assertTrue(all(call.args[0].metadata.scene_generation == 0 for call in tracked))
        self.assertTrue(all(call.args[0].metadata.frame_id > 1 for call in tracked))
        self.assertIn('stale=1', output)

    def test_initial_camera_failure_and_manual_reopen(self):
        worker = DelayedPerception()
        rendered, tracked, shown, output = self.run_ui(worker,
            [ord('c'), -1, ord('c'), -1, -1, ord('q')], open_results=[False, False, True])
        self.assertTrue(rendered)
        self.assertEqual(worker.invalidations, 2)
        self.assertTrue(all(call.args[0].metadata.scene_generation == 2 for call in tracked))
        self.assertIn('CAMERA REOPENED index=0 scene=2', output)
        self.assertGreater(len(shown), len(rendered))

    def test_read_failure_reopen_rejects_old_frame_at_same_dimensions(self):
        worker = DelayedPerception()
        good = (True, np.full((480, 640, 3), 123, np.uint8))
        rendered, tracked, shown, output = self.run_ui(worker,
            [-1, -1, ord('c'), -1, -1, ord('q')],
            open_results=[True, True], camera_frames=[good, (False, None), good, good, good])
        self.assertTrue(rendered)
        self.assertTrue(all(call.args[0].metadata.scene_generation == 2 for call in tracked))
        self.assertIn('CAMERA REOPENED', output)
        self.assertGreaterEqual(worker.invalidations, 2)

    def test_reopen_rejects_reconstruction_already_in_flight(self):
        from tests.test_reconstruction import result_for
        old_requests = []
        def complete_on_reopen(key, controller, gpu):
            if key == ord('c'):
                self.assertIsNotNone(controller.active)
                old_requests.append(controller.active)
                gpu.poll.return_value = result_for(controller.active)
            if key == ord('q'):
                self.assertFalse(controller.valid.any())
        worker = DelayedPerception()
        rendered, tracked, shown, output = self.run_ui(worker,
            [-1] * 50 + [ord('c')] + [-1] * 4 + [ord('q')], open_results=[True, True],
            on_key=complete_on_reopen)
        self.assertEqual(len(old_requests), 1)
        self.assertTrue(any(call.args[0].metadata.scene_generation == 1 for call in tracked))
        self.assertIn('CAMERA REOPENED', output)


if __name__ == '__main__':
    unittest.main()
