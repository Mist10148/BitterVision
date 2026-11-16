import queue
from dataclasses import replace
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np

from scripts.perception import FrameMetadata
from scripts.perception_worker import PerceptionRequest, PerceptionWorker
from scripts.reconstruction import ReconstructionConfig, ReconstructionRequest, ReconstructionWorker
from scripts.worker_lifecycle import process_exited, stop_process


class WorkerLifecycleTest(unittest.TestCase):
    def test_unstarted_process_needs_no_join(self):
        process = Mock(pid=None)
        self.assertTrue(stop_process(process))
        process.join.assert_not_called()
        process.terminate.assert_not_called()

    def test_kill_escalation_requires_confirmed_exit(self):
        process = Mock(pid=123)
        process.is_alive.return_value = True
        process.kill.side_effect = lambda: setattr(process.is_alive, 'return_value', False)
        self.assertTrue(stop_process(process))
        process.terminate.assert_called_once()
        process.kill.assert_called_once()
        self.assertTrue(process_exited(process))

    def test_surviving_process_blocks_both_worker_replacements(self):
        for kind in ('reconstruction', 'perception'):
            with self.subTest(kind=kind):
                context = Mock()
                process = context.Process.return_value
                process.pid = 123
                process.is_alive.return_value = True
                requests, responses = Mock(), Mock()
                responses.get.side_effect = queue.Empty
                context.Queue.side_effect = [requests, responses]
                with patch('multiprocessing.get_context', return_value=context):
                    if kind == 'reconstruction':
                        worker = ReconstructionWorker(ReconstructionConfig(timeout=.02))
                    else:
                        worker = PerceptionWorker(timeout=.02)
                    try:
                        now = time.perf_counter_ns()
                        metadata = FrameMetadata(1, now / 1e9, 80, 64)
                        frame = np.zeros((64, 80, 3), np.uint8)
                        if kind == 'reconstruction':
                            source = ReconstructionRequest(1, metadata, 1, (1, 2), 'covering',
                                                           frame, np.ones((64, 80), bool), time.monotonic())
                            worker.invalidate(source.key)
                        else:
                            source = PerceptionRequest(metadata, now, frame)
                        self.assertTrue(worker.submit(source))
                        deadline = time.monotonic() + 5
                        result = None
                        while result is None and time.monotonic() < deadline:
                            result = worker.poll()
                            time.sleep(.005)
                        self.assertIsNotNone(result)
                        self.assertIn('replacement blocked', result.error)
                        if kind == 'reconstruction':
                            worker.reset()
                            worker.invalidate(source.key)
                        else:
                            worker.invalidate(retry=True)
                            source = PerceptionRequest(replace(metadata, frame_id=2, timestamp=(now + 100_000_000) / 1e9),
                                                       now + 100_000_000, frame)
                        self.assertFalse(worker.submit(source))
                        self.assertEqual(context.Process.call_count, 1)
                        process.kill.assert_called()
                    finally:
                        process.is_alive.return_value = False
                        self.assertIsNone(worker.close())


if __name__ == '__main__':
    unittest.main()
