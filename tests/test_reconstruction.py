from contextlib import ExitStack
from dataclasses import replace
from functools import partial
import io
import multiprocessing as mp
import os
import time
import types
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
import torch

from scripts.inpaint_experiment import LoadedModel, ExperimentError, run_request
from scripts.interaction import InteractionState
from scripts.cover import apply_cover
from scripts.operator_ui import OperatorControls, OperatorTiming, render_operator
from scripts.perception import FrameMetadata
from scripts.perception import adapt_result
from scripts.perception_worker import PerceptionResult
from scripts.reconstruction import (LamaEngine, ReconstructionConfig, ReconstructionController,
    ReconstructionRequest, ReconstructionResult, ReconstructionStatus, ReconstructionWorker,
    _validate_payload, render_snapshot)
from scripts.pose_diagnostic import main, run_diagnostic
from tests.test_operator_ui import scene
from tests.test_interaction import synthetic_pose_result
from tests.test_cover import rectangle
from tests.test_hug_evidence import observation


def request(identity=1, generation=1):
    frame = np.full((64, 80, 3), (10, 50, 100), dtype=np.uint8)
    mask = np.zeros((64, 80), bool)
    mask[20:40, 30:50] = True
    return ReconstructionRequest(identity, FrameMetadata(identity, float(identity), 80, 64),
        generation, (1, 2), "covering", frame, mask, time.monotonic())


def payload(req, config):
    scale = min(1, config.long_side / max(req.metadata.width, req.metadata.height))
    width, height = max(1, round(req.metadata.width * scale)), max(1, round(req.metadata.height * scale))
    source = req.frame.copy()
    prediction = source.copy()
    prediction[req.mask.astype(bool)] = 70
    padded = ((width + 7) // 8 * 8, (height + 7) // 8 * 8)
    transform = dict(source=(req.metadata.width, req.metadata.height), resized=(width, height), padded=padded,
        scale=(width / req.metadata.width, height / req.metadata.height), padding=(0, 0, padded[0] - width, padded[1] - height))
    region = cv2.resize(cv2.resize(req.mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST),
                        (req.metadata.width, req.metadata.height), interpolation=cv2.INTER_NEAREST).astype(bool) & req.mask.astype(bool)
    prediction[~region] = source[~region]
    provenance = {key: 'synthetic' for key in ('model', 'config_sha256', 'checkpoint_sha256', 'source_revision', 'torch', 'cuda', 'device', 'device_name', 'precision', 'numpy', 'opencv')}
    return source, prediction, req.metadata.width, req.metadata.height, 2.0, region, transform, provenance, 1.0, 1.0


def result_for(req, elapsed=10, error=None):
    values = payload(req, ReconstructionConfig())
    return ReconstructionResult(req, *values[:5], elapsed, error, *values[5:])


class SyntheticEngine:
    def __call__(self, req, config):
        return payload(req, config)


class FailingEngine:
    def __init__(self):
        raise RuntimeError("synthetic model load failure")


class InvalidEngine:
    def __call__(self, req, config):
        return np.zeros((1, 1)), np.zeros((1, 1)), 1, 1, 0


class ExitEngine:
    def __call__(self, req, config):
        os._exit(7)


class OutOfMemoryEngine:
    def __call__(self, req, config):
        raise torch.cuda.OutOfMemoryError('synthetic out-of-memory failure')


class EventEngine:
    def __init__(self, started, release):
        self.started, self.release = started, release

    def __call__(self, req, config):
        self.started.set()
        self.release.wait(20)
        return payload(req, config)


class WarmEngine:
    def __init__(self, loads, warms, fail):
        with loads.get_lock():
            loads.value += 1
        self.warms, self.fail = warms, fail

    def warmup(self, req, config):
        with self.warms.get_lock():
            self.warms.value += 1
        if self.fail.value:
            raise RuntimeError('synthetic warmup failure')

    def __call__(self, req, config):
        return payload(req, config)


def wait_result(worker, timeout=30):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = worker.poll()
        if result is not None:
            return result
        time.sleep(.01)
    raise AssertionError("Worker did not return a completion")


class ContractTest(unittest.TestCase):
    def test_request_owns_immutable_arrays_and_carries_identifiers(self):
        original = request()
        frame, mask = original.frame.copy(), original.mask.copy()
        value = replace(original, frame=frame, mask=mask)
        frame[:] = 0
        mask[:] = False
        self.assertTrue(value.mask.any())
        self.assertEqual(value.frame[0, 0].tolist(), [10, 50, 100])
        self.assertFalse(value.frame.flags.writeable)
        self.assertFalse(value.mask.flags.writeable)
        self.assertEqual(value.metadata.frame_id, 1)
        self.assertEqual(value.key[0], 0)
        self.assertEqual(value.key[-2:], (1, (1, 2)))

    def test_invalid_requests_config_and_payloads(self):
        good = request()
        for kwargs in ({"mask": np.zeros((64, 80))}, {"mask": np.ones((64, 80)) * 2},
                       {"frame": np.zeros((64, 80, 3))}, {"pair": (2, 1)},
                       {"request_id": 0}, {"coverage_status": "unavailable"}):
            with self.assertRaises(ValueError):
                replace(good, **kwargs)
        for kwargs in ({"timeout": 0}, {"timeout": float("nan")}, {"long_side": 7}):
            with self.assertRaises(ValueError):
                ReconstructionConfig(**kwargs)
        config = ReconstructionConfig()
        valid = payload(good, config)
        for invalid in ((valid[0], valid[1], 79, 64, *valid[4:]),
                        (valid[0], valid[1].astype(float), *valid[2:]),
                        (*valid[:4], float("nan"), *valid[5:])):
            with self.assertRaises(ValueError):
                _validate_payload(invalid, good, config)

    def test_adapter_color_mask_and_processing_alignment(self):
        req = request()
        def run(case, size, loaded, cv, np_module):
            self.assertEqual(case.image_rgb[0, 0].tolist(), [100, 50, 10])
            self.assertEqual(set(np.unique(case.mask_gray)), {0, 255})
            self.assertEqual(size, 320)
            return 3.5, types.SimpleNamespace(width=80, height=64, padded_width=80, padded_height=64, mask=case.mask_gray), case.image_rgb, case.image_rgb
        engine = LamaEngine.__new__(LamaEngine)
        engine.loaded, engine.case_type, engine.run_request = Mock(), __import__('scripts.inpaint_experiment', fromlist=['CaseInput']).CaseInput, run
        engine.provenance, engine.load_ms, engine.warmup_ms = {'model': 'test'}, 1, 1
        output = engine(req, ReconstructionConfig())
        np.testing.assert_array_equal(output[0], req.frame)
        np.testing.assert_array_equal(output[1], req.frame)
        self.assertEqual(output[2:5], (80, 64, 3.5))

    def test_nonfinite_and_wrong_prediction_shape_rejected_before_uint8(self):
        req = request()
        case = types.SimpleNamespace(image_rgb=req.frame, mask_gray=req.mask.astype(np.uint8) * 255)
        for generator in (lambda value: torch.full((1, 3, 64, 80), float("nan")),
                          lambda value: torch.zeros((1, 3, 64, 79))):
            loaded = LoadedModel(generator, torch, torch.device("cpu"))
            with patch.object(torch.cuda, "synchronize"), self.assertRaises(ExperimentError):
                run_request(case, 320, loaded, cv2, np)

    def test_asymmetric_restoration_and_lost_thin_mask(self):
        from scripts.inpaint_experiment import CaseInput, resize_and_pad
        frame = np.full((101, 173, 3), (3, 4, 5), np.uint8)
        mask = np.zeros((101, 173), np.uint8)
        mask[12:70, 51:120] = 1
        req = ReconstructionRequest(1, FrameMetadata(1, 1., 173, 101), 1, (1, 2), 'partial', frame, mask, time.monotonic())
        engine = LamaEngine.__new__(LamaEngine)
        engine.case_type, engine.loaded = CaseInput, Mock()
        engine.loaded.torch.cuda.max_memory_allocated.return_value = 100
        engine.loaded.torch.cuda.max_memory_reserved.return_value = 200
        engine.provenance, engine.load_ms, engine.warmup_ms = {'model': 'test'}, 1, 1
        def run(case, size, *args):
            prepared = resize_and_pad(case.image_rgb, case.mask_gray, size, cv2, np)
            if not prepared.mask.any():
                raise ValueError('empty at processing resolution')
            raw = np.full((prepared.height, prepared.width, 3), (30, 20, 10), np.uint8)
            return 1., prepared, raw, raw
        engine.run_request = run
        output = engine(req, ReconstructionConfig(long_side=80))
        self.assertEqual(output[6]['resized'], (80, 47))
        self.assertEqual(output[6]['padded'], (80, 48))
        self.assertEqual(output[1].shape, frame.shape)
        self.assertTrue(output[5].any())
        self.assertTrue(np.all(output[1][output[5]] == (10, 20, 30)))
        np.testing.assert_array_equal(output[1][~output[5]], frame[~output[5]])
        thin = np.zeros_like(mask); thin[1, 1] = 1
        with self.assertRaisesRegex(ValueError, 'empty'):
            engine(replace(req, mask=thin), ReconstructionConfig(long_side=80))

    def test_snapshot_preview_alignment_labels_and_operator_status(self):
        req = request()
        result = result_for(req)
        with patch.object(cv2, "putText", wraps=cv2.putText) as draw:
            image = render_snapshot(result)
        x = (image.shape[1] - 160) // 2
        np.testing.assert_array_equal(image[160:, x:x + 80], result.source)
        np.testing.assert_array_equal(image[160:, x + 80:x + 160], result.prediction)
        for call in draw.call_args_list:
            text, (tx, _), font, scale = call.args[1:5]
            self.assertLessEqual(tx + cv2.getTextSize(text, font, scale, 1)[0][0], image.shape[1])
        self.assertTrue(any("NOT LIVE REPLACEMENT" in call.args[1] for call in draw.call_args_list))
        frame, tracking, interaction, covered = scene()
        with patch.object(cv2, "putText", wraps=cv2.putText) as draw:
            render_operator(frame, tracking, interaction, covered, OperatorControls(), OperatorTiming(),
                            ReconstructionStatus("unavailable", "CUDA unavailable; press r to retry"))
        self.assertTrue(any("UNAVAILABLE" in call.args[1] for call in draw.call_args_list))
        self.assertFalse(any("not connected" in call.args[1] for call in draw.call_args_list))


class WorkerTest(unittest.TestCase):
    def worker(self, **kwargs):
        worker = ReconstructionWorker(**kwargs)
        self.addCleanup(worker.close)
        return worker

    def test_spawned_success_and_bounded_completion_slot(self):
        worker = self.worker(engine_factory=SyntheticEngine)
        first = request()
        worker.invalidate(first.key)
        self.assertTrue(worker.submit(first))
        result = wait_result(worker)
        self.assertIsNone(result.error)
        self.assertEqual(result.request.metadata, first.metadata)
        self.assertEqual((result.width, result.height), (80, 64))
        self.assertIsNone(worker.poll())
        worker.submit(request(2))
        for identity in (2, 3):
            if identity == 3:
                worker.submit(request(3))
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                with worker._condition:
                    done = worker._completion is not None and worker._completion.request.request_id == identity
                if done:
                    break
                time.sleep(.01)
            self.assertTrue(done)
        # No poll consumed request 2: the one completion slot now contains only request 3.
        self.assertEqual(worker.poll().request.request_id, 3)
        self.assertIsNone(worker.poll())
        self.assertIsNone(worker.close())

    def test_warmup_once_and_failed_warmup_restarts(self):
        ctx = mp.get_context('spawn')
        loads, warms, fail = ctx.Value('i', 0), ctx.Value('i', 0), ctx.Value('i', 0)
        worker = self.worker(engine_factory=partial(WarmEngine, loads, warms, fail))
        req = request(); worker.invalidate(req.key)
        for i in (1, 2):
            worker.submit(request(i)); self.assertIsNone(wait_result(worker).error)
        self.assertEqual((loads.value, warms.value), (1, 1))
        worker.close()
        fail.value = 1
        worker = self.worker(engine_factory=partial(WarmEngine, loads, warms, fail))
        worker.invalidate(req.key); worker.submit(req)
        self.assertIn('warmup failure', wait_result(worker).error)
        fail.value = 0; worker.reset(); worker.invalidate(req.key); worker.submit(request(3))
        self.assertIsNone(wait_result(worker).error)
        self.assertEqual((loads.value, warms.value), (3, 3))

    def test_reset_rejects_active_result_even_when_key_reused(self):
        ctx = mp.get_context('spawn'); started, release = ctx.Event(), ctx.Event()
        worker = self.worker(engine_factory=partial(EventEngine, started, release))
        req = request(); worker.invalidate(req.key); worker.submit(req)
        self.assertTrue(started.wait(10))
        worker.reset(); worker.invalidate(req.key); release.set()
        deadline = time.monotonic() + 5
        while worker._active is not None and time.monotonic() < deadline:
            time.sleep(.01)
        self.assertIsNone(worker.poll())

    def test_event_blocked_active_newest_pending_and_stale_success(self):
        ctx = mp.get_context("spawn")
        started, release = ctx.Event(), ctx.Event()
        worker = self.worker(engine_factory=partial(EventEngine, started, release))
        first = request()
        worker.invalidate(first.key)
        worker.submit(first)
        self.assertTrue(started.wait(10))
        second, third = request(2, 2), request(3, 3)
        worker.invalidate(second.key)
        worker.submit(second)
        worker.invalidate(third.key)
        worker.submit(third)
        # Main-thread polls/status reads remain available while real child inference is blocked.
        for _ in range(50):
            self.assertIsNone(worker.poll())
            self.assertEqual(worker.status.state, "queued")
        with worker._condition:
            self.assertEqual(worker._active.request_id, 1)
            self.assertEqual(worker._pending.request_id, 3)
        release.set()
        result = wait_result(worker)
        self.assertEqual(result.request.request_id, 3)
        self.assertIsNone(result.error)
        self.assertIsNone(worker.poll())

    def test_stale_error_does_not_poison_new_generation(self):
        # Use the real bridge but deterministic in-process factory failure result filtering.
        worker = self.worker(engine_factory=FailingEngine)
        first, next_request = request(), request(2, 2)
        worker.invalidate(first.key)
        worker.submit(first)
        worker.invalidate(next_request.key)
        worker.submit(next_request)
        result = wait_result(worker)
        self.assertEqual(result.request.key, next_request.key)
        self.assertIn("synthetic model load failure", result.error)
        self.assertNotEqual(first.key, worker._failed)

    def test_load_invalid_output_exit_latch_and_explicit_reset(self):
        for factory, text in ((FailingEngine, "model load failure"), (InvalidEngine, "dimensions"), (ExitEngine, "exited")):
            worker = self.worker(engine_factory=factory)
            req = request()
            worker.invalidate(req.key)
            worker.submit(req)
            result = wait_result(worker)
            self.assertIn(text, result.error)
            self.assertFalse(worker.submit(request(2)))
            self.assertEqual(worker.status.state, "unavailable")
            worker.reset()
            worker.invalidate(req.key)
            self.assertTrue(worker.submit(request(3)))
            self.assertIsNotNone(wait_result(worker).error)
            self.assertIsNone(worker.close())

    def test_timeout_and_shutdown_of_blocked_process(self):
        ctx = mp.get_context("spawn")
        started, release = ctx.Event(), ctx.Event()
        worker = self.worker(config=ReconstructionConfig(timeout=60),
                             engine_factory=partial(EventEngine, started, release))
        req = request()
        worker.invalidate(req.key)
        worker.submit(req)
        self.assertTrue(started.wait(30))
        worker.config = ReconstructionConfig(timeout=.05)
        self.assertIn("TimeoutError", wait_result(worker).error)
        worker.close()
        started, release = ctx.Event(), ctx.Event()
        worker = self.worker(engine_factory=partial(EventEngine, started, release))
        worker.invalidate(req.key)
        worker.submit(req)
        self.assertTrue(started.wait(10))
        before = time.monotonic()
        self.assertIsNone(worker.close())
        self.assertLess(time.monotonic() - before, 2.1)
        self.assertFalse(worker.submit(request(2)))
        self.assertEqual(worker.statistics['active'], 0)

    def test_oom_latches_across_scene_changes_until_explicit_retry(self):
        worker = self.worker(engine_factory=OutOfMemoryEngine)
        source = request()
        worker.invalidate(source.key)
        worker.submit(source)
        self.assertIn('OutOfMemoryError', wait_result(worker).error)
        changed = replace(request(2, 2), metadata=replace(source.metadata, scene_generation=1))
        worker.reset(retry=False)
        worker.invalidate(changed.key)
        self.assertFalse(worker.submit(changed))
        worker._factory = SyntheticEngine
        worker.reset()
        worker.invalidate(changed.key)
        self.assertTrue(worker.submit(changed))
        self.assertIsNone(wait_result(worker).error)

    def test_process_start_failure_returns_error_and_can_retry(self):
        worker = self.worker(engine_factory=SyntheticEngine)
        source = request()
        worker.invalidate(source.key)
        with patch('multiprocessing.context.SpawnProcess.start', side_effect=OSError('synthetic start failure')):
            worker.submit(source)
            self.assertIn('synthetic start failure', wait_result(worker).error)
        worker.reset()
        worker.invalidate(source.key)
        worker.submit(request(2))
        self.assertIsNone(wait_result(worker).error)


class ControllerTest(unittest.TestCase):
    def setUp(self):
        self.worker = Mock()
        self.worker.poll.return_value = None
        self.worker.submit.return_value = True
        self.worker.status = ReconstructionStatus("running", "Worker running")
        self.controller = ReconstructionController(self.worker)
        self.frame, self.tracking, self.interaction, self.cover = scene()

    def update(self, tracking=None, interaction=None, cover=None):
        return self.controller.update(self.frame, tracking or self.tracking,
                                      interaction or self.interaction, cover or self.cover)

    def completion(self, error=None):
        req = self.worker.submit.call_args.args[0]
        return result_for(req, 15, error)

    def test_blended_outline_can_request_reconstruction_and_remains_partial(self):
        blended = replace(self.interaction, identity_trusted=False, blended_index=0)
        partial = replace(self.cover, status="partial")
        self.update(interaction=blended, cover=partial)
        self.worker.submit.assert_called_once()
        self.assertTrue(self.controller.fallback.any())
        self.assertIn("PARTIAL", self.controller.status.display)

    def test_short_estimated_cover_can_request_reconstruction_without_trusted_identity(self):
        missing = replace(self.interaction, identity_trusted=False)
        estimated = replace(self.cover, status="partial", estimated=True)
        self.update(interaction=missing, cover=estimated)
        self.worker.submit.assert_called_once()
        self.assertTrue(self.controller.fallback.any())

    def test_cache_movement_growth_ownership_and_reset(self):
        self.update()
        first = self.completion()
        area = first.generated_mask.copy()
        ys, xs = np.where(area)
        split = (xs.min() + xs.max()) // 2
        area[:, split:] = False
        pixels = np.full_like(first.prediction, 211)
        first = replace(first, prediction=pixels, generated_mask=area)
        self.worker.poll.return_value = first
        self.update()
        np.testing.assert_array_equal(self.controller.valid, area)
        pixels[:] = 19
        self.assertTrue(np.all(self.controller.pixels[area] == 211))

        target = np.zeros_like(area)
        target[ys.min():ys.max() + 1, split - 2:xs.max() + 6] = True
        current = np.full_like(self.frame, 37)
        covered_frame = current.copy()
        covered_frame[target] = 0
        moved = replace(self.cover, frame=covered_frame, target_mask=target, alpha=target.astype(np.float32))
        self.frame = current
        self.worker.poll.return_value = None
        self.update(cover=moved)
        np.testing.assert_array_equal(self.controller.replacement, target & area)
        np.testing.assert_array_equal(self.controller.fallback, target & ~area)
        output = self.controller.covered.frame
        self.assertTrue(np.all(output[target & area] == 211))
        self.assertTrue(np.all(output[target & ~area] == 0))
        np.testing.assert_array_equal(output[~target], current[~target])

        interaction = replace(self.interaction, interaction_generation=self.interaction.interaction_generation + 1)
        moved = replace(moved, interaction_generation=interaction.interaction_generation)
        self.update(interaction=interaction, cover=moved)
        second = self.completion()
        region = second.generated_mask.copy()
        second = replace(second, prediction=np.full_like(current, 99), generated_mask=region)
        self.worker.poll.return_value = second
        self.update(interaction=interaction, cover=moved)
        np.testing.assert_array_equal(self.controller.valid, area | region)
        self.assertTrue(np.all(self.controller.pixels[area] == 211))
        self.assertTrue(np.all(self.controller.pixels[region & ~area] == 99))
        self.update(interaction=interaction, cover=moved)
        self.assertTrue(np.all(self.controller.pixels[area] == 211))
        self.controller.reset()
        self.update(interaction=interaction, cover=moved)
        self.assertFalse(self.controller.valid.any())
        self.assertFalse(self.controller.replacement.any())

    def test_cache_rejects_invalid_and_suppresses_unsafe_targets(self):
        self.update()
        good = self.completion()
        self.worker.poll.return_value = good
        self.update()
        before_pixels, before_valid = self.controller.pixels.copy(), self.controller.valid.copy()
        for bad in (replace(good, prediction=good.prediction.astype(np.float32)),
                    replace(good, generated_mask=good.generated_mask.astype(np.uint8)),
                    replace(good, generated_mask=good.generated_mask[:-1]),
                    replace(good, width=1)):
            with self.assertRaises(ValueError):
                self.controller._admit(bad)
            np.testing.assert_array_equal(self.controller.pixels, before_pixels)
            np.testing.assert_array_equal(self.controller.valid, before_valid)
        with self.assertRaises(ValueError):
            self.controller._admit(replace(good, error="synthetic failure"))
        np.testing.assert_array_equal(self.controller.valid, before_valid)
        with self.assertRaises(ValueError):
            self.controller._admit(replace(good, request=replace(good.request,
                metadata=replace(good.request.metadata, scene_generation=2))))
        np.testing.assert_array_equal(self.controller.valid, before_valid)
        self.worker.poll.return_value = None
        self.update(interaction=replace(self.interaction, identity_trusted=False))
        self.assertFalse(self.controller.replacement.any())
        self.assertFalse(self.controller.fallback.any())
        np.testing.assert_array_equal(self.controller.covered.frame, self.frame)
        empty = replace(self.cover, target_mask=np.zeros_like(self.cover.target_mask), status="unavailable")
        self.update(cover=empty)
        self.assertFalse(self.controller.replacement.any())
        self.assertFalse(self.controller.fallback.any())
        metadata = replace(self.tracking.metadata, scene_generation=1)
        self.update(replace(self.tracking, metadata=metadata), replace(self.interaction, metadata=metadata),
                    replace(self.cover, metadata=metadata))
        self.assertFalse(self.controller.valid.any())

    def test_malformed_issued_results_leave_cache_unchanged(self):
        for field in ("prediction", "generated_mask", "width", "outside_mask"):
            with self.subTest(field=field):
                self.setUp()
                self.update()
                good = self.completion()
                changes = dict(prediction=good.prediction.astype(np.float32))
                if field == "generated_mask":
                    changes = dict(generated_mask=good.generated_mask.astype(np.uint8))
                elif field == "width":
                    changes = dict(width=1)
                elif field == "outside_mask":
                    changes = dict(generated_mask=np.ones_like(good.generated_mask))
                self.worker.poll.return_value = replace(good, **changes)
                self.update()
                self.assertEqual(self.controller.status.state, "unavailable")
                self.assertFalse(self.controller.valid.any())
                self.assertFalse(self.controller.pixels.any())
                np.testing.assert_array_equal(self.controller.covered.frame, self.cover.frame)

    def test_cache_survives_mode_off_but_scene_and_size_changes_clear_it(self):
        self.update()
        self.worker.poll.return_value = self.completion()
        self.update()
        valid = self.controller.valid.copy()
        self.worker.poll.return_value = None
        self.update(interaction=replace(self.interaction, state=InteractionState.DISABLED))
        np.testing.assert_array_equal(self.controller.valid, valid)
        np.testing.assert_array_equal(self.controller.covered.frame, self.frame)
        self.update()
        np.testing.assert_array_equal(self.controller.replacement, (self.cover.alpha > 0) & valid)
        for width, height, generation in ((80, 64, 1), (96, 72, 1)):
            metadata = replace(self.tracking.metadata, width=width, height=height, scene_generation=generation)
            self.frame = np.full((height, width, 3), 31, np.uint8)
            cover = replace(self.cover, metadata=metadata, frame=self.frame.copy(),
                            target_mask=np.zeros((height, width), bool), alpha=np.zeros((height, width), np.float32))
            self.update(replace(self.tracking, metadata=metadata),
                        replace(self.interaction, metadata=metadata), cover)
            self.assertEqual(self.controller.valid.shape, (height, width))
            self.assertFalse(self.controller.valid.any())

    def test_pending_same_mask_uses_newest_original_frame(self):
        self.update()
        first = self.worker.submit.call_args.args[0]
        moved = replace(self.cover, target_mask=np.roll(self.cover.target_mask, 5, axis=1),
                        alpha=np.roll(self.cover.alpha, 5, axis=1), frame=np.roll(self.cover.frame, 5, axis=1))
        self.update(cover=moved)
        pending = self.controller.pending
        self.assertIsNotNone(pending)
        metadata = replace(self.tracking.metadata, frame_id=2, timestamp=self.tracking.metadata.timestamp + .05)
        self.frame = np.full_like(self.frame, 123)
        self.update(replace(self.tracking, metadata=metadata),
                    replace(self.interaction, metadata=metadata), replace(moved, metadata=metadata))
        self.assertEqual(self.controller.pending.metadata, metadata)
        np.testing.assert_array_equal(self.controller.pending.frame, self.frame)
        self.worker.submit.assert_called_once()
        self.worker.poll.return_value = result_for(first)
        self.update(replace(self.tracking, metadata=metadata),
                    replace(self.interaction, metadata=metadata), replace(moved, metadata=metadata))
        submitted = self.worker.submit.call_args.args[0]
        self.assertEqual(submitted.metadata, metadata)
        np.testing.assert_array_equal(submitted.frame, self.frame)

    def test_cached_pixels_do_not_replace_protected_bystander(self):
        self.update()
        self.worker.poll.return_value = self.completion()
        self.update()
        bystander = replace(observation(3), mask=rectangle())
        tracking = replace(self.tracking, observations=(*self.tracking.observations, bystander))
        cover = apply_cover(self.frame, tracking.metadata, tracking, self.interaction)
        self.worker.poll.return_value = None
        self.update(tracking=tracking, cover=cover)
        protected = bystander.mask.astype(bool)
        self.assertTrue(np.any(protected & self.controller.valid))
        self.assertFalse(np.any(protected & self.controller.replacement))
        np.testing.assert_array_equal(self.controller.covered.frame[protected], self.frame[protected])

    def test_deferred_partial_one_request_and_result_acceptance(self):
        empty = replace(self.cover, target_mask=np.zeros_like(self.cover.target_mask), status="unavailable")
        self.update(cover=empty)
        self.assertEqual(self.controller.status.state, "waiting-for-mask")
        self.worker.submit.assert_not_called()
        self.update(cover=replace(self.cover, status="partial"))
        req = self.worker.submit.call_args.args[0]
        self.assertEqual(req.coverage_status, "partial")
        self.update()
        self.worker.submit.assert_called_once()
        completion = self.completion()
        self.worker.poll.return_value = completion
        self.assertIs(self.update(), completion)
        self.assertIn(self.controller.status.state, ("ready", "unavailable"))
        np.testing.assert_array_equal(self.frame, req.frame)
        self.assertFalse(np.array_equal(self.frame, self.cover.frame))
        np.testing.assert_array_equal(req.mask, self.cover.alpha > 0)

    def test_stale_success_and_error_after_all_invalidations(self):
        for error in (None, "late failure"):
            for change in ("off", "reset", "sensitivity", "scene", "dimensions", "interaction", "pair", "uncertain"):
                self.setUp()
                self.update()
                completion = self.completion(error)
                tracking, interaction, cover = self.tracking, self.interaction, self.cover
                if change == "off":
                    interaction = replace(interaction, state=InteractionState.DISABLED)
                elif change == "uncertain":
                    interaction = replace(interaction, identity_trusted=False)
                elif change in ("reset", "sensitivity", "interaction"):
                    interaction = replace(interaction, interaction_generation=99)
                    if change == "reset":
                        self.controller.reset()
                elif change == "pair":
                    interaction = replace(interaction, active_pair=(1, 3))
                else:
                    metadata = replace(tracking.metadata, **({"scene_generation": 1} if change == "scene" else {"width": 320}))
                    tracking, interaction, cover = replace(tracking, metadata=metadata), replace(interaction, metadata=metadata), replace(cover, metadata=metadata)
                    if change == "dimensions":
                        self.frame = self.frame[:, :320].copy()
                        cover = replace(cover, frame=self.frame.copy(), target_mask=cover.target_mask[:, :320], alpha=cover.alpha[:, :320])
                self.worker.poll.return_value = completion
                self.assertIsNone(self.update(tracking, interaction, cover), change)
                self.assertNotEqual(self.controller.status.state, "snapshot-ready", change)

    def test_uncertainty_invalidates_work_before_reissuing(self):
        self.update()
        self.update(interaction=replace(self.interaction, identity_trusted=False))
        self.update()
        self.assertEqual(self.worker.submit.call_count, 2)

    def test_movement_replaces_pending_and_accepts_active(self):
        self.update()
        first = self.worker.submit.call_args.args[0]
        for offset in (20, 40):
            mask = np.roll(self.cover.target_mask, offset, axis=1)
            moved = replace(self.cover, target_mask=mask, alpha=mask.astype(np.float32),
                            frame=np.where(mask[..., None], 0, self.frame).astype(np.uint8))
            self.update(cover=moved)
        newest = self.controller.pending
        self.assertIsNotNone(newest)
        self.worker.submit.assert_called_once()
        np.testing.assert_array_equal(newest.frame, self.frame)
        self.worker.poll.return_value = result_for(first)
        self.update(cover=moved)
        self.assertTrue(self.controller.valid.any())
        self.assertEqual(self.worker.submit.call_count, 2)
        self.assertNotEqual(self.controller.active.request_id, first.request_id)

    def test_full_coverage_status_and_loss(self):
        self.update()
        self.controller.valid[:] = True
        self.worker.poll.return_value = None
        self.update()
        self.assertEqual(self.controller.status.display, "PEACE RESTORED")
        self.controller.valid[self.cover.target_mask] = False
        self.update()
        self.assertNotEqual(self.controller.status.display, "PEACE RESTORED")
        self.controller.valid[:] = True
        self.update(cover=replace(self.cover, status="partial"))
        self.assertEqual(self.controller.status.display, "PARTIAL COVERAGE")

    def test_valid_feather_blends_cached_pixels_with_current_source(self):
        self.update()
        req = self.worker.submit.call_args.args[0]
        np.testing.assert_array_equal(req.mask, self.cover.alpha > 0)
        self.controller.valid[:] = True
        self.controller.pixels[:] = 211
        self.update()
        core = self.cover.target_mask
        band = (self.cover.alpha > 0) & ~core
        self.assertTrue(band.any())
        output = self.controller.covered.frame
        self.assertTrue(np.all(output[core] == 211))
        expected = np.rint(self.frame[band] * (1 - self.cover.alpha[band, None])
                           + 211 * self.cover.alpha[band, None]).astype(np.uint8)
        np.testing.assert_array_equal(output[band], expected)
        np.testing.assert_array_equal(output[self.cover.alpha == 0], self.frame[self.cover.alpha == 0])
        self.assertEqual(self.controller.status.display, 'PEACE RESTORED')
        self.controller.valid[band] = False
        self.update()
        np.testing.assert_array_equal(self.controller.covered.frame[band], self.cover.frame[band])
        self.assertNotEqual(self.controller.status.display, 'PEACE RESTORED')

    def test_invalid_alpha_rejected_before_cache_changes(self):
        self.update()
        before = self.controller.valid.copy()
        for value in (np.nan, np.inf, -1.0, 1.1, 0.5):
            with self.subTest(value=value):
                alpha = self.cover.alpha.copy()
                alpha[self.cover.target_mask] = value
                with self.assertRaises(ValueError):
                    self.update(cover=replace(self.cover, alpha=alpha))
                np.testing.assert_array_equal(self.controller.valid, before)

    def test_lighting_and_moving_background_need_explicit_cache_reset(self):
        self.update()
        self.controller.valid[:] = True
        self.controller.pixels[:] = 70
        changed = np.full_like(self.frame, 180)
        changed[:20, :20] = (20, 80, 220)
        current = apply_cover(changed, self.tracking.metadata, self.tracking, self.interaction)
        self.controller.update(changed, self.tracking, self.interaction, current)
        outside = current.alpha == 0
        np.testing.assert_array_equal(self.controller.covered.frame[outside], changed[outside])
        self.assertTrue(np.all(self.controller.covered.frame[current.target_mask] == 70))
        self.controller.reset(retry=False)
        self.controller.update(changed, self.tracking, self.interaction, current)
        self.assertFalse(self.controller.valid.any())
        self.assertTrue(np.all(self.controller.covered.frame[current.target_mask] == 0))
        np.testing.assert_array_equal(self.controller.covered.frame[outside], changed[outside])

    def test_thin_unsupported_need_does_not_retry(self):
        mask = np.zeros_like(self.cover.target_mask)
        mask[1, 1] = True
        thin = replace(self.cover, target_mask=mask, alpha=mask.astype(np.float32))
        self.update(cover=thin)
        self.update(cover=thin)
        self.worker.submit.assert_not_called()
        self.assertEqual(self.controller.status.display, "RECONSTRUCTION UNAVAILABLE")

    def test_pending_satisfied_by_active_completion_is_skipped(self):
        self.update()
        first = self.worker.submit.call_args.args[0]
        moved = replace(self.cover, target_mask=np.roll(self.cover.target_mask, 5, axis=1),
                        alpha=np.roll(self.cover.alpha, 5, axis=1), frame=np.roll(self.cover.frame, 5, axis=1))
        self.update(cover=moved)
        self.assertIsNotNone(self.controller.pending)
        # Model a cache extension by other valid work before the active result is consumed.
        self.controller.valid[(moved.alpha > 0) & ~first.mask] = True
        self.worker.poll.return_value = result_for(first)
        self.update(cover=moved)
        self.worker.submit.assert_called_once()
        self.assertIsNone(self.controller.pending)

    def test_failure_and_empty_mask_never_report_restored(self):
        self.update()
        self.worker.poll.return_value = self.completion("CUDA unavailable")
        self.update()
        self.assertEqual(self.controller.status.display, "RECONSTRUCTION UNAVAILABLE")
        empty = replace(self.cover, status="unavailable", target_mask=np.zeros_like(self.cover.target_mask))
        self.update(cover=empty)
        self.assertNotEqual(self.controller.status.display, "PEACE RESTORED")

    def test_error_retained_until_reset_fresh_confirmation_and_bad_metadata(self):
        self.update()
        self.worker.poll.return_value = self.completion("CUDA unavailable")
        self.update()
        self.assertEqual(self.controller.status.state, "unavailable")
        self.update()
        self.worker.submit.assert_called_once()
        self.controller.reset()
        self.worker.poll.return_value = None
        self.update(interaction=replace(self.interaction, interaction_generation=4),
                    cover=replace(self.cover, interaction_generation=4))
        self.assertEqual(self.worker.submit.call_count, 2)
        with self.assertRaises(ValueError):
            self.update(interaction=replace(self.interaction, metadata=replace(self.tracking.metadata, frame_id=2)))


class ImmediatePerception:
    """Deterministic worker boundary for diagnostic composition tests."""

    def __init__(self, model):
        self.model = model
        self.pending = None
        self.error = None
        self.replaced = self.discarded = 0

    def submit(self, request):
        self.pending = request
        return True

    def poll(self):
        request, self.pending = self.pending, None
        result = self.model.detect_for_video(None, request.read_ns // 1_000_000)
        return PerceptionResult(request, adapt_result(request.metadata, result), 1.0, request.read_ns)

    def invalidate(self, **kwargs):
        self.pending = None

    def close(self):
        self.model.close()


class DiagnosticTest(unittest.TestCase):
    def test_inspector_opens_once_updates_and_stays_closed_until_reopened(self):
        with ExitStack() as stack:
            model, capture, controller = Mock(), Mock(), Mock()
            model.detect_for_video.return_value = types.SimpleNamespace(pose_landmarks=[], segmentation_masks=[])
            capture.read.return_value = (True, np.full((480, 640, 3), 123, np.uint8))
            controller.worker.close.return_value = None
            controller.status = ReconstructionStatus("running", "test")
            counter_result = iter(range(1, 30))
            def update(frame, tracking, interaction, covered):
                controller.covered = covered
                number = next(counter_result)
                req = types.SimpleNamespace(request_id=number, metadata=tracking.metadata, interaction_generation=0)
                return types.SimpleNamespace(request=req, error=None, elapsed_ms=1., adapter_ms=1.)
            controller.update.side_effect = update
            stack.enter_context(patch("scripts.pose_diagnostic.ReconstructionController", return_value=controller))
            stack.enter_context(patch("scripts.pose_diagnostic.PerceptionWorker", return_value=ImmediatePerception(model)))
            for name, value in (("_sha256", "checksum"), ("_open_camera", capture)):
                stack.enter_context(patch("scripts.pose_diagnostic." + name, return_value=value))
            stack.enter_context(patch("scripts.pose_diagnostic.MODEL_PATHS", {"full": Mock()}))
            windows = stack.enter_context(patch.object(cv2, "namedWindow"))
            for name in ("destroyWindow", "createTrackbar", "imshow"):
                stack.enter_context(patch.object(cv2, name))
            rendered = stack.enter_context(patch("scripts.pose_diagnostic.render_snapshot", return_value=np.zeros((4, 4, 3), np.uint8)))
            keys = iter([-1, ord("i"), -1, -1, -1, ord("i"), -1, ord("q")])
            step = [0]
            def wait(_):
                step[0] += 1
                return next(keys)
            stack.enter_context(patch.object(cv2, "waitKey", side_effect=wait))
            stack.enter_context(patch.object(cv2, "getWindowProperty", side_effect=lambda name, prop: 0 if "snapshot" in name and step[0] == 4 else 1))
            stack.enter_context(patch("sys.stdout", new_callable=io.StringIO))
            ticks = iter(range(10000))
            clock = lambda: 1_000_000_000 + next(ticks) * 1_000_000
            mp_stub = types.SimpleNamespace(Image=lambda **kw: kw, ImageFormat=types.SimpleNamespace(SRGB="rgb"))
            self.assertEqual(run_diagnostic(0, "full", False, cv2, mp_stub, np, clock_ns=clock, reconstruct=True), 0)
            self.assertEqual(sum("snapshot" in call.args[0] for call in windows.call_args_list), 2)
            # Two updates before dismissal and two only after the explicit reopen.
            self.assertEqual(rendered.call_count, 4)

    def test_open_inspector_is_reused_when_results_end_between_interactions(self):
        with ExitStack() as stack:
            model, capture, controller = Mock(), Mock(), Mock()
            model.detect_for_video.return_value = types.SimpleNamespace(pose_landmarks=[], segmentation_masks=[])
            capture.read.return_value = (True, np.full((480, 640, 3), 123, np.uint8))
            controller.worker.close.return_value = None
            controller.status = ReconstructionStatus("running", "test")
            ids = iter([None, 1, 1, None, None, 2, 2, None])  # two interactions, results cleared between
            def update(frame, tracking, interaction, covered):
                controller.covered = covered
                number = next(ids)
                if number is None:
                    return None
                req = types.SimpleNamespace(request_id=number, metadata=tracking.metadata, interaction_generation=number)
                return types.SimpleNamespace(request=req, error=None, elapsed_ms=1., adapter_ms=1.)
            controller.update.side_effect = update
            stack.enter_context(patch("scripts.pose_diagnostic.ReconstructionController", return_value=controller))
            stack.enter_context(patch("scripts.pose_diagnostic.PerceptionWorker", return_value=ImmediatePerception(model)))
            for name, value in (("_sha256", "checksum"), ("_open_camera", capture)):
                stack.enter_context(patch("scripts.pose_diagnostic." + name, return_value=value))
            stack.enter_context(patch("scripts.pose_diagnostic.MODEL_PATHS", {"full": Mock()}))
            windows = stack.enter_context(patch.object(cv2, "namedWindow"))
            destroyed = stack.enter_context(patch.object(cv2, "destroyWindow"))
            for name in ("createTrackbar", "imshow"):
                stack.enter_context(patch.object(cv2, name))
            rendered = stack.enter_context(patch("scripts.pose_diagnostic.render_snapshot", return_value=np.zeros((4, 4, 3), np.uint8)))
            stack.enter_context(patch.object(cv2, "waitKey", side_effect=iter([ord("i")] + [-1] * 6 + [ord("q")])))
            stack.enter_context(patch.object(cv2, "getWindowProperty", return_value=1))
            stack.enter_context(patch("sys.stdout", new_callable=io.StringIO))
            ticks = iter(range(10000))
            clock = lambda: 1_000_000_000 + next(ticks) * 1_000_000
            mp_stub = types.SimpleNamespace(Image=lambda **kw: kw, ImageFormat=types.SimpleNamespace(SRGB="rgb"))
            self.assertEqual(run_diagnostic(0, "full", False, cv2, mp_stub, np, clock_ns=clock, reconstruct=True), 0)
            self.assertEqual(sum("snapshot" in call.args[0] for call in windows.call_args_list), 1)
            # At most the final exit cleanup closes it; never between the two interactions.
            self.assertLessEqual(sum("snapshot" in call.args[0] for call in destroyed.call_args_list), 1)
            self.assertEqual(rendered.call_count, 2)  # once per distinct result, none while empty

    def test_cli_enables_reconstruction_without_saving(self):
        with patch.dict("sys.modules", {"mediapipe": Mock()}), patch(
                "scripts.pose_diagnostic.run_diagnostic", return_value=0) as runner:
            self.assertEqual(main(["--reconstruct"]), 0)
        self.assertTrue(runner.call_args.kwargs["reconstruct"])
        self.assertFalse(runner.call_args.args[2])

    def test_stale_perception_is_discarded_before_tracking(self):
        with ExitStack() as stack:
            worker, model, capture = Mock(), Mock(), Mock()
            model.detect_for_video.return_value = types.SimpleNamespace(pose_landmarks=[], segmentation_masks=[])
            worker.close.return_value = None
            controller = ReconstructionController(worker)
            stack.enter_context(patch("scripts.pose_diagnostic.ReconstructionController", return_value=controller))
            perception = ImmediatePerception(model)
            stack.enter_context(patch("scripts.pose_diagnostic.PerceptionWorker", return_value=perception))
            tracker = stack.enter_context(patch("scripts.pose_diagnostic.ParticipantTracker")).return_value
            capture.read.return_value = (True, np.full((64, 80, 3), 123, np.uint8))
            for name, value in (("_sha256", "checksum"), ("_make_landmarker", model), ("_open_camera", capture)):
                stack.enter_context(patch("scripts.pose_diagnostic." + name, return_value=value))
            stack.enter_context(patch("scripts.pose_diagnostic.MODEL_PATHS", {"full": Mock()}))
            for name in ("namedWindow", "destroyWindow", "createTrackbar"):
                stack.enter_context(patch.object(cv2, name))
            shown = stack.enter_context(patch.object(cv2, "imshow"))
            stack.enter_context(patch.object(cv2, "waitKey", return_value=ord("q")))
            stack.enter_context(patch.object(cv2, "getWindowProperty", return_value=1))
            stack.enter_context(patch("sys.stdout", new_callable=io.StringIO))
            counter = iter(range(100))
            clock = lambda: next(counter) * 1_100_000_000
            mp_stub = types.SimpleNamespace(Image=lambda **kw: kw, ImageFormat=types.SimpleNamespace(SRGB="rgb"))
            self.assertEqual(run_diagnostic(0, "full", False, cv2, mp_stub, np, clock_ns=clock, reconstruct=True), 0)
            tracker.update.assert_not_called()
            worker.invalidate.assert_called_once()
            self.assertEqual(shown.call_args.args[1].shape, (204, 1100, 3))
            worker.close.assert_called_once()

    def test_mocked_pipeline_preview_dismissal_invalidation_and_cleanup(self):
        with ExitStack() as stack:
            worker = Mock()
            worker.poll.return_value = None
            worker.submit.return_value = True
            worker.status = ReconstructionStatus("running", "Synthetic inference blocked")
            worker.close.return_value = None
            controller = ReconstructionController(worker)
            stack.enter_context(patch("scripts.pose_diagnostic.ReconstructionController", return_value=controller))
            model, capture = Mock(), Mock()
            stack.enter_context(patch("scripts.pose_diagnostic.PerceptionWorker", return_value=ImmediatePerception(model)))
            pose = synthetic_pose_result()
            pose.segmentation_masks = [rectangle(150, width=80), rectangle(225, width=80)]  # touching
            model.detect_for_video.return_value = pose
            capture.read.return_value = (True, np.full((480, 640, 3), 123, np.uint8))
            for name, value in (("_sha256", "checksum"), ("_make_landmarker", model), ("_open_camera", capture)):
                stack.enter_context(patch("scripts.pose_diagnostic." + name, return_value=value))
            stack.enter_context(patch("scripts.pose_diagnostic.MODEL_PATHS", {"full": Mock()}))
            windows = stack.enter_context(patch.object(cv2, "namedWindow"))
            stack.enter_context(patch.object(cv2, "destroyWindow"))
            shown = stack.enter_context(patch.object(cv2, "imshow"))
            rendered = stack.enter_context(patch("scripts.pose_diagnostic.render_operator", wraps=render_operator))
            snapshot_render = stack.enter_context(patch("scripts.pose_diagnostic.render_snapshot", wraps=render_snapshot))
            stack.enter_context(patch.object(cv2, "createTrackbar"))
            stack.enter_context(patch.object(cv2, "setTrackbarPos"))
            stack.enter_context(patch("sys.stdout", new_callable=io.StringIO))
            keys = iter([-1] * 24 + [ord("r"), -1, ord("q")])
            frames = [0]
            def wait(_delay):
                frames[0] += 1
                # Simulate a completed result after multiple UI updates while inference was blocked.
                if frames[0] == 23:
                    req = worker.submit.call_args.args[0]
                    worker.poll.return_value = result_for(req, 30)
                return next(keys)
            stack.enter_context(patch.object(cv2, "waitKey", side_effect=wait))
            stack.enter_context(patch.object(cv2, "getWindowProperty", side_effect=lambda name, prop: -1 if "snapshot" in name else 1))
            counter = iter(range(10000))
            clock = lambda: 1_000_000_000 + next(counter) * 25_000_000
            mp_stub = types.SimpleNamespace(Image=lambda **kw: kw, ImageFormat=types.SimpleNamespace(SRGB="rgb"))
            capture_hook, processed_hook, key_hook = Mock(), Mock(), Mock()
            self.assertEqual(run_diagnostic(0, "full", False, cv2, mp_stub, np, clock_ns=clock, reconstruct=True,
                on_capture=capture_hook, on_processed=processed_hook, on_key=key_hook), 0)
            self.assertEqual(capture.read.call_count, 27)
            self.assertEqual(capture_hook.call_count, 27)
            self.assertEqual(processed_hook.call_count, 27)
            self.assertEqual(key_hook.call_count, 27)
            for call in processed_hook.call_args_list:
                frame, comparison, tracking, interaction, owner, submitted, controls = call.args
                self.assertEqual(tracking.metadata, interaction.metadata)
                self.assertEqual(frame.shape[:2], (tracking.metadata.height, tracking.metadata.width))
            self.assertEqual(worker.submit.call_count, 1)
            self.assertEqual(sum("snapshot" in call.args[0] for call in windows.call_args_list), 0)
            snapshot_render.assert_not_called()
            self.assertEqual(sum("operator" in call.args[0] for call in shown.call_args_list), 27)
            self.assertTrue(any(np.any(call.args[3].frame == 70) for call in rendered.call_args_list))
            self.assertFalse(controller.valid.any())
            worker.reset.assert_called_once()
            worker.close.assert_called_once()
            capture.release.assert_called_once()
            model.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
