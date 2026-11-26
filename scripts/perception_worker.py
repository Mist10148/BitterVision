"""Bounded source-aligned perception in one spawned MediaPipe process."""

from copy import copy
from dataclasses import dataclass
from functools import partial
import math
import multiprocessing as mp
import queue
import threading
import time

import numpy as np

try:
    from .perception import FrameMetadata, PerceptionFrame, adapt_result
    from .worker_lifecycle import process_exited, stop_process, close_channels
except ImportError:
    from perception import FrameMetadata, PerceptionFrame, adapt_result
    from worker_lifecycle import process_exited, stop_process, close_channels


@dataclass(frozen=True)
class PerceptionRequest:
    metadata: FrameMetadata
    read_ns: int
    frame: np.ndarray
    reset_token: int = 0

    def __post_init__(self):
        m = self.metadata
        if (type(self.reset_token) is not int or self.reset_token < 0
                or type(self.read_ns) is not int or self.read_ns / 1e9 != m.timestamp
                or not isinstance(self.frame, np.ndarray) or self.frame.dtype != np.uint8
                or self.frame.shape != (m.height, m.width, 3)):
            raise ValueError("Perception request must own an aligned uint8 BGR source")
        source = self.frame.copy()
        source.setflags(write=False)
        object.__setattr__(self, "frame", source)


@dataclass(frozen=True)
class PerceptionResult:
    request: PerceptionRequest
    perception: PerceptionFrame | None
    inference_ms: float
    completed_ns: int
    error: str | None = None
    primary_ms: float | None = None
    second_ms: float | None = None


class PoseEngine:
    def __init__(self, model_path):
        import cv2
        import mediapipe
        try:
            from .pose_diagnostic import _make_landmarker
            from .partner_recovery import PartnerRecovery
        except ImportError:
            from pose_diagnostic import _make_landmarker
            from partner_recovery import PartnerRecovery
        self.cv2, self.mp = cv2, mediapipe
        self.model = _make_landmarker(mediapipe, model_path)
        self.recovery = PartnerRecovery()
        self.recovery_token = 0
        self.previous_ms = None

    def __call__(self, request):
        if request.reset_token != self.recovery_token:
            self.recovery = type(self.recovery)()
            self.recovery_token = request.reset_token
        rgb = np.ascontiguousarray(self.cv2.cvtColor(request.frame, self.cv2.COLOR_BGR2RGB))
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        timestamp_ms = request.read_ns // 1_000_000
        if self.previous_ms is not None:
            timestamp_ms = max(timestamp_ms, self.previous_ms + 1)
        self.previous_ms = timestamp_ms
        started = time.perf_counter_ns()
        # The hint selects a current-frame detector crop; it never supplies a held pose.
        def recover(primary, detector):
            attempted, recovered = self.recovery.recover(
                primary, request.frame, request.metadata, detector, self.mp)
            return attempted, recovered, self.recovery.last_detector_ms
        result = self.model.detect_for_video(image, timestamp_ms, recovery=recover)
        elapsed_ms = (time.perf_counter_ns() - started) / 1e6
        perception = adapt_result(request.metadata, result, request.frame)
        self.recovery.observe(perception, allow_anchor=not getattr(self.model, 'last_guided', False))
        return (perception, elapsed_ms, time.perf_counter_ns(),
                (getattr(self.model, 'last_primary_ms', None), getattr(self.model, 'last_second_ms', None)))

    def close(self):
        self.model.close()


def _child(requests, responses, factory):
    engine = None
    try:
        engine = factory()
        while True:
            request = requests.get()
            if request is None:
                break
            responses.put((engine(request), None))
    except Exception as exc:
        responses.put((None, f"{type(exc).__name__}: {exc}"))
    finally:
        if engine is not None and hasattr(engine, "close"):
            engine.close()


class PerceptionWorker:
    """One active source, one newest pending source, and one completion."""

    def __init__(self, model_path=None, *, timeout=120.0, engine_factory=None):
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Perception timeout must be finite and positive")
        self.timeout = timeout
        self._factory = engine_factory or partial(PoseEngine, model_path)
        self._condition = threading.Condition()
        self._stop = threading.Event()
        self._pending = self._active = self._completion = None
        self._epoch = 0
        self._last_submitted = self._last_returned = None
        self._process = None
        self._quarantined = False
        self.error = None
        self.replaced = self.discarded = 0
        self.submitted = self.started = self.completed = self.failures = 0
        self.cancelled = 0
        self._thread = threading.Thread(target=self._bridge, name="perception-ipc", daemon=True)
        self._thread.start()

    def invalidate(self, *, retry=False):
        with self._condition:
            self._epoch += 1
            self.cancelled += int(self._pending is not None)
            self._pending = self._completion = None
            if retry and (not self._quarantined or process_exited(self._process)):
                self.error = None
                self._quarantined = False

    def submit(self, request):
        with self._condition:
            m = request.metadata
            if self._last_submitted is not None:
                previous = self._last_submitted
                if m.frame_id <= previous.frame_id or m.timestamp <= previous.timestamp:
                    raise ValueError("Perception submissions must strictly increase")
            if self.error or self._stop.is_set():
                return False
            self._last_submitted = m
            self.submitted += 1
            self.replaced += self._pending is not None
            # The source array is already owned and read-only; copy only the request
            # envelope when attaching the invalidation token, not the whole frame.
            owned = copy(request)
            object.__setattr__(owned, 'reset_token', self._epoch)
            self._pending = owned
            self._condition.notify()
            return True

    def poll(self):
        with self._condition:
            result, self._completion = self._completion, None
            if result is not None:
                m = result.request.metadata
                if self._last_returned is not None and (
                        m.frame_id <= self._last_returned.frame_id or m.timestamp <= self._last_returned.timestamp):
                    self.discarded += 1
                    return None
                self._last_returned = m
            return result

    @property
    def statistics(self):
        with self._condition:
            return dict(active=int(self._active is not None), pending=int(self._pending is not None),
                        completion=int(self._completion is not None), submitted=self.submitted,
                        started=self.started, completed=self.completed, failures=self.failures,
                        replaced=self.replaced, discarded=self.discarded, cancelled=self.cancelled,
                        pending_age_ms=max(0,(time.perf_counter_ns() - self._pending.read_ns) / 1e6) if self._pending is not None else 0)

    def _bridge(self):
        ctx = mp.get_context("spawn")
        process = requests = responses = None
        try:
            while not self._stop.is_set():
                with self._condition:
                    self._condition.wait_for(lambda: self._pending is not None or self._stop.is_set())
                    if self._stop.is_set():
                        break
                    request, self._pending = self._pending, None
                    self._active, epoch = request, self._epoch
                    self.started += 1
                error, payload = None, None
                try:
                    started = time.monotonic()
                    if process is None or process_exited(process):
                        close_channels(requests, responses)
                        requests, responses = ctx.Queue(maxsize=1), ctx.Queue(maxsize=1)
                        process = ctx.Process(target=_child, args=(requests, responses, self._factory), daemon=True)
                        self._process = process
                        process.start()
                    requests.put_nowait(request)
                    while not self._stop.is_set():
                        remaining = self.timeout - (time.monotonic() - started)
                        if remaining <= 0:
                            raise TimeoutError("Perception timed out including startup; press r to retry")
                        try:
                            payload, error = responses.get(timeout=min(.02, remaining))
                            break
                        except queue.Empty:
                            if not process.is_alive():
                                raise RuntimeError(f"Perception process exited ({process.exitcode}); press r to retry")
                    if self._stop.is_set():
                        break
                    if error is None:
                        if len(payload) == 3:
                            perception, inference_ms, completed_ns = payload
                            pass_times = (None, None)
                        else:
                            perception, inference_ms, completed_ns, pass_times = payload
                        if (not isinstance(pass_times, tuple) or len(pass_times) != 2 or any(
                                v is not None and (not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0)
                                for v in pass_times)):
                            raise ValueError("Invalid perception pass timings")
                        if (not isinstance(perception, PerceptionFrame) or perception.metadata != request.metadata
                                or not math.isfinite(inference_ms) or inference_ms < 0
                                or type(completed_ns) is not int or completed_ns < request.read_ns):
                            raise ValueError("Invalid source-aligned perception result")
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
                if error:
                    if stop_process(process):
                        close_channels(requests, responses)
                        process = requests = responses = None
                        self._process = None
                    else:
                        error += "; previous perception process is still alive; replacement blocked"
                        with self._condition:
                            self._quarantined = True
                            self.error = error
                            self._pending = None
                    perception, inference_ms, completed_ns = None, 0.0, time.perf_counter_ns()
                    pass_times = (None, None)
                result = PerceptionResult(request, perception, inference_ms, completed_ns, error, *pass_times)
                with self._condition:
                    self._active = None
                    self.completed += 1
                    self.failures += error is not None
                    if epoch == self._epoch:
                        self.discarded += self._completion is not None
                        self._completion = result
                        if error:
                            self.error = error
                            self._pending = None
                    else:
                        self.discarded += 1
        finally:
            if process is not None and not process_exited(process):
                # Let an idle model close normally; blocked inference is terminated.
                try:
                    requests.put_nowait(None)
                except queue.Full:
                    pass
                process.join(timeout=.3)
            if stop_process(process):
                close_channels(requests, responses)
                self._process = None
                with self._condition:
                    self.cancelled += int(self._active is not None)
                    self._active = None

    def close(self):
        self._stop.set()
        with self._condition:
            self.cancelled += int(self._pending is not None)
            self._pending = self._completion = None
            self._condition.notify_all()
        self._thread.join(timeout=2)
        return (None if not self._thread.is_alive() and process_exited(self._process)
                else "Perception cleanup exceeded two-second budget; process replacement blocked")
