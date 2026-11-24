"""Bounded asynchronous inference and scene-scoped generated background cache."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import math
import multiprocessing as mp
import os
from pathlib import Path
import queue
import threading
import time

import cv2
import numpy as np

try:
    from .perception import FrameMetadata
    from .interaction import InteractionState
    from .worker_lifecycle import process_exited, stop_process, close_channels
except ImportError:
    from perception import FrameMetadata
    from interaction import InteractionState
    from worker_lifecycle import process_exited, stop_process, close_channels


@dataclass(frozen=True)
class ReconstructionConfig:
    long_side: int = 320
    timeout: float = 120.0

    def __post_init__(self):
        if type(self.long_side) is not int or self.long_side < 8:
            raise ValueError("Processing long side must be an integer >=8")
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("Worker timeout must be finite and positive")


@dataclass(frozen=True)
class ReconstructionRequest:
    request_id: int
    metadata: FrameMetadata
    interaction_generation: int
    pair: tuple[int, int]
    coverage_status: str
    frame: np.ndarray
    mask: np.ndarray
    submitted: float

    def __post_init__(self):
        shape = (self.metadata.height, self.metadata.width)
        if not isinstance(self.frame, np.ndarray) or self.frame.dtype != np.uint8 or self.frame.shape != (*shape, 3) or min(shape) < 8:
            raise ValueError("Snapshot must be a source-sized uint8 BGR image")
        if (not isinstance(self.mask, np.ndarray) or self.mask.dtype not in (np.bool_, np.uint8)
                or self.mask.shape != shape or not np.isin(self.mask, (0, 1)).all() or not self.mask.any()):
            raise ValueError("Snapshot mask must be source-sized, binary, and nonempty")
        if (type(self.request_id) is not int or self.request_id < 1
                or type(self.interaction_generation) is not int or self.interaction_generation < 0
                or len(self.pair) != 2 or any(type(i) is not int or i < 1 for i in self.pair)
                or self.pair[0] >= self.pair[1] or self.coverage_status not in ("covering", "partial")
                or not math.isfinite(self.submitted)):
            raise ValueError("Invalid snapshot identifiers, coverage, or time")
        for name in ("frame", "mask"):
            value = np.array(getattr(self, name), copy=True)
            value.setflags(write=False)
            object.__setattr__(self, name, value)

    @property
    def key(self):
        m = self.metadata
        return (m.scene_generation, m.width, m.height, m.transform, self.interaction_generation, self.pair)


@dataclass(frozen=True)
class ReconstructionResult:
    request: ReconstructionRequest
    source: np.ndarray | None
    prediction: np.ndarray | None
    width: int
    height: int
    adapter_ms: float | None
    elapsed_ms: float
    error: str | None = None
    generated_mask: np.ndarray | None = None
    transform: dict | None = None
    provenance: dict | None = None
    load_ms: float | None = None
    warmup_ms: float | None = None

    @property
    def source_age_ms(self):
        return self.elapsed_ms + (self.request.submitted - self.request.metadata.timestamp) * 1000


@dataclass(frozen=True)
class ReconstructionStatus:
    state: str
    detail: str
    display: str = ""


class LamaEngine:
    def __init__(self):
        try:
            from .inpaint_experiment import load_model, run_request, CaseInput, model_paths, sha256_file, EXPECTED_LAMA_COMMIT
        except ImportError:
            from inpaint_experiment import load_model, run_request, CaseInput, model_paths, sha256_file, EXPECTED_LAMA_COMMIT
        started = time.monotonic()
        self.loaded = load_model()
        self.run_request, self.case_type = run_request, CaseInput
        _, config_path, checkpoint_path = model_paths(Path(__file__).resolve().parents[1] / '.models' / 'big-lama')
        torch = self.loaded.torch
        self.provenance = dict(model='Big-LaMa', process_id=os.getpid(), config_sha256=sha256_file(config_path),
            checkpoint_sha256=sha256_file(checkpoint_path), source_revision=EXPECTED_LAMA_COMMIT,
            torch=torch.__version__, cuda=torch.version.cuda, device=str(self.loaded.device),
            device_name=torch.cuda.get_device_name(self.loaded.device), precision='float32',
            numpy=np.__version__, opencv=cv2.__version__)
        self.load_ms = (time.monotonic() - started) * 1000
        self.warmup_ms = None

    def warmup(self, request, config):
        image = np.zeros_like(request.frame)
        mask = np.zeros(request.mask.shape, np.uint8)
        mask[::2, ::2] = 255
        case = self.case_type('warmup', Path('synthetic'), Path('synthetic'), image, mask)
        started = time.monotonic()
        self.run_request(case, config.long_side, self.loaded, cv2, np)
        self.warmup_ms = (time.monotonic() - started) * 1000

    def __call__(self, request, config):
        self.request_count = getattr(self, 'request_count', 0) + 1
        self.loaded.torch.cuda.reset_peak_memory_stats(self.loaded.device)
        image = cv2.cvtColor(request.frame, cv2.COLOR_BGR2RGB)
        mask = request.mask.astype(np.uint8) * 255
        case = self.case_type("worker_snapshot", Path("memory-source"), Path("memory-mask"), image, mask)
        elapsed, prepared, raw, _composite = self.run_request(case, config.long_side, self.loaded, cv2, np)
        size = (request.metadata.width, request.metadata.height)
        generated = cv2.resize(prepared.mask[:prepared.height, :prepared.width], size, interpolation=cv2.INTER_NEAREST).astype(bool) & request.mask.astype(bool)
        if not generated.any():
            raise ValueError('Target mask has no supported pixels after restoration')
        prediction = request.frame.copy()
        restored = cv2.resize(cv2.cvtColor(raw, cv2.COLOR_RGB2BGR), size, interpolation=cv2.INTER_NEAREST)
        prediction[generated] = restored[generated]
        transform = dict(source=size, resized=(prepared.width, prepared.height),
            padded=(prepared.padded_width, prepared.padded_height),
            scale=(prepared.width / size[0], prepared.height / size[1]), padding=(0, 0, prepared.padded_width - prepared.width, prepared.padded_height - prepared.height))
        provenance = dict(self.provenance,
            engine_request_index=self.request_count,
            peak_allocated_bytes=self.loaded.torch.cuda.max_memory_allocated(self.loaded.device),
            peak_reserved_bytes=self.loaded.torch.cuda.max_memory_reserved(self.loaded.device))
        return request.frame.copy(), prediction, *size, elapsed, generated, transform, provenance, self.load_ms, self.warmup_ms


def _child(requests, responses, engine_factory):
    engine = None
    while True:
        item = requests.get()
        if item is None:
            return
        request, config = item
        try:
            if engine is None:
                engine = engine_factory()
                if hasattr(engine, 'warmup'):
                    engine.warmup(request, config)
            responses.put((engine(request, config), None))
        except Exception as exc:
            responses.put((None, f"{type(exc).__name__}: {exc}. Check CUDA/model setup; press r to retry after fixing it."))
            return


def _validate_payload(payload, request, config):
    if not isinstance(payload, tuple) or len(payload) != 10:
        raise ValueError('Worker output dimensions or contract are invalid')
    source, prediction, width, height, adapter, generated, transform, provenance, load_ms, warmup_ms = payload
    scale = min(1.0, config.long_side / max(request.metadata.width, request.metadata.height))
    expected = (max(1, round(request.metadata.width * scale)), max(1, round(request.metadata.height * scale)))
    if (width, height) != (request.metadata.width, request.metadata.height):
        raise ValueError("Worker output dimensions do not match source")
    for value in (source, prediction):
        if not isinstance(value, np.ndarray) or value.dtype != np.uint8 or value.shape != (height, width, 3):
            raise ValueError("Worker output must be aligned uint8 BGR images")
    if not isinstance(generated, np.ndarray) or generated.dtype != np.bool_ or generated.shape != (height, width) or not generated.any() or np.any(generated & ~request.mask.astype(bool)):
        raise ValueError('Invalid generated region')
    resized_mask = cv2.resize(request.mask.astype(np.uint8), expected, interpolation=cv2.INTER_NEAREST)
    expected_mask = cv2.resize(resized_mask, (width, height), interpolation=cv2.INTER_NEAREST).astype(bool) & request.mask.astype(bool)
    if not np.array_equal(generated, expected_mask):
        raise ValueError('Generated region does not match inference mask')
    padded = tuple((v + 7) // 8 * 8 for v in expected)
    expected_transform = dict(source=(width, height), resized=expected, padded=padded,
        scale=(expected[0] / width, expected[1] / height), padding=(0, 0, padded[0] - expected[0], padded[1] - expected[1]))
    if transform != expected_transform or not isinstance(provenance, dict) or not all(isinstance(provenance.get(k), str) and provenance[k] for k in ('model', 'config_sha256', 'checkpoint_sha256', 'source_revision', 'torch', 'cuda', 'device', 'device_name', 'precision', 'numpy', 'opencv')):
        raise ValueError('Invalid reconstruction transform or provenance')
    if any(not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0 for v in (adapter, load_ms, warmup_ms)):
        raise ValueError('Invalid worker duration')
    if not np.array_equal(source, request.frame) or not np.array_equal(prediction[~generated], source[~generated]):
        raise ValueError('Worker output is inconsistent with source or generated region')
    return payload


class ReconstructionWorker:
    """Main thread only copies snapshots and exchanges bounded in-memory slots."""

    def __init__(self, config=None, *, engine_factory=LamaEngine):
        self.config = config or ReconstructionConfig()
        self._factory = engine_factory
        self._condition = threading.Condition()
        self._stop = threading.Event()
        self._pending = self._active = self._completion = None
        self._key = None
        self._epoch = 0
        self._failed = None
        self._error = None
        self._quarantined = False
        self.submitted = self.started = self.completed = self.failures = self.replaced = self.discarded = 0
        self.cancelled = 0
        self._process = None
        self._thread = threading.Thread(target=self._bridge, name="reconstruction-ipc", daemon=True)
        self._thread.start()

    def invalidate(self, key=None):
        with self._condition:
            self._epoch += 1
            self._key = key
            self.cancelled += int(self._pending is not None)
            self._pending = self._completion = None

    def reset(self, *, retry=True):
        with self._condition:
            self._epoch += 1
            if retry and (not self._quarantined or process_exited(self._process)):
                self._failed = self._error = None
                self._quarantined = False
            self._key = None
            self.cancelled += int(self._pending is not None)
            self._pending = self._completion = None

    def submit(self, request):
        with self._condition:
            if self._stop.is_set() or request.key != self._key or self._error is not None:
                return False
            self.submitted += 1
            self.replaced += self._pending is not None
            self._pending = request
            self._condition.notify()
            return True

    def poll(self):
        with self._condition:
            result, self._completion = self._completion, None
            return result if result and result.request.key == self._key else None

    @property
    def status(self):
        with self._condition:
            if self._error is not None:
                return ReconstructionStatus("unavailable", self._error)
            if self._pending and self._pending.key == self._key:
                return ReconstructionStatus("queued", "Newest snapshot queued")
            if self._active and self._active.key == self._key:
                return ReconstructionStatus("running", "Loading/inference/transfer in worker")
            return ReconstructionStatus("idle", "No current snapshot running")

    @property
    def statistics(self):
        with self._condition:
            return dict(active=int(self._active is not None), pending=int(self._pending is not None),
                        completion=int(self._completion is not None), submitted=self.submitted,
                        started=self.started, completed=self.completed, failures=self.failures,
                        replaced=self.replaced, discarded=self.discarded, cancelled=self.cancelled,
                        pending_age_ms=max(0,(time.perf_counter_ns() / 1e9 - self._pending.metadata.timestamp) * 1000) if self._pending is not None else 0)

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
                    if request.key != self._key or self._error is not None:
                        continue
                    self._active = request
                    self.started += 1
                    epoch = self._epoch
                error, payload = None, None
                try:
                    started = time.monotonic()
                    if process is None or process_exited(process):
                        close_channels(requests, responses)
                        requests, responses = ctx.Queue(maxsize=1), ctx.Queue(maxsize=1)
                        process = ctx.Process(target=_child, args=(requests, responses, self._factory), daemon=True)
                        self._process = process
                        process.start()
                    requests.put_nowait((request, self.config))
                    while not self._stop.is_set():
                        remaining = self.config.timeout - (time.monotonic() - started)
                        if remaining <= 0:
                            raise TimeoutError(f"Reconstruction exceeded {self.config.timeout:g}s including loading; press r to retry")
                        try:
                            payload, error = responses.get(timeout=min(.02, remaining))
                            break
                        except queue.Empty:
                            if not process.is_alive():
                                # Queue feeder may publish the error just after process exit.
                                try:
                                    payload, error = responses.get(timeout=.05)
                                    break
                                except queue.Empty:
                                    raise RuntimeError(f"Reconstruction worker exited (code {process.exitcode}); press r to retry")
                    if self._stop.is_set():
                        break
                    if error is None:
                        payload = _validate_payload(payload, request, self.config)
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
                if error:
                    stopped = stop_process(process)
                    if stopped:
                        close_channels(requests, responses)
                        process = requests = responses = None
                        self._process = None
                    else:
                        error += "; previous inference process is still alive; replacement blocked"
                        with self._condition:
                            self._quarantined = True
                            self._error = error
                            self._pending = None
                    payload = (None, None, 0, 0, None, None, None, None, None, None)
                result = ReconstructionResult(request, *payload[:5],
                    (time.monotonic() - request.submitted) * 1000, error, *payload[5:])
                with self._condition:
                    self._active = None
                    self.completed += 1
                    self.failures += error is not None
                    if request.key == self._key and epoch == self._epoch:
                        self.discarded += self._completion is not None
                        self._completion = result
                        if error:
                            self._failed = request.key
                            self._error = error
                            self._pending = None
                    else:
                        self.discarded += 1
        finally:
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
                else "Reconstruction cleanup exceeded two-second budget; process replacement blocked")


class ReconstructionController:
    """Bounded current-need scheduling and scene-scoped cache composition."""

    def __init__(self, worker=None):
        self.worker = worker or ReconstructionWorker()
        self.key = self.active = self.pending = self.result = None
        self.blocked = None
        self.failure = None
        self.next_id = 1
        self.pending_replaced = 0
        self.status = ReconstructionStatus("idle", "Waiting for confirmed interaction")
        self.scene = self.pixels = self.valid = None
        self.covered = self.replacement = self.fallback = None

    @property
    def statistics(self):
        return dict(active=int(self.active is not None), pending=int(self.pending is not None),
                    completion=int(self.result is not None), pending_replaced=self.pending_replaced,
                    pending_age_ms=max(0, (time.monotonic() - self.pending.metadata.timestamp) * 1000) if self.pending is not None else 0)

    def reset(self, *, retry=True):
        self.worker.reset(retry=retry)
        self.key = self.active = self.pending = self.result = None
        self.blocked = self.failure = None
        self.scene = self.pixels = self.valid = None
        self.covered = self.replacement = self.fallback = None
        self.status = ReconstructionStatus("idle", "Waiting for confirmed interaction")

    def invalidate(self):
        """Discard interaction work while retaining same-scene cache pixels."""
        self.worker.invalidate()
        self.key = self.active = self.pending = self.result = None
        self.blocked = self.failure = None
        self.covered = self.replacement = self.fallback = None

    def _admit(self, result):
        shape = (result.request.metadata.height, result.request.metadata.width)
        mask, pixels = result.generated_mask, result.prediction
        if (result.error or (result.request.metadata.scene_generation, shape[1], shape[0], result.request.metadata.transform) != self.scene
                or (result.width, result.height) != (shape[1], shape[0])
                or not isinstance(pixels, np.ndarray) or pixels.dtype != np.uint8 or pixels.shape != (*shape, 3)
                or not isinstance(mask, np.ndarray) or mask.dtype != np.bool_ or mask.shape != shape
                or not mask.any() or np.any(mask & ~result.request.mask.astype(bool))):
            raise ValueError("Invalid reconstruction cache update")
        new = mask & ~self.valid
        self.pixels[new] = pixels[new]
        self.valid[new] = True

    def update(self, frame, tracking, interaction, covered):
        if tracking.metadata != interaction.metadata or tracking.metadata != covered.metadata:
            raise ValueError("Reconstruction inputs must share frame metadata")
        m = tracking.metadata
        shape = (m.height, m.width)
        if (type(m.scene_generation) is not int or m.scene_generation < 0
                or type(m.width) is not int or type(m.height) is not int
                or not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or frame.shape != (*shape, 3)
                or not isinstance(covered.frame, np.ndarray) or covered.frame.dtype != np.uint8 or covered.frame.shape != frame.shape
                or not isinstance(covered.target_mask, np.ndarray) or covered.target_mask.dtype != np.bool_ or covered.target_mask.shape != shape
                or not isinstance(covered.alpha, np.ndarray) or covered.alpha.shape != shape):
            raise ValueError("Reconstruction inputs must be source-sized and aligned")
        if (not np.issubdtype(covered.alpha.dtype, np.number) or np.iscomplexobj(covered.alpha)
                or not np.isfinite(covered.alpha).all() or np.any(covered.alpha < 0)
                or np.any(covered.alpha > 1) or np.any(covered.alpha[covered.target_mask] != 1)):
            raise ValueError("Cover alpha must be finite in [0,1] and opaque throughout the target")
        scene = (m.scene_generation, m.width, m.height, m.transform)
        if scene != self.scene:
            self.scene = scene
            self.pixels = np.zeros((*shape, 3), dtype=np.uint8)
            self.valid = np.zeros(shape, dtype=bool)
        eligible = (interaction.state in (InteractionState.CONFIRMED, InteractionState.RELEASING)
                    and (interaction.identity_trusted or interaction.blended_index is not None or covered.estimated)
                    and covered.interaction_generation == interaction.interaction_generation
                    and covered.active_pair == interaction.active_pair)
        key = (m.scene_generation, m.width, m.height, m.transform,
               interaction.interaction_generation, interaction.active_pair) if eligible else None
        if key != self.key:
            self.worker.invalidate(key)
            self.key, self.result = key, None
            self.active = self.pending = self.failure = None
            self.blocked = np.zeros(shape, dtype=bool)
        completion = self.worker.poll()
        if (completion is not None and self.active is not None and key is not None
                and completion.request.key == key
                and completion.request.request_id == self.active.request_id
                and completion.request.metadata == self.active.metadata
                and completion.request.submitted == self.active.submitted
                and np.array_equal(completion.request.mask, self.active.mask)
                and np.array_equal(completion.request.frame, self.active.frame)):
            issued = self.active
            self.active = None
            self.result = completion
            if not completion.error:
                try:
                    self._admit(completion)
                    self.blocked |= issued.mask.astype(bool) & ~self.valid
                except ValueError as exc:
                    self.result = replace(completion, error=str(exc))
            if self.result.error:
                self.failure = self.result.error
                self.pending = None
        target = (covered.alpha > 0 if eligible and covered.status in ("covering", "partial")
                  and covered.target_mask.any() else np.zeros(shape, dtype=bool))
        self.replacement = target & self.valid
        self.fallback = target & ~self.valid
        if key is not None and self.failure is None:
            need = self.fallback & ~self.blocked
            if self.active is not None:
                need &= ~self.active.mask.astype(bool)
            config = getattr(self.worker, 'config', None)
            long_side = config.long_side if isinstance(config, ReconstructionConfig) else 320
            scale = min(1.0, long_side / max(m.width, m.height))
            size = (max(1, round(m.width * scale)), max(1, round(m.height * scale)))
            supported = cv2.resize(cv2.resize(target.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST),
                                   (m.width, m.height), interpolation=cv2.INTER_NEAREST).astype(bool) & need
            if supported.any():
                if (self.pending is None or self.pending.metadata != m
                        or not np.array_equal(self.pending.mask, target)):
                    self.pending_replaced += self.pending is not None
                    self.pending = ReconstructionRequest(self.next_id, m, interaction.interaction_generation,
                        interaction.active_pair, covered.status, frame, target, time.monotonic())
                    self.next_id += 1
            else:
                self.blocked |= need
                self.pending = None
            if self.active is None and self.pending is not None:
                if self.worker.submit(self.pending):
                    self.active, self.pending = self.pending, None
                else:
                    worker_status = self.worker.status
                    self.failure = (worker_status.detail if isinstance(worker_status, ReconstructionStatus)
                                    else "Reconstruction unavailable; press r to retry")
                    self.pending = None
        partial = covered.status == "partial"
        if key is None:
            self.status = ReconstructionStatus("idle", "Waiting for confirmed, trusted interaction")
        elif not target.any():
            self.status = ReconstructionStatus("waiting-for-mask", "Waiting for usable current target mask", "COVER UNAVAILABLE")
        elif self.fallback.any():
            unavailable = self.failure or (np.any(self.fallback & self.blocked) and not (self.active or self.pending))
            display = "RECONSTRUCTION UNAVAILABLE" if unavailable else "RECONSTRUCTING"
            if partial:
                display = "PARTIAL COVERAGE | " + display
            detail = self.failure or ("Some target pixels cannot be reconstructed at processing resolution" if unavailable else "Current uncovered target remains covered")
            self.status = ReconstructionStatus("unavailable" if unavailable else "running", detail, display)
        elif partial:
            self.status = ReconstructionStatus("partial", "Selected-pair coverage is incomplete", "PARTIAL COVERAGE")
        else:
            self.status = ReconstructionStatus("ready", "Current target fully reconstructed", "PEACE RESTORED")
        assembled = covered.frame.copy() if eligible else frame.copy()
        assembled[~target] = frame[~target]
        alpha = covered.alpha[self.replacement, None]
        assembled[self.replacement] = np.rint(
            frame[self.replacement].astype(np.float32) * (1 - alpha)
            + self.pixels[self.replacement].astype(np.float32) * alpha).astype(np.uint8)
        self.covered = replace(covered, frame=assembled)
        return self.result


def render_snapshot(result):
    if result.error or result.source is None or result.prediction is None:
        raise ValueError("No successful snapshot to preview")
    pair = np.hstack((result.source, result.prediction))
    scale = min(1.0, 1200 / pair.shape[1], 560 / pair.shape[0])
    pair = cv2.resize(pair, (round(pair.shape[1] * scale), round(pair.shape[0] * scale)), interpolation=cv2.INTER_AREA)
    width = max(960, pair.shape[1])
    output = np.full((pair.shape[0] + 160, width, 3), 24, np.uint8)
    output[160:, (width - pair.shape[1]) // 2:(width + pair.shape[1]) // 2] = pair
    r = result.request
    lines = ["SOURCE SNAPSHOT (left) | RECONSTRUCTED SNAPSHOT (right)",
             "SNAPSHOT - NOT LIVE REPLACEMENT | AI-generated, not recovered ground truth",
             f"Request {r.request_id} | frame {r.metadata.frame_id} @ {r.metadata.timestamp:.3f}s | pair {r.pair} | {r.coverage_status}",
             f"Scene {r.metadata.scene_generation} | interaction {r.interaction_generation} | generated pixels {result.generated_mask.sum()} | {result.provenance['model']}",
             f"Total {result.elapsed_ms:.1f}ms | adapter {result.adapter_ms:.1f}ms | source age {result.source_age_ms:.1f}ms"]
    for i, line in enumerate(lines):
        cv2.putText(output, line, (12, 24 + i * 29), cv2.FONT_HERSHEY_SIMPLEX, .5, (240, 240, 240), 1, cv2.LINE_AA)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="camera-free synthetic request through the real CUDA adapter")
    parser.add_argument("--timeout", type=float, default=120)
    args = parser.parse_args(argv)
    if not args.smoke:
        parser.error("use --smoke for the camera-free worker check")
    worker = ReconstructionWorker(ReconstructionConfig(timeout=args.timeout))
    m = FrameMetadata(1, time.monotonic(), 80, 64)
    frame = np.full((64, 80, 3), 90, np.uint8)
    mask = np.zeros((64, 80), bool)
    mask[18:50, 28:54] = True
    request = ReconstructionRequest(1, m, 1, (1, 2), "covering", frame, mask, time.monotonic())
    worker.invalidate(request.key)
    worker.submit(request)
    deadline = time.monotonic() + args.timeout + 3
    try:
        while time.monotonic() < deadline:
            result = worker.poll()
            if result:
                print(f"request=1 frame=1 scene=0 interaction=1 pair=1/2 status={'unavailable' if result.error else 'snapshot-ready'} total_ms={result.elapsed_ms:.1f} adapter_ms={result.adapter_ms} size={result.width}x{result.height}")
                print(result.error or "PASSED real CUDA worker request")
                return 1 if result.error else 0
            time.sleep(.02)
        print("FAILED worker did not report a result before smoke deadline")
        return 1
    finally:
        warning = worker.close()
        if warning:
            print(warning)


if __name__ == "__main__":
    mp.freeze_support()
    raise SystemExit(main())
