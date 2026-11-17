"""Deterministic software-fixture benchmarks through the application entry point."""

import argparse
from datetime import datetime
from functools import partial
import importlib.metadata
import json
import math
import multiprocessing
from pathlib import Path
import time
from types import SimpleNamespace
import uuid
from zoneinfo import ZoneInfo

import cv2
import numpy as np

try:
    from .perception import adapt_result
    from .perception_worker import PerceptionWorker
    from .pose_diagnostic import run_diagnostic
    from .reconstruction import LamaEngine, ReconstructionConfig, ReconstructionController, ReconstructionWorker
    from .pipeline_metrics import PipelineMetrics
    from .inpaint_experiment import GpuSampler, load_model, run_request, CaseInput, model_paths, sha256_file, EXPECTED_LAMA_COMMIT
except ImportError:
    from perception import adapt_result
    from perception_worker import PerceptionWorker
    from pose_diagnostic import run_diagnostic
    from reconstruction import LamaEngine, ReconstructionConfig, ReconstructionController, ReconstructionWorker
    from pipeline_metrics import PipelineMetrics
    from inpaint_experiment import GpuSampler, load_model, run_request, CaseInput, model_paths, sha256_file, EXPECTED_LAMA_COMMIT


ROOT = Path(__file__).resolve().parents[1]


def fixture_people(tick):
    phase = (tick / 30) % 60
    if phase < 2 or phase >= 55:
        first, second, hugging = 150.0, 470.0, False
    elif phase < 5:
        progress = (phase - 2) / 3
        first, second, hugging = 150 + 50 * progress, 470 - 170 * progress, True
    elif phase < 52:
        offset = 20 * math.sin((phase - 45) * .8) if phase >= 45 else 0
        first, second, hugging = 200 + offset, 300 + offset, True
    else:
        progress = (phase - 52) / 3
        first, second, hugging = 200 - 50 * progress, 300 + 170 * progress, False
    people = [(first, second if hugging else first, True),
              (second, first if hugging else second, True)]
    if 15 <= phase < 30:
        people.append((520.0, 520.0, False))
    return people


def tick_from_frame(frame):
    return int(frame[0, 0, 0]) + (int(frame[0, 0, 1]) << 8) + (int(frame[0, 0, 2]) << 16)


class ControlledPoseEngine:
    """Injected observations; the fixture does not measure MediaPipe inference."""

    def __call__(self, request):
        started = time.perf_counter_ns()
        poses, masks = [], []
        for center, wrist, _selected in fixture_people(tick_from_frame(request.frame)):
            points = [SimpleNamespace(x=center / 640, y=220 / 480, z=0., visibility=1., presence=1.) for _ in range(33)]
            positions = {11:(center - 25,170),12:(center + 25,170),23:(center - 25,270),24:(center + 25,270),
                         13:((center + wrist) / 2,220),14:((center + wrist) / 2,220),15:(wrist,220),16:(wrist,220)}
            for index, (x,y) in positions.items():
                points[index] = SimpleNamespace(x=x / 640,y=y / 480,z=0.,visibility=1.,presence=1.)
            mask = np.zeros((480,640),np.float32)
            left, right = max(0,round(center - 30)), min(640,round(center + 30))
            mask[100:400,left:right] = 1
            poses.append(points)
            masks.append(mask)
        result = adapt_result(request.metadata, SimpleNamespace(pose_landmarks=poses,segmentation_masks=masks))
        finished = time.perf_counter_ns()
        return result, (finished - started) / 1e6, finished


class FaultLamaEngine(LamaEngine):
    def __init__(self, injected):
        super().__init__()
        self.injected = injected
        self.invocations = 0

    def __call__(self, request, config):
        self.invocations += 1
        if self.invocations == 3:
            with self.injected.get_lock():
                if not self.injected.value:
                    self.injected.value = True
                    raise self.loaded.torch.cuda.OutOfMemoryError('benchmark injected failure; no allocation attempted')
        return super().__call__(request, config)


class Timeline:
    def __init__(self, seconds, *, controls=False):
        self.seconds = seconds
        self.start = None
        self.completed = False
        self.actions = [(100,'r'),(160,'d'),(163,'d'),(220,'c'),(340,'r'),(460,'d'),(463,'d')]
        self.controls = controls
        self.next_action = 0
        self.failure_seen = None
        self.failure_reset = False
        self.recovered = False
        self.offered_frames = 0

    def elapsed(self):
        return time.monotonic() - self.start if self.start is not None else 0

    def capture(self, cv, index):
        if self.start is None:
            self.start = time.monotonic()
        return FixtureCapture(self)

    def control(self, now_ns, controller):
        elapsed = self.elapsed()
        if self.controls and self.failure_reset and controller.result is not None and not controller.result.error:
            self.recovered = True
        if elapsed >= self.seconds:
            self.completed = True
            return ord('q')
        if self.controls:
            if controller.failure and not self.failure_reset:
                if self.failure_seen is None:
                    self.failure_seen = elapsed
                if elapsed - self.failure_seen >= 2:
                    self.failure_reset = True
                    return ord('r')
            if self.next_action < len(self.actions) and elapsed >= self.actions[self.next_action][0]:
                key = self.actions[self.next_action][1]
                self.next_action += 1
                return ord(key)
        return -1


class FixtureCapture:
    def __init__(self, timeline):
        self.timeline = timeline
        self.closed = False
        self.last_tick = -1
        y,x = np.indices((480,640))
        self.background = np.stack((x % 256,y % 256,(x+y) % 256),axis=-1).astype(np.uint8)

    def read(self):
        if self.closed:
            return False, None
        tick = int(self.timeline.elapsed() * 30)
        if tick <= self.last_tick:
            time.sleep(max(0, (self.last_tick + 1) / 30 - self.timeline.elapsed()))
            tick = int(self.timeline.elapsed() * 30)
        self.last_tick = tick
        self.timeline.offered_frames = max(self.timeline.offered_frames, tick + 1)
        source = self.background.copy()
        for center, _wrist, selected in fixture_people(tick):
            source[100:400,max(0,round(center - 30)):min(640,round(center + 30))] = (40,70,180) if selected else (200,160,30)
        source[0,0] = tick & 255, (tick >> 8) & 255, (tick >> 16) & 255
        return True, source

    def release(self):
        self.closed = True


class HeadlessDisplay:
    """Explicit submission proxy while retaining real OpenCV image operations."""

    def __getattr__(self, name):
        return getattr(cv2,name)

    def namedWindow(self,*args):
        pass

    def createTrackbar(self,*args):
        pass

    def setTrackbarPos(self,*args):
        pass

    def imshow(self,*args):
        pass

    def destroyWindow(self,*args):
        pass

    def getWindowProperty(self,*args):
        return 1

    def waitKey(self,delay):
        time.sleep(delay / 1000)
        return -1


def case_failures(metrics, mode, seconds, completed):
    failures = []
    if not completed:
        failures.append('requested duration not completed')
    if not metrics.bounds_ok:
        failures.append('queue bound exceeded')
    if metrics.counts['processed_display'] < 2:
        failures.append('fewer than two distinct processed submissions')
    if mode == 'controlled' and seconds >= 60:
        for event in ('confirmation', 'reconstruction_displayed'):
            if not metrics.counts[event]:
                failures.append(f'expected {event} not observed')
    return failures


def run_case(output, mode, seconds, long_side, *, headless=False, faults=False):
    import mediapipe as mp
    timeline = Timeline(seconds, controls=faults)
    context = dict(source='deterministic synthetic v1', mode=mode,
                   observations='injected' if mode == 'controlled' else 'real MediaPipe output',
                   display='headless submission proxy' if headless else 'native OpenCV submission',
                   requested_seconds=seconds,long_side=long_side,source_size=[640,480],offered_fps=30,
                   precision='float32',fault_injection=faults,
                   packages={name:importlib.metadata.version(name) for name in ('mediapipe','torch','numpy','opencv-contrib-python')})
    metrics = PipelineMetrics(output,context=context)
    memory = GpuSampler(max_samples=4)
    memory.start()
    factory = partial(PerceptionWorker,engine_factory=ControlledPoseEngine) if mode == 'controlled' else None
    injected = multiprocessing.get_context('spawn').Value('b', False) if faults else None
    engine = partial(FaultLamaEngine, injected) if faults else LamaEngine
    def reconstruction():
        return ReconstructionController(ReconstructionWorker(ReconstructionConfig(long_side=long_side),engine_factory=engine))
    status = 1
    try:
        status = run_diagnostic(0,'lite',False,HeadlessDisplay() if headless else cv2,mp,np,
            reconstruct=True,long_side=long_side,metrics=metrics,capture_factory=timeline.capture,
            perception_factory=factory,reconstruction_factory=reconstruction,control_source=timeline.control)
        failures = case_failures(metrics, mode, seconds, timeline.completed)
        metrics.context['validation_failures'] = failures
        if failures:
            status = 1
        if faults and not (injected.value and timeline.failure_reset and timeline.recovered):
            failures.append('fault injection, reset or fresh recovery result missing')
            status = 1
        return status
    finally:
        memory.stop()
        metrics.context.update(completed_duration=timeline.completed,offered_frames=timeline.offered_frames,
                               fault_exercised=bool(injected.value) if injected is not None else False,
                               explicit_fault_reset=timeline.failure_reset, fault_recovered=timeline.recovered)
        metrics.finish(status,memory=memory.summary())
        print(f'BENCHMARK {output / "summary.json"} status={status}',flush=True)


def precision_probe(output):
    import torch
    output.mkdir(parents=True,exist_ok=False)
    report = dict(mode='isolated synthetic FP16 autocast compatibility probe',adopted=False)
    stage = "load"
    status = 0
    y,x = np.indices((480,640))
    rgb = np.stack((x % 256,y % 256,(x+y) % 256),axis=-1).astype(np.uint8)
    mask = np.zeros((480,640),np.uint8)
    mask[100:400,180:400] = 255
    case = CaseInput('precision',Path('synthetic'),Path('synthetic'),rgb,mask)
    try:
        loaded = load_model()
        _, config_path, checkpoint_path = model_paths(ROOT / '.models/big-lama')
        report['provenance'] = dict(source_revision=EXPECTED_LAMA_COMMIT,
            config_sha256=sha256_file(config_path), checkpoint_sha256=sha256_file(checkpoint_path),
            torch=torch.__version__,cuda=torch.version.cuda,device=str(loaded.device),
            device_name=torch.cuda.get_device_name(loaded.device))
        stage = 'fp32 baseline'
        baseline_ms, prepared, baseline, _ = run_request(case,320,loaded,cv2,np)
        report['fp32_ms'] = baseline_ms
        report['processing_shape'] = [prepared.height,prepared.width]
        stage = 'FP16 autocast'
        with torch.autocast('cuda',dtype=torch.float16):
            elapsed, _, predicted, _ = run_request(case,320,loaded,cv2,np)
        delta = np.abs(predicted.astype(np.float32) - baseline.astype(np.float32))
        region = prepared.mask[:prepared.height,:prepared.width] > 0
        report.update(compatible=True,autocast_ms=elapsed,generated_mae=float(delta[region].mean()),
                      generated_max_error=float(delta[region].max()))
    except (RuntimeError, ValueError, OSError) as exc:
        status = 0 if stage == 'FP16 autocast' else 1
        report.update(compatible=False if stage == 'FP16 autocast' else None, failed_stage=stage, error=f'{type(exc).__name__}: {exc}')
    finally:
        report['reason'] = 'Production remains FP32 pending compatibility and representative quality review.'
        (output / 'precision.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))
    return status


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT / 'outputs/task36')
    parser.add_argument('--mode',choices=('controlled','mediapipe','suite','precision'),default='suite')
    parser.add_argument('--seconds',type=float,default=60)
    parser.add_argument('--long-side',type=int,default=320)
    parser.add_argument('--soak-seconds',type=float,default=600)
    parser.add_argument('--headless',action='store_true',help='explicit headless submission proxy')
    parser.add_argument('--faults',action='store_true',help='controlled mode: inject one failure and require reset/recovery')
    args = parser.parse_args(argv)
    if args.faults and args.mode != 'controlled':
        parser.error('--faults requires --mode controlled; the suite already enables recovery checks')
    if any(not math.isfinite(value) or value <= 0 for value in (args.seconds,args.soak_seconds)):
        parser.error('Run durations must be finite and positive')
    try:
        ReconstructionConfig(long_side=args.long_side)
    except ValueError as exc:
        parser.error(str(exc))
    stamp = datetime.now(ZoneInfo('Asia/Manila')).strftime('%Y%m%d-%H%M%S') + '-' + uuid.uuid4().hex[:6]
    output = args.output / stamp
    output.mkdir(parents=True,exist_ok=False)
    if args.mode == 'precision':
        return precision_probe(output / 'precision')
    if args.mode != 'suite':
        return run_case(output / args.mode,args.mode,args.seconds,args.long_side,headless=args.headless,faults=args.faults)
    cases = [('mediapipe',30,320,False)] + [('controlled',60,size,False) for size in (256,320,512)]
    cases.append(('controlled',args.soak_seconds,320,True))
    for index,(mode,seconds,size,faults) in enumerate(cases):
        status = run_case(output / f'{index:02d}-{mode}-{size}',mode,seconds,size,headless=args.headless,faults=faults)
        if status:
            return status
    return precision_probe(output / 'precision')


if __name__ == '__main__':
    raise SystemExit(main())
