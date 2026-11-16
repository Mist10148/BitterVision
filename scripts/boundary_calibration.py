"""Local, explicitly activated capture and replay for boundary calibration."""

import argparse
from dataclasses import asdict
from datetime import datetime
from itertools import combinations
import json
import math
from pathlib import Path
import sys
import time
import uuid
from zoneinfo import ZoneInfo

import cv2
import numpy as np

try:
    from .cover import CoverConfig, apply_cover
    from .interaction import InteractionResult, InteractionState, _trusted
    from .perception import FrameMetadata, Landmark, Observation, ParticipantTracker, TrackingResult
    from .perception_worker import PerceptionRequest, PerceptionWorker
    from .pose_diagnostic import MODEL_PATHS, LITE_SHA256, _sha256, _fit_dashboard
    from .preview import _open_camera
    from .reconstruction import LamaEngine, ReconstructionController, ReconstructionWorker
    from .inpaint_experiment import GpuSampler
except ImportError:
    from cover import CoverConfig, apply_cover
    from interaction import InteractionResult, InteractionState, _trusted
    from perception import FrameMetadata, Landmark, Observation, ParticipantTracker, TrackingResult
    from perception_worker import PerceptionRequest, PerceptionWorker
    from pose_diagnostic import MODEL_PATHS, LITE_SHA256, _sha256, _fit_dashboard
    from preview import _open_camera
    from reconstruction import LamaEngine, ReconstructionController, ReconstructionWorker
    from inpaint_experiment import GpuSampler


ROOT = Path(__file__).resolve().parents[1]
LOCAL_TIME = ZoneInfo('Asia/Manila')


def run_name():
    return datetime.now(LOCAL_TIME).strftime('%Y%m%d-%H%M%S') + '-' + uuid.uuid4().hex[:6]


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def write_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f'Could not write {path}')


def window_open(window):
    try:
        return cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) >= 1
    except cv2.error:
        return False


def close_window(window):
    try:
        cv2.destroyWindow(window)
    except cv2.error:
        if window_open(window):
            raise


def artifact(directory, filename):
    path = (directory / filename).resolve()
    if not path.is_relative_to(directory.resolve()):
        raise ValueError('Recording artifact must be inside its session directory')
    return path


def save_frame(directory, frame, tracking, number):
    stem = f'{number:04d}'
    masks, observations = {}, []
    for observation in tracking.observations:
        record = dict(result_index=observation.result_index,
                      landmarks=[asdict(point) for point in observation.landmarks],
                      torso_center=observation.torso_center, torso_length=observation.torso_length,
                      reasons=observation.reasons, track_id=observation.track_id, status=observation.status,
                      mask=None)
        if observation.mask is not None:
            key = f'slot_{observation.result_index}'
            masks[key] = observation.mask
            record['mask'] = key
        observations.append(record)
    write_image(directory / f'{stem}.png', frame)
    np.savez_compressed(directory / f'{stem}.npz', **masks)
    return dict(source=f'{stem}.png', masks=f'{stem}.npz',
                metadata=asdict(tracking.metadata), observations=observations)


def load_frame(directory, record):
    metadata_record = dict(record['metadata'])
    transform = metadata_record.pop('transform')
    if transform != dict(scale=[1.0, 1.0], padding=[0, 0, 0, 0], mirrored=False):
        raise ValueError('Calibration requires source-sized identity coordinates')
    metadata = FrameMetadata(**metadata_record)
    frame = cv2.imread(str(artifact(directory, record['source'])), cv2.IMREAD_COLOR)
    shape = (metadata.height, metadata.width)
    if frame is None or frame.shape != (*shape, 3):
        raise ValueError('Recording source image is missing or misaligned')
    observations = []
    with np.load(artifact(directory, record['masks']), allow_pickle=False) as stored:
        for entry in record['observations']:
            values = dict(entry)
            key = values.pop('mask')
            mask = None
            if key is not None:
                mask = stored[key].copy()
                if (mask.dtype != np.float32 or mask.shape != shape or not np.isfinite(mask).all()
                        or np.any(mask < 0) or np.any(mask > 1)):
                    raise ValueError('Recording mask must be finite source-sized float32 probabilities')
                mask.setflags(write=False)
            values['landmarks'] = tuple(Landmark(**point) for point in values['landmarks'])
            values['reasons'] = tuple(values['reasons'])
            if values['torso_center'] is not None:
                values['torso_center'] = tuple(values['torso_center'])
            observations.append(Observation(mask=mask, **values))
    return frame, TrackingResult(metadata, tuple(observations), ())


def manual_interaction(tracking, pair):
    selected = [observation for observation in tracking.observations if observation.track_id in pair]
    trusted = len(selected) == 2 and all(_trusted(observation) for observation in selected)
    return InteractionResult(tracking.metadata, InteractionState.CONFIRMED, pair,
                             0.0, 0.0, trusted, 'CALIBRATION — manually selected pair; no hug confirmation', 1)


def capture(args):
    model = MODEL_PATHS['lite']
    if _sha256(model) != LITE_SHA256:
        raise ValueError('Lite model checksum mismatch')
    camera = _open_camera(cv2, args.index)
    if camera is None:
        return 1
    worker = None
    window_created = False
    window = 'BitterVision boundary capture - manual pair calibration'
    directory, manifest, started = None, None, None
    selected, choice, sequence, next_sample = None, 0, 0, 0
    pairs, last_result_ns = [], None
    last_display = np.zeros((480, 640, 3), np.uint8)
    shape = None
    print('CAPTURE PREVIEW: obtain consent from everyone visible. c records the selected pair; q exits.', flush=True)
    try:
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        worker = PerceptionWorker(model)
        tracker = ParticipantTracker()
        cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
        window_created = True
        while True:
            ok, source = camera.read()
            read_ns = time.perf_counter_ns()
            if not ok or source is None or not source.size:
                raise RuntimeError('Camera read failed')
            if shape is not None and source.shape != shape:
                raise RuntimeError('Camera dimensions changed; restart the recording')
            shape = source.shape
            sequence += 1
            m = FrameMetadata(sequence, read_ns / 1e9, shape[1], shape[0])
            worker.submit(PerceptionRequest(m, read_ns, source))
            completion = worker.poll()
            if completion is not None:
                if completion.error:
                    raise RuntimeError(completion.error)
                age = time.perf_counter_ns() - completion.request.read_ns
                if age <= 1_000_000_000:
                    last_result_ns = completion.request.read_ns
                    tracked = tracker.update(completion.perception)
                    ids = sorted(o.track_id for o in tracked.observations if o.track_id is not None and _trusted(o))
                    pairs = list(combinations(ids, 2))
                    if started is None:
                        selected = pairs[choice % len(pairs)] if pairs else None
                    last_display = completion.request.frame.copy()
                    for observation in tracked.observations:
                        if observation.torso_center is not None:
                            x, y = map(round, observation.torso_center)
                            color = (80, 255, 90) if selected and observation.track_id in selected else (255, 180, 40)
                            cv2.putText(last_display, f'ID {observation.track_id} {observation.status}',
                                        (max(0, x), max(20, y)), cv2.FONT_HERSHEY_SIMPLEX, .6, color, 2)
                    if started is not None and completion.request.metadata.timestamp >= next_sample:
                        item = save_frame(directory, completion.request.frame, tracked, len(manifest['frames']) + 1)
                        manifest['frames'].append(item)
                        next_sample = completion.request.metadata.timestamp + 1 / args.sample_hz
                        write_json(directory / 'session.json', manifest)
                else:
                    pairs = []
                    tracker.reset()
            display = last_display.copy()
            elapsed = time.monotonic() - started if started is not None else 0
            lines = ['MANUAL PAIR CALIBRATION — participant consent required',
                     f'Pair {selected} | [ / ] select | c record | q exit',
                     f'RECORDING {elapsed:.1f}/{args.seconds:g}s | saved {len(manifest["frames"])}' if manifest
                     else 'Preview only — no source images saved until c']
            strip = np.full((100, display.shape[1], 3), 24, np.uint8)
            for index, line in enumerate(lines):
                cv2.putText(strip, line, (8, 25 + index * 28), cv2.FONT_HERSHEY_SIMPLEX, .48, (240, 240, 240), 1)
            cv2.imshow(window, _fit_dashboard(cv2, np.vstack((strip, display))))
            key = cv2.waitKey(1) & 0xff
            if key in (ord('['), ord(']')) and started is None:
                choice += -1 if key == ord('[') else 1
            elif key == ord('c') and started is None:
                if (selected is None or selected not in pairs or last_result_ns is None
                        or time.perf_counter_ns() - last_result_ns > 1_000_000_000):
                    print('WAITING: both selected IDs must currently be reliably tracked.', flush=True)
                else:
                    directory = args.output / run_name()
                    directory.mkdir(parents=True, exist_ok=False)
                    manifest = dict(version=1, mode='manual-pair calibration', pair=selected,
                                    created=datetime.now(LOCAL_TIME).isoformat(), camera_index=args.index,
                                    requested_size=[args.width, args.height], actual_size=[shape[1], shape[0]],
                                    seconds=args.seconds, sample_hz=args.sample_hz, pose_sha256=LITE_SHA256,
                                    completed=False, frames=[])
                    write_json(directory / 'session.json', manifest)
                    started = time.monotonic()
                    next_sample = read_ns / 1e9
                    print(f'RECORDING session={directory} pair={selected}', flush=True)
            if started is not None and elapsed >= args.seconds:
                manifest['completed'] = True
                break
            if key in (ord('q'), 27) or not window_open(window):
                break
    finally:
        camera.release()
        warning = worker.close() if worker is not None else None
        if window_created:
            close_window(window)
        if manifest is not None:
            write_json(directory / 'session.json', manifest)
            print(f'SAVED session={directory} frames={len(manifest["frames"])} completed={manifest["completed"]}', flush=True)
        if warning:
            raise RuntimeError(warning)
    return 0


class MeasuredLamaEngine(LamaEngine):
    """Add per-request CUDA allocation peaks to the production provenance."""

    def __call__(self, request, config):
        torch, device = self.loaded.torch, self.loaded.device
        torch.cuda.reset_peak_memory_stats(device)
        payload = super().__call__(request, config)
        provenance = dict(payload[7], peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                          peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
        return (*payload[:7], provenance, *payload[8:])


def variants(stage, dilation, feather):
    if stage == 'dilation':
        return [(value, 2, False) for value in (1, 2, 3)]
    if stage == 'feather':
        return [(dilation, value, False) for value in (1, 2, 3)]
    return [(dilation, feather, False), (dilation, feather, True)]


def run_frame(controller, frame, tracking, pair, config, deadline):
    interaction = manual_interaction(tracking, pair)
    covered = apply_cover(frame, tracking.metadata, tracking, interaction, config)
    if time.monotonic() >= deadline:
        raise TimeoutError('Replay budget reached before submission; partial results retained')
    controller.update(frame, tracking, interaction, covered)
    while controller.active is not None or controller.pending is not None:
        time.sleep(.005)
        if time.monotonic() >= deadline:
            raise TimeoutError('Replay budget reached; partial results retained')
        controller.update(frame, tracking, interaction, covered)
    if controller.failure:
        raise RuntimeError(controller.failure)
    return covered


def replay(args):
    session = args.session.resolve()
    manifest = json.loads((session / 'session.json').read_text(encoding='utf-8'))
    if manifest.get('version') != 1 or manifest.get('mode') != 'manual-pair calibration':
        raise ValueError('Unsupported calibration recording')
    records = manifest['frames']
    if not records:
        raise ValueError('Recording contains no frames')
    indices = np.linspace(0, len(records) - 1, min(args.max_frames, len(records)), dtype=int).tolist()
    pair = tuple(manifest['pair'])
    output = session / 'replays' / run_name()
    output.mkdir(parents=True, exist_ok=False)
    report = dict(version=1, session=str(session), created=datetime.now(LOCAL_TIME).isoformat(),
                  stage=args.stage, indices=indices, pair=pair, processing_long_side=320,
                  budget_seconds=args.budget_seconds, completed=False, variants=[])
    write_json(output / 'report.json', report)
    started = time.monotonic()
    deadline = started + args.budget_seconds
    worker = ReconstructionWorker(engine_factory=MeasuredLamaEngine)
    memory = GpuSampler()
    memory.start()
    try:
        for dilation, feather, per_frame in variants(args.stage, args.dilation, args.feather):
            label = f'd{dilation:g}-f{feather:g}-' + ('per-frame' if per_frame else 'cached')
            directory = output / label
            directory.mkdir()
            variant = dict(label=label, dilation=dilation, feather=feather, per_frame=per_frame,
                           frames=[], requests=[], shared_interior_mae=[])
            report['variants'].append(variant)
            config = CoverConfig(dilation_radius=dilation, feather_radius=feather)
            controller = ReconstructionController(worker)
            controller.reset()
            previous_pixels = previous_core = previous_valid = None
            last_request = None
            variant_started = time.monotonic()
            for number, index in enumerate(indices):
                if time.monotonic() >= deadline:
                    raise TimeoutError('Replay budget reached; partial results retained')
                frame, tracking = load_frame(session, records[index])
                if per_frame:
                    controller.reset()
                covered = run_frame(controller, frame, tracking, pair, config, deadline)
                result = controller.result
                if result is not None and result.request.request_id != last_request:
                    last_request = result.request.request_id
                    variant['requests'].append(dict(request_id=last_request, total_ms=result.elapsed_ms,
                        adapter_ms=result.adapter_ms, load_ms=result.load_ms, warmup_ms=result.warmup_ms,
                        provenance=result.provenance))
                if previous_pixels is not None and previous_pixels.shape == frame.shape:
                    shared = covered.target_mask & previous_core & controller.valid & previous_valid
                    if shared.any():
                        delta = np.abs(controller.pixels[shared].astype(np.float32) - previous_pixels[shared].astype(np.float32))
                        variant['shared_interior_mae'].append(dict(pixels=int(shared.sum()), mae=float(delta.mean())))
                previous_pixels = controller.pixels.copy()
                previous_valid = controller.valid.copy()
                previous_core = covered.target_mask.copy()
                stem = f'{number:04d}'
                write_image(directory / f'{stem}.png', controller.covered.frame)
                write_image(directory / f'{stem}-cover.png', covered.frame)
                np.savez_compressed(directory / f'{stem}.npz', valid=controller.valid,
                                    replacement=controller.replacement, fallback=controller.fallback,
                                    core=covered.target_mask, alpha=covered.alpha)
                variant['frames'].append(dict(source_index=index, source_frame=tracking.metadata.frame_id,
                    timestamp=tracking.metadata.timestamp, image=f'{label}/{stem}.png',
                    cover=f'{label}/{stem}-cover.png', masks=f'{label}/{stem}.npz',
                    status=controller.status.display or controller.status.detail,
                    core_pixels=int(covered.target_mask.sum()), valid_pixels=int(controller.valid.sum()),
                    fallback_pixels=int(controller.fallback.sum())))
                write_json(output / 'report.json', report)
            variant['elapsed_seconds'] = time.monotonic() - variant_started
            variant['adapter_ms_sum'] = sum(item['adapter_ms'] for item in variant['requests'])
            variant['request_total_ms_sum'] = sum(item['total_ms'] for item in variant['requests'])
            if not any(record['core_pixels'] for record in variant['frames']):
                raise RuntimeError('No usable selected-pair masks in this replay; capture a reliably tracked pair')
            print(f'REPLAY {label} frames={len(variant["frames"])} requests={len(variant["requests"])} '
                  f'adapter_ms_sum={variant["adapter_ms_sum"]:.3f}', flush=True)
        report['completed'] = True
    except Exception as exc:
        report['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        warning = worker.close()
        memory.stop()
        report['elapsed_seconds'] = time.monotonic() - started
        report['device_memory'] = memory.summary()
        report['memory_sampling_error'] = memory.error
        report['cleanup_warning'] = warning
        write_json(output / 'report.json', report)
        print(f'REPORT {output / "report.json"}', flush=True)
        if warning:
            raise RuntimeError(warning)
    return 0


def review(args):
    path = args.report.resolve()
    report = json.loads(path.read_text(encoding='utf-8'))
    if report.get('version') != 1 or not report.get('completed'):
        raise ValueError('Review requires a completed version-1 replay')
    manifest = json.loads((Path(report['session']) / 'session.json').read_text(encoding='utf-8'))
    variants_record = report['variants']
    count = len(variants_record[0]['frames'])
    if not count:
        raise ValueError('Replay has no comparison frames')
    window = 'BitterVision boundary review - local participant images'
    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    index, show_cover, switching, switch_at = 0, False, False, 0
    visited = set()
    try:
        while True:
            source_index = report['indices'][index]
            source, _tracking = load_frame(Path(report['session']), manifest['frames'][source_index])
            images = [('ORIGINAL', source)]
            for number, variant in enumerate(variants_record):
                record = variant['frames'][index]
                filename = record['cover'] if show_cover or switching else record['image']
                image = cv2.imread(str(artifact(path.parent, filename)), cv2.IMREAD_COLOR)
                if image is None or image.shape != source.shape:
                    raise ValueError('Comparison image is missing or misaligned')
                label = f'{number + 1} {variant["label"]} | fallback {record["fallback_pixels"]}'
                images.append((label, image))
            canvas = np.full((690, 1040, 3), 24, np.uint8)
            lines = [f'CALIBRATION — manual pair | frame {index + 1}/{count} source {source_index} | AI-generated background',
                     'a / d previous / next | Space cover / result | t direct switch | 1-3 select variant | q exit',
                     f'VIEW {"cover" if show_cover or switching else "reconstructed"} | selection {report.get("review", {}).get("selected_variant", "pending")}']
            for row, line in enumerate(lines):
                cv2.putText(canvas, line, (10, 22 + row * 25), cv2.FONT_HERSHEY_SIMPLEX, .45, (240, 240, 240), 1)
            for tile, (label, image) in enumerate(images):
                x, y = (tile % 2) * 520, 85 + (tile // 2) * 300
                cv2.putText(canvas, label, (x + 8, y + 20), cv2.FONT_HERSHEY_SIMPLEX, .48, (90, 220, 255), 1)
                scale = min(500 / image.shape[1], 260 / image.shape[0])
                resized = cv2.resize(image, (round(image.shape[1] * scale), round(image.shape[0] * scale)))
                canvas[y + 30:y + 30 + resized.shape[0], x + 8:x + 8 + resized.shape[1]] = resized
            cv2.imshow(window, canvas)
            if not show_cover and not switching:
                visited.add(index)
            key = cv2.waitKey(20) & 0xff
            if key in (ord('a'), ord('d')):
                index = (index + (-1 if key == ord('a') else 1)) % count
            elif key == ord(' '):
                show_cover = not show_cover
            elif key == ord('t'):
                switching, switch_at = True, time.monotonic() + .4
            elif ord('1') <= key < ord('1') + len(variants_record):
                selected = variants_record[key - ord('1')]['label']
                report['review'] = dict(selected_variant=selected, reviewed_indices=sorted(visited),
                                        updated=datetime.now(LOCAL_TIME).isoformat())
                write_json(path, report)
                print(f'OPERATOR SELECTION {selected}', flush=True)
            if switching and time.monotonic() >= switch_at:
                switching, show_cover = False, False
            if key in (ord('q'), 27) or not window_open(window):
                break
    finally:
        close_window(window)
        review_record = report.setdefault('review', {})
        review_record['reviewed_indices'] = sorted(visited)
        write_json(path, report)
    return 0


def positive(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError('Value must be finite and positive')
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    record = commands.add_parser('capture', help='explicit consented local recording; c begins saving')
    record.add_argument('--index', type=int, default=0)
    record.add_argument('--width', type=int, default=640)
    record.add_argument('--height', type=int, default=480)
    record.add_argument('--seconds', type=positive, default=12)
    record.add_argument('--sample-hz', type=positive, default=10)
    record.add_argument('--output', type=Path, default=ROOT / 'outputs/task34')
    record.set_defaults(action=capture)
    experiment = commands.add_parser('replay', help='bounded CUDA sweep or cached/per-frame comparison')
    experiment.add_argument('--session', type=Path, required=True)
    experiment.add_argument('--stage', choices=('dilation', 'feather', 'compare'), required=True)
    experiment.add_argument('--dilation', type=positive, default=2)
    experiment.add_argument('--feather', type=positive, default=2)
    experiment.add_argument('--max-frames', type=int, choices=range(1, 21), default=20)
    experiment.add_argument('--budget-seconds', type=positive, default=900)
    experiment.set_defaults(action=replay)
    inspect = commands.add_parser('review', help='display private comparisons and record operator selection')
    inspect.add_argument('--report', type=Path, required=True)
    inspect.set_defaults(action=review)
    args = parser.parse_args(argv)
    if args.command == 'replay' and args.budget_seconds > 900:
        parser.error('Replay budget must be at most 900 seconds')
    if args.command == 'capture' and (args.index < 0 or min(args.width, args.height) < 8):
        parser.error('Camera index must be nonnegative and requested dimensions at least eight')
    try:
        return args.action(args)
    except KeyboardInterrupt:
        print('Calibration interrupted; resources released and partial recording retained.', file=sys.stderr)
        return 130
    except (OSError, ValueError, RuntimeError, TimeoutError, KeyError, cv2.error) as exc:
        print(f'CALIBRATION ERROR: {type(exc).__name__}: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
