"""Private, operator-reviewed integrated trials through the normal detector."""

import argparse
from collections import Counter
from datetime import datetime
from functools import partial
import hashlib
import json
import math
import multiprocessing
from pathlib import Path
import queue
import subprocess
import threading
import time
import uuid
from zoneinfo import ZoneInfo

import cv2

from .inpaint_experiment import GpuSampler
from .pipeline_metrics import PipelineMetrics
from .pose_diagnostic import run_diagnostic
from .reconstruction import LamaEngine, ReconstructionController, ReconstructionWorker

ROOT = Path(__file__).resolve().parents[1]


def source_context():
    fingerprint = hashlib.sha256()
    for path in sorted([*ROOT.glob('scripts/*.py'), *ROOT.glob('requirements*.txt')]):
        fingerprint.update(str(path.relative_to(ROOT)).encode())
        fingerprint.update(path.read_bytes())
    revision = subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip()
    dirty = bool(subprocess.check_output(['git','status','--porcelain'], cwd=ROOT, text=True).strip())
    return dict(source_revision=revision, source_dirty=dirty, runtime_sha256=fingerprint.hexdigest())


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def artifact(directory, relative):
    path = (directory / relative).resolve()
    if not path.is_relative_to(directory.resolve()):
        raise ValueError('Artifact must remain inside the session')
    return path


def scenarios():
    positives = ['hug-near-frontal', 'hug-far-frontal', 'hug-angled',
                 'hug-moving', 'hug-occlusion-bystander']
    negatives = ['close-frontal', 'close-angled', 'crossing', 'walking-past',
                 'brief-hug-a', 'brief-hug-b', 'handshake', 'high-five', 'solo', 'ordinary-arms']
    auxiliary = ['separation-reentry-new-hug', 'partial-and-reset', 'mode-during-inference',
                 'model-failure-recovery', 'camera-reopen']
    return [dict(scenario=name, expected_confirmation=positive, primary=primary)
            for names, positive, primary in ((positives, True, True), (negatives, False, True),
                                             (auxiliary, None, False)) for name in names]


class FrameWriter:
    """One writer, two waiting owned samples; the application never waits for disk."""

    def __init__(self, directory):
        self.directory = directory
        self.waiting = queue.Queue(maxsize=2)
        self.error = None
        self.saved = Counter()
        self.dropped = Counter()
        self.stopping = threading.Event()
        self.thread = threading.Thread(target=self._run, name='trial-writer', daemon=True)
        self.thread.start()

    def submit(self, clip, stream, metadata, image, *, source=None):
        if self.error or self.stopping.is_set():
            return False
        record = dict(clip=clip, stream=stream, frame=metadata.frame_id,
                      read_time=metadata.timestamp, scene=metadata.scene_generation,
                      source_size=[metadata.width, metadata.height], image_size=[image.shape[1], image.shape[0]])
        try:
            self.waiting.put_nowait((record, image.copy(), source.copy() if source is not None else None))
            return True
        except queue.Full:
            self.dropped[f'{clip}:{stream}'] += 1
            return False

    def _run(self):
        try:
            with (self.directory / 'frames.jsonl').open('w', encoding='utf-8') as log:
                while not self.stopping.is_set() or not self.waiting.empty():
                    try:
                        record, image, source = self.waiting.get(timeout=.05)
                    except queue.Empty:
                        continue
                    relative = f"clips/{record['clip']}/{record['stream']}-{record['frame']:08d}.png"
                    path = self.directory / relative
                    path.parent.mkdir(parents=True, exist_ok=True)
                    if source is not None:
                        paired = f"clips/{record['clip']}/paired-source-{record['frame']:08d}.png"
                        if not cv2.imwrite(str(self.directory/paired), source, [cv2.IMWRITE_PNG_COMPRESSION, 3]):
                            raise OSError('Paired source writer returned failure')
                        record['paired_source_path'] = paired
                        self.saved[f"{record['clip']}:paired-source"] += 1
                    if not cv2.imwrite(str(path), image, [cv2.IMWRITE_PNG_COMPRESSION, 3]):
                        raise OSError('Image writer returned failure')
                    record['path'] = relative
                    log.write(json.dumps(record) + '\n')
                    log.flush()
                    self.saved[f"{record['clip']}:{record['stream']}"] += 1
        except Exception as exc:
            self.error = f'{type(exc).__name__}: {exc}'

    def close(self):
        self.stopping.set()
        self.thread.join(timeout=2)
        return not self.thread.is_alive() and self.error is None


class TrialSession:
    def __init__(self, directory, context, *, writer_factory=FrameWriter):
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=False)
        self.manifest = dict(version=1, **context, settings=dict(model='lite', long_side=320,
            precision='float32', dilation=2, feather=2, sensitivity='Standard'),
            recording_hz=10, retention='local until manually deleted by team',
            scenarios=scenarios(), clips=[], completed=False)
        self.writer = writer_factory(directory)
        self.log = (directory / 'observations.jsonl').open('w', encoding='utf-8')
        self.current = None
        self.choice = 0
        self.next_sample = {}
        self.last_frame = None
        self.started = time.perf_counter()
        self.closed = False
        if not self.save():
            self.log.close()
            self.writer.close()
            raise OSError('Could not initialize trial manifest')

    def save(self):
        try:
            write_json(self.directory / 'session.json', self.manifest)
            return True
        except OSError as exc:
            self.writer.error = f'Manifest write failed: {exc}'
            return False

    def observe(self, row, *, flush=False):
        try:
            self.log.write(json.dumps(row) + '\n')
            if flush:
                self.log.flush()
        except OSError as exc:
            self.writer.error = f'Observation write failed: {exc}'
            self.stop(False, self.writer.error)

    def caption(self):
        state = 'RECORDING' if self.current else 'PREVIEW - not recording'
        if self.writer.error:
            state = 'RECORDING FAILED - see session report'
        case = self.manifest['scenarios'][self.choice]['scenario']
        return f'{state} | {case} | v start/stop | n next | f inject next job | q exit'

    def stop(self, completed, reason):
        if self.current is not None:
            self.current.update(end_time=time.perf_counter(), completed=completed, stop_reason=reason)
            self.current = None
            self.save()

    def key(self, key, controller=None):
        now = time.perf_counter()
        if self.writer.error:
            self.stop(False, self.writer.error)
        if key == ord('v') and not self.writer.error:
            if self.current:
                self.stop(True, 'operator stop')
            else:
                number = f'C{len(self.manifest["clips"]) + 1:03d}'
                case = self.manifest['scenarios'][self.choice]
                self.current = dict(clip_id=number, **case, start_time=now, completed=False)
                self.manifest['clips'].append(self.current)
                self.next_sample = {}
                self.save()
        elif key == ord('n') and self.current is None:
            self.choice = min(self.choice + 1, len(self.manifest['scenarios']) - 1)
        if key not in (-1, 255):
            self.observe(dict(type='control', time=now, key=key,
                              clip=self.current['clip_id'] if self.current else None), flush=True)

    def _sample(self, stream, image, metadata, *, source=None):
        if self.writer.error:
            self.stop(False, self.writer.error)
        if self.current is None or metadata.timestamp < self.current['start_time']:
            return
        if time.perf_counter() - self.current['start_time'] >= 60:
            self.stop(True, '60-second clip limit')
            return
        if metadata.timestamp >= self.next_sample.get(stream, 0):
            self.writer.submit(self.current['clip_id'], stream, metadata, image, source=source)
            self.next_sample[stream] = metadata.timestamp + .1

    def capture(self, frame, metadata):
        self._sample('source', frame, metadata)

    def processed(self, frame, comparison, tracking, interaction, controller, submitted_ns, controls):
        m = tracking.metadata
        if m.frame_id == self.last_frame:
            return
        self.last_frame = m.frame_id
        if self.current is None or m.timestamp < self.current['start_time']:
            return
        settings = dict(self.manifest['settings'], sensitivity=controls.preset.name)
        if 'settings' not in self.current:
            self.current['settings'] = settings
        elif self.current['settings'] != settings:
            self.current['settings_changed'] = True
        self.observe(dict(type='processed', clip=self.current['clip_id'], frame=m.frame_id,
            read_time=m.timestamp, submitted_ns=submitted_ns, scene=m.scene_generation,
            confirmation=interaction.confirmation_event is not None,
            interaction_generation=interaction.interaction_generation,
            pair=interaction.active_pair, state=interaction.state.value,
            identity_trusted=interaction.identity_trusted, settings=settings,
            reconstruction=controller.status.state,
            replacement_pixels=int(controller.replacement.sum()) if controller.replacement is not None else 0,
            fallback_pixels=int(controller.fallback.sum()) if controller.fallback is not None else 0))
        self._sample('comparison', comparison, m, source=frame)

    def close(self, status):
        if self.closed:
            return
        self.stop(False, 'application ended during clip')
        try:
            self.log.close()
        except OSError as exc:
            self.writer.error = f'Observation close failed: {exc}'
        clean = self.writer.close()
        if not clean:
            for clip in self.manifest['clips']:
                clip['completed'] = False
        self.manifest.update(completed=status == 0 and clean, application_status=status,
            elapsed_seconds=time.perf_counter() - self.started, writer_clean=clean,
            writer_error=self.writer.error, saved=dict(self.writer.saved), dropped=dict(self.writer.dropped))
        if not self.save():
            self.manifest.update(completed=False, writer_clean=False, writer_error=self.writer.error)
        self.closed = True


class TriggeredLamaEngine(LamaEngine):
    def __init__(self, trigger):
        super().__init__()
        self.trigger = trigger

    def __call__(self, request, config):
        with self.trigger.get_lock():
            fail = self.trigger.value
            self.trigger.value = False
        if fail:
            raise self.loaded.torch.cuda.OutOfMemoryError('validation injected failure; no allocation attempted')
        return super().__call__(request, config)


def capture(args):
    import mediapipe as mp
    import numpy as np
    stamp = datetime.now(ZoneInfo('Asia/Manila')).strftime('%Y%m%d-%H%M%S') + '-' + uuid.uuid4().hex[:6]
    directory = args.output / stamp
    context = dict(session=args.session, split=args.split, camera_index=args.index,
        near_metres=args.near_metres, far_metres=args.far_metres, lighting=args.lighting,
        clothing=args.clothing, consent_confirmed=True, startup_people_visible=args.startup_people_visible,
        **source_context(), notes=args.notes)
    preset = 'Standard'
    if args.split == 'evaluation':
        if args.frozen_session is None:
            raise ValueError('Evaluation requires --frozen-session from a reviewed tuning report --freeze')
        frozen = json.loads((args.frozen_session / 'frozen.json').read_text(encoding='utf-8'))
        if frozen['runtime_sha256'] != context['runtime_sha256']:
            raise ValueError('Runtime changed since tuning freeze; retest tuning before evaluation')
        preset = frozen['settings']['sensitivity']
        context['frozen_from'] = str(args.frozen_session.resolve())
        context['frozen_settings'] = frozen['settings']
    trial = TrialSession(directory, context)
    metrics = PipelineMetrics(directory / 'metrics', context=dict(**context, source='real camera',
        display='native submission', recording_overhead_included=True))
    sampler = GpuSampler(max_samples=4)
    trigger = multiprocessing.get_context('spawn').Value('b', False)
    def reconstruction():
        return ReconstructionController(ReconstructionWorker(engine_factory=partial(TriggeredLamaEngine, trigger)))
    def key(value, controller):
        trial.key(value, controller)
        if value == ord('f') and trial.current is not None and trial.current['scenario'] == 'model-failure-recovery' and not trigger.value:
            trigger.value = True
            print('FAULT ARMED: next actual reconstruction will fail once; r resets/retries.', flush=True)
        if trial.current is None:
            trigger.value = False
    def deadline(now, controller):
        return ord('q') if time.perf_counter() - trial.started >= 1200 else -1
    status = 1
    sampler.start()
    print(f'TRIAL {directory} | preview only until v | no manual pair activation', flush=True)
    try:
        status = run_diagnostic(args.index, 'lite', False, cv2, mp, np, reconstruct=True,
            metrics=metrics, reconstruction_factory=reconstruction, control_source=deadline,
            on_capture=trial.capture, on_processed=trial.processed, on_key=key, trial_status=trial.caption,
            initial_sensitivity=('Low','Standard','High').index(preset))
    finally:
        trial.close(status)
        if not trial.manifest['writer_clean']:
            status = 1
        sampler.stop()
        metrics.finish(status, memory=sampler.summary())
    return status if trial.manifest['writer_clean'] else 1


def json_lines(path):
    if not path.exists():
        return []
    # A truncated last line makes the evidence incomplete rather than silently disappearing.
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def eligible_events(manifest, directory):
    eligible, excluded = [], []
    frames = json_lines(directory / 'frames.jsonl')
    for clip in manifest['clips']:
        label_path = directory / f"{manifest['session']}_{clip['clip_id']}_{clip['scenario']}.json"
        label = json.loads(label_path.read_text(encoding='utf-8')) if label_path.exists() else None
        clip_frames = [r for r in frames if r['clip'] == clip['clip_id']]
        streams = {r['stream'] for r in clip_frames}
        if (not manifest.get('writer_clean') or not clip['completed'] or not label
                or not label.get('reviewed') or not label.get('reviewer')
                or label.get('visual_outcome') not in ('pass', 'fail')
                or streams != {'source', 'comparison'}
                or not all('path' in r and artifact(directory,r['path']).is_file()
                    and ('paired_source_path' not in r or artifact(directory,r['paired_source_path']).is_file())
                    for r in clip_frames)):
            excluded.append(clip['clip_id'])
            continue
        for event in label['events']:
            start, end = event['start_seconds'], event['end_seconds']
            if (not math.isfinite(start) or not math.isfinite(end) or not 0 <= start < end
                    or end > clip['end_time'] - clip['start_time'] + .001
                    or event['expected_confirmation'] != clip['expected_confirmation']):
                raise ValueError('Invalid reviewed event boundary or expected confirmation')
        if label.get('session') != manifest['session'] or label.get('split') != manifest['split'] or label.get('clip_id') != clip['clip_id']:
            raise ValueError('Reviewed labels belong to a different session, split or clip')
        intervals = sorted((event['start_seconds'], event['end_seconds']) for event in label['events'])
        if not intervals or any(a[1] > b[0] for a, b in zip(intervals, intervals[1:])):
            raise ValueError('Reviewed events must be nonempty and nonoverlapping')
        eligible.append((clip, label))
    if manifest['split'] == 'evaluation':
        settings = [clip.get('settings') for clip in manifest['clips'] if clip.get('primary') and clip.get('settings')]
        if any(clip.get('settings_changed') for clip in manifest['clips']) or any(value != settings[0] for value in settings):
            raise ValueError('Evaluation settings changed; retain evidence and collect a new session')
        if manifest.get('frozen_settings') and any(value != manifest['frozen_settings'] for value in settings):
            raise ValueError('Evaluation differs from the frozen tuning settings')
    return eligible, excluded


def score(manifest, reviewed, observations):
    totals = Counter()
    visual = Counter()
    details = []
    negative_seconds = 0.
    for clip, label in reviewed:
        visual[label['visual_outcome']] += 1
        if not clip['primary']:
            continue
        confirmations = [r for r in observations if r['type'] == 'processed'
                         and r['clip'] == clip['clip_id'] and r['confirmation']]
        seen = set()
        confirmations = [r for r in confirmations if not (r['interaction_generation'] in seen
            or seen.add(r['interaction_generation']))]
        used = set()
        for event in label['events']:
            expected = event['expected_confirmation']
            matching = [i for i, row in enumerate(confirmations) if i not in used
                and event['start_seconds'] <= row['read_time'] - clip['start_time'] < event['end_seconds']]
            found = bool(matching)
            if expected:
                totals['positive_events'] += 1
                totals['true_positive' if found else 'false_negative'] += 1
                if found:
                    used.add(matching[0])
            else:
                totals['negative_events'] += 1
                totals['negative_events_with_trigger' if found else 'true_negative'] += 1
                negative_seconds += event['end_seconds'] - event['start_seconds']
                for index in matching:
                    used.add(index)
                    totals['false_positive'] += 1
                    totals['negative_false_triggers'] += 1
            details.append(dict(clip=clip['clip_id'], event=event['event_id'], expected=expected,
                                observed=found, visual=label['visual_outcome']))
        totals['false_positive'] += len(confirmations) - len(used)
    tp, fp, fn = (totals[k] for k in ('true_positive', 'false_positive', 'false_negative'))
    return dict(split=manifest['split'], counts=dict(totals), visual=dict(visual), events=details,
        precision=tp / (tp + fp) if tp + fp else None,
        recall=tp / (tp + fn) if tp + fn else None,
        negative_seconds=negative_seconds,
        false_triggers_per_negative_minute=totals['negative_false_triggers'] * 60 / negative_seconds if negative_seconds else None)


def export_clip(directory, clip, records):
    exports = []
    for stream in ('source', 'comparison'):
        samples = sorted((r for r in records if r['clip'] == clip['clip_id'] and r['stream'] == stream),
                         key=lambda r: r['read_time'])
        if not samples:
            continue
        output = directory / 'exports' / f"{clip['clip_id']}-{stream}.avi"
        output.parent.mkdir(exist_ok=True)
        first = cv2.imread(str(artifact(directory, samples[0]['path'])))
        if first is None:
            raise ValueError('Missing recording frame')
        height, width = first.shape[:2]
        writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*'MJPG'), 10, (width, height))
        if not writer.isOpened():
            raise OSError('MJPG export could not open')
        cursor, current = 0, first
        try:
            length = max(1, math.ceil((samples[-1]['read_time'] - samples[0]['read_time']) * 10 - 1e-6) + 1)
            for index in range(length):
                at = samples[0]['read_time'] + index / 10
                while cursor + 1 < len(samples) and samples[cursor + 1]['read_time'] <= at:
                    cursor += 1
                    current = cv2.imread(str(artifact(directory, samples[cursor]['path'])))
                    if current is None or current.shape != first.shape:
                        raise ValueError('Missing or inconsistent export frame')
                writer.write(current)
        finally:
            writer.release()
        exports.append(dict(path=str(output.relative_to(directory)), stream=stream,
            first_read_time=samples[0]['read_time'], fps=10, timing='review resampling; not measured throughput'))
    return exports


def report(args):
    directory = args.session.resolve()
    manifest = json.loads((directory / 'session.json').read_text(encoding='utf-8'))
    reviewed, excluded = eligible_events(manifest, directory)
    result = score(manifest, reviewed, json_lines(directory / 'observations.jsonl'))
    result.update(version=1, session=manifest['session'], excluded_clips=excluded,
                  settings=manifest['settings'], retention=manifest['retention'], recording_drops=manifest.get('dropped', {}))
    covered = {clip['scenario'] for clip, _ in reviewed}
    result['missing_scenarios'] = [case['scenario'] for case in manifest['scenarios'] if case['scenario'] not in covered]
    result['evidence_status'] = 'incomplete' if excluded or result['missing_scenarios'] else 'reviewed; inspect failures and metrics'
    result['actual_clip_settings'] = {clip['clip_id']:clip.get('settings') for clip in manifest['clips']}
    metrics_path = directory / 'metrics/summary.json'
    result['metrics'] = json.loads(metrics_path.read_text(encoding='utf-8')) if metrics_path.exists() else None
    result['exports'] = []
    if args.export:
        records = json_lines(directory / 'frames.jsonl')
        for clip, _label in reviewed:
            result['exports'].extend(export_clip(directory, clip, records))
    result['limits'] = ['Only completed, operator-reviewed clips enter event counts.',
        'Tuning and evaluation are separate reports; no automatic quality or supported-envelope approval.',
        'Application timing includes recording overhead and excludes sensor/physical screen latency.',
        'Generated content is synthesized; hidden-background ground truth is unknown.']
    if args.freeze:
        primary = [clip for clip, label in reviewed if clip['primary']]
        required = {case['scenario'] for case in scenarios() if case['primary']}
        chosen = primary[-1]['settings'] if primary else None
        covered_at_settings = {clip['scenario'] for clip in primary
            if clip.get('settings') == chosen and not clip.get('settings_changed')}
        if manifest['split'] != 'tuning' or covered_at_settings != required:
            raise ValueError('Freeze needs all 15 reviewed primary scenarios at one unchanged setting in tuning')
        if source_context()['runtime_sha256'] != manifest['runtime_sha256']:
            raise ValueError('Runtime changed after recording; rerun tuning before freezing')
        write_json(directory/'frozen.json',dict(runtime_sha256=manifest['runtime_sha256'],settings=chosen,
            meaning='Frozen for evaluation; does not approve quality or claim success'))
    write_json(directory / 'report.json', result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('events', 'metrics')}, indent=2))
    return 0


def review(args):
    directory = args.session.resolve()
    manifest = json.loads((directory / 'session.json').read_text(encoding='utf-8'))
    clip = next(c for c in manifest['clips'] if c['clip_id'] == args.clip)
    if not clip['completed'] or not manifest.get('writer_clean'):
        raise ValueError('Incomplete clips cannot be approved; preserve them as failure evidence')
    all_records = [r for r in json_lines(directory / 'frames.jsonl') if r['clip'] == args.clip]
    stream = 'comparison'
    records = [r for r in all_records if r['stream'] == stream]
    if not records:
        raise ValueError('No comparison samples to review')
    index, start, end, outcome, playing = 0, None, None, None, False
    window = 'BitterVision LOCAL trial review'
    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    try:
        while True:
            row = records[index]
            image = cv2.imread(str(artifact(directory, row['path'])))
            if image is None:
                raise ValueError('Missing comparison sample')
            at = row['read_time'] - clip['start_time']
            cv2.putText(image, f'{index+1}/{len(records)} frame {row["frame"]} t={at:.3f} | i/o boundaries {start}/{end}',
                        (8, 24), cv2.FONT_HERSHEY_SIMPLEX, .48, (0,255,255), 1)
            cv2.putText(image, f'a/d frame j/k skip Space play t view | 1 pass 2 fail 3 N/A: {outcome} | y save q cancel',
                        (8, 48), cv2.FONT_HERSHEY_SIMPLEX, .48, (0,255,255), 1)
            cv2.imshow(window, image)
            key = cv2.waitKey(100 if playing else 30) & 255
            if key == ord('a'):
                index = max(0, index - 1)
            elif key == ord('d'):
                index = min(len(records)-1, index+1)
            elif key in (ord('j'),ord('k')):
                index = max(0,min(len(records)-1,index + (-10 if key == ord('j') else 10)))
            elif key == ord(' '):
                playing = not playing
            elif key == ord('i'):
                start = at
            elif key == ord('o'):
                end = at
            elif key == ord('t'):
                stream = 'source' if stream == 'comparison' else 'comparison'
                other = [r for r in all_records if r['stream'] == stream]
                if other:
                    records = other
                    index = min(range(len(records)), key=lambda i:abs(records[i]['read_time'] - row['read_time']))
            elif key in (ord('1'), ord('2'), ord('3')):
                outcome = {ord('1'):'pass', ord('2'):'fail', ord('3'):'unmeasured'}[key]
            elif key == ord('y') and start is not None and end is not None and start < end and outcome:
                label = dict(session=manifest['session'], clip_id=clip['clip_id'], split=manifest['split'],
                    reviewed=True, reviewer=args.reviewer, visual_outcome=outcome, notes=args.notes,
                    events=[dict(event_id='E01', scenario=clip['scenario'], start_seconds=start, end_seconds=end,
                        expected_participants=['P01'] if clip['scenario']=='solo' else ['P01','P02'],
                        expected_confirmation=clip['expected_confirmation'], known_occlusions=args.occlusions)])
                write_json(directory / f"{manifest['session']}_{clip['clip_id']}_{clip['scenario']}.json", label)
                return 0
            if key in (ord('q'),27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                return 1
            if playing and key == 255:
                index = min(len(records)-1,index+1)
                if index == len(records)-1:
                    playing = False
    finally:
        try:
            cv2.destroyWindow(window)
        except cv2.error:
            pass


def positive(value):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError('Expected finite positive value')
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    record = commands.add_parser('capture')
    record.add_argument('--index', type=int, default=0)
    record.add_argument('--session', choices=('S01','S02','S03','S04'), required=True)
    record.add_argument('--split', choices=('tuning','evaluation'), required=True)
    record.add_argument('--near-metres', type=positive, required=True)
    record.add_argument('--far-metres', type=positive, required=True)
    record.add_argument('--lighting', required=True)
    record.add_argument('--clothing', required=True, help='anonymous descriptions only')
    record.add_argument('--notes', default='')
    record.add_argument('--frozen-session', type=Path, help='required for evaluation; reviewed tuning report --freeze')
    record.add_argument('--consent-confirmed', action='store_true', required=True)
    record.add_argument('--startup-people-visible', action='store_true')
    record.add_argument('--output', type=Path, default=Path(__file__).resolve().parents[1] / 'outputs/task37')
    inspect = commands.add_parser('review')
    inspect.add_argument('--session', type=Path, required=True)
    inspect.add_argument('--clip', required=True)
    inspect.add_argument('--reviewer', required=True)
    inspect.add_argument('--notes', default='')
    inspect.add_argument('--occlusions', default='none')
    summarize = commands.add_parser('report')
    summarize.add_argument('--session', type=Path, required=True)
    summarize.add_argument('--export', action='store_true')
    summarize.add_argument('--freeze', action='store_true', help='freeze fully reviewed tuning settings for evaluation')
    args = parser.parse_args(argv)
    if args.command == 'capture' and args.near_metres >= args.far_metres:
        parser.error('near-metres must be less than far-metres')
    try:
        return {'capture':capture, 'review':review, 'report':report}[args.command](args)
    except (ValueError, OSError, StopIteration, cv2.error) as exc:
        print(f'VALIDATION FAILED: {type(exc).__name__}: {exc}', flush=True)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
