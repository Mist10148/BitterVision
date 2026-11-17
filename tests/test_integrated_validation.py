from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from scripts.benchmark_pipeline import case_failures, Timeline, run_case
from scripts.integrated_validation import (FrameWriter, TrialSession, scenarios, eligible_events,
    score, write_json, artifact, export_clip, review, report, capture)
from scripts.operator_ui import OperatorControls
from tests.test_operator_ui import scene


def context():
    return dict(session='S01', split='tuning')


class BenchmarkAuditTest(unittest.TestCase):
    def test_empty_and_missing_milestones_fail_but_negative_control_is_valid(self):
        metrics = SimpleNamespace(bounds_ok=True, counts=Counter())
        self.assertEqual(len(case_failures(metrics, 'controlled', 60, True)), 3)
        metrics.counts['processed_display'] = 2
        self.assertEqual(case_failures(metrics, 'mediapipe', 30, True), [])
        self.assertEqual(case_failures(metrics, 'controlled', 3, True), [])
        metrics.counts.update(confirmation=1, reconstruction_displayed=1)
        self.assertEqual(case_failures(metrics, 'controlled', 60, True), [])
        metrics.bounds_ok = False
        self.assertIn('queue bound exceeded', case_failures(metrics, 'controlled', 60, True))

    def test_run_case_no_longer_returns_success_without_any_processing(self):
        class Completed(Timeline):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.completed = True
        with tempfile.TemporaryDirectory() as temporary, patch('scripts.benchmark_pipeline.Timeline', Completed), patch(
                'scripts.benchmark_pipeline.run_diagnostic', return_value=0), patch('scripts.benchmark_pipeline.GpuSampler') as sampler:
            sampler.return_value.summary.return_value = 'test sampler'
            directory = Path(temporary) / 'run'
            self.assertEqual(run_case(directory, 'controlled', 60, 320, headless=True), 1)
            self.assertEqual(json.loads((directory/'summary.json').read_text())['exit_status'], 1)

    def test_recovery_on_deadline_is_observed_before_exit(self):
        timeline = Timeline(90, controls=True)
        timeline.failure_reset = True
        with patch.object(timeline, 'elapsed', return_value=90):
            self.assertEqual(timeline.control(0, SimpleNamespace(result=SimpleNamespace(error=None))), ord('q'))
        self.assertTrue(timeline.recovered)


class RecorderTest(unittest.TestCase):
    def test_preview_saves_no_images_then_recorded_source_and_output_keep_metadata(self):
        with tempfile.TemporaryDirectory() as temporary:
            trial = TrialSession(Path(temporary)/'session', context())
            frame, tracking, interaction, covered = scene(timestamp=time.perf_counter())
            trial.capture(frame, tracking.metadata)
            self.assertEqual(trial.writer.waiting.qsize(), 0)
            trial.key(ord('v'))
            timestamp = time.perf_counter()
            tracking = replace(tracking, metadata=replace(tracking.metadata, timestamp=timestamp))
            interaction = replace(interaction, metadata=tracking.metadata)
            target = covered.alpha > 0
            controller = SimpleNamespace(status=SimpleNamespace(state='partial'), replacement=target,
                                         fallback=~target)
            trial.capture(frame, tracking.metadata)
            trial.processed(frame, frame, tracking, interaction, controller, time.perf_counter_ns(), OperatorControls())
            trial.key(ord('v'))
            trial.close(0)
            records = [json.loads(line) for line in (trial.directory/'frames.jsonl').read_text().splitlines()]
            self.assertEqual({r['stream'] for r in records}, {'source','comparison'})
            self.assertTrue(all(r['frame']==tracking.metadata.frame_id and r['read_time']==timestamp for r in records))
            np.testing.assert_array_equal(cv2.imread(str(trial.directory/records[0]['path'])), frame)
            paired=next(r['paired_source_path'] for r in records if r['stream']=='comparison')
            np.testing.assert_array_equal(cv2.imread(str(trial.directory/paired)),frame)
            self.assertTrue(trial.manifest['clips'][0]['completed'])
            self.assertTrue(trial.manifest['writer_clean'])

    def test_pending_pre_record_frame_and_interrupted_clip_are_not_approved(self):
        with tempfile.TemporaryDirectory() as temporary:
            trial = TrialSession(Path(temporary)/'session', context())
            frame, tracking, _, _ = scene(timestamp=0)
            trial.key(ord('v'))
            trial.capture(frame, tracking.metadata)
            trial.close(0)
            self.assertFalse(trial.manifest['clips'][0]['completed'])
            self.assertFalse(list(trial.directory.glob('clips/**/*.png')))
            self.assertEqual(eligible_events(trial.manifest, trial.directory)[0], [])

    def test_bounded_writer_owns_pixels_drops_when_full_and_flushes(self):
        entered, release = threading.Event(), threading.Event()
        images = []
        def blocked(path, image, options):
            images.append(image.copy())
            entered.set()
            release.wait(3)
            return True
        with tempfile.TemporaryDirectory() as temporary, patch('scripts.integrated_validation.cv2.imwrite', side_effect=blocked):
            writer = FrameWriter(Path(temporary))
            frame, tracking, _, _ = scene()
            writer.submit('C001', 'source', tracking.metadata, frame)
            self.assertTrue(entered.wait(2))
            writer.submit('C001', 'source', tracking.metadata, frame)
            writer.submit('C001', 'source', tracking.metadata, frame)
            self.assertFalse(writer.submit('C001', 'source', tracking.metadata, frame))
            frame[:] = 0
            self.assertEqual(writer.waiting.qsize(), 2)
            release.set()
            self.assertTrue(writer.close())
            self.assertTrue(all(np.all(image==123) for image in images))
            self.assertEqual(writer.dropped['C001:source'], 1)

    def test_disk_failure_marks_clip_incomplete_and_recording_stays_stopped(self):
        with tempfile.TemporaryDirectory() as temporary, patch('scripts.integrated_validation.cv2.imwrite', return_value=False):
            trial = TrialSession(Path(temporary)/'session', context())
            trial.key(ord('v'))
            frame, tracking, _, _ = scene(timestamp=time.perf_counter())
            trial.capture(frame, tracking.metadata)
            trial.writer.thread.join(timeout=2)
            trial.key(-1)
            trial.key(ord('v'))
            self.assertIsNone(trial.current)
            trial.close(0)
            self.assertFalse(trial.manifest['writer_clean'])
            self.assertFalse(trial.manifest['clips'][0]['completed'])


class EvidenceTest(unittest.TestCase):
    def test_protocol_has_five_positive_ten_negative_and_auxiliary_cases(self):
        cases = scenarios()
        self.assertEqual(sum(c['primary'] and c['expected_confirmation'] for c in cases), 5)
        self.assertEqual(sum(c['primary'] and not c['expected_confirmation'] for c in cases), 10)
        self.assertEqual(len({c['scenario'] for c in cases}), len(cases))

    def test_event_matching_duplicates_extra_confirmations_and_denominators(self):
        positive = dict(clip_id='C001', primary=True, start_time=100.)
        negative = dict(clip_id='C002', primary=True, start_time=200.)
        def label(expected):
            return dict(visual_outcome='pass', events=[dict(event_id='E01', expected_confirmation=expected,
                                                          start_seconds=1., end_seconds=5.)])
        rows = [dict(type='processed', clip='C001', confirmation=True, read_time=102., interaction_generation=1),
                dict(type='processed', clip='C001', confirmation=True, read_time=103., interaction_generation=1),
                dict(type='processed', clip='C001', confirmation=True, read_time=104., interaction_generation=2),
                dict(type='processed', clip='C002', confirmation=True, read_time=202., interaction_generation=3)]
        result = score(context(), [(positive,label(True)),(negative,label(False))], rows)
        self.assertEqual(result['counts']['true_positive'], 1)
        self.assertEqual(result['counts']['false_positive'], 2)
        self.assertEqual(result['counts']['negative_events_with_trigger'], 1)
        self.assertEqual(result['precision'], 1/3)
        self.assertEqual(result['recall'], 1)
        self.assertEqual(result['false_triggers_per_negative_minute'], 15)
        empty = score(context(), [], [])
        self.assertIsNone(empty['precision'])
        self.assertIsNone(empty['recall'])

    def test_reviewed_failure_counts_but_unreviewed_and_unmeasured_do_not(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            clip = dict(clip_id='C001', scenario='hug', expected_confirmation=True, primary=True,
                        start_time=10.,end_time=20.,completed=True)
            manifest = dict(**context(), writer_clean=True, clips=[clip])
            cv2.imwrite(str(directory/'frame.png'),np.zeros((32,48,3),np.uint8))
            (directory/'frames.jsonl').write_text('\n'.join(json.dumps(dict(clip='C001',stream=s,path='frame.png'))
                                                          for s in ('source','comparison')))
            self.assertEqual(eligible_events(manifest,directory)[1], ['C001'])
            label = dict(**context(), clip_id='C001', reviewed=True, reviewer='test operator', visual_outcome='fail',
                events=[dict(start_seconds=1.,end_seconds=5.,expected_confirmation=True,event_id='E01')])
            path = directory/'S01_C001_hug.json'
            write_json(path,label)
            reviewed, excluded = eligible_events(manifest,directory)
            self.assertEqual(excluded, [])
            self.assertEqual(score(manifest,reviewed,[])['counts']['false_negative'], 1)
            label['visual_outcome']='unmeasured'
            write_json(path,label)
            self.assertEqual(eligible_events(manifest,directory)[0], [])

    def test_export_resamples_timestamp_gaps_without_changing_sources(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            image = np.full((32,48,3),123,np.uint8)
            cv2.imwrite(str(directory/'a.png'),image)
            records = [dict(clip='C001',stream='source',read_time=t,path='a.png') for t in (10.,10.4)]
            exports = export_clip(directory,dict(clip_id='C001'),records)
            video = cv2.VideoCapture(str(directory/exports[0]['path']))
            try:
                self.assertEqual(round(video.get(cv2.CAP_PROP_FRAME_COUNT)),5)
            finally:
                video.release()
            self.assertIn('not measured throughput',exports[0]['timing'])
            with self.assertRaises(ValueError):
                artifact(directory,'../outside.png')

    def test_local_review_requires_boundaries_and_preserves_operator_failure(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            clip = dict(clip_id='C001', scenario='hug', expected_confirmation=True,
                        primary=True,start_time=10.,end_time=20.,completed=True)
            manifest = dict(**context(), writer_clean=True, clips=[clip])
            write_json(directory/'session.json',manifest)
            cv2.imwrite(str(directory/'frame.png'),np.full((64,80,3),100,np.uint8))
            records=[dict(clip='C001',stream=s,frame=i,path='frame.png',read_time=t)
                for s in ('source','comparison') for i,t in enumerate((11.,15.),1)]
            (directory/'frames.jsonl').write_text('\n'.join(json.dumps(r) for r in records))
            args=SimpleNamespace(session=directory,clip='C001',reviewer='test operator',notes='synthetic failure',occlusions='none')
            with patch.object(cv2,'namedWindow'),patch.object(cv2,'imshow'),patch.object(cv2,'destroyWindow'),patch.object(
                    cv2,'getWindowProperty',return_value=1),patch.object(cv2,'waitKey',side_effect=map(ord,'yido2y')):
                self.assertEqual(review(args),0)
            label=json.loads((directory/'S01_C001_hug.json').read_text())
            self.assertEqual(label['visual_outcome'],'fail')
            self.assertEqual(label['events'][0]['start_seconds'],1)
            self.assertEqual(label['events'][0]['end_seconds'],5)
            self.assertEqual(len(eligible_events(manifest,directory)[0]),1)

    def test_evaluation_rejects_changed_settings_and_overlapping_annotations(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory=Path(temporary)
            clips=[dict(clip_id=f'C{i:03d}',scenario='hug',expected_confirmation=True,primary=True,
                start_time=10.,end_time=20.,completed=True,settings=dict(sensitivity=preset))
                for i,preset in ((1,'Standard'),(2,'High'))]
            manifest=dict(session='S02',split='evaluation',writer_clean=True,clips=clips)
            cv2.imwrite(str(directory/'frame.png'),np.zeros((32,48,3),np.uint8))
            (directory/'frames.jsonl').write_text('\n'.join(json.dumps(dict(clip=c['clip_id'],stream=s,path='frame.png'))
                for c in clips for s in ('source','comparison')))
            for c in clips:
                write_json(directory/f'S02_{c["clip_id"]}_hug.json',dict(session='S02',split='evaluation',
                    clip_id=c['clip_id'],reviewed=True,reviewer='test operator',visual_outcome='pass',
                    events=[dict(event_id='E01',start_seconds=1.,end_seconds=4.,expected_confirmation=True)]))
            with self.assertRaisesRegex(ValueError,'Evaluation settings changed'):
                eligible_events(manifest,directory)
            clips[1]['settings']=clips[0]['settings']
            path=directory/'S02_C001_hug.json'
            label=json.loads(path.read_text());label['events'].append(dict(label['events'][0],event_id='E02'))
            write_json(path,label)
            with self.assertRaisesRegex(ValueError,'nonoverlapping'):
                eligible_events(manifest,directory)

    def test_writer_cleanup_is_bounded_when_storage_is_blocked(self):
        entered,release=threading.Event(),threading.Event()
        def blocked(*args):
            entered.set();release.wait(5);return True
        with tempfile.TemporaryDirectory() as temporary,patch('scripts.integrated_validation.cv2.imwrite',side_effect=blocked):
            writer=FrameWriter(Path(temporary))
            frame,tracking,_,_=scene()
            writer.submit('C001','source',tracking.metadata,frame)
            self.assertTrue(entered.wait(2))
            started=time.perf_counter()
            try:
                self.assertFalse(writer.close())
                self.assertLess(time.perf_counter()-started,2.8)
            finally:
                release.set();writer.thread.join(timeout=2)

    def test_freeze_keeps_misses_and_evaluation_rejects_changed_runtime_before_camera(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory=Path(temporary)
            cv2.imwrite(str(directory/'frame.png'),np.zeros((32,48,3),np.uint8))
            settings=dict(model='lite',long_side=320,precision='float32',dilation=2,feather=2,sensitivity='Standard')
            clips=[dict(case,clip_id=f'C{i:03d}',completed=True,start_time=10.,end_time=20.,settings=settings)
                for i,case in enumerate(scenarios()[:15],1)]
            manifest=dict(**context(),clips=clips,settings=settings,writer_clean=True,runtime_sha256='recorded',
                          retention='local',scenarios=scenarios())
            write_json(directory/'session.json',manifest)
            (directory/'frames.jsonl').write_text('\n'.join(json.dumps(dict(clip=c['clip_id'],stream=s,path='frame.png'))
                for c in clips for s in ('source','comparison')))
            (directory/'observations.jsonl').write_text('')
            for c in clips:
                write_json(directory/f'S01_{c["clip_id"]}_{c["scenario"]}.json',dict(**context(),clip_id=c['clip_id'],
                    reviewed=True,reviewer='test operator',visual_outcome='fail',events=[dict(event_id='E01',
                    start_seconds=1.,end_seconds=5.,expected_confirmation=c['expected_confirmation'])]))
            with patch('scripts.integrated_validation.source_context',return_value=dict(runtime_sha256='recorded')),patch('builtins.print'):
                self.assertEqual(report(SimpleNamespace(session=directory,export=False,freeze=True)),0)
            result=json.loads((directory/'report.json').read_text())
            self.assertEqual(result['counts']['false_negative'],5)
            self.assertTrue((directory/'frozen.json').exists())
            args=SimpleNamespace(output=directory,session='S02',split='evaluation',index=0,near_metres=2.,far_metres=3.,
                lighting='synthetic',clothing='synthetic',startup_people_visible=True,notes='',frozen_session=directory)
            with patch('scripts.integrated_validation.source_context',return_value=dict(runtime_sha256='changed')),patch(
                    'scripts.integrated_validation.run_diagnostic') as runner:
                with self.assertRaisesRegex(ValueError,'Runtime changed'):
                    capture(args)
                runner.assert_not_called()


if __name__ == '__main__':
    unittest.main()
