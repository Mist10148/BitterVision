from dataclasses import replace
import multiprocessing
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace

import numpy as np

from scripts.pipeline_metrics import Distribution, PipelineMetrics
from scripts.inpaint_experiment import GpuSampler
from scripts.benchmark_pipeline import ControlledPoseEngine, FaultLamaEngine, FixtureCapture, Timeline, precision_probe
from scripts.reconstruction import LamaEngine
from scripts.perception_worker import PerceptionRequest
from tests.test_operator_ui import scene
from tests.test_reconstruction import result_for, request


class MetricsTest(unittest.TestCase):
    def test_summary_write_failure_still_closes_event_stream(self):
        with tempfile.TemporaryDirectory() as temporary:
            metrics=PipelineMetrics(Path(temporary)/'run')
            with patch.object(Path,'write_text',side_effect=OSError('storage unavailable')):
                with self.assertRaises(OSError):
                    metrics.finish(1)
            self.assertTrue(metrics.closed)
            self.assertTrue(metrics.stream.closed)

    def test_histogram_empty_quantiles_overflow_and_invalid_values(self):
        values = Distribution()
        self.assertIsNone(values.summary()['p95_upper_ms'])
        for value in range(1,101):
            values.add(value - .25)
        self.assertEqual(values.summary()['p95_upper_ms'],95)
        values.add(200000)
        self.assertEqual(values.summary()['maximum'],200000)
        self.assertEqual(values.summary()['overflow_count'],1)
        for value in (-1, np.nan, np.inf):
            with self.assertRaises(ValueError):
                values.add(value)

    def test_duplicate_redraws_do_not_add_samples_and_empty_metrics_are_unmeasured(self):
        with tempfile.TemporaryDirectory() as temporary:
            metrics = PipelineMetrics(Path(temporary) / 'run')
            frame, tracking, interaction, cover = scene(timestamp=10)
            metrics.displayed(tracking.metadata,cover,None,10_100_000_000)
            metrics.displayed(tracking.metadata,cover,None,10_200_000_000)
            metrics.finish(0)
            summary=json.loads((metrics.directory / 'summary.json').read_text())
            self.assertEqual(summary['counts']['processed_display'],1)
            self.assertEqual(summary['distributions']['app_read_to_submit_ms']['count'],1)
            self.assertEqual(summary['targets']['confirmation_to_cover_proxy']['outcome'],'unmeasured')
            self.assertEqual(summary['targets']['processed_rate_proxy']['outcome'],'unmeasured')

    def test_confirmation_generation_and_usable_display_boundaries(self):
        with tempfile.TemporaryDirectory() as temporary:
            metrics = PipelineMetrics(Path(temporary) / 'run')
            frame, tracking, interaction, cover = scene(timestamp=10)
            interaction=replace(interaction,confirmation_event=Mock())
            metrics.interaction(interaction,10_000_000_000)
            source=replace(request(),submitted=10.)
            result=result_for(source,elapsed=20)
            controller=Mock(replacement=result.generated_mask,fallback=~result.generated_mask)
            metrics.result(result,10_020_000_000)
            metrics.displayed(tracking.metadata,cover,controller,10_050_000_000)
            self.assertEqual(metrics.distributions['confirmation_to_cover_ms'].summary()['mean'],50)
            self.assertEqual(metrics.distributions['request_to_usable_display_ms'].count,1)
            self.assertEqual(metrics.counts['reconstruction_displayed'],1)
            metrics.result(result,10_060_000_000)
            self.assertEqual(metrics.counts['reconstruction_accepted'],1)
            metrics.invalidate('reset',10_100_000_000)
            self.assertIsNone(metrics.confirmation)
            metrics.finish(0)

    def test_full_run_rate_and_bounded_windows(self):
        with tempfile.TemporaryDirectory() as temporary:
            metrics=PipelineMetrics(Path(temporary) / 'run')
            metrics.event('capture',at_ns=1_000_000_000)
            metrics.event('capture',at_ns=2_000_000_000)
            for index in range(200):
                metrics.window(metrics.started_ns + index * 30_000_000_000)
            self.assertEqual(len(metrics.windows),120)
            metrics.finish(1)
            summary=json.loads((metrics.directory / 'summary.json').read_text())
            self.assertEqual(summary['capture_reads_per_second'],1)
            self.assertEqual(summary['exit_status'],1)

    def test_memory_retention_preserves_full_run_peak(self):
        sampler=GpuSampler(max_samples=2)
        samples=[dict(total_mib=6000,used_mib=value,free_mib=6000-value) for value in (5000,100,200)]
        with patch.object(sampler,'snapshot',side_effect=samples):
            for _ in range(3):
                sampler._sample()
        self.assertEqual(len(sampler.samples),2)
        self.assertEqual(sampler.peak_used,5000)
        self.assertIn('samples=3',sampler.summary())

    def test_worker_slot_overflow_is_preserved_as_failure(self):
        with tempfile.TemporaryDirectory() as temporary:
            metrics = PipelineMetrics(Path(temporary) / 'run')
            worker = SimpleNamespace(statistics=dict(active=2, pending=1, completion=0))
            controller = SimpleNamespace(worker=worker, statistics=dict(active=0, pending=0, completion=0))
            metrics.workers(worker, controller, time.perf_counter_ns())
            worker.statistics['active'] = 0
            metrics.workers(worker, controller, time.perf_counter_ns())
            metrics.finish(1)
            summary = json.loads((metrics.directory / 'summary.json').read_text())
            self.assertFalse(summary['queue_bounds_ok'])
            self.assertEqual(summary['max_queue_slots']['perception_active'], 2)

    def test_fixture_observations_follow_source_and_do_not_require_camera(self):
        timeline=Timeline(1)
        timeline.start=time.monotonic()-10
        capture=FixtureCapture(timeline)
        ok,frame=capture.read()
        self.assertTrue(ok)
        from scripts.perception import FrameMetadata
        now=time.perf_counter_ns()
        source=PerceptionRequest(FrameMetadata(1,now/1e9,640,480),now,frame)
        observed,elapsed,finished=ControlledPoseEngine()(source)
        self.assertEqual(len(observed.observations),2)
        self.assertEqual(observed.metadata,source.metadata)
        self.assertTrue(all(observation.mask.shape==(480,640) for observation in observed.observations))
        capture.release()
        self.assertFalse(capture.read()[0])

    def test_first_accepted_resident_result_is_not_classified_as_cold(self):
        with tempfile.TemporaryDirectory() as temporary:
            metrics = PipelineMetrics(Path(temporary) / 'run')
            result = result_for(request(), elapsed=20)
            result = replace(result, provenance=dict(result.provenance, process_id=123, engine_request_index=2))
            metrics.result(result, time.perf_counter_ns())
            self.assertIn('resident_reconstruction_validated_ms', metrics.distributions)
            self.assertNotIn('cold_reconstruction_validated_ms', metrics.distributions)
            self.assertEqual(metrics.distributions['first_accepted_process_validated_ms'].count, 1)
            metrics.finish(0)

    def test_fault_is_once_across_restarts_and_counts_actual_calls(self):
        injected = multiprocessing.get_context('spawn').Value('b', False)
        with patch.object(LamaEngine, '__init__', return_value=None), patch.object(LamaEngine, '__call__', return_value='ok'):
            engine = FaultLamaEngine(injected)
            engine.loaded = SimpleNamespace(torch=SimpleNamespace(cuda=SimpleNamespace(OutOfMemoryError=MemoryError)))
            source = request()  # Its request ID is irrelevant, including repeated/skipped IDs.
            self.assertEqual(engine(source, None), 'ok')
            self.assertEqual(engine(source, None), 'ok')
            with self.assertRaisesRegex(MemoryError, 'injected'):
                engine(source, None)
            self.assertTrue(injected.value)
            restarted = FaultLamaEngine(injected)
            for _ in range(4):
                self.assertEqual(restarted(source, None), 'ok')

    def test_probe_load_failure_is_not_reported_as_precision_incompatibility(self):
        with tempfile.TemporaryDirectory() as temporary, patch('scripts.benchmark_pipeline.load_model', side_effect=OSError('missing asset')):
            output = Path(temporary) / 'probe'
            self.assertEqual(precision_probe(output), 1)
            report = json.loads((output / 'precision.json').read_text())
            self.assertIsNone(report['compatible'])
            self.assertEqual(report['failed_stage'], 'load')


if __name__=='__main__':
    unittest.main()
