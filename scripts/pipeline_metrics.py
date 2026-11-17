"""Numeric-only, bounded-memory telemetry for the reconstruction pipeline."""

from collections import Counter
import json
import math
from pathlib import Path
import platform
import time

import numpy as np


class Distribution:
    """Full-run 1 ms histogram, capped at a labeled overflow bin."""

    def __init__(self):
        self.bins = Counter()
        self.count = 0
        self.total = 0.0
        self.minimum = self.maximum = None

    def add(self, value):
        if not math.isfinite(value) or value < 0:
            raise ValueError('Timing samples must be finite and nonnegative')
        self.count += 1
        self.total += value
        self.minimum = value if self.minimum is None else min(self.minimum, value)
        self.maximum = value if self.maximum is None else max(self.maximum, value)
        self.bins[min(120000, math.ceil(value))] += 1

    def summary(self):
        def percentile(fraction):
            if not self.count:
                return None
            needed, total = math.ceil(self.count * fraction), 0
            for value, count in sorted(self.bins.items()):
                total += count
                if total >= needed:
                    return value if value < 120000 else None
        return dict(count=self.count, minimum=self.minimum, maximum=self.maximum,
                    mean=self.total / self.count if self.count else None,
                    p50_upper_ms=percentile(.5), p95_upper_ms=percentile(.95),
                    quantiles='1 ms upper bounds; values >=120000 ms use overflow bin',
                    overflow_count=self.bins[120000])


class PipelineMetrics:
    def __init__(self, directory, *, context=None):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.stream = (self.directory / 'events.jsonl').open('w', encoding='utf-8')
        self.started_ns = time.perf_counter_ns()
        self.last_flush = self.started_ns
        self.context = dict(context or {})
        self.counts = Counter()
        self.distributions = {}
        self.max_slots = Counter()
        self.windows = {}
        self.last_frame = None
        self.first_capture_ns = self.last_capture_ns = None
        self.first_display_ns = self.last_display_ns = None
        self.last_result = None
        self.confirmation = None
        self.awaiting_result = None
        self.worker_counts = {}
        self.last_worker_pid = None
        self.framework_allocated = self.framework_reserved = None
        self.bounds_ok = True
        self.closed = False

    def event(self, event, *, at_ns=None, **values):
        at_ns = time.perf_counter_ns() if at_ns is None else at_ns
        self.stream.write(json.dumps(dict(event=event, at_ns=at_ns, **values), allow_nan=False) + '\n')
        self.counts[event] += 1
        if event == 'capture':
            if self.first_capture_ns is None:
                self.first_capture_ns = at_ns
            self.last_capture_ns = at_ns
        if at_ns - self.last_flush >= 1_000_000_000:
            self.stream.flush()
            self.last_flush = at_ns

    def sample(self, name, milliseconds):
        self.distributions.setdefault(name, Distribution()).add(milliseconds)

    def window(self, now_ns):
        index = int(max(0, now_ns - self.started_ns) / 30_000_000_000)
        if index not in self.windows and len(self.windows) >= 120:
            del self.windows[min(self.windows)]
        return self.windows.setdefault(index, dict(processed=0, age=Distribution(), pending_age=Distribution()))

    def workers(self, perception, controller, now_ns):
        for name, owner in (('perception', perception), ('reconstruction', controller.worker), ('controller', controller)):
            stats = getattr(owner, 'statistics', None)
            if not isinstance(stats, dict):
                continue
            self.worker_counts[name] = stats
            for slot in ('active', 'pending', 'completion'):
                value = stats.get(slot, 0)
                self.max_slots[f'{name}_{slot}'] = max(self.max_slots[f'{name}_{slot}'], value)
                self.bounds_ok &= 0 <= value <= 1
        values = self.window(now_ns)
        age = self.worker_counts.get('controller', {}).get('pending_age_ms', 0)
        values['pending_age'].add(age)

    def interaction(self, interaction, now_ns):
        key = (interaction.metadata.scene_generation, interaction.interaction_generation)
        if self.confirmation is not None and self.confirmation['key'] != key:
            if not self.confirmation['replacement']:
                self.event('confirmation_ended_without_replacement', at_ns=now_ns)
            self.confirmation = None
        if interaction.confirmation_event is not None:
            self.confirmation = dict(key=key, at_ns=now_ns, covered=False, replacement=False)
            self.event('confirmation', at_ns=now_ns, scene=key[0], generation=key[1], pair=interaction.active_pair)

    def result(self, result, now_ns):
        if result is None or result.request.request_id == self.last_result:
            return
        self.last_result = result.request.request_id
        self.event('reconstruction_error' if result.error else 'reconstruction_accepted', at_ns=now_ns,
                   request=result.request.request_id, scene=result.request.metadata.scene_generation,
                   generation=result.request.interaction_generation, error=result.error,
                   total_ms=result.elapsed_ms, adapter_ms=result.adapter_ms,
                   load_ms=result.load_ms, warmup_ms=result.warmup_ms, provenance=result.provenance)
        if result.error:
            return
        self.sample('reconstruction_validated_ms', result.elapsed_ms)
        self.sample('reconstruction_adapter_ms', result.adapter_ms)
        pid = (result.provenance or {}).get('process_id')
        first = self.counts['reconstruction_accepted'] == 1 or (pid is not None and pid != self.last_worker_pid)
        self.last_worker_pid = pid
        request_index = (result.provenance or {}).get('engine_request_index')
        group = ('cold' if request_index == 1 else 'resident' if request_index is not None or not first
                 else 'unknown_startup')
        self.sample(f'{group}_reconstruction_validated_ms', result.elapsed_ms)
        if first:
            self.sample('first_accepted_process_validated_ms', result.elapsed_ms)
        if first:
            self.sample('model_load_ms', result.load_ms)
            self.sample('model_warmup_ms', result.warmup_ms)
        if self.awaiting_result is not None:
            self.event('accepted_result_superseded_before_display', at_ns=now_ns,
                       request=self.awaiting_result.request.request_id)
        self.awaiting_result = result
        provenance = result.provenance or {}
        for field, attribute in (('peak_allocated_bytes', 'framework_allocated'), ('peak_reserved_bytes', 'framework_reserved')):
            value = provenance.get(field)
            if isinstance(value, int):
                setattr(self, attribute, max(getattr(self, attribute) or 0, value))

    def invalidate(self, reason, now_ns):
        if self.awaiting_result is not None:
            self.event('accepted_result_invalidated_before_display', at_ns=now_ns,
                       request=self.awaiting_result.request.request_id)
        if self.confirmation is not None and not self.confirmation['replacement']:
            self.event('confirmation_ended_without_replacement', at_ns=now_ns)
        self.confirmation = self.awaiting_result = None
        self.event('invalidate', at_ns=now_ns, reason=reason)

    def displayed(self, metadata, covered, controller, now_ns):
        if self.last_frame is not None and metadata.frame_id <= self.last_frame:
            return
        self.last_frame = metadata.frame_id
        if self.first_display_ns is None:
            self.first_display_ns = now_ns
        self.last_display_ns = now_ns
        age_ms = (now_ns / 1e9 - metadata.timestamp) * 1000
        self.sample('app_read_to_submit_ms', age_ms)
        values = self.window(now_ns)
        values['processed'] += 1
        values['age'].add(age_ms)
        replacement = controller.replacement if controller is not None else None
        replacement_pixels = int(replacement.sum()) if replacement is not None else 0
        self.event('processed_display', at_ns=now_ns, frame=metadata.frame_id,
                   scene=metadata.scene_generation, source_time=metadata.timestamp, age_ms=age_ms,
                   replacement_pixels=replacement_pixels,
                   fallback_pixels=int(controller.fallback.sum()) if controller is not None else None)
        current = self.confirmation
        if current is not None:
            if not current['covered'] and np.any(covered.alpha > 0):
                self.sample('confirmation_to_cover_ms', (now_ns - current['at_ns']) / 1e6)
                current['covered'] = True
            if not current['replacement'] and replacement_pixels:
                self.sample('confirmation_to_replacement_ms', (now_ns - current['at_ns']) / 1e6)
                current['replacement'] = True
        result = self.awaiting_result
        if (result is not None and replacement is not None
                and np.any(replacement & result.generated_mask)):
            latency = (now_ns / 1e9 - result.request.submitted) * 1000
            if latency >= 0:
                self.sample('request_to_usable_display_ms', latency)
            self.event('reconstruction_displayed', at_ns=now_ns, request=result.request.request_id,
                       request_to_display_ms=latency if latency >= 0 else None)
            self.awaiting_result = None

    def finish(self, status, *, memory=None):
        if self.closed:
            return
        now_ns = time.perf_counter_ns()
        self.invalidate('shutdown', now_ns)
        elapsed = (now_ns - self.started_ns) / 1e9
        distributions = {name: values.summary() for name, values in self.distributions.items()}
        def rate(count, first, last):
            return (count - 1) * 1e9 / (last - first) if count > 1 and last > first else None
        def target(metric, limit, comparison='le'):
            value = distributions.get(metric, {}).get('p95_upper_ms')
            passed = value is not None and (value < limit if comparison == 'lt' else value <= limit)
            return dict(value=value, limit=limit, outcome='unmeasured' if value is None else 'pass' if passed else 'miss',
                        scope='application/fixture proxy; representative validation pending')
        summary = dict(version=1, context=self.context, python=platform.python_version(),
            elapsed_seconds=elapsed, exit_status=status, counts=dict(self.counts),
            capture_reads_per_second=rate(self.counts['capture'],self.first_capture_ns,self.last_capture_ns),
            distinct_processed_per_second=rate(self.counts['processed_display'],self.first_display_ns,self.last_display_ns),
            whole_run_processed_per_second=self.counts['processed_display'] / elapsed,
            distributions=distributions, max_queue_slots=dict(self.max_slots), queue_bounds_ok=bool(self.bounds_ok),
            final_worker_statistics=self.worker_counts, device_memory=memory,
            framework_peak_allocated_bytes=self.framework_allocated,
            framework_peak_reserved_bytes=self.framework_reserved,
            targets=dict(app_read_to_submit_proxy=target('app_read_to_submit_ms',250),
                         confirmation_to_cover_proxy=target('confirmation_to_cover_ms',100,'lt'),
                         confirmation_to_replacement_proxy=target('confirmation_to_replacement_ms',3000),
                         request_to_usable_display_proxy=target('request_to_usable_display_ms',3000)),
            windows=[dict(index=index, processed=value['processed'], age=value['age'].summary(),
                          interval_seconds=max(.001,min(30,elapsed-index*30)),
                          processed_per_second=value['processed'] / max(.001,min(30,elapsed-index*30)),
                          pending_age=value['pending_age'].summary()) for index,value in sorted(self.windows.items())],
            limits=['Application reads exclude sensor buffering; submission excludes physical screen presentation.',
                    'Controlled observations bypass MediaPipe estimation cost; real-scene quality remains unmeasured.',
                    'Histogram quantiles are conservative 1 ms upper bounds.'])
        processed_rate = summary['distinct_processed_per_second']
        summary['targets']['processed_rate_proxy'] = dict(value=processed_rate, limit=15,
             outcome='unmeasured' if processed_rate is None else 'pass' if processed_rate >= 15 else 'miss',
             scope='application/fixture proxy; representative validation pending')
        temporary = self.directory / 'summary.json.tmp'
        try:
            temporary.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding='utf-8')
            temporary.replace(self.directory / 'summary.json')
        finally:
            self.closed = True
            self.stream.close()
