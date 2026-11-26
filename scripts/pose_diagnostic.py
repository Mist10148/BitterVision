"""Preview frame-aligned MediaPipe poses and per-person segmentation masks."""

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import math
from pathlib import Path
import statistics
import sys
import time
import textwrap
from types import SimpleNamespace

try:
    from .preview import _camera_index, _error, _open_camera
    from .perception import FrameMetadata, ParticipantTracker, adapt_result
    from .perception_worker import PerceptionWorker, PerceptionRequest
    from .hug_evidence import HugEvidenceCalculator
    from .interaction import InteractionMachine
    from .cover import CoverConfig, CoverStabilizer
    from .operator_ui import OperatorControls, OperatorTiming, TRACKBAR, render_operator
    from .reconstruction import ReconstructionController, ReconstructionWorker, ReconstructionConfig, render_snapshot
except ImportError:
    from preview import _camera_index, _error, _open_camera
    from perception import FrameMetadata, ParticipantTracker, adapt_result
    from perception_worker import PerceptionWorker, PerceptionRequest
    from hug_evidence import HugEvidenceCalculator
    from interaction import InteractionMachine
    from cover import CoverConfig, CoverStabilizer
    from operator_ui import OperatorControls, OperatorTiming, TRACKBAR, render_operator
    from reconstruction import ReconstructionController, ReconstructionWorker, ReconstructionConfig, render_snapshot


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATHS = {
    "lite": ROOT / ".models" / "pose_landmarker_lite.task",
    "full": ROOT / ".models" / "pose_landmarker_full.task",
}
MODEL_URLS = {
    "lite": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
    "full": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task",
}
LITE_SHA256 = "59929E1D1EE95287735DDD833B19CF4AC46D29BC7AFDDBBF6753C459690D574A"
MAX_POSES = 3
WARMUP_FRAMES = 30
LOW_VISIBILITY_THRESHOLD = 0.5
DISPLAY_MAX_SIZE = (1200, 760)
SCENARIOS = {
    ord("1"): ("apart", 2),
    ord("2"): ("approaching", 2),
    ord("3"): ("hugging", 2),
    ord("4"): ("separating", 2),
    ord("5"): ("crossing", 2),
    ord("6"): ("bystander", 3),
}
POSE_COLORS = ((40, 220, 255), (255, 180, 40), (80, 255, 90))
# Tracked skeletons take their color from the persistent ID; uncertain ones are thin gray.
TRACK_COLORS = POSE_COLORS + ((230, 90, 255), (60, 120, 255), (255, 255, 120))
UNCERTAIN_COLOR = (150, 150, 150)
POSE_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10),
    (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20), (11, 23),
    (12, 24), (23, 24), (23, 25), (25, 27), (27, 29), (29, 31), (27, 31),
    (24, 26), (26, 28), (28, 30), (30, 32), (28, 32),
)


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as model_file:
        for chunk in iter(lambda: model_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def _landmarker(mp, model_path, running_mode):
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(model_path),
            delegate=mp.tasks.BaseOptions.Delegate.CPU,
        ),
        running_mode=running_mode,
        num_poses=MAX_POSES,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_segmentation_masks=True,
    )
    return mp.tasks.vision.PoseLandmarker.create_from_options(options)


def _make_landmarker(mp, model_path):
    modes = mp.tasks.vision.RunningMode
    # IMAGE mode keeps the doctored second-pass input out of VIDEO-mode temporal state.
    return SecondPassLandmarker(mp, _landmarker(mp, model_path, modes.VIDEO),
                                _landmarker(mp, model_path, modes.IMAGE))


def _torso_px(pose, width, height):
    points = [(pose[i].x * width, pose[i].y * height) for i in (11, 12, 23, 24)]
    shoulder = ((points[0][0] + points[1][0]) / 2, (points[0][1] + points[1][1]) / 2)
    hip = ((points[2][0] + points[3][0]) / 2, (points[2][1] + points[3][1]) / 2)
    center = (shoulder[0] / 2 + hip[0] / 2, shoulder[1] / 2 + hip[1] / 2)
    return center, max(1.0, math.dist(shoulder, hip))


class SecondPassLandmarker:
    """When only one person is found, blank that person's mask and look once more for a partner.

    Overlapping people often hide the second pose from the detector; removing the first
    body exposes it. At most one extra pose is added, and only if its torso lies outside
    the blanked region and away from the first torso, so it cannot duplicate person one.
    """

    FILL = 127
    DILATION = 9  # px kernel; covers soft mask edges so the first body is not re-detected

    def __init__(self, mp, video, image):
        import cv2
        import numpy
        self.mp, self.cv2, self.np = mp, cv2, numpy
        self.video, self.image = video, image
        self.last_primary_ms = None
        self.last_second_ms = None

    def detect_for_video(self, image, timestamp_ms, recovery=None):
        started = time.perf_counter_ns()
        result = self.video.detect_for_video(image, timestamp_ms)
        self.last_primary_ms = (time.perf_counter_ns() - started) / 1e6
        self.last_second_ms = None
        self.last_guided = False
        poses = list(getattr(result, "pose_landmarks", None) or [])
        masks = list(getattr(result, "segmentation_masks", None) or [])
        # Runs on every one-person frame: hug timing needs pairs on consecutive frames.
        if len(poses) != 1 or len(masks) != 1:
            return result
        if recovery is not None:
            attempted, recovered, detector_ms = recovery(result, self.image)
            if attempted:
                self.last_second_ms = detector_ms
                self.last_guided = True
                return recovered
        np, cv2 = self.np, self.cv2
        rgb = np.asarray(image.numpy_view())
        mask = _mask_array(masks[0], np)
        if mask is None or rgb.ndim != 3 or mask.shape != rgb.shape[:2]:
            return result
        covered = cv2.dilate((mask > 0.5).astype(np.uint8), np.ones((self.DILATION, self.DILATION), np.uint8))
        doctored = rgb.copy()
        doctored[covered > 0] = self.FILL
        second_started = time.perf_counter_ns()
        extra = self.image.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB,
                                                data=np.ascontiguousarray(doctored)))
        self.last_second_ms = (time.perf_counter_ns() - second_started) / 1e6
        height, width = covered.shape
        first_center, first_length = _torso_px(poses[0], width, height)
        for pose, extra_mask in zip(getattr(extra, "pose_landmarks", None) or [],
                                    getattr(extra, "segmentation_masks", None) or []):
            if len(pose) != 33:
                continue
            (x, y), length = _torso_px(pose, width, height)
            if not all(math.isfinite(value) for value in (x, y, length)):
                continue
            inside = 0 <= x < width and 0 <= y < height and covered[int(y), int(x)]
            if inside or math.dist((x, y), first_center) < 0.5 * (length + first_length) / 2:
                continue
            return SimpleNamespace(pose_landmarks=poses + [pose], segmentation_masks=masks + [extra_mask])
        return result

    def close(self):
        try:
            self.video.close()
        finally:
            self.image.close()


def _bgr_to_rgb(frame, cv2, np):
    return np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


def _timestamp_ms(read_ns, start_ns, previous_ms):
    elapsed_ms = max(0, (read_ns - start_ns) // 1_000_000)
    return elapsed_ms if previous_ms is None else max(previous_ms + 1, elapsed_ms)


def _draw_pose_landmarks(cv2, display, poses, colors=None):
    height, width = display.shape[:2]
    low_visibility = []
    for pose_index, landmarks in enumerate(poses[:MAX_POSES]):
        color = colors[pose_index] if colors else POSE_COLORS[pose_index]
        thickness = 1 if color == UNCERTAIN_COLOR else 2
        points = []
        for landmark_index, landmark in enumerate(landmarks):
            x = int(round(landmark.x * width))
            y = int(round(landmark.y * height))
            point = (x, y) if 0 <= x < width and 0 <= y < height else None
            points.append(point)
            if point and getattr(landmark, "visibility", 1.0) < LOW_VISIBILITY_THRESHOLD:
                low_visibility.append((pose_index, landmark_index))
        for start, end in POSE_CONNECTIONS:
            if start < len(points) and end < len(points) and points[start] and points[end]:
                cv2.line(display, points[start], points[end], color, thickness, cv2.LINE_AA)
        for landmark_index, point in enumerate(points):
            if point is not None:
                visibility = getattr(landmarks[landmark_index], "visibility", 1.0)
                if visibility < LOW_VISIBILITY_THRESHOLD:
                    cv2.circle(display, point, 4, (0, 0, 255), -1, cv2.LINE_AA)
                    cv2.putText(
                        display,
                        str(landmark_index),
                        (point[0] + 4, point[1] - 4),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.4,
                        (0, 0, 255),
                        1,
                        cv2.LINE_AA,
                    )
                else:
                    cv2.circle(display, point, 3, color, -1, cv2.LINE_AA)
    return low_visibility


def _mask_array(mask, np):
    values = mask.numpy_view() if hasattr(mask, "numpy_view") else mask
    values = np.asarray(values)
    if values.ndim == 3 and values.shape[2] == 1:
        values = values[:, :, 0]
    if values.ndim != 2 or not np.isfinite(values).all():
        return None
    if values.size and (values.min() < 0 or values.max() > 1):
        return None
    return values.astype(np.float32, copy=False)


def _caption(cv2, panel, lines):
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.rectangle(panel, (0, 0), (panel.shape[1], len(lines) * 19 + 5), (0, 0, 0), -1)
    for index, line in enumerate(lines):
        cv2.putText(panel, line, (8, 22 + index * 19), font, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
    return panel


def _placeholder(cv2, frame, lines):
    return _caption(cv2, frame * 0, lines)


def _mask_overlay(cv2, frame, probability, np):
    heatmap = cv2.applyColorMap(np.uint8(np.clip(probability, 0, 1) * 255), cv2.COLORMAP_TURBO)
    alpha = probability[:, :, None] * 0.55
    return np.uint8(frame.astype(np.float32) * (1 - alpha) + heatmap.astype(np.float32) * alpha)


def _fit_dashboard(cv2, dashboard):
    height, width = dashboard.shape[:2]
    scale = min(1.0, DISPLAY_MAX_SIZE[0] / width, DISPLAY_MAX_SIZE[1] / height)
    if scale == 1.0:
        return dashboard
    size = (round(width * scale), round(height * scale))
    return cv2.resize(dashboard, size, interpolation=cv2.INTER_AREA)


def _tracking_label(observation):
    identity = f"ID {observation.track_id}" if observation.track_id is not None else "ID ?"
    return f"{identity} {observation.status}"


def _identity_color(observation):
    if observation.track_id is None:
        return UNCERTAIN_COLOR
    return TRACK_COLORS[(observation.track_id - 1) % len(TRACK_COLORS)]


def _skeleton_label(observation):
    """On-body label lines: status word always present, plus why a seen torso is unusable."""
    lines = [_tracking_label(observation)]
    if observation.status == "unavailable" and any("torso confidence" in r for r in observation.reasons):
        lines.append("torso unconfirmed")
    return lines


def _label_anchor(observation):
    if observation.torso_center is not None:
        return observation.torso_center
    if len(observation.landmarks) == 33:
        left, right = observation.landmarks[11], observation.landmarks[12]
        anchor = (left.x / 2 + right.x / 2, left.y / 2 + right.y / 2)
        if all(math.isfinite(value) for value in anchor):
            return anchor
    return None


def _build_dashboard(cv2, np, frame, result, sequence, read_ns, start_ns, scenario, warmup, tracking=None):
    poses = list(getattr(result, "pose_landmarks", None) or [])
    masks = list(getattr(result, "segmentation_masks", None) or [])
    height, width = frame.shape[:2]
    if tracking is not None:
        # Draw only validated, current-frame observations, keeping invalid slots empty.
        if (tracking.metadata.frame_id != sequence or tracking.metadata.timestamp != read_ns / 1e9
                or (tracking.metadata.width, tracking.metadata.height) != (width, height)):
            raise ValueError("Tracking result does not belong to the displayed frame")
        poses = [[SimpleNamespace(x=p.x / width, y=p.y / height, visibility=p.visibility)
                  for p in observation.landmarks] for observation in tracking.observations]
        masks = [observation.mask for observation in tracking.observations]
    source = frame.copy()
    colors = [_identity_color(o) for o in tracking.observations] if tracking is not None else None
    low_visibility = _draw_pose_landmarks(cv2, source, poses, colors)
    if tracking is not None:
        for observation in tracking.observations:
            anchor = _label_anchor(observation)
            if anchor is not None:
                lines = _skeleton_label(observation)
                for index, label in enumerate(lines):
                    text_width = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0]
                    # Keep the whole label inside the frame instead of clipping at the edge.
                    x = int(max(0, min(width - 1 - text_width, anchor[0])))
                    y = int(min(height - 1, max(100, anchor[1]) + index * 18))
                    # Dark outline keeps colored labels readable on any background.
                    cv2.putText(source, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
                    cv2.putText(source, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                                0.5, _identity_color(observation), 1, cv2.LINE_AA)
    active = f"interval={scenario[0]} expected={scenario[1]}" if scenario else "interval=none"
    warm = f"warm-up (first {WARMUP_FRAMES} processed)" if warmup else "timing active"
    header = [
        f"Frame {sequence} | {width}x{height} | APP READ +{(read_ns - start_ns) / 1e9:.3f}s",
        f"poses={len(poses)} masks={len(masks)} low-vis<0.5={len(low_visibility)} | {warm}",
        f"{active} | 1-6 mark, 0 ends, s saves (consent), q quits",
    ]
    if tracking is not None:
        ambiguous = sum(o.status == "ambiguous" for o in tracking.observations)
        unavailable = sum(o.status == "unavailable" for o in tracking.observations)
        header.append(f"ambiguous={ambiguous} unavailable={unavailable} lost={len(tracking.lost_tracks)}")
    source = _caption(cv2, source, header)

    panels = [source]
    counts_match = len(poses) == len(masks)
    for slot in range(MAX_POSES):
        if not counts_match:
            panel = _placeholder(cv2, frame, (
                f"Frame {sequence} | mask slot {slot}",
                f"COUNT MISMATCH: poses={len(poses)} masks={len(masks)}",
                "Overlay suppressed; no person attribution",
            ))
        elif slot >= len(masks):
            panel = _placeholder(cv2, frame, (
                f"Frame {sequence} | slot {slot}",
                "No mask for this result slot",
                "Empty panel cleared this frame",
            ))
        else:
            probability = None if masks[slot] is None else _mask_array(masks[slot], np)
            if probability is None:
                panel = _placeholder(cv2, frame, (
                    f"Frame {sequence} | mask slot {slot}",
                    "Invalid mask shape or probability values",
                    "Overlay suppressed",
                ))
            elif probability.shape != (height, width):
                panel = _placeholder(cv2, frame, (
                    f"Frame {sequence} | mask slot {slot}",
                    f"Unaligned mask {probability.shape[1]}x{probability.shape[0]}",
                    f"Source {width}x{height}; overlay suppressed",
                ))
            else:
                panel = _mask_overlay(cv2, frame, probability, np)
                panel = _caption(cv2, panel, (
                    f"Frame {sequence} | result slot {slot} | probability 0-1",
                    "Heatmap opacity follows probability; no threshold",
                    "Slot/color is frame-local; not a persistent identity",
                ))
        if tracking is not None and slot < len(tracking.observations):
            observation = tracking.observations[slot]
            panel = _caption(cv2, panel, (
                f"Frame {sequence} | slot {slot} | {_tracking_label(observation)} | color follows ID",
                "Source-aligned probability mask" if observation.mask is not None else "Mask unavailable; overlay suppressed",
                "; ".join(observation.reasons)[:100] or "Identity matching is provisional; validate with participants",
            ))
            cv2.rectangle(panel, (panel.shape[1] - 26, 6), (panel.shape[1] - 8, 24), _identity_color(observation), -1)
        panels.append(panel)
    return np.vstack((np.hstack(panels[:2]), np.hstack(panels[2:])))


def _timing_summary(values):
    if not values:
        return "n=0 (all samples were warm-up)"
    ordered = sorted(values)
    p95 = ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]
    return f"n={len(ordered)} p50={statistics.median(ordered):.2f} p95={p95:.2f} min={ordered[0]:.2f} max={ordered[-1]:.2f} ms"


def _append_evidence_panel(cv2, np, dashboard, evidence, tracking):
    if evidence.metadata != tracking.metadata:
        raise ValueError("Evidence does not belong to the displayed tracking frame")
    lines = ["HUG EVIDENCE (provisional; not confirmation) | P=proximity A=arms C=contact M=movement"]
    if not evidence.pairs:
        lines.append("Fewer than two eligible tracks; pair evidence unavailable")
    for pair in evidence.pairs[:3]:
        def summary(cue):
            value = "-" if cue.value is None else f"{cue.value:.3f}"
            return f"{cue.status} {value}"
        lines.extend((
            f"IDs {pair.pair[0]}/{pair.pair[1]} {pair.status} | P {summary(pair.proximity)} | A {summary(pair.arm)}"
            + (f" | C {summary(pair.contact)}" if pair.contact is not None else "") + f" | M {summary(pair.movement)}",
            f"P: {pair.proximity.reason} | A: {pair.arm.reason}",
            f"M: {pair.movement.reason}",
            "Arm features: " + (", ".join(pair.arm_features) or "none usable"),
        ))
    if len(evidence.pairs) > 3:
        lines.append(f"{len(evidence.pairs) - 3} more pairs omitted from diagnostic (model capacity is three people)")
    lines.extend(evidence.excluded_reasons[:3])
    lines = lines[:18]
    width = dashboard.shape[1]
    panel = np.zeros((len(lines) * 20 + 12, width, 3), dtype=np.uint8)
    for index, line in enumerate(lines):
        # Fit bounded text without changing the source-coordinate dashboard above it.
        limit = len(line)
        while cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)[0][0] > width - 16 and limit > 5:
            limit -= 1
            line = textwrap.shorten(lines[index], width=limit, placeholder="...")
        cv2.putText(panel, line, (8, 22 + index * 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack((dashboard, panel))


def _append_interaction_panel(cv2, np, dashboard, interaction, tracking):
    if interaction.metadata != tracking.metadata:
        raise ValueError("Interaction does not belong to the displayed tracking frame")
    pair = "/".join(map(str, interaction.active_pair)) if interaction.active_pair else "none"
    lines = [
        f"INTERACTION {interaction.state.value} | pair={pair} | identity trusted={interaction.identity_trusted}",
        f"Observed qualifying={interaction.qualifying_duration:.3f}s progress={interaction.progress:.0%} | generation={interaction.interaction_generation}",
        f"{interaction.reason} | d toggles mode, r resets (next frame)",
    ]
    width = dashboard.shape[1]
    panel = np.zeros((76, width, 3), dtype=np.uint8)
    for index, original in enumerate(lines):
        line, limit = original, len(original)
        while cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)[0][0] > width - 16 and limit > 5:
            limit -= 1
            line = textwrap.shorten(original, width=limit, placeholder="...")
        cv2.putText(panel, line, (8, 22 + index * 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack((dashboard, panel))


def _prepend_cover_panel(cv2, np, dashboard, frame, covered):
    """Keep comparison pixels clean; all labels live in separate strips."""
    height, width = frame.shape[:2]
    if covered.frame.shape != frame.shape or dashboard.shape[1] != 2 * width:
        raise ValueError("Cover comparison must use equal source-sized views")
    strip = np.zeros((90, 2 * width, 3), dtype=np.uint8)
    message = "EMOTIONAL THREAT DETECTED" if covered.status != "inactive" else "COVER INACTIVE"
    lines = [f"ORIGINAL | COVERED | Frame {covered.metadata.frame_id}",
             f"{message} | {covered.status.upper()} | pair={covered.active_pair}",
             "; ".join(covered.reasons)]
    for index, line in enumerate(lines):
        scale = min(0.5, (2 * width - 12) / max(1, cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 1, 1)[0][0]))
        cv2.putText(strip, line, (6, 20 + index * 27), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack((strip, np.hstack((frame, covered.frame)), dashboard))


class _Interval:
    def __init__(self, name, expected, min_sequence=0):
        self.name = name
        self.expected = expected
        self.min_sequence = min_sequence
        self.first_sequence = None
        self.last_sequence = None
        self.first_read_ns = None
        self.last_read_ns = None
        self.samples = 0
        self.pose_counts = Counter()
        self.mask_counts = Counter()
        self.expected_frames = 0
        self.inference_ms = []
        self.loop_ms = []

    def add(self, sequence, read_ns, pose_count, mask_count, inference_ms, loop_ms, warmup):
        if sequence < self.min_sequence:
            return
        if self.first_sequence is None:
            self.first_sequence = sequence
            self.first_read_ns = read_ns
        self.last_sequence = sequence
        self.last_read_ns = read_ns
        self.samples += 1
        self.pose_counts[pose_count] += 1
        self.mask_counts[mask_count] += 1
        self.expected_frames += pose_count == self.expected
        if not warmup:
            self.inference_ms.append(inference_ms)
            self.loop_ms.append(loop_ms)

    def report(self, start_ns):
        if not self.samples:
            return
        read_start = (self.first_read_ns - start_ns) / 1e9
        read_end = (self.last_read_ns - start_ns) / 1e9
        print(
            f"Interval {self.name}: frames={self.first_sequence}-{self.last_sequence} "
            f"app_read=+{read_start:.3f}s..+{read_end:.3f}s samples={self.samples} "
            f"expected_poses={self.expected} expected_count_frames={self.expected_frames} "
            f"miss_frames={self.samples - self.expected_frames} "
            f"pose_counts={dict(sorted(self.pose_counts.items()))} "
            f"mask_counts={dict(sorted(self.mask_counts.items()))} "
            f"inference_ms[{_timing_summary(self.inference_ms)}] "
            f"diagnostic_loop_ms[{_timing_summary(self.loop_ms)}]"
        )


def _save_still(cv2, dashboard, sequence, run_id):
    directory = ROOT / "captures" / "task14" / run_id
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"frame_{sequence:06d}.png"
    if not cv2.imwrite(str(path), dashboard):
        raise OSError(f"could not save annotated still to {path}")
    print(f"Saved consented annotated still: {path}")


def run_diagnostic(index, model_name, save_stills, cv2, mp, np, clock_ns=None, tracking=False,
                   hug_evidence=False, interaction=False, cover=False, operator=False, reconstruct=False, cover_config=None, long_side=320,
                   metrics=None, capture_factory=None, perception_factory=None, reconstruction_factory=None,
                   control_source=None, on_capture=None, on_processed=None, on_key=None, trial_status=None,
                   initial_sensitivity=1, operator_renderer=None):
    clock_ns = clock_ns or time.perf_counter_ns
    cover_config = cover_config or CoverConfig()
    model_path = MODEL_PATHS[model_name]
    landmarker = None
    capture = None
    window_created = False
    debug_created = False
    snapshot_created = False
    snapshot_id = None
    inspector_enabled = False
    reconstructor = None
    perception_worker = None
    capture_sequence = processed_count = stale_count = 0
    scene_generation = 0
    source_shape = None
    camera_error = None
    last_display_read_ns = None
    last_processed_metadata = None
    operator = operator or reconstruct
    controls = OperatorControls() if operator else None
    if controls is not None:
        controls.request(initial_sensitivity)
    timing = OperatorTiming() if operator else None
    cover = cover or operator
    status = 0
    sequence = 0
    active_interval = None
    start_ns = None
    previous_timestamp_ms = None
    tracker = ParticipantTracker() if tracking or hug_evidence or interaction or cover else None
    evidence_calculator = HugEvidenceCalculator() if hug_evidence or interaction or cover else None
    interaction_machine = InteractionMachine() if interaction or cover else None
    cover_stabilizer = CoverStabilizer() if cover else None
    interaction_enabled = True
    pending_reset = False
    last_dashboard = None
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")

    def close_window(name):
        try:
            cv2.destroyWindow(name)
        except cv2.error:
            try:
                visible = cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) >= 1
            except cv2.error:
                visible = False
            if visible:
                raise

    def clear_camera(reason):
        nonlocal capture, scene_generation, source_shape, camera_error, pending_reset
        if capture is not None:
            capture.release()
            capture = None
        scene_generation += 1
        source_shape = None
        camera_error = reason
        pending_reset = True
        invalidate_perception(clear_cache=True)

    def reopen_camera():
        nonlocal capture, camera_error
        clear_camera("CAMERA UNAVAILABLE - press c to reopen")
        try:
            capture = (capture_factory or _open_camera)(cv2, index)
        except Exception as exc:
            _error(index, f"camera reopen raised {type(exc).__name__}: {exc}", "Fix the connection and press c to retry.")
        if capture is not None:
            camera_error = None
            print(f"CAMERA REOPENED index={index} scene={scene_generation}")
        else:
            print(f"CAMERA UNAVAILABLE index={index}; press c to retry")

    def invalidate_perception(clear_cache=False, retry=False):
        nonlocal last_dashboard, last_display_read_ns
        nonlocal snapshot_created, snapshot_id, debug_created
        if metrics is not None:
            metrics.invalidate('pipeline reset' if clear_cache else 'interaction invalidation', clock_ns())
        perception_worker.invalidate(retry=retry)
        if clear_cache:
            reconstructor.reset(retry=retry)
        else:
            reconstructor.invalidate()
        tracker.reset()
        evidence_calculator.reset()
        interaction_machine.reset()
        cover_stabilizer.reset()
        timing.clear_pending()
        last_dashboard = last_display_read_ns = None
        if snapshot_created:
            close_window(snapshot_window)
            snapshot_created = False
            snapshot_id = None
        if debug_created:
            close_window(debug_window)
            debug_created = False

    try:
        if not model_path.is_file():
            raise FileNotFoundError(
                f"Pose model missing: {model_path}. Download {model_name} from {MODEL_URLS[model_name]}"
            )
        checksum = _sha256(model_path)
        if model_name == "lite" and checksum != LITE_SHA256:
            raise ValueError(f"Lite model checksum mismatch: {checksum}; expected {LITE_SHA256}")
        print(
            f"Model={model_name} path={model_path} sha256={checksum} "
            "delegate=CPU mode=VIDEO num_poses=3 segmentation_masks=True "
            "confidence=(0.5,0.5,0.5) second_pass=masked-partner"
        )
        if reconstruct:
            perception_worker = (perception_factory or PerceptionWorker)(model_path)
        else:
            landmarker = _make_landmarker(mp, model_path)
        if reconstruct:
            if reconstruction_factory is not None:
                reconstructor = reconstruction_factory()
            elif long_side != 320:
                reconstructor = ReconstructionController(ReconstructionWorker(ReconstructionConfig(long_side=long_side)))
            else:
                reconstructor = ReconstructionController()
            try:
                capture = (capture_factory or _open_camera)(cv2, index)
            except Exception as exc:
                _error(index, f"camera open raised {type(exc).__name__}: {exc}", "Fix the connection and press c to retry.")
            if capture is None:
                camera_error = "CAMERA UNAVAILABLE - press c to reopen"
        else:
            capture = (capture_factory or _open_camera)(cv2, index)
            if capture is None:
                return 1

        window = f"BitterVision {'operator' if operator else 'pose diagnostic'} - camera {index}"
        debug_window = f"BitterVision debug - camera {index}"
        snapshot_window = f"BitterVision reconstruction snapshot - camera {index}"
        cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
        window_created = True
        if operator:
            cv2.createTrackbar(TRACKBAR, window, controls.requested, 2, controls.request)
        start_ns = clock_ns()
        if save_stills:
            print(
                "Still capture enabled: obtain consent from every visible person before pressing s. "
                "Only the annotated still is saved locally under ignored captures/task14/."
            )
        else:
            print("Still capture disabled. Use --save-stills only after everyone visible has consented.")

        while True:
            loop_start_ns = clock_ns()
            if operator:
                if controls.apply_pending():
                    evidence_calculator = HugEvidenceCalculator(controls.preset.evidence_config())
                    pending_reset = True
                    if reconstruct:
                        invalidate_perception()
                if pending_reset:
                    timing.clear_pending()
            frame = None
            read_ns = clock_ns()
            capture_started_ns = read_ns
            if capture is not None:
                try:
                    ok, frame = capture.read()
                    read_ns = clock_ns()
                    if not ok or frame is None or frame.size == 0:
                        raise RuntimeError("camera frame read failed or returned an empty frame")
                except Exception as exc:
                    _error(index, f"camera read failed: {type(exc).__name__}: {exc}",
                           "Check the connection, permissions, and other camera apps; press c to reopen in reconstruction mode.")
                    if reconstruct:
                        clear_camera("CAMERA UNAVAILABLE - press c to reopen")
                        frame = None
                    else:
                        status = 1
                        break

            if frame is not None:
                capture_sequence += 1
                if metrics is not None:
                    metrics.sample('capture_read_ms', (read_ns - capture_started_ns) / 1e6)
                    metrics.event('capture', at_ns=read_ns, frame=capture_sequence)
            ready = frame is not None
            adapted = None
            if reconstruct:
                completion = None
                if frame is not None:
                    shape = frame.shape[:2]
                    if source_shape is not None and shape != source_shape:
                        scene_generation += 1
                        invalidate_perception(clear_cache=True)
                    source_shape = shape
                    height, width = shape
                    metadata = FrameMetadata(capture_sequence, read_ns / 1e9, width, height, scene_generation)
                    if on_capture is not None:
                        on_capture(frame, metadata)
                    accepted = perception_worker.submit(PerceptionRequest(metadata, read_ns, frame))
                    if metrics is not None and not accepted:
                        metrics.event('perception_submission_declined', at_ns=read_ns)
                    completion = perception_worker.poll()
                now_ns = clock_ns()
                ready = False
                if completion is not None and completion.error is None:
                    request = completion.request
                    m = request.metadata
                    ordered = (last_processed_metadata is None or (
                        m.frame_id > last_processed_metadata.frame_id and m.timestamp > last_processed_metadata.timestamp))
                    aligned = (m.scene_generation == scene_generation
                               and (m.height, m.width) == source_shape
                               and completion.perception.metadata == m)
                    fresh = request.read_ns <= completion.completed_ns <= now_ns and now_ns - request.read_ns <= 1_000_000_000
                    if ordered and aligned and fresh:
                        frame, read_ns, sequence = request.frame, request.read_ns, m.frame_id
                        adapted = completion.perception
                        result = None
                        inference_ms = completion.inference_ms
                        last_processed_metadata = m
                        ready = True
                        if metrics is not None:
                            metrics.sample('perception_model_ms', inference_ms)
                            if completion.primary_ms is not None:
                                metrics.sample('perception_primary_ms', completion.primary_ms)
                            if completion.second_ms is not None:
                                metrics.sample('perception_second_ms', completion.second_ms)
                            metrics.sample('source_to_perception_complete_ms', (completion.completed_ns - read_ns) / 1e6)
                            metrics.sample('perception_transport_ms', (now_ns - completion.completed_ns) / 1e6)
                    else:
                        stale_count += 1
                        if metrics is not None:
                            metrics.event('stale_perception', at_ns=now_ns, frame=m.frame_id)
                        invalidate_perception()
                if (not ready and last_display_read_ns is not None
                        and now_ns - last_display_read_ns > 1_000_000_000):
                    stale_count += 1
                    invalidate_perception()
                if completion is not None and completion.error:
                    if metrics is not None:
                        metrics.event('perception_error', at_ns=now_ns, error=completion.error)
                    print(f"PERCEPTION UNAVAILABLE: {completion.error}", file=sys.stderr)
                    invalidate_perception()
                if not ready:
                    dashboard = last_dashboard.copy() if last_dashboard is not None else np.zeros((180, 1100, 3), np.uint8)
                    if last_dashboard is None:
                        message = "WAITING FOR FRESH ALIGNED PERCEPTION"
                        if camera_error:
                            message = camera_error
                        elif perception_worker.error:
                            message = "PERCEPTION UNAVAILABLE - press r to retry"
                        elif stale_count:
                            message = "STALE PERCEPTION - waiting for aligned frame"
                        cv2.putText(dashboard, message, (15, 60), cv2.FONT_HERSHEY_SIMPLEX,
                                    0.65, (90, 220, 255), 1, cv2.LINE_AA)
                        cv2.putText(dashboard, f"Single Defense Mode {'ON' if interaction_enabled else 'OFF'}", (15, 85),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 1, cv2.LINE_AA)
                        cv2.putText(dashboard, "d mode | r reset | c reopen camera | [ / ] sensitivity | q / Esc exit", (15, 110),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 1, cv2.LINE_AA)
                        cv2.putText(dashboard, "After camera adjustment or scene change, press r to reset background", (15, 140),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 240, 240), 1, cv2.LINE_AA)
            else:
                sequence = capture_sequence
                timestamp_ms = _timestamp_ms(read_ns, start_ns, previous_timestamp_ms)
                previous_timestamp_ms = timestamp_ms
                rgb = _bgr_to_rgb(frame, cv2, np)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                inference_start_ns = clock_ns()
                result = landmarker.detect_for_video(mp_image, timestamp_ms)
                inference_end_ns = clock_ns()
                inference_ms = (inference_end_ns - inference_start_ns) / 1_000_000
            if ready:
                processing_started_ns = clock_ns() if metrics is not None else 0
                processed_count += 1
                pose_count = len(adapted.observations) if adapted is not None else len(getattr(result, "pose_landmarks", None) or [])
                mask_count = sum(o.mask is not None for o in adapted.observations) if adapted is not None else len(getattr(result, "segmentation_masks", None) or [])
                warmup = processed_count <= WARMUP_FRAMES
                scenario = (active_interval.name, active_interval.expected) if active_interval else None
                tracked = None
                if tracker is not None:
                    height, width = frame.shape[:2]
                    metadata = FrameMetadata(sequence, read_ns / 1e9, width, height, scene_generation)
                    tracked = tracker.update(adapted if adapted is not None else adapt_result(metadata, result, frame))
                if metrics is not None:
                    metrics.sample('tracking_ms', (clock_ns() - processing_started_ns) / 1e6)
                rules_started_ns = clock_ns() if metrics is not None else 0
                show_diagnostic = not operator or controls.debug
                dashboard = (_build_dashboard(cv2, np, frame, result, sequence, read_ns, start_ns, scenario, warmup, tracked)
                             if show_diagnostic else None)
                if evidence_calculator is not None:
                    evidence = evidence_calculator.update(tracked)
                    if show_diagnostic:
                        dashboard = _append_evidence_panel(cv2, np, dashboard, evidence, tracked)
                    if interaction_machine is not None:
                        interaction_result = interaction_machine.update(
                            tracked, evidence, enabled=interaction_enabled, reset=pending_reset)
                        if metrics is not None:
                            metrics.interaction(interaction_result, clock_ns())
                            metrics.sample('rules_ms', (clock_ns() - rules_started_ns) / 1e6)
                        if operator:
                            timing.observe(interaction_result, clock_ns() / 1e9)
                        pending_reset = False
                        if show_diagnostic:
                            dashboard = _append_interaction_panel(cv2, np, dashboard, interaction_result, tracked)
                        if cover:
                            cover_started_ns = clock_ns() if metrics is not None else 0
                            covered = cover_stabilizer.update(frame, tracked, interaction_result, cover_config)
                            if metrics is not None:
                                metrics.sample('cover_ms', (clock_ns() - cover_started_ns) / 1e6)
                            if not operator:
                                dashboard = _prepend_cover_panel(cv2, np, dashboard, frame, covered)
                        event = interaction_result.confirmation_event
                        if event is not None:
                            print(f"CONFIRMATION pair={event.pair[0]}/{event.pair[1]} frame={event.metadata.frame_id} "
                                  f"app_read=+{event.metadata.timestamp - start_ns / 1e9:.3f}s "
                                  f"generation={event.interaction_generation}")
                if operator:
                    if controls.debug:
                        if not debug_created:
                            cv2.namedWindow(debug_window, cv2.WINDOW_AUTOSIZE)
                            debug_created = True
                        cv2.imshow(debug_window, _fit_dashboard(cv2, dashboard))
                    elif debug_created:
                        close_window(debug_window)
                        debug_created = False
                    if reconstructor is not None:
                        composite_started_ns = clock_ns() if metrics is not None else 0
                        snapshot = reconstructor.update(frame, tracked, interaction_result, covered)
                        if metrics is not None:
                            metrics.sample('composition_ms', (clock_ns() - composite_started_ns) / 1e6)
                            metrics.result(snapshot, clock_ns())
                        available = snapshot is not None and snapshot.error is None
                        new_id = snapshot.request.request_id if available else None
                        if snapshot_created and not available:
                            close_window(snapshot_window)
                            snapshot_created = False
                            snapshot_id = None
                        if inspector_enabled and available:
                            if not snapshot_created:
                                cv2.namedWindow(snapshot_window, cv2.WINDOW_AUTOSIZE)
                                snapshot_created = True
                            if new_id != snapshot_id:
                                snapshot_id = new_id
                                print(f"RECONSTRUCTION snapshot-ready request={new_id} frame={snapshot.request.metadata.frame_id} "
                                      f"scene={snapshot.request.metadata.scene_generation} interaction={snapshot.request.interaction_generation} "
                                      f"total_ms={snapshot.elapsed_ms:.1f} adapter_ms={snapshot.adapter_ms:.1f}")
                                cv2.imshow(snapshot_window, render_snapshot(snapshot))
                        render_started_ns = clock_ns() if metrics is not None else 0
                        dashboard = (operator_renderer or render_operator)(frame, tracked, interaction_result, reconstructor.covered, controls, timing,
                                                    reconstruction=reconstructor.status)
                        if metrics is not None:
                            metrics.sample('render_ms', (clock_ns() - render_started_ns) / 1e6)
                    else:
                        dashboard = (operator_renderer or render_operator)(frame, tracked, interaction_result, covered, controls, timing)
            display_dashboard = dashboard
            if reconstruct:
                display_dashboard = np.vstack((dashboard, np.full((24, dashboard.shape[1], 3), 24, np.uint8)))
                label = (f"Captured {capture_sequence} | processed {processed_count} | "
                         f"pending replaced {perception_worker.replaced} | stale {stale_count} | "
                         f"worker discarded {perception_worker.discarded}")
                cv2.putText(display_dashboard, label, (14, display_dashboard.shape[0] - 6), cv2.FONT_HERSHEY_SIMPLEX,
                            0.45, (240, 240, 240), 1, cv2.LINE_AA)
            if trial_status is not None:
                strip = np.full((48, display_dashboard.shape[1], 3), 24, np.uint8)
                cv2.putText(strip, trial_status(), (10, 29), cv2.FONT_HERSHEY_SIMPLEX,
                            .48, (240, 240, 240), 1, cv2.LINE_AA)
                display_dashboard = np.vstack((display_dashboard, strip))
            cv2.imshow(window, display_dashboard if operator else _fit_dashboard(cv2, dashboard))
            key = cv2.waitKey(30 if reconstruct and capture is None else 1) & 0xFF
            if control_source is not None and key == 255:
                key = control_source(clock_ns(), reconstructor)
            if metrics is not None and key not in (-1, 255):
                metrics.event('control', at_ns=clock_ns(), key=key)
            if operator:
                # HighGUI backends may return -1 or raise after a native close.
                try:
                    window_visible = cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) >= 1
                except cv2.error:
                    window_visible = False
                if not window_visible:
                    window_created = False
                if debug_created:
                    try:
                        debug_visible = cv2.getWindowProperty(debug_window, cv2.WND_PROP_VISIBLE) >= 1
                    except cv2.error:
                        debug_visible = False
                    if not debug_visible:
                        controls.debug = False
                        debug_created = False
                if snapshot_created:
                    try:
                        snapshot_visible = cv2.getWindowProperty(snapshot_window, cv2.WND_PROP_VISIBLE) >= 1
                    except cv2.error:
                        snapshot_visible = False
                    if not snapshot_visible:
                        snapshot_created = False
                        snapshot_id = None
                        inspector_enabled = False
            else:
                window_visible = cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) >= 1
            submitted_ns = clock_ns()
            loop_ms = (submitted_ns - loop_start_ns) / 1_000_000
            if ready:
                if operator:
                    timing.submit(sequence, read_ns / 1e9, submitted_ns / 1e9, covered)
                if metrics is not None:
                    metrics.displayed(tracked.metadata, reconstructor.covered if reconstructor is not None else covered,
                                      reconstructor, submitted_ns)
                    metrics.sample('main_processing_ms', (submitted_ns - processing_started_ns) / 1e6)
                if on_processed is not None:
                    on_processed(frame, display_dashboard, tracked, interaction_result, reconstructor, submitted_ns, controls)
                last_dashboard = dashboard
                last_display_read_ns = read_ns

            if metrics is not None and reconstructor is not None:
                metrics.workers(perception_worker, reconstructor, submitted_ns)
            if on_key is not None:
                on_key(key, reconstructor)
            if active_interval and ready:
                active_interval.add(sequence, read_ns, pose_count, mask_count, inference_ms, loop_ms, warmup)
            if key in SCENARIOS:
                if active_interval and active_interval.name != SCENARIOS[key][0]:
                    active_interval.report(start_ns)
                    active_interval = None
                if active_interval is None:
                    active_interval = _Interval(*SCENARIOS[key], min_sequence=capture_sequence + 1 if reconstruct else 0)
                    print(f"Started {active_interval.name} interval; first sample is the next frame.")
            elif key == ord("0") and active_interval:
                active_interval.report(start_ns)
                active_interval = None
            elif key == ord("s"):
                if not save_stills:
                    print("Still not saved: restart with --save-stills after obtaining consent from everyone visible.")
                elif last_dashboard is None:
                    print("Still not saved: waiting for a fresh aligned comparison.")
                else:
                    _save_still(cv2, display_dashboard, sequence, run_id)
            elif reconstruct and key == ord("c"):
                reopen_camera()
            elif interaction_machine is not None and key in (ord("d"), ord("r")):
                if key == ord("d"):
                    interaction_enabled = not interaction_enabled
                else:
                    pending_reset = True
                    if reconstructor is not None:
                        scene_generation += 1
                if reconstruct:
                    invalidate_perception(clear_cache=key == ord("r"), retry=key == ord("r"))
                evidence_calculator.reset()

            if operator:
                if key in (ord("["), ord("]")):
                    controls.step(-1 if key == ord("[") else 1)
                    cv2.setTrackbarPos(TRACKBAR, window, controls.requested)
                elif key == ord("g"):
                    controls.debug = not controls.debug
                elif key == ord("i") and reconstruct:
                    inspector_enabled = not inspector_enabled
                    if not inspector_enabled and snapshot_created:
                        close_window(snapshot_window)
                        snapshot_created = False
                        snapshot_id = None

            if key == ord("q") or (operator and key == 27) or not window_visible:
                break

    except KeyboardInterrupt:
        print("Pose diagnostic interrupted; releasing camera and model.")
    except Exception as exc:
        _error(index, f"pose diagnostic failed: {type(exc).__name__}: {exc}", "Check the model file, run the documented pose environment check, and retry.")
        status = 1
        if metrics is not None:
            metrics.event('application_error', error=f'{type(exc).__name__}: {exc}')
    finally:
        if active_interval and start_ns is not None:
            active_interval.report(start_ns)
        if capture is not None:
            try:
                capture.release()
            except Exception as exc:
                print(f"Warning: could not release camera index {index}: {exc}", file=sys.stderr)
                status = 1
        if window_created:
            try:
                close_window(window)
            except Exception as exc:
                print(f"Warning: could not close diagnostic window: {exc}", file=sys.stderr)
                status = 1
        if debug_created:
            try:
                close_window(debug_window)
            except Exception as exc:
                print(f"Warning: could not close debug window: {exc}", file=sys.stderr)
                status = 1
        if snapshot_created:
            try:
                close_window(snapshot_window)
            except Exception as exc:
                print(f"Warning: could not close snapshot window: {exc}", file=sys.stderr)
                status = 1
        if reconstructor is not None:
            warning = reconstructor.worker.close()
            if warning:
                print(f"Warning: {warning}", file=sys.stderr)
                status = 1
        if perception_worker is not None:
            warning = perception_worker.close()
            print(f"Perception summary: captured={capture_sequence} processed={processed_count} "
                  f"pending_replaced={perception_worker.replaced} stale={stale_count} worker_discarded={perception_worker.discarded}")
            if warning:
                print(f"Warning: {warning}", file=sys.stderr)
                status = 1
        if landmarker is not None:
            try:
                landmarker.close()
            except Exception as exc:
                print(f"Warning: could not close pose model: {exc}", file=sys.stderr)
                status = 1
        if sequence:
            print(f"Diagnostic summary: captured={capture_sequence} processed={processed_count}; first {WARMUP_FRAMES} processed frames flagged as warm-up.")
        if operator:
            print(timing.summary())
        if metrics is not None:
            if reconstructor is not None and perception_worker is not None:
                metrics.workers(perception_worker, reconstructor, clock_ns())
            metrics.context['completed_source_reads'] = capture_sequence
            metrics.context['completed_processed_frames'] = processed_count
            # The caller finalizes after stopping its optional GPU sampler.
    return status


def _run_qt(args, cv2, mp, np, cover_config, metrics):
    try:
        try:
            from .qt_operator import run_qt_operator
        except ImportError as exc:
            if 'PySide6' in str(exc):
                raise
            from qt_operator import run_qt_operator
    except ImportError as exc:
        _error(args.index, f"Qt dashboard unavailable: {exc}", "Install requirements-ui.txt into the project .venv, or omit --ui qt.")
        return 1
    return run_qt_operator(run_diagnostic, cv2, mp, np, SCENARIOS, args.index, args.model, args.save_stills,
                           args.reconstruct, cover_config=cover_config, long_side=args.long_side, metrics=metrics)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=_camera_index, default=0, help="OpenCV camera index (default: 0)")
    parser.add_argument("--model", choices=tuple(MODEL_PATHS), default="lite", help="local official model size (default: lite)")
    parser.add_argument("--save-stills", action="store_true", help="enable the s key to save consented annotated stills privately")
    parser.add_argument("--tracking", action="store_true", help="show conservative persistent IDs and uncertain associations")
    parser.add_argument("--hug-evidence", action="store_true", help="show per-pair hug cues (enables tracking; no confirmation)")
    parser.add_argument("--interaction", action="store_true", help="show timed hug states (enables tracking/evidence; d toggles, r resets)")
    parser.add_argument("--cover", action="store_true", help="cover the confirmed pair (enables tracking/evidence/interaction; d toggles, r resets)")
    parser.add_argument("--operator", action="store_true", help="operator comparison, controls and timing (enables the full cover pipeline)")
    parser.add_argument("--reconstruct", action="store_true", help="asynchronous perception and cached CUDA reconstruction (enables operator; r retries)")
    parser.add_argument("--dilation", type=float, default=2, help="cover dilation radius at 640x480 (default: 2)")
    parser.add_argument("--feather", type=float, default=2, help="outward feather radius at 640x480 (default: 2)")
    parser.add_argument('--long-side', type=int, default=320, help='reconstruction long-side cap (default: 320)')
    parser.add_argument('--metrics-output', type=Path, help='new directory for numeric telemetry and summary')
    parser.add_argument('--ui', choices=('opencv', 'qt'), default='opencv',
                        help='operator presentation: opencv (default) or the qt dashboard (needs requirements-ui.txt)')
    args = parser.parse_args(argv)
    try:
        cover_config = CoverConfig(dilation_radius=args.dilation, feather_radius=args.feather)
        ReconstructionConfig(long_side=args.long_side)
        if args.metrics_output and not args.reconstruct:
            parser.error('--metrics-output requires --reconstruct')
        if args.ui == 'qt' and not (args.operator or args.reconstruct):
            parser.error('--ui qt requires --operator or --reconstruct')
    except ValueError as exc:
        parser.error(str(exc))
    try:
        import cv2
        import mediapipe as mp
        import numpy as np
    except ImportError as exc:
        _error(args.index, f"vision package import failed: {exc}", "Use the project .venv interpreter and install the documented requirements.")
        return 1
    metrics = sampler = None
    if args.metrics_output is not None:
        try:
            from .pipeline_metrics import PipelineMetrics
            from .inpaint_experiment import GpuSampler
        except ImportError:
            from pipeline_metrics import PipelineMetrics
            from inpaint_experiment import GpuSampler
        metrics = PipelineMetrics(args.metrics_output, context=dict(source='camera', display='native submission', long_side=args.long_side))
        sampler = GpuSampler(max_samples=4)
        sampler.start()
    status = 1
    try:
        if args.ui == 'qt':
            status = _run_qt(args, cv2, mp, np, cover_config, metrics)
            return status
        status = run_diagnostic(args.index, args.model, args.save_stills, cv2, mp, np,
                              tracking=args.tracking, hug_evidence=args.hug_evidence, interaction=args.interaction,
                              cover=args.cover, operator=args.operator, reconstruct=args.reconstruct, cover_config=cover_config,
                              long_side=args.long_side, metrics=metrics)
        return status
    finally:
        if sampler is not None:
            sampler.stop()
        if metrics is not None:
            metrics.finish(status, memory=sampler.summary())



if __name__ == "__main__":
    raise SystemExit(main())
