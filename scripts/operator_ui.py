"""OpenCV operator presentation, provisional presets, and application timing."""

from collections import deque
from dataclasses import dataclass, replace
import math
import textwrap

import cv2
import numpy as np

try:
    from .hug_evidence import HugEvidenceConfig
    from .interaction import InteractionState
except ImportError:
    from hug_evidence import HugEvidenceConfig
    from interaction import InteractionState


@dataclass(frozen=True)
class SensitivityPreset:
    name: str
    proximity: float
    arm_distance: float

    def evidence_config(self):
        return replace(HugEvidenceConfig(), proximity=self.proximity, arm_distance=self.arm_distance)


PRESETS = (SensitivityPreset("Low", 1.25, 0.40), SensitivityPreset("Standard", 1.50, 0.50),
           SensitivityPreset("High", 1.75, 0.60))
TRACKBAR = "Sensitivity: 0 Low / 1 Standard / 2 High"


class OperatorControls:
    """Callbacks queue values; the processing loop alone applies them."""

    def __init__(self):
        self.sensitivity = 1
        self.requested = 1
        self.debug = False

    @property
    def preset(self):
        return PRESETS[self.sensitivity]

    def request(self, value):
        self.requested = max(0, min(2, int(value)))

    def step(self, delta):
        self.request(self.requested + delta)

    def apply_pending(self):
        if self.requested == self.sensitivity:
            return False
        self.sensitivity = self.requested
        return True


class OperatorTiming:
    """Successful distinct submissions, never redraw FPS or sensor latency."""

    def __init__(self):
        self.submissions = deque()
        self.ages_ms = deque(maxlen=120)
        self.cover_delays_ms = deque(maxlen=120)
        self.pending = None
        self.last_frame_id = None
        self.last_submission = None
        self.generation = None

    def clear_pending(self):
        self.pending = None

    def observe(self, interaction, now):
        if not math.isfinite(now):
            raise ValueError("Timing clock must be finite")
        if interaction.interaction_generation != self.generation:
            self.clear_pending()
            self.generation = interaction.interaction_generation
        if interaction.state not in (InteractionState.CONFIRMED, InteractionState.RELEASING):
            self.clear_pending()
        if interaction.confirmation_event is not None:
            self.pending = (interaction.interaction_generation, now)

    def submit(self, frame_id, read_time, now, covered):
        if self.last_frame_id is not None and frame_id <= self.last_frame_id:
            return False
        if (not all(math.isfinite(v) for v in (read_time, now)) or now < read_time
                or (self.last_submission is not None and now <= self.last_submission)):
            raise ValueError("Submission times must be finite, ordered, and after the read")
        self.last_frame_id, self.last_submission = frame_id, now
        self.submissions.append(now)
        while self.submissions and self.submissions[0] < now - 2:
            self.submissions.popleft()
        self.ages_ms.append((now - read_time) * 1000)
        if (self.pending is not None and self.pending[0] == covered.interaction_generation
                and np.any(covered.alpha > 0)):
            self.cover_delays_ms.append((now - self.pending[1]) * 1000)
            self.clear_pending()
        return True

    @property
    def processed_rate(self):
        if len(self.submissions) < 2:
            return None
        return (len(self.submissions) - 1) / (self.submissions[-1] - self.submissions[0])

    def lines(self):
        def value(number, unit):
            return "N/A" if number is None else f"{number:.1f}{unit}"
        age = self.ages_ms[-1] if self.ages_ms else None
        delay = self.cover_delays_ms[-1] if self.cover_delays_ms else None
        return [f"Processed updates: {value(self.processed_rate, '/s')} (rolling 2s; distinct frames)",
                f"Latest completed app read-to-submit: {value(age, ' ms')} | confirmation-to-cover: {value(delay, ' ms')}",
                "Application timing includes event pumping; excludes sensor buffering / physical screen latency."]

    def summary(self):
        def stats(values):
            return "N/A (n=0)" if not values else f"n={len(values)} latest={values[-1]:.2f}ms p95={np.percentile(values, 95):.2f}ms"
        return f"Operator timing (last <=120 samples): app read-to-submit {stats(self.ages_ms)}; confirmation-to-cover {stats(self.cover_delays_ms)}"


def operator_status(interaction, covered, tracking, reconstruction=None):
    state = interaction.state
    if state == InteractionState.DISABLED:
        return "DISABLED - Single Defense Mode off"
    if state in (InteractionState.CONFIRMED, InteractionState.RELEASING):
        prefix = "RELEASING | " if state == InteractionState.RELEASING else ""
        if (interaction.blended_index is not None or covered.estimated) and covered.status in ("covering", "partial"):
            detail = (reconstruction.display if reconstruction is not None and reconstruction.display
                      else "POSSIBLE BLENDED PAIR - PARTIAL COVERAGE")
        elif not interaction.identity_trusted:
            detail = "TRACKING UNCERTAIN - cover suppressed"
        elif reconstruction is not None and reconstruction.display:
            detail = reconstruction.display
        else:
            detail = {"covering": "COVERING", "partial": "PARTIAL COVERAGE",
                      "unavailable": "COVER UNAVAILABLE"}.get(covered.status, covered.status.upper())
        return f"{prefix}EMOTIONAL THREAT DETECTED | {detail}"
    if state == InteractionState.CANDIDATE:
        return f"CANDIDATE | {interaction.qualifying_duration:.2f}s observed | {interaction.progress:.0%}"
    # Tracked IDs are exactly the observations hug evidence may pair; nothing here starts timing.
    tracked = sorted(o.track_id for o in tracking.observations if o.status in ("new", "matched"))
    if any(o.status == "ambiguous" for o in tracking.observations):
        return "TRACKING UNCERTAIN - identity ambiguous; no pair designated"
    if len(tracked) > 2:
        return f"{len(tracked)} PARTICIPANTS TRACKED - no partner pair designated; waiting for one qualifying pair"
    if len(tracked) == 2:
        return f"PAIR TRACKED - IDs {tracked[0]}/{tracked[1]} evaluating; no hug yet"
    unconfirmed = any(o.status == "unavailable" for o in tracking.observations)
    if tracked and tracking.lost_tracks:
        lost = max(tracking.lost_tracks, key=lambda track: track.last_seen)
        seen = "; another person seen, torso unconfirmed" if unconfirmed else ""
        return f"PARTNER TEMPORARILY LOST - ID {lost.track_id} unseen {lost.age_seconds:.1f}s; tracking ID {tracked[0]}{seen}"
    if unconfirmed:
        return "PARTICIPANT SEEN, TORSO NOT CONFIRMED - hips/shoulders not confidently in frame"
    if tracked:
        return f"ONE PARTICIPANT TRACKED (ID {tracked[0]}) - partner not detected; overlap can hide a person"
    if tracking.lost_tracks:
        return "TRACKING UNCERTAIN - participants lost; searching"
    return "SEARCHING - looking for one qualifying pair"


def render_operator(frame, tracking, interaction, covered, controls, timing, reconstruction=None):
    """Scale only the comparison images; draw readable labels and help afterward."""
    if tracking.metadata != interaction.metadata or tracking.metadata != covered.metadata:
        raise ValueError("Operator views must belong to the same frame")
    height, width = frame.shape[:2]
    if frame.shape != covered.frame.shape or (width, height) != (tracking.metadata.width, tracking.metadata.height):
        raise ValueError("Operator comparison must use source-sized aligned frames")
    # A stable minimum canvas width keeps help readable even for tiny test inputs.
    canvas_width = min(1200, max(960, width * 2))
    scale = min(1.0, canvas_width / (2 * width), 380 / height)
    panel_size = (max(1, int(width * scale)), max(1, int(height * scale)))
    original = cv2.resize(frame, panel_size, interpolation=cv2.INTER_AREA)
    filtered = cv2.resize(covered.frame, panel_size, interpolation=cv2.INTER_AREA)
    images = np.hstack((original, filtered))
    image_y = 162
    output = np.full((image_y + panel_size[1] + 180, canvas_width, 3), (32, 24, 30), np.uint8)
    # Bright accents frame the live feed without drawing over camera pixels.
    cv2.rectangle(output, (0, 0), (canvas_width, 6), (185, 242, 157), -1)
    cv2.rectangle(output, (0, 69), (canvas_width, 108), (57, 43, 54), -1)
    image_x = (canvas_width - images.shape[1]) // 2
    cv2.rectangle(output, (image_x - 3, image_y - 3),
                  (image_x + images.shape[1] + 2, image_y + images.shape[0] + 2), (185, 242, 157), -1)
    output[image_y:image_y + images.shape[0], image_x:image_x + images.shape[1]] = images

    def text(line, y, x=14, scale=0.53, color=(240, 240, 240)):
        cv2.putText(output, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)

    preset = controls.preset
    text(f"BITTERVISION  /  HUG DEFENSE {'OFF' if interaction.state == InteractionState.DISABLED else 'ON'}", 31, scale=0.75, color=(185, 242, 157))
    status = operator_status(interaction, covered, tracking, reconstruction)
    text(status, 60, scale=0.56, color=(100, 210, 255))
    text(f"SENSITIVITY: {preset.name.upper()}  |  Hug detection preset (uncalibrated)", 94, color=(235, 225, 244))
    if reconstruction is None:
        text("AI FILL: Reconstruction not connected", 128)
    else:
        text(f"AI FILL: {reconstruction.state.upper()}  |  Cached where valid", 128)
    text("01 / REALITY", 153, image_x + 8, color=(185, 242, 157))
    text("ORIGINAL", 153, image_x + 135, scale=0.42)
    text("02 / BITTERVISION", 153, image_x + panel_size[0] + 8, color=(185, 242, 157))
    text("FILTERED", 153, image_x + panel_size[0] + 180, scale=0.42)
    footer_y = image_y + panel_size[1] + 23
    # Bound text by character wrapping rather than shrinking the whole interface.
    reason = "; ".join(covered.reasons) if covered.status != "inactive" else interaction.reason
    if reconstruction is not None:
        reason = reconstruction.detail + " | " + reason
    reason_lines = textwrap.wrap(reason, width=105)[:2]
    for index, line in enumerate(reason_lines):
        text(line, footer_y + index * 22)
    for index, line in enumerate(timing.lines()):
        text(line, footer_y + 48 + index * 22, scale=0.48)
    camera_help = " | c reopen camera" if reconstruction is not None else ""
    text(f"d mode | r reset{camera_help} | [ / ] sensitivity | g debug | q / Esc exit", footer_y + 121)
    if reconstruction is not None:
        text("Camera moved? Press r to reset", 128, x=610, scale=0.43)
    text("1-6 scenarios | 0 ends interval | s explicit consented still (--save-stills required)", footer_y + 146, scale=0.48)
    return output
