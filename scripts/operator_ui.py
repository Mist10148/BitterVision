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


CANVAS_WIDTH, CANVAS_HEIGHT = 1200, 750
GUTTER, PANEL_Y, PANEL_MAX_HEIGHT = 16, 120, 420
FONT = cv2.FONT_HERSHEY_SIMPLEX
BACKGROUND, BAR, TEXT, MUTED, DARK_TEXT = (24, 24, 24), (38, 38, 38), (240, 240, 240), (165, 165, 165), (20, 20, 20)
GREEN, AMBER, ORANGE, RED, GRAY = (60, 140, 50), (0, 175, 240), (0, 120, 220), (45, 45, 205), (90, 90, 90)


def _put(canvas, line, org, scale=0.5, color=TEXT, thickness=1, max_width=None):
    """Draw text, shrinking it only when it would overflow its slot."""
    limit = (max_width or canvas.shape[1] - org[0]) - 4
    while scale > 0.3 and cv2.getTextSize(line, FONT, scale, thickness)[0][0] > limit:
        scale -= 0.02
    cv2.putText(canvas, line, org, FONT, scale, color, thickness, cv2.LINE_AA)


def status_tone(interaction, status):
    """One of disabled / threat / uncertain / candidate / idle, shared by both operator UIs."""
    state = interaction.state
    if state == InteractionState.DISABLED:
        return "disabled"
    if state in (InteractionState.CONFIRMED, InteractionState.RELEASING):
        return "threat" if interaction.identity_trusted else "uncertain"
    if state == InteractionState.CANDIDATE:
        return "candidate"
    return "uncertain" if status.startswith("TRACKING UNCERTAIN") else "idle"


TONE_COLORS = {"disabled": (GRAY, TEXT), "threat": (RED, TEXT), "uncertain": (ORANGE, DARK_TEXT),
               "candidate": (AMBER, DARK_TEXT), "idle": (GREEN, TEXT)}


def banner_colors(interaction, status):
    """(background, text) for the status banner: green idle, amber candidate, red covering."""
    return TONE_COLORS[status_tone(interaction, status)]


def _draw_header(output, interaction, controls, status):
    output[:44] = BAR
    _put(output, "BITTERVISION", (GUTTER, 30), 0.8, TEXT, 2)
    mode_on = interaction.state != InteractionState.DISABLED
    pills = ((f"DEFENSE {'ON' if mode_on else 'OFF'}", GREEN if mode_on else GRAY),
             (f"SENSITIVITY {controls.preset.name.upper()}", (90, 70, 40)))
    x = CANVAS_WIDTH - GUTTER
    for label, color in pills:
        width = cv2.getTextSize(label, FONT, 0.5, 1)[0][0] + 20
        x -= width
        cv2.rectangle(output, (x, 10), (x + width, 34), color, -1)
        _put(output, label, (x + 10, 27), 0.5)
        x -= 8
    background, foreground = banner_colors(interaction, status)
    output[44:92] = background
    text_width = CANVAS_WIDTH - 2 * GUTTER
    if interaction.state == InteractionState.CANDIDATE:
        bar_x, text_width = CANVAS_WIDTH - GUTTER - 240, text_width - 256
        progress = max(0.0, min(1.0, interaction.progress))
        cv2.rectangle(output, (bar_x, 60), (bar_x + 240, 76), DARK_TEXT, 1)
        cv2.rectangle(output, (bar_x + 2, 62), (bar_x + 2 + int(236 * progress), 74), DARK_TEXT, -1)
    _put(output, status, (GUTTER, 76), 0.75, foreground, 2, text_width)


def _draw_panels(output, frame, covered_frame, filtered_colors):
    """Scale only the comparison images; borders and titles sit outside their pixels."""
    height, width = frame.shape[:2]
    scale = min((CANVAS_WIDTH - 3 * GUTTER) / (2 * width), PANEL_MAX_HEIGHT / height)
    size = (max(1, int(width * scale)), max(1, int(height * scale)))
    left = (CANVAS_WIDTH - 2 * size[0] - GUTTER) // 2
    panels = ((frame, "ORIGINAL", (BAR, TEXT)), (covered_frame, "FILTERED", filtered_colors))
    for index, (image, title, (color, title_color)) in enumerate(panels):
        x = left + index * (size[0] + GUTTER)
        cv2.rectangle(output, (x - 1, PANEL_Y - 25), (x + size[0], PANEL_Y + size[1]), color, 1)
        output[PANEL_Y - 24:PANEL_Y, x:x + size[0]] = color
        output[PANEL_Y:PANEL_Y + size[1], x:x + size[0]] = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        _put(output, title, (x + 8, PANEL_Y - 7), 0.5, title_color, 1, size[0] - 8)
    return PANEL_Y + size[1]


def _draw_footer(output, top, lines, controls, reconstruction):
    y = top + 30
    for line, color in lines:
        _put(output, line, (GUTTER, y), 0.48, color)
        y += 22
    output[CANVAS_HEIGHT - 36:] = BAR
    camera_help = "  c camera  |  i inspect  |" if reconstruction is not None else ""
    keys = (f"d defense  |  r reset  |{camera_help}  [ / ] sensitivity  |  g details {'ON' if controls.debug else 'OFF'}"
            "  |  q / Esc exit  |  1-6 / 0 scenarios  |  s still (--save-stills)")
    _put(output, keys, (GUTTER, CANVAS_HEIGHT - 13), 0.48, MUTED)


def render_operator(frame, tracking, interaction, covered, controls, timing, reconstruction=None):
    """Header, colored status banner, side-by-side panels, short footer; details only with g."""
    if tracking.metadata != interaction.metadata or tracking.metadata != covered.metadata:
        raise ValueError("Operator views must belong to the same frame")
    height, width = frame.shape[:2]
    if frame.shape != covered.frame.shape or (width, height) != (tracking.metadata.width, tracking.metadata.height):
        raise ValueError("Operator comparison must use source-sized aligned frames")
    output = np.full((CANVAS_HEIGHT, CANVAS_WIDTH, 3), BACKGROUND, np.uint8)
    status = operator_status(interaction, covered, tracking, reconstruction)
    _draw_header(output, interaction, controls, status)
    panel_bottom = _draw_panels(output, frame, covered.frame, banner_colors(interaction, status))
    reason = "; ".join(covered.reasons) if covered.status != "inactive" else interaction.reason
    if reconstruction is not None:
        reason = reconstruction.detail + " | " + reason
    lines = [(line, TEXT) for line in textwrap.wrap(reason, width=130)[:2]]
    if reconstruction is None:
        lines.append(("Presets provisional / uncalibrated | Reconstruction not connected", MUTED))
    else:
        lines.append((f"Presets uncalibrated | Reconstruction: {reconstruction.state.upper()} (cached where valid)"
                      " | after camera / scene changes press r", MUTED))
    if controls.debug:
        preset = controls.preset
        lines.append((f"Frame {tracking.metadata.frame_id} | Pair {interaction.active_pair} | torso <= {preset.proximity:.2f}"
                      f" / arm <= {preset.arm_distance:.2f} mean torso lengths", MUTED))
        lines.extend((line, MUTED) for line in timing.lines())
    _draw_footer(output, panel_bottom, lines, controls, reconstruction)
    return output
