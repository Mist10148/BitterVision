"""Thread-safe link between the unchanged OpenCV processing loop and a desktop UI.

The loop keeps running in its own thread. Its HighGUI calls (imshow, waitKey, window
properties) become data here, keys arrive through the loop's existing control_source
hook, and every operator frame is published as an immutable snapshot of real backend
values. Nothing in this module imports Qt, so it is testable headless.
"""

from collections import deque
from dataclasses import dataclass
import queue
import sys
import threading
import time

try:
    from .interaction import InteractionState
    from .operator_ui import operator_status, render_operator, status_tone
except ImportError:
    from interaction import InteractionState
    from operator_ui import operator_status, render_operator, status_tone

NO_KEY = 255
ESC = 27
STALE_SECONDS = 1.0


@dataclass(frozen=True)
class OperatorSnapshot:
    """One processed frame as the backend saw it; None means the backend has no value."""
    original: object
    filtered: object
    published_at: float
    frame_id: int
    status: str
    tone: str
    defense_on: bool
    interaction_state: str
    progress: float
    pair: tuple | None
    identity_trusted: bool
    reason: str
    cover_status: str
    sensitivity_index: int
    requested_index: int
    sensitivity_name: str
    torso_limit: float
    arm_limit: float
    debug: bool
    processed_rate: float | None
    read_to_submit_ms: float | None
    confirmation_to_cover_ms: float | None
    track_counts: tuple
    lost_tracks: int
    mean_visibility: float | None
    reconstruction_state: str | None
    reconstruction_detail: str | None


def tone_is_defending(interaction):
    return interaction.state != InteractionState.DISABLED


def _mean_visibility(tracking):
    """Mean MediaPipe landmark visibility over tracked people; not a tracking-confidence score."""
    values = [lm.visibility for o in tracking.observations if o.track_id is not None for lm in o.landmarks]
    return sum(values) / len(values) if values else None


def build_snapshot(frame, tracking, interaction, covered, controls, timing, reconstruction, now):
    status = operator_status(interaction, covered, tracking, reconstruction)
    counts = {}
    for observation in tracking.observations:
        counts[observation.status] = counts.get(observation.status, 0) + 1
    reason = "; ".join(covered.reasons) if covered.status != "inactive" else interaction.reason
    preset = controls.preset
    return OperatorSnapshot(
        original=frame.copy(), filtered=covered.frame.copy(), published_at=now,
        frame_id=tracking.metadata.frame_id, status=status, tone=status_tone(interaction, status),
        defense_on=tone_is_defending(interaction), interaction_state=interaction.state.value,
        progress=float(interaction.progress), pair=interaction.active_pair,
        identity_trusted=interaction.identity_trusted, reason=reason, cover_status=covered.status,
        sensitivity_index=controls.sensitivity, requested_index=controls.requested, sensitivity_name=preset.name,
        torso_limit=preset.proximity, arm_limit=preset.arm_distance, debug=controls.debug,
        processed_rate=timing.processed_rate,
        read_to_submit_ms=timing.ages_ms[-1] if timing.ages_ms else None,
        confirmation_to_cover_ms=timing.cover_delays_ms[-1] if timing.cover_delays_ms else None,
        track_counts=tuple(sorted(counts.items())), lost_tracks=len(tracking.lost_tracks),
        mean_visibility=_mean_visibility(tracking),
        reconstruction_state=reconstruction.state if reconstruction is not None else None,
        reconstruction_detail=reconstruction.detail if reconstruction is not None else None)


@dataclass(frozen=True)
class BridgeView:
    """What the UI reads on each tick."""
    version: int
    snapshot: OperatorSnapshot | None
    fallback: object | None
    debug_image: object | None
    reconstruction_image: object | None
    scenario: str | None
    started_at: float = 0.0
    confirmations: tuple = ()  # (monotonic time, pair) per backend confirmation event, oldest first


class OperatorBridge:
    def __init__(self, scenarios, clock=time.monotonic):
        self._scenarios = dict(scenarios)
        self._clock = clock
        self._lock = threading.Lock()
        self._keys = queue.Queue()
        self._version = 0
        self._snapshot = self._fallback = self._debug_image = self._reconstruction_image = None
        self._snapshot_dismissed = False
        self._scenario = None
        self._started_at = clock()
        self._confirmations = ()
        self.closed = threading.Event()
        self.logs = deque(maxlen=500)

    # UI side -------------------------------------------------------------
    def press(self, key):
        self._keys.put(int(key) & 0xFF)

    def dismiss_reconstruction(self):
        with self._lock:
            self._snapshot_dismissed = True
            self._reconstruction_image = None
            self._version += 1

    def view(self):
        with self._lock:
            return BridgeView(self._version, self._snapshot, self._fallback, self._debug_image,
                              self._reconstruction_image, self._scenario, self._started_at, self._confirmations)

    def is_stale(self, snapshot):
        return snapshot is None or self._clock() - snapshot.published_at > STALE_SECONDS

    # Loop side -----------------------------------------------------------
    def control_source(self, _now_ns, _reconstructor):
        """Hand the loop one queued key and mirror its scenario-interval rules exactly."""
        try:
            key = self._keys.get_nowait()
        except queue.Empty:
            return NO_KEY
        with self._lock:
            if key in self._scenarios:
                self._scenario = self._scenarios[key][0]
            elif key == ord("0"):
                self._scenario = None
            self._version += 1
        return key

    def renderer(self, frame, tracking, interaction, covered, controls, timing, reconstruction=None):
        """Keep the classic image (stills still save it) and publish the real state."""
        image = render_operator(frame, tracking, interaction, covered, controls, timing, reconstruction)
        snapshot = build_snapshot(frame, tracking, interaction, covered, controls, timing, reconstruction, self._clock())
        event = interaction.confirmation_event
        with self._lock:
            self._snapshot = snapshot
            if event is not None:  # the backend's own confirmation, counted once per event
                self._confirmations = self._confirmations + ((snapshot.published_at, event.pair),)
            self._version += 1
        return image

    def _show(self, name, image):
        with self._lock:
            if "snapshot" in name:
                if not self._snapshot_dismissed:
                    self._reconstruction_image = image.copy()
            elif "debug" in name:
                self._debug_image = image.copy()
            else:
                self._fallback = image.copy()
            self._version += 1

    def _destroy(self, name):
        with self._lock:
            if "snapshot" in name:
                self._reconstruction_image = None
            elif "debug" in name:
                self._debug_image = None
            self._version += 1

    def _named(self, name):
        if "snapshot" in name:
            with self._lock:
                self._snapshot_dismissed = False

    def _visible(self, name):
        if "snapshot" in name:
            with self._lock:
                return 0.0 if self._snapshot_dismissed else 1.0
        if "debug" in name:
            return 1.0
        return 0.0 if self.closed.is_set() else 1.0

    def highgui(self, cv2):
        return HeadlessHighGui(cv2, self)


class HeadlessHighGui:
    """Forwards everything to real cv2 except the window calls, which go to the bridge."""

    def __init__(self, cv2, bridge):
        self._cv2 = cv2
        self._bridge = bridge

    def __getattr__(self, name):
        return getattr(self._cv2, name)

    def namedWindow(self, name, *_):
        self._bridge._named(name)

    def imshow(self, name, image):
        self._bridge._show(name, image)

    def destroyWindow(self, name):
        self._bridge._destroy(name)

    def getWindowProperty(self, name, _prop):
        return self._bridge._visible(name)

    def waitKey(self, delay=0):
        # Real waitKey pumps events for `delay` ms; sleeping keeps the loop from spinning hot.
        time.sleep(max(delay, 1) / 1000)
        return -1

    def createTrackbar(self, *_):
        pass

    def setTrackbarPos(self, *_):
        pass


class LogTee:
    """Copy stdout/stderr lines into the bridge log while still printing them."""

    def __init__(self, stream, sink):
        self._stream = stream
        self._sink = sink
        self._partial = ""

    def write(self, text):
        self._stream.write(text)
        lines = (self._partial + text).split("\n")
        self._partial = lines.pop()
        self._sink.extend(line for line in lines if line.strip())
        return len(text)

    def flush(self):
        self._stream.flush()

    def __getattr__(self, name):
        return getattr(self._stream, name)


def tee_output(bridge):
    """Install the log tee; returns a function that restores the original streams."""
    original = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = LogTee(sys.stdout, bridge.logs), LogTee(sys.stderr, bridge.logs)

    def restore():
        sys.stdout, sys.stderr = original
    return restore
