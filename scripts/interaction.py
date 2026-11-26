"""Timestamp-based hug confirmation; no rendering effect or reconstruction work."""

from dataclasses import dataclass
from enum import Enum
import math

try:
    from .perception import FrameMetadata, TrackingResult
    from .hug_evidence import EvidenceResult
except ImportError:
    from perception import FrameMetadata, TrackingResult
    from hug_evidence import EvidenceResult


EPSILON = 1e-9


class InteractionState(str, Enum):
    DISABLED = "DISABLED"
    IDLE = "IDLE"
    CANDIDATE = "CANDIDATE"
    CONFIRMED = "CONFIRMED"
    RELEASING = "RELEASING"


@dataclass(frozen=True)
class InteractionConfig:
    # Observed hugging time, provisional from one recording; shorter for partial embraces.
    confirmation_duration: float = 0.8
    max_observation_gap: float = 0.2
    # Brief candidate misses pause rather than reset.
    unavailable_tolerance: float = 1.0
    release_delay: float = 1.5
    blend_hold: float = 8.0

    def __post_init__(self):
        if any(not math.isfinite(value) or value <= 0 for value in vars(self).values()):
            raise ValueError("Interaction durations must be finite and positive")


@dataclass(frozen=True)
class ConfirmationEvent:
    pair: tuple[int, int]
    metadata: FrameMetadata
    interaction_generation: int


@dataclass(frozen=True)
class InteractionResult:
    metadata: FrameMetadata
    state: InteractionState
    active_pair: tuple[int, int] | None
    qualifying_duration: float
    progress: float
    identity_trusted: bool
    reason: str
    interaction_generation: int
    confirmation_event: ConfirmationEvent | None = None
    blended_index: int | None = None


def _trusted(observation):
    if (observation.status != "matched" or observation.torso_center is None
            or observation.torso_length is None or len(observation.landmarks) != 33):
        return False
    if not math.isfinite(observation.torso_length) or observation.torso_length < 1:
        return False
    if not all(math.isfinite(value) for value in observation.torso_center):
        return False
    for index in (11, 12, 23, 24):
        point = observation.landmarks[index]
        if (not all(math.isfinite(value) for value in (point.x, point.y, point.visibility))
                or not 0.5 <= point.visibility <= 1):
            return False
        if point.presence is not None and (not math.isfinite(point.presence) or not 0.5 <= point.presence <= 1):
            return False
    return True


class InteractionMachine:
    def __init__(self, config: InteractionConfig | None = None):
        self.config = config or InteractionConfig()
        self._generation = 0
        self._previous: FrameMetadata | None = None
        self._enabled = False
        self._blocked_pair = None
        self._clear(False)

    def _clear(self, enabled):
        self._enabled = enabled
        self._state = InteractionState.IDLE if enabled else InteractionState.DISABLED
        self._pair = None
        self._duration = 0.0
        self._adverse_since = None
        self._blend_since = None
        self._pair_anchor = None
        self._strong_contact_seen = False
        self._weak_contact_since = None

    def _invalidate(self, enabled):
        self._generation += 1
        self._clear(enabled)

    def reset(self):
        """Invalidate work and ordering baseline, preserving monotonic generations."""
        self._invalidate(self._enabled)
        self._previous = None
        self._blocked_pair = None

    def _validate(self, tracking, evidence):
        metadata = tracking.metadata
        if metadata != evidence.metadata:
            raise ValueError("Tracking and evidence metadata must match")
        if self._previous and (metadata.frame_id <= self._previous.frame_id
                               or metadata.timestamp <= self._previous.timestamp):
            raise ValueError("Interaction frame IDs and timestamps must strictly increase")
        observations = {}
        for observation in tracking.observations:
            identity = observation.track_id
            if identity is not None:
                if identity in observations:
                    raise ValueError("Duplicate observation track IDs")
                observations[identity] = observation
        pairs = {}
        statuses = {"pass", "fail", "unavailable"}
        for pair in evidence.pairs:
            key = pair.pair
            if (len(key) != 2 or any(type(identity) is not int or identity < 1 for identity in key)
                    or key[0] >= key[1] or key in pairs):
                raise ValueError("Evidence pairs must be canonical, unique positive track IDs")
            required = tuple(cue for cue in (pair.proximity, pair.arm, pair.contact) if cue is not None)
            cues = required + (pair.movement,)
            if pair.status not in statuses or any(cue.status not in statuses for cue in cues):
                raise ValueError("Invalid evidence status")
            if any(cue.value is not None and not math.isfinite(cue.value) for cue in cues):
                raise ValueError("Evidence values must be finite when supplied")
            if pair.status == "pass" and (pair.movement.status == "fail" or any(
                    cue.status != "pass" or cue.value is None for cue in required)):
                raise ValueError("Passing pair must have measured passing cues and no movement failure")
            pairs[key] = pair
        trusted_ids = {identity for identity, observation in observations.items() if _trusted(observation)}
        return pairs, trusted_ids

    def _select(self, pairs, trusted_ids):
        if self._blocked_pair in pairs:
            blocked = pairs[self._blocked_pair]
            if blocked.status == "pass" and not self._weak_contact(blocked):
                self._blocked_pair = None
        passing = [key for key, pair in pairs.items()
                   if pair.status == "pass" and set(key) <= trusted_ids and key != self._blocked_pair]
        if len(passing) != 1:
            return "Multiple passing pairs; waiting for one pair" if passing else "Searching for one passing pair"
        self._generation += 1
        self._pair = passing[0]
        self._state = InteractionState.CANDIDATE
        return "Candidate started; observed qualifying time is zero"

    @staticmethod
    def _weak_contact(pair):
        return (pair.raised_only and pair.contact is not None and pair.contact.value is not None
                and pair.contact.value < .2)

    def _finish(self, metadata, trusted_ids, reason, event=None, blended_index=None):
        self._previous = metadata
        trusted = self._pair is not None and set(self._pair) <= trusted_ids
        return InteractionResult(metadata, self._state, self._pair, self._duration,
                                 min(1.0, self._duration / self.config.confirmation_duration),
                                 trusted, reason, self._generation, event, blended_index)

    def update(self, tracking: TrackingResult, evidence: EvidenceResult, *, enabled: bool,
               reset: bool = False) -> InteractionResult:
        pairs, trusted_ids = self._validate(tracking, evidence)
        metadata, previous = tracking.metadata, self._previous
        now = metadata.timestamp
        config = self.config
        scene_changed = previous is not None and (
            metadata.scene_generation, metadata.width, metadata.height, metadata.transform
        ) != (previous.scene_generation, previous.width, previous.height, previous.transform)
        if reset or scene_changed:
            self._blocked_pair = None
            self._invalidate(enabled)
            return self._finish(metadata, trusted_ids, "Explicit reset" if reset else "Scene coordinates changed")
        if not enabled:
            self._blocked_pair = None
            if self._enabled:
                self._invalidate(False)
            return self._finish(metadata, trusted_ids, "Interaction mode disabled")
        if not self._enabled:
            self._clear(True)
        if self._state == InteractionState.IDLE:
            return self._finish(metadata, trusted_ids, self._select(pairs, trusted_ids))

        gap = now - previous.timestamp
        trusted = set(self._pair) <= trusted_ids
        pair = pairs.get(self._pair)
        status = pair.status if pair is not None else "unavailable"
        passing = trusted and status == "pass"

        if trusted and self._pair:
            selected = [o for o in tracking.observations if o.track_id in self._pair]
            self._pair_anchor = (tuple(sum(o.torso_center[i] for o in selected) / 2 for i in (0, 1)),
                                 sum(o.torso_length for o in selected) / 2)

        if self._state == InteractionState.CANDIDATE:
            expired_pause = (self._adverse_since is not None
                             and now - self._adverse_since > config.unavailable_tolerance + EPSILON)
            invalid_reason = None
            if gap > config.max_observation_gap + EPSILON:
                invalid_reason = "Candidate observation gap exceeded limit"
            elif trusted and pair is not None and pair.proximity.status == "fail":
                # Only moving apart resets; a momentary contact or arm miss inside a hug just pauses.
                invalid_reason = "Candidate pair separated"
            elif expired_pause:
                invalid_reason = "Candidate pause tolerance exceeded (identity or evidence missing)"
            if invalid_reason:
                self._invalidate(True)
                selection = self._select(pairs, trusted_ids)
                return self._finish(metadata, trusted_ids, f"{invalid_reason}; {selection}")
            if not passing:
                # Blended or missing partner: pause without credit; only this pair's own evidence resumes it.
                if self._adverse_since is None:
                    self._adverse_since = now
                detail = "identity missing or ambiguous" if not trusted else "unavailable evidence"
                return self._finish(metadata, trusted_ids, f"Candidate paused; {detail} adds no time")
            # Each observed passing frame counts for its own sampling interval (at most max_observation_gap).
            self._duration += gap
            self._adverse_since = None
            if self._duration + EPSILON >= config.confirmation_duration:
                self._duration = config.confirmation_duration
                self._state = InteractionState.CONFIRMED
                self._strong_contact_seen = bool(pair.contact and pair.contact.value is not None
                                                 and pair.contact.value >= .2)
                event = ConfirmationEvent(self._pair, metadata, self._generation)
                return self._finish(metadata, trusted_ids, "Hug confirmed from observed qualifying time", event)
            return self._finish(metadata, trusted_ids, "Accumulating observed same-pair evidence")

        # A single nearby outline can be the two confirmed people merged by the detector.
        # Keep this distinct from trusted identity, bounded in time and never include bystanders.
        if trusted and pair is not None:
            if pair.contact is not None and pair.contact.value is not None and pair.contact.value >= .2:
                self._strong_contact_seen = True
            if self._strong_contact_seen and self._weak_contact(pair):
                if self._weak_contact_since is None:
                    self._weak_contact_since = now
                elif now - self._weak_contact_since >= .6 - EPSILON:
                    blocked = self._pair
                    self._invalidate(True)
                    self._blocked_pair = blocked
                    return self._finish(metadata, trusted_ids, "Contact weakened; interaction ended")
            elif pair.status == "pass":
                self._weak_contact_since = None

        if (not trusted and self._pair_anchor and len(tracking.observations) == 1
                and gap <= config.max_observation_gap + EPSILON):
            obs = tracking.observations[0]
            center, scale = self._pair_anchor
            if (obs.torso_center is not None and obs.torso_length is not None and obs.mask is not None
                    and math.dist(center, obs.torso_center) <= 1.5 * scale
                    and obs.torso_length >= 0.4 * scale):
                if self._blend_since is None:
                    self._blend_since = now
                if now - self._blend_since < config.blend_hold:
                    self._state = InteractionState.CONFIRMED
                    self._adverse_since = None
                    self._pair_anchor = (obs.torso_center, scale)
                    return self._finish(metadata, trusted_ids, "Confirmed pair may be blended; current outline held",
                                        blended_index=obs.result_index)
        elif trusted:
            self._blend_since = None

        # Confirmed/releasing pair remains locked; interruption and recovery do not re-emit events.
        if gap > config.max_observation_gap + EPSILON and self._adverse_since is None:
            self._adverse_since = previous.timestamp
        if self._adverse_since is not None and now - self._adverse_since + EPSILON >= config.release_delay:
            self._invalidate(True)
            return self._finish(metadata, trusted_ids, "Release delay expired; interaction ended")
        if passing:
            self._adverse_since = None
            self._state = InteractionState.CONFIRMED
            return self._finish(metadata, trusted_ids, "Locked pair confirmed; same-pair evidence valid")
        if self._adverse_since is None:
            self._adverse_since = now
        if (not trusted or status == "fail"
                or now - self._adverse_since > config.unavailable_tolerance + EPSILON):
            self._state = InteractionState.RELEASING
            reason = "Locked identity uncertain" if not trusted else "Locked pair evidence failed or hold expired"
        else:
            # Once release has begun, unavailable evidence does not promote the state.
            reason = "Unavailable evidence; bounded hold, no positive evidence added"
        return self._finish(metadata, trusted_ids, reason)
