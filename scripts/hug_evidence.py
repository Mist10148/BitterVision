"""Explain current hug-like geometry and movement, without confirming interactions."""

from dataclasses import dataclass
from itertools import combinations
import math
from typing import Literal

import cv2
import numpy as np

try:
    from .perception import FrameMetadata, Observation, TrackingResult
except ImportError:
    from perception import FrameMetadata, Observation, TrackingResult


EvidenceStatus = Literal["pass", "fail", "unavailable"]


@dataclass(frozen=True)
class HugEvidenceConfig:
    visibility: float = 0.5
    proximity: float = 1.5
    arm_distance: float = 0.5
    movement_window: float = 0.5
    reference_tolerance: float = 0.2
    max_pair_gap: float = 0.2
    max_distance_increase: float = 0.25
    # Hugging bodies touch; people standing side by side do not. Provisional values from one
    # screen-crop recording: hugs median 0.05-0.06 contact, side by side / apart 0.00.
    contact: float = 0.01
    contact_dilation: float = 0.13  # outline growth in mean torso lengths before testing contact
    raised_wrist: float = 1.0  # allows a lower arm position in a partial embrace
    max_pair_scale_ratio: float = 2.2  # extreme apparent size differences are ambiguous in a 2-D view

    def __post_init__(self):
        if any(not math.isfinite(v) or v <= 0 for v in vars(self).values()):
            raise ValueError("Evidence thresholds must be finite and positive")
        if self.visibility > 1:
            raise ValueError("Visibility threshold must be at most one")
        if self.max_pair_scale_ratio < 1:
            raise ValueError("Pair scale ratio must be at least one")


@dataclass(frozen=True)
class CueEvidence:
    status: EvidenceStatus
    value: float | None
    reason: str


@dataclass(frozen=True)
class PairEvidence:
    pair: tuple[int, int]
    proximity: CueEvidence
    arm: CueEvidence
    movement: CueEvidence
    status: EvidenceStatus
    arm_features: tuple[str, ...] = ()
    contact: CueEvidence | None = None
    raised_only: bool = False


@dataclass(frozen=True)
class EvidenceResult:
    metadata: FrameMetadata
    pairs: tuple[PairEvidence, ...]
    excluded_reasons: tuple[str, ...]


def _cue(value, threshold, description):
    return CueEvidence("pass" if value <= threshold else "fail", value,
                       f"{description}: {value:.3f} <= {threshold:.3f}")


def _usable(point, threshold):
    values = (point.x, point.y, point.visibility)
    if point.presence is not None:
        values += (point.presence,)
    return (all(math.isfinite(v) for v in values)
            and threshold <= point.visibility <= 1
            and (point.presence is None or threshold <= point.presence <= 1))


def _segment_distance(center, start, end):
    dx, dy = end.x - start.x, end.y - start.y
    length = math.hypot(dx, dy)
    if length == 0:
        return math.dist(center, (start.x, start.y))
    ux, uy = dx / length, dy / length
    along = max(0.0, min(length, (center[0] - start.x) * ux + (center[1] - start.y) * uy))
    return math.dist(center, (start.x + along * ux, start.y + along * uy))


def _arm_evidence(first, second, scale, config):
    features, raised = [], []
    for source, target in ((first, second), (second, first)):
        shoulder_y = source.landmarks[11].y / 2 + source.landmarks[12].y / 2
        for side, elbow_index, wrist_index in (("left", 13, 15), ("right", 14, 16)):
            wrist, elbow = source.landmarks[wrist_index], source.landmarks[elbow_index]
            if not _usable(wrist, config.visibility):
                continue
            label = f"ID {source.track_id} {side}"
            features.append((math.dist((wrist.x, wrist.y), target.torso_center) / scale,
                             f"{label} wrist -> ID {target.track_id} torso"))
            if _usable(elbow, config.visibility):
                features.append((_segment_distance(target.torso_center, elbow, wrist) / scale,
                                 f"{label} forearm -> ID {target.track_id} torso"))
            height = (wrist.y - shoulder_y) / source.torso_length
            if math.isfinite(height) and height <= config.raised_wrist:
                raised.append(f"{label} wrist raised ({height:.2f} torso below shoulders)")
    features = [(value, label) for value, label in features if math.isfinite(value)]
    if not features:
        return CueEvidence("unavailable", None, "No usable wrist or forearm"), (), False
    minimum = min(value for value, _ in features)
    contributors = tuple(label for value, label in features if math.isclose(value, minimum, abs_tol=1e-9))
    cue = _cue(minimum, config.arm_distance, "Arm distance / pair scale")
    if cue.status == "fail" and raised:
        # Arms wrapped behind a partner's back sit far from their torso center but stay raised.
        return CueEvidence("pass", minimum, f"{cue.reason}; arms raised as in an embrace"), tuple(raised), True
    return cue, contributors, False


def _contact_evidence(first, second, scale, config):
    """Fraction of the smaller body outline touching the other (after slight growth)."""
    if first.mask is None or second.mask is None or first.mask.shape != second.mask.shape:
        return CueEvidence("unavailable", None, "Body outline missing for contact")
    a, b = first.mask > 0.5, second.mask > 0.5
    smaller = min(int(a.sum()), int(b.sum()))
    if smaller == 0:
        return CueEvidence("unavailable", None, "Empty body outline")
    size = max(3, int(round(config.contact_dilation * scale)) | 1)
    grown = cv2.dilate(a.astype(np.uint8), np.ones((size, size), np.uint8)).astype(bool)
    value = float((grown & b).sum() / smaller)
    passed = value >= config.contact
    return CueEvidence("pass" if passed else "fail", value,
                       f"Body contact: {value:.3f} {'>=' if passed else '<'} {config.contact:.3f}")


def _eligible(observation: Observation, config):
    if observation.track_id is None or observation.status not in ("new", "matched"):
        return "identity is not reliably assigned"
    if (observation.torso_center is None or observation.torso_length is None
            or len(observation.landmarks) != 33):
        return "torso or landmarks unavailable"
    if (not all(math.isfinite(v) for v in observation.torso_center)
            or not math.isfinite(observation.torso_length) or observation.torso_length < 1):
        return "invalid torso geometry"
    if any(not _usable(observation.landmarks[index], config.visibility) for index in (11, 12, 23, 24)):
        return "torso landmarks do not meet confidence requirements"
    return None


class HugEvidenceCalculator:
    def __init__(self, config: HugEvidenceConfig | None = None):
        self.config = config or HugEvidenceConfig()
        self._previous: FrameMetadata | None = None
        self._history: dict[tuple[int, int], list[tuple[float, float]]] = {}

    def reset(self):
        self._previous = None
        self._history.clear()

    def update(self, tracking_result: TrackingResult) -> EvidenceResult:
        metadata = tracking_result.metadata
        previous = self._previous
        if previous and (metadata.frame_id <= previous.frame_id or metadata.timestamp <= previous.timestamp):
            raise ValueError("Evidence frame IDs and read timestamps must strictly increase")
        ids = [o.track_id for o in tracking_result.observations if o.track_id is not None]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate track IDs in current observations")
        scene_changed = previous is not None and (
            metadata.scene_generation, metadata.width, metadata.height, metadata.transform
        ) != (previous.scene_generation, previous.width, previous.height, previous.transform)
        history = {} if scene_changed else self._history
        eligible, excluded = [], []
        for observation in tracking_result.observations:
            reason = _eligible(observation, self.config)
            if reason:
                excluded.append(f"Slot {observation.result_index}: {reason} ({observation.status})")
            else:
                eligible.append(observation)
        eligible.sort(key=lambda observation: observation.track_id)
        pairs, next_history = [], {}
        config = self.config
        now = metadata.timestamp
        # Small tolerance handles decimal-second arithmetic at inclusive boundaries.
        epsilon = 1e-9
        for first, second in combinations(eligible, 2):
            pair = (first.track_id, second.track_id)
            scale = first.torso_length / 2 + second.torso_length / 2
            distance = math.dist(first.torso_center, second.torso_center) / scale
            proximity = _cue(distance, config.proximity, "Torso distance / pair scale")
            arm, contributors, raised_only = _arm_evidence(first, second, scale, config)
            ratio = max(first.torso_length, second.torso_length) / min(first.torso_length, second.torso_length)
            if ratio > config.max_pair_scale_ratio and raised_only:
                proximity = CueEvidence("unavailable", distance,
                                        f"Pair scale ratio {ratio:.2f} exceeds {config.max_pair_scale_ratio:.2f}; "
                                        "raised-arm fallback is ambiguous")
            samples = list(history.get(pair, ()))
            matched = first.status == second.status == "matched"
            if not matched:
                samples = []
                missing_reason = "New identity; movement history restarted"
            elif samples and now - samples[-1][0] > config.max_pair_gap + epsilon:
                samples = []
                missing_reason = "Pair observation gap exceeded freshness limit"
            else:
                missing_reason = "Movement history warming up"
            target = now - config.movement_window
            oldest = target - config.reference_tolerance
            samples = [(stamp, value) for stamp, value in samples if stamp >= oldest - epsilon]
            references = [(stamp, value) for stamp, value in samples if stamp <= target + epsilon]
            if references and matched:
                _, old_distance = references[-1]
                movement = _cue(distance - old_distance, config.max_distance_increase,
                                "Normalized distance increase")
            else:
                movement = CueEvidence("unavailable", None, missing_reason)
            samples.append((now, distance))
            next_history[pair] = samples
            contact = _contact_evidence(first, second, scale, config)
            if (raised_only and contact.status == "pass" and contact.value is not None
                    and contact.value < .2):
                contact = CueEvidence("unavailable", contact.value,
                                      "Weak outline contact is insufficient for raised-arm fallback")
            cues = (proximity, arm, contact, movement)
            # Movement can veto (moving apart) but cannot block: hugs rarely give 0.5 s of unbroken history.
            required = (proximity, arm, contact)
            status = ("fail" if any(cue.status == "fail" for cue in cues) else
                      "pass" if matched and all(cue.status == "pass" for cue in required) else "unavailable")
            pairs.append(PairEvidence(pair, proximity, arm, movement, status, contributors, contact, raised_only))
        # Commit after validation/calculation; missing pairs lose all earlier history.
        self._history = next_history
        self._previous = metadata
        return EvidenceResult(metadata, tuple(pairs), tuple(excluded))
