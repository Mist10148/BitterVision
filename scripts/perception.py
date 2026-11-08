"""Frame-aligned observations and conservative, image-space participant tracking."""

from dataclasses import dataclass, replace
import math
from typing import Literal

import numpy as np


@dataclass(frozen=True)
class Transform:
    """Source-to-inference transform; the current adapter supports identity only."""

    scale: tuple[float, float] = (1.0, 1.0)
    padding: tuple[int, int, int, int] = (0, 0, 0, 0)
    mirrored: bool = False


@dataclass(frozen=True)
class FrameMetadata:
    frame_id: int
    timestamp: float
    width: int
    height: int
    scene_generation: int = 0
    transform: Transform = Transform()

    def __post_init__(self):
        if self.width <= 0 or self.height <= 0 or not math.isfinite(self.timestamp):
            raise ValueError("Frame dimensions must be positive and timestamp finite")
        if self.transform != Transform():
            raise ValueError("Only source-sized, unmirrored inference is supported")


@dataclass(frozen=True)
class Landmark:
    x: float
    y: float
    z: float  # MediaPipe normalized depth, not shared room coordinates
    visibility: float
    presence: float | None


@dataclass(frozen=True)
class Observation:
    result_index: int
    landmarks: tuple[Landmark, ...]
    mask: np.ndarray | None
    torso_center: tuple[float, float] | None
    torso_length: float | None
    reasons: tuple[str, ...] = ()
    track_id: int | None = None
    status: Literal["new", "matched", "ambiguous", "unavailable"] = "unavailable"


@dataclass(frozen=True)
class PerceptionFrame:
    metadata: FrameMetadata
    observations: tuple[Observation, ...]


@dataclass(frozen=True)
class LostTrack:
    track_id: int
    last_seen: float
    age_seconds: float


@dataclass(frozen=True)
class TrackingResult:
    metadata: FrameMetadata
    observations: tuple[Observation, ...]
    lost_tracks: tuple[LostTrack, ...]


def _landmarks(pose, metadata):
    if len(pose) != 33:
        raise ValueError("expected 33 landmarks")
    points = []
    for point in pose:
        x, y = float(point.x), float(point.y)
        z = float(getattr(point, "z", 0.0))
        visibility = float(point.visibility)
        presence = getattr(point, "presence", None)
        presence = None if presence is None else float(presence)
        values = (x, y, z, visibility) + (() if presence is None else (presence,))
        if not all(math.isfinite(value) for value in values):
            raise ValueError("non-finite landmark")
        if not 0 <= visibility <= 1 or (presence is not None and not 0 <= presence <= 1):
            raise ValueError("confidence outside [0,1]")
        px, py = x * metadata.width, y * metadata.height
        if not math.isfinite(px) or not math.isfinite(py):
            raise ValueError("non-finite source coordinates")
        points.append(Landmark(px, py, z, visibility, presence))
    return tuple(points)


def _torso(points):
    torso = [points[index] for index in (11, 12, 23, 24)]
    if any(p.visibility < 0.5 or (p.presence is not None and p.presence < 0.5) for p in torso):
        raise ValueError("torso confidence below 0.5")
    shoulder = (torso[0].x / 2 + torso[1].x / 2, torso[0].y / 2 + torso[1].y / 2)
    hip = (torso[2].x / 2 + torso[3].x / 2, torso[2].y / 2 + torso[3].y / 2)
    length = math.dist(shoulder, hip)
    if not math.isfinite(length) or length < 1:
        raise ValueError("torso length below one pixel or invalid")
    return (shoulder[0] / 2 + hip[0] / 2, shoulder[1] / 2 + hip[1] / 2), length


def adapt_result(metadata: FrameMetadata, result) -> PerceptionFrame:
    """Own masks and validate each slot without letting invalid poses shift indices."""
    poses = list(getattr(result, "pose_landmarks", None) or [])
    masks = list(getattr(result, "segmentation_masks", None) or [])
    observations = []
    for index, pose in enumerate(poses):
        reasons = []
        points, center, length, mask = (), None, None, None
        try:
            points = _landmarks(pose, metadata)
            center, length = _torso(points)
        except (AttributeError, TypeError, ValueError, OverflowError) as exc:
            reasons.append(f"pose: {exc}")
        if len(poses) != len(masks):
            reasons.append("mask: pose/mask count mismatch")
        else:
            try:
                source = masks[index]
                values = np.asarray(source.numpy_view() if hasattr(source, "numpy_view") else source)
                if values.ndim == 3 and values.shape[2] == 1:
                    values = values[:, :, 0]
                if values.shape != (metadata.height, metadata.width):
                    raise ValueError("mask is not source-sized")
                if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
                    raise ValueError("invalid mask probabilities")
                mask = np.array(values, dtype=np.float32, copy=True)
                mask.setflags(write=False)
            except (AttributeError, TypeError, ValueError, OverflowError) as exc:
                reasons.append(f"mask: {exc}")
        observations.append(Observation(index, points, mask, center, length, tuple(reasons)))
    return PerceptionFrame(metadata, tuple(observations))


@dataclass(frozen=True)
class TrackerConfig:
    lost_timeout: float = 0.5
    prediction_horizon: float = 0.2
    max_speed: float = 2.0
    min_scale_ratio: float = 0.5
    max_scale_ratio: float = 2.0
    base_gate: float = 0.75
    gate_growth: float = 2.0
    scale_weight: float = 0.5
    match_margin: float = 0.25

    def __post_init__(self):
        if any(not math.isfinite(value) or value <= 0 for value in vars(self).values()):
            raise ValueError("Tracker parameters must be finite and positive")
        if not self.min_scale_ratio <= 1 <= self.max_scale_ratio:
            raise ValueError("Scale ratio interval must include one")


@dataclass(frozen=True)
class _Track:
    track_id: int
    center: tuple[float, float]
    length: float
    last_seen: float
    velocity: tuple[float, float] = (0.0, 0.0)


class ParticipantTracker:
    def __init__(self, config: TrackerConfig | None = None):
        self.config = config or TrackerConfig()
        self._tracks: dict[int, _Track] = {}
        self._next_id = 1
        self._previous: FrameMetadata | None = None

    def reset(self):
        """Clear the scene and ordering baseline, without reusing allocated IDs."""
        self._tracks.clear()
        self._previous = None

    def _cost(self, track, observation, timestamp):
        config = self.config
        ratio = observation.torso_length / track.length
        if not config.min_scale_ratio <= ratio <= config.max_scale_ratio:
            return None
        dt = min(timestamp - track.last_seen, config.prediction_horizon)
        predicted = tuple(c + v * dt for c, v in zip(track.center, track.velocity))
        distance = math.dist(predicted, observation.torso_center) / (track.length / 2 + observation.torso_length / 2)
        if distance > config.base_gate + config.gate_growth * dt:
            return None
        return distance + config.scale_weight * abs(math.log(ratio))

    def update(self, frame: PerceptionFrame) -> TrackingResult:
        metadata = frame.metadata
        previous = self._previous
        if previous and (metadata.frame_id <= previous.frame_id or metadata.timestamp <= previous.timestamp):
            raise ValueError("Frame IDs and read timestamps must strictly increase; reset after reopening")
        if previous and (metadata.scene_generation, metadata.width, metadata.height, metadata.transform) != (
            previous.scene_generation, previous.width, previous.height, previous.transform
        ):
            self._tracks.clear()
        self._tracks = {key: track for key, track in self._tracks.items()
                        if metadata.timestamp - track.last_seen <= self.config.lost_timeout}
        costs = {}
        for index, observation in enumerate(frame.observations):
            if observation.torso_center is None or observation.torso_length is None:
                continue
            for key, track in self._tracks.items():
                cost = self._cost(track, observation, metadata.timestamp)
                if cost is not None:
                    costs[key, index] = cost

        def confident_best(candidates):
            ordered = sorted(candidates, key=lambda item: item[1])
            if not ordered:
                return None
            if len(ordered) > 1 and ordered[1][1] - ordered[0][1] < self.config.match_margin:
                return None
            return ordered[0][0]

        track_best = {key: confident_best([(index, cost) for (tid, index), cost in costs.items() if tid == key])
                      for key in self._tracks}
        output = []
        seen = set()
        for index, observation in enumerate(frame.observations):
            # Ignore any association supplied by the caller; only this update owns identity.
            observation = replace(observation, track_id=None, status="unavailable")
            if observation.torso_center is None or observation.torso_length is None:
                output.append(observation)
                continue
            candidates = [(key, cost) for (key, slot), cost in costs.items() if slot == index]
            key = confident_best(candidates)
            if candidates and (key is None or track_best[key] != index):
                output.append(replace(observation, status="ambiguous"))
                continue
            velocity = (0.0, 0.0)
            if candidates:
                old = self._tracks[key]
                dt = metadata.timestamp - old.last_seen
                velocity = tuple((a - b) / dt for a, b in zip(observation.torso_center, old.center))
                speed = math.hypot(*velocity)
                maximum = self.config.max_speed * observation.torso_length
                if speed > maximum:
                    velocity = tuple(value / speed * maximum for value in velocity)
                status = "matched"
            else:
                key = self._next_id
                self._next_id += 1
                status = "new"
            self._tracks[key] = _Track(key, observation.torso_center, observation.torso_length, metadata.timestamp, velocity)
            seen.add(key)
            output.append(replace(observation, track_id=key, status=status))
        self._previous = metadata
        lost = tuple(LostTrack(key, track.last_seen, metadata.timestamp - track.last_seen)
                     for key, track in self._tracks.items() if key not in seen)
        return TrackingResult(metadata, tuple(output), lost)
