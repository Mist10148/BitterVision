"""Current-frame selected-pair covering; no historical masks or reconstruction."""

from dataclasses import dataclass
import math

import cv2
import numpy as np

try:
    from .perception import FrameMetadata, TrackingResult
    from .interaction import InteractionResult, InteractionState, _trusted
except ImportError:
    from perception import FrameMetadata, TrackingResult
    from interaction import InteractionResult, InteractionState, _trusted


@dataclass(frozen=True)
class CoverConfig:
    threshold: float = 0.5
    min_component_area: float = 16
    max_hole_area: float = 64
    dilation_radius: float = 2
    feather_radius: float = 2

    def __post_init__(self):
        if any(not math.isfinite(v) or v <= 0 for v in vars(self).values()):
            raise ValueError("Cover parameters must be finite and positive")
        if self.threshold > 1:
            raise ValueError("Probability threshold must be <=1")

    def scaled(self, width, height):
        area = width * height / (640 * 480)
        radius = min(width / 640, height / 480)
        return tuple(max(1, int(round(v * scale))) for v, scale in (
            (self.min_component_area, area), (self.max_hole_area, area),
            (self.dilation_radius, radius), (self.feather_radius, radius)))


@dataclass(frozen=True)
class CoverResult:
    metadata: FrameMetadata
    interaction_generation: int
    active_pair: tuple[int, int] | None
    frame: np.ndarray
    target_mask: np.ndarray
    alpha: np.ndarray
    status: str
    reasons: tuple[str, ...]


def _support(mask, shape, threshold):
    if mask is None:
        return None
    values = np.asarray(mask)
    if (values.shape != shape or not np.issubdtype(values.dtype, np.number)
            or np.iscomplexobj(values) or not np.isfinite(values).all()
            or (values < 0).any() or (values > 1).any()):
        return None
    binary = values >= threshold
    return binary if binary.any() else None


def _dilate(mask, radius):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    return cv2.dilate(mask.astype(np.uint8), kernel).astype(bool)


def _clean(mask, min_area, hole_area):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = np.zeros(count, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    cleaned = keep[labels]
    count, labels, stats, _ = cv2.connectedComponentsWithStats((~cleaned).astype(np.uint8), connectivity=8)
    border = set(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1])).tolist())
    fill = np.zeros(count, dtype=bool)
    for index in range(1, count):
        fill[index] = index not in border and stats[index, cv2.CC_STAT_AREA] <= hole_area
    return cleaned | fill[labels]


def apply_cover(frame: np.ndarray, metadata: FrameMetadata, tracking: TrackingResult,
                interaction: InteractionResult, config: CoverConfig | None = None) -> CoverResult:
    """Composite black only over fresh, trusted targets; invalid silhouettes degrade safely."""
    config = config or CoverConfig()
    shape = (metadata.height, metadata.width)
    if frame.dtype != np.uint8 or frame.shape != (*shape, 3):
        raise ValueError("Cover requires a source-sized uint8 BGR frame")
    if metadata != tracking.metadata or metadata != interaction.metadata:
        raise ValueError("Cover metadata must match tracking and interaction")
    identities = [o.track_id for o in tracking.observations if o.track_id is not None]
    if (any(type(i) is not int or i <= 0 for i in identities)
            or len(identities) != len(set(identities))):
        raise ValueError("Observation track IDs must be unique positive integers")
    target = np.zeros(shape, dtype=bool)
    alpha = np.zeros(shape, dtype=np.float32)

    def finish(status, reasons):
        output = frame.copy()
        affected = alpha > 0
        output[affected] = np.rint(frame[affected].astype(np.float32) * (1 - alpha[affected, None])).astype(np.uint8)
        return CoverResult(metadata, interaction.interaction_generation, interaction.active_pair,
                           output, target, alpha, status, tuple(reasons))

    if interaction.state not in (InteractionState.CONFIRMED, InteractionState.RELEASING):
        return finish("inactive", ["No confirmed interaction"])
    pair = interaction.active_pair
    if (pair is None or len(pair) != 2 or any(type(i) is not int or i <= 0 for i in pair)
            or pair[0] >= pair[1]):
        raise ValueError("Active pair must contain two canonical positive track IDs")
    selected = {o.track_id: o for o in tracking.observations if o.track_id in pair}
    if (not interaction.identity_trusted or len(selected) != 2
            or not all(_trusted(o) for o in selected.values())):
        return finish("unavailable", ["Selected identities missing or uncertain; cover suppressed"])

    min_area, hole_area, dilation, feather = config.scaled(metadata.width, metadata.height)
    protection = np.zeros(shape, dtype=bool)
    for observation in tracking.observations:
        if observation.track_id in pair:
            continue
        support = _support(observation.mask, shape, config.threshold)
        if support is None:
            return finish("unavailable", ["Non-selected silhouette unavailable; cannot protect bystander"])
        protection |= _dilate(support, dilation + feather)

    reasons = []
    for identity in pair:
        support = _support(selected[identity].mask, shape, config.threshold)
        if support is not None:
            support = _clean(support, min_area, hole_area)
        if support is None or not support.any():
            reasons.append(f"Selected ID {identity} silhouette unavailable or empty")
            continue
        target |= _dilate(support, dilation)
    if not target.any():
        return finish("unavailable", reasons)
    # Distance is measured outward from the opaque interior, never blurred inward.
    distance = cv2.distanceTransform((~target).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    alpha[:] = np.clip(1 - distance / (feather + 1), 0, 1)
    alpha[distance > feather] = 0
    alpha[target] = 1
    if np.any(protection & (alpha > 0)):
        reasons.append("Cover clipped to protect current non-selected silhouettes")
    target[protection] = False
    alpha[protection] = 0
    if not np.any(alpha):
        return finish("unavailable", reasons + ["No safe effect region remains"])
    return finish("partial" if reasons else "covering", reasons or ["Current confirmed pair covered"])
