"""Recover a currently visible partner from an aspect-preserving source crop."""

import math
import time
from types import SimpleNamespace

import cv2
import numpy as np

try:
    from .perception import ParticipantTracker, adapt_result, appearance_distance
except ImportError:
    from perception import ParticipantTracker, adapt_result, appearance_distance


class PartnerRecovery:
    """Use recent clean observations only as a search hint, never as a pose."""

    def __init__(self):
        self.tracker = ParticipantTracker()
        self.anchors = {}
        self.anchor_time = None
        self.scene = None
        self.last_detector_ms = None

    def observe(self, perception, allow_anchor):
        m = perception.metadata
        scene = (m.scene_generation, m.width, m.height, m.transform)
        if scene != self.scene:
            self.tracker.reset()
            self.anchors.clear()
            self.anchor_time = None
            self.scene = scene
        tracked = self.tracker.update(perception)
        if len(tracked.observations) > 2:
            self.anchors.clear()
            self.anchor_time = None
            return
        people = [o for o in tracked.observations if o.status == 'matched' and o.track_id is not None
                  and o.torso_center is not None and o.appearance is not None]
        if (allow_anchor and len(people) == len(tracked.observations) == 2
                and math.dist(people[0].torso_center, people[1].torso_center)
                > 1.2 * (people[0].torso_length + people[1].torso_length) / 2):
            known = self.tracker._appearance
            if all(o.track_id in known for o in people):
                self.anchors = {o.track_id: (o.torso_center, o.torso_length, known[o.track_id].copy()) for o in people}
                self.anchor_time = m.timestamp

    def recover(self, result, frame, metadata, image_detector, mp):
        """Return (attempted, result); every accepted pose is measured on this frame."""
        self.last_detector_ms = None
        if (len(self.anchors) != 2 or self.anchor_time is None or
                not 0 <= metadata.timestamp - self.anchor_time <= 6 or
                len(result.pose_landmarks or []) != 1 or len(result.segmentation_masks or []) != 1):
            return False, result
        first = adapt_result(metadata, result, frame).observations[0]
        if first.torso_center is None or first.appearance is None or first.mask is None:
            return False, result
        nearest = min(self.anchors, key=lambda k: math.dist(first.torso_center, self.anchors[k][0]))
        missing = next(k for k in self.anchors if k != nearest)
        own = appearance_distance(first.appearance, self.anchors[nearest][2])
        other = appearance_distance(first.appearance, self.anchors[missing][2])
        if own > .5 or own + .15 > other:
            return False, result
        (ax, ay), scale, missing_hist = self.anchors[missing]
        h, w = frame.shape[:2]
        x1, x2 = max(0, int(ax - 1.3 * scale)), min(w, int(ax + 1.3 * scale))
        y1, y2 = max(0, int(ay - 1.8 * scale)), min(h, int(ay + 2.4 * scale))
        if x2 - x1 < 40 or y2 - y1 < 40:
            return False, result
        # Keep the original aspect ratio: stretching a narrow crop invents misplaced torsos.
        crop = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
        started = time.perf_counter_ns()
        extra = image_detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(crop)))
        self.last_detector_ms = (time.perf_counter_ns() - started) / 1e6
        for pose, source_mask in zip(extra.pose_landmarks or [], extra.segmentation_masks or []):
            if len(pose) != 33:
                continue
            points = [SimpleNamespace(x=(x1 + p.x * (x2 - x1)) / w, y=(y1 + p.y * (y2 - y1)) / h,
                                      z=p.z, visibility=p.visibility, presence=p.presence) for p in pose]
            mask = np.zeros((h, w), np.float32)
            mask[y1:y2, x1:x2] = cv2.resize(source_mask.numpy_view(), (x2 - x1, y2 - y1))
            candidate = SimpleNamespace(pose_landmarks=[points], segmentation_masks=[mask])
            second = adapt_result(metadata, candidate, frame).observations[0]
            if second.torso_center is None or second.appearance is None or second.mask is None:
                continue
            mean_scale = (first.torso_length + second.torso_length) / 2
            a, b = first.landmarks[0], second.landmarks[0]
            sep = math.dist(first.torso_center, second.torso_center) / mean_scale
            head_sep = math.dist((a.x, a.y), (b.x, b.y)) / mean_scale
            target_distance = appearance_distance(missing_hist, second.appearance)
            wrong_distance = appearance_distance(self.anchors[nearest][2], second.appearance)
            first_mask, second_mask = first.mask > .5, second.mask > .5
            overlap = np.count_nonzero(first_mask & second_mask) / max(1, min(first_mask.sum(), second_mask.sum()))
            if (a.visibility < .5 or b.visibility < .5 or head_sep < .3 or
                    second.torso_center[1] - b.y < .35 * second.torso_length or sep <= .5 or
                    math.dist(second.torso_center, (ax, ay)) >= 1.5 * scale or target_distance > .5 or
                    target_distance + .15 > wrong_distance or overlap >= .95):
                continue
            return True, SimpleNamespace(pose_landmarks=list(result.pose_landmarks) + [points],
                                         segmentation_masks=list(result.segmentation_masks) + [mask])
        return True, result
