from contextlib import ExitStack
from dataclasses import replace
import io
import types
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from scripts.cover import CoverConfig, CoverStabilizer, _clean, apply_cover
from scripts.interaction import InteractionConfig, InteractionMachine, InteractionResult, InteractionState
from scripts.pose_diagnostic import _prepend_cover_panel, main, run_diagnostic
from tests.test_hug_evidence import observation, tracked
from tests.test_interaction import evidence_for, synthetic_pose_result


def rectangle(x=80, y=100, width=40, height=90):
    mask = np.zeros((480, 640), dtype=np.float32)
    mask[y:y + height, x:x + width] = 1
    return mask


def confirmed(tracking, state=InteractionState.CONFIRMED, trusted=True):
    return InteractionResult(tracking.metadata, state, (1, 2), 1.5, 1, trusted, "synthetic", 3)


class CoverTest(unittest.TestCase):
    def setUp(self):
        self.frame = np.random.default_rng(4).integers(1, 256, (480, 640, 3), dtype=np.uint8)
        self.people = [replace(observation(), mask=rectangle()),
                       replace(observation(2, 300), mask=rectangle(280))]
        self.tracking = tracked(observations=self.people)

    def render(self, tracking=None, interaction=None, **kwargs):
        tracking = tracking or self.tracking
        return apply_cover(self.frame, tracking.metadata, tracking, interaction or confirmed(tracking), **kwargs)

    def test_opaque_interior_outer_feather_exact_outside_and_immutable_inputs(self):
        before = self.frame.copy()
        masks = [o.mask.copy() for o in self.people]
        result = self.render()
        self.assertEqual(result.status, "covering")
        self.assertTrue(np.all(result.alpha[result.target_mask] == 1))
        self.assertTrue(np.all(result.frame[result.target_mask] == 0))
        self.assertTrue(np.any((result.alpha > 0) & (result.alpha < 1)))
        np.testing.assert_array_equal(result.frame[result.alpha == 0], before[result.alpha == 0])
        np.testing.assert_array_equal(self.frame, before)
        for person, mask in zip(self.people, masks):
            np.testing.assert_array_equal(person.mask, mask)
        self.assertFalse(np.shares_memory(result.frame, self.frame))
        self.assertEqual(result.metadata, self.tracking.metadata)
        self.assertEqual(result.interaction_generation, 3)

    def test_selected_ids_survive_slot_reordering_and_exclude_third_person(self):
        third = replace(observation(3, 450), mask=rectangle(450))
        tracking = tracked(observations=[third, self.people[1], self.people[0]])
        result = self.render(tracking)
        self.assertEqual(result.status, "covering")
        self.assertEqual(result.alpha[120, 460], 0)
        np.testing.assert_array_equal(result.frame[third.mask > 0], self.frame[third.mask > 0])
        np.testing.assert_array_equal(result.frame, self.render().frame)

    def test_overlapping_bystander_including_unassigned_is_protected(self):
        for identity in (3, None):
            third = replace(observation(identity), mask=rectangle(100))
            result = self.render(tracked(observations=self.people + [third]))
            self.assertEqual(result.status, "partial")
            self.assertFalse(result.target_mask[third.mask > 0].any())
            self.assertFalse(result.alpha[third.mask > 0].any())
            np.testing.assert_array_equal(result.frame[third.mask > 0], self.frame[third.mask > 0])
            self.assertEqual(result.alpha[120, 98], 0)  # guard extends beyond silhouette

    def test_unknown_or_empty_nonselected_silhouette_suppresses_everything(self):
        for mask in (None, np.zeros((480, 640), np.float32), np.ones((3, 3))):
            third = replace(observation(3), mask=mask)
            result = self.render(tracked(observations=self.people + [third]))
            self.assertEqual(result.status, "unavailable")
            np.testing.assert_array_equal(result.frame, self.frame)

    def test_missing_invalid_empty_selected_masks_degrade_without_rectangles(self):
        invalid = rectangle()
        invalid[0, 0] = np.nan
        for mask in (None, np.zeros((480, 640)), np.ones((3, 3)), invalid,
                     np.full((480, 640), 2), np.full((480, 640), -1)):
            first = replace(self.people[0], mask=mask)
            result = self.render(tracked(observations=[first, self.people[1]]))
            self.assertEqual(result.status, "partial")
            self.assertEqual(result.alpha[120, 90], 0)
            self.assertEqual(result.alpha[120, 290], 1)
        result = self.render(tracked(observations=[replace(p, mask=None) for p in self.people]))
        self.assertEqual(result.status, "unavailable")
        np.testing.assert_array_equal(result.frame, self.frame)

    def test_uncertain_missing_or_new_identity_suppresses_effect(self):
        cases = [self.tracking, tracked(observations=self.people[:1]),
                 tracked(observations=[replace(self.people[0], status="ambiguous"), self.people[1]]),
                 tracked(observations=[replace(self.people[0], status="new"), self.people[1]])]
        for index, tracking in enumerate(cases):
            result = self.render(tracking, confirmed(tracking, trusted=index != 0))
            self.assertEqual(result.status, "unavailable")
            self.assertFalse(result.alpha.any())

    def test_explicit_blend_hold_covers_only_current_single_outline(self):
        merged = replace(observation(None, 250, status="ambiguous"), mask=rectangle(230))
        tracking = tracked(observations=[merged])
        interaction = replace(confirmed(tracking, trusted=False), blended_index=merged.result_index)
        result = self.render(tracking, interaction)
        self.assertEqual(result.status, "partial")
        self.assertTrue(result.target_mask[120, 240])
        self.assertFalse(result.target_mask[120, 400])
        extra = tracked(observations=[merged, self.people[1]])
        self.assertEqual(self.render(extra, replace(interaction, metadata=extra.metadata)).status, "unavailable")

    def test_stabilizer_holds_empty_frames_briefly_and_clears_on_expiry(self):
        stabilizer = CoverStabilizer(hold_seconds=0.6)
        first = stabilizer.update(self.frame, self.tracking, confirmed(self.tracking))
        self.assertTrue(first.estimated)
        self.assertTrue(first.target_mask[120, 200])  # space between both silhouettes
        empty = tracked(2, 0.4, [])
        held = stabilizer.update(self.frame, empty, confirmed(empty, InteractionState.RELEASING, False))
        self.assertTrue(held.estimated)
        np.testing.assert_array_equal(held.target_mask, first.target_mask)
        empty = tracked(3, 0.7, [])
        expired = stabilizer.update(self.frame, empty, confirmed(empty, InteractionState.RELEASING, False))
        self.assertEqual(expired.status, "unavailable")
        self.assertFalse(expired.target_mask.any())

    def test_stabilizer_does_not_hold_or_expand_through_bystander_or_reset(self):
        stabilizer = CoverStabilizer()
        stabilizer.update(self.frame, self.tracking, confirmed(self.tracking))
        third = replace(observation(3, 450), mask=rectangle(450))
        tracking = tracked(2, 0.1, self.people + [third])
        covered = stabilizer.update(self.frame, tracking, confirmed(tracking))
        self.assertFalse(covered.estimated)
        self.assertFalse(covered.alpha[third.mask > 0].any())
        empty = tracked(3, 0.2, [])
        self.assertFalse(stabilizer.update(self.frame, empty, confirmed(empty, trusted=False)).estimated)
        stabilizer.update(self.frame, self.tracking, confirmed(self.tracking))
        stabilizer.reset()
        self.assertFalse(stabilizer.update(self.frame, empty, confirmed(empty, trusted=False)).estimated)
        stabilizer.update(self.frame, self.tracking, confirmed(self.tracking))
        uncertain = tracked(4, 0.1, [replace(self.people[0], track_id=None, status="ambiguous"),
                                     replace(self.people[1], track_id=None, status="ambiguous")])
        stabilizer.update(self.frame, uncertain, confirmed(uncertain, trusted=False))
        self.assertFalse(stabilizer.update(self.frame, empty, confirmed(empty, trusted=False)).estimated)

    def test_stabilizer_holds_blended_outline_with_new_id_but_not_with_extra_person(self):
        # Nov 24 19.9 s: the merged outline got a fresh ID, and the hold dropped before empty frames.
        stabilizer = CoverStabilizer(hold_seconds=0.6)
        stabilizer.update(self.frame, self.tracking, confirmed(self.tracking))
        merged = replace(observation(4, 250, status="new"), mask=rectangle(230))
        single = tracked(2, 0.1, [merged])
        blended = replace(confirmed(single, trusted=False), blended_index=merged.result_index)
        outline = stabilizer.update(self.frame, single, blended)
        self.assertTrue(outline.estimated)
        empty = tracked(3, 0.3, [])
        held = stabilizer.update(self.frame, empty, confirmed(empty, InteractionState.RELEASING, False))
        self.assertTrue(held.estimated)
        np.testing.assert_array_equal(held.target_mask, outline.target_mask)
        bystander = replace(observation(5, 520), mask=rectangle(500))
        two = tracked(4, 0.4, [merged, bystander])
        covered = stabilizer.update(self.frame, two, replace(blended, metadata=two.metadata))
        self.assertFalse(covered.estimated)
        self.assertFalse(covered.alpha[bystander.mask > 0].any())

    def test_only_confirmed_and_trusted_releasing_render(self):
        for state in InteractionState:
            result = self.render(interaction=confirmed(self.tracking, state))
            self.assertEqual(result.status, "covering" if state in (
                InteractionState.CONFIRMED, InteractionState.RELEASING) else "inactive")

    def test_current_movement_never_accumulates_trails(self):
        original = self.render()
        moved = tracked(2, 0.1, [replace(p, mask=rectangle(400 + index * 80))
                                for index, p in enumerate(self.people)])
        result = self.render(moved)
        self.assertFalse(result.alpha[original.alpha > 0].any())

    def test_full_protection_reports_unavailable(self):
        third = replace(observation(3), mask=np.ones((480, 640), np.float32))
        result = self.render(tracked(observations=self.people + [third]))
        self.assertEqual(result.status, "unavailable")
        self.assertFalse(result.alpha.any())

    def test_stale_metadata_duplicate_ids_and_bad_frame_rejected(self):
        for change in ({"frame_id": 2}, {"timestamp": 0.1}, {"scene_generation": 1},
                       {"width": 320}):
            bad = replace(confirmed(self.tracking), metadata=replace(self.tracking.metadata, **change))
            with self.assertRaises(ValueError):
                self.render(interaction=bad)
        with self.assertRaises(ValueError):
            self.render(tracked(observations=[self.people[0], self.people[0]]))
        with self.assertRaises(ValueError):
            apply_cover(self.frame.astype(np.float32), self.tracking.metadata,
                        self.tracking, confirmed(self.tracking))
        with self.assertRaises(ValueError):
            self.render(interaction=replace(confirmed(self.tracking), active_pair=(2, 1)))

    def test_cleanup_component_boundaries_and_enclosed_holes(self):
        mask = np.zeros((50, 70), bool)
        mask[0:5, 0:5] = True  # border foreground survives
        mask[10:40, 10:60] = True
        mask[12:14, 12:14] = False  # small enclosed hole
        mask[20:30, 20:30] = False  # large gap survives
        mask[42:45, 10:15] = True  # 15-pixel noise removed
        mask[42:46, 30:34] = True  # exactly 16 survives
        result = _clean(mask, 16, 64)
        self.assertTrue(result[:5, :5].all())
        self.assertTrue(result[12:14, 12:14].all())
        self.assertFalse(result[20:30, 20:30].any())
        self.assertFalse(result[42:45, 10:15].any())
        self.assertTrue(result[42:46, 30:34].all())
        self.assertFalse(result[-1].any())  # exterior background never filled

    def test_empty_and_full_frame_cleanup(self):
        for value in (False, True):
            mask = np.full((20, 20), value, dtype=bool)
            np.testing.assert_array_equal(_clean(mask, 16, 64), mask)

    def test_config_scaling_threshold_and_validation(self):
        self.assertEqual(CoverConfig().scaled(640, 480), (16, 64, 2, 2))
        self.assertEqual(CoverConfig().scaled(1280, 960), (64, 256, 4, 4))
        self.assertEqual(CoverConfig().scaled(320, 240), (4, 16, 1, 1))
        self.assertEqual(CoverConfig().scaled(1280, 480), (32, 128, 2, 2))
        for kwargs in ({"threshold": 0}, {"threshold": 1.1}, {"min_component_area": -1},
                       {"max_hole_area": float("inf")}, {"feather_radius": float("nan")}):
            with self.assertRaises(ValueError):
                CoverConfig(**kwargs)
        low = [replace(p, mask=p.mask * 0.49) for p in self.people]
        self.assertEqual(self.render(tracked(observations=low)).status, "unavailable")
        exact = [replace(p, mask=p.mask * 0.5) for p in self.people]
        self.assertEqual(self.render(tracked(observations=exact)).status, "covering")

    def test_machine_reset_mode_off_and_release_expiry_clear_cover(self):
        for action in ("reset", "off", "release"):
            # Original timings keep the 0.5 s release expiry this test checks.
            machine = InteractionMachine(InteractionConfig(confirmation_duration=1.5, unavailable_tolerance=0.2,
                                                           release_delay=0.5))
            for index in range(16):
                tracking = replace(self.tracking, metadata=replace(self.tracking.metadata,
                                   frame_id=index + 1, timestamp=index / 10))
                interaction = machine.update(tracking, evidence_for(tracking), enabled=True)
            self.assertEqual(self.render(tracking, interaction).status, "covering")
            tracking = replace(tracking, metadata=replace(tracking.metadata, frame_id=17, timestamp=1.6))
            interaction = machine.update(tracking, evidence_for(tracking, [((1, 2), "fail")]),
                                         enabled=action != "off", reset=action == "reset")
            if action == "release":
                self.assertEqual(self.render(tracking, interaction).status, "covering")
                tracking = replace(tracking, metadata=replace(tracking.metadata, frame_id=18, timestamp=2.1))
                interaction = machine.update(tracking, evidence_for(tracking, []), enabled=True)
            self.assertEqual(self.render(tracking, interaction).status, "inactive")


class DiagnosticTest(unittest.TestCase):
    def test_flag_propagation_default_saving_off(self):
        with patch.dict("sys.modules", {"mediapipe": Mock()}), patch(
                "scripts.pose_diagnostic.run_diagnostic", return_value=0) as runner:
            self.assertEqual(main(["--cover"]), 0)
        self.assertTrue(runner.call_args.kwargs["cover"])
        self.assertFalse(runner.call_args.args[2])

    def test_panel_preserves_images_and_places_alert_outside(self):
        frame = np.full((480, 640, 3), 123, np.uint8)
        tracking = tracked(observations=[replace(observation(), mask=rectangle()),
                                        replace(observation(2, 300), mask=rectangle(280))])
        covered = apply_cover(frame, tracking.metadata, tracking, confirmed(tracking))
        dashboard = np.full((960, 1280, 3), 41, np.uint8)
        with patch.object(cv2, "putText", wraps=cv2.putText) as draw:
            shown = _prepend_cover_panel(cv2, np, dashboard, frame, covered)
        self.assertTrue(any("EMOTIONAL THREAT DETECTED" in call.args[1] for call in draw.call_args_list))
        np.testing.assert_array_equal(shown[90:570, :640], frame)
        np.testing.assert_array_equal(shown[90:570, 640:], covered.frame)
        np.testing.assert_array_equal(shown[570:], dashboard)

    def test_mocked_real_pipeline_covers_confirmation_frame_and_controls_clear_it(self):
        with ExitStack() as stack:
            model, capture = Mock(), Mock()
            result = synthetic_pose_result()
            # Touching silhouettes: contact is required hug evidence.
            result.segmentation_masks = [rectangle(150, width=80), rectangle(225, width=80)]
            model.detect_for_video.return_value = result
            capture.read.return_value = (True, np.full((480, 640, 3), 123, np.uint8))
            for name, value in (("_sha256", "checksum"), ("_make_landmarker", model), ("_open_camera", capture)):
                stack.enter_context(patch("scripts.pose_diagnostic." + name, return_value=value))
            stack.enter_context(patch("scripts.pose_diagnostic.MODEL_PATHS", {"full": Mock()}))
            for name in ("namedWindow", "imshow", "destroyWindow"):
                stack.enter_context(patch.object(cv2, name))
            stack.enter_context(patch.object(cv2, "waitKey", side_effect=[-1] * 23 + [ord("r"), ord("d"), ord("s"), ord("q")]))
            stack.enter_context(patch.object(cv2, "getWindowProperty", return_value=1))
            cover = stack.enter_context(patch("scripts.cover.apply_cover", wraps=apply_cover))
            panel = stack.enter_context(patch("scripts.pose_diagnostic._prepend_cover_panel", wraps=_prepend_cover_panel))
            save = stack.enter_context(patch("scripts.pose_diagnostic._save_still"))
            stack.enter_context(patch("sys.stdout", new_callable=io.StringIO))
            counter = iter(range(10000))
            clock = lambda: 1_000_000_000 + next(counter) * 20_000_000
            mp = types.SimpleNamespace(Image=lambda **kw: kw, ImageFormat=types.SimpleNamespace(SRGB="rgb"))
            self.assertEqual(run_diagnostic(0, "full", False, cv2, mp, np, clock_ns=clock, cover=True), 0)
            interactions = [call.args[3] for call in cover.call_args_list]
            covers = [call.args[4] for call in panel.call_args_list]
            event_index = next(i for i, interaction in enumerate(interactions) if interaction.confirmation_event)
            self.assertEqual(covers[event_index].status, "partial")
            self.assertEqual(covers[event_index].metadata, interactions[event_index].confirmation_event.metadata)
            self.assertTrue(all(c.status == "inactive" for c in covers[:event_index]))
            self.assertEqual(covers[24].status, "inactive")
            self.assertEqual(covers[25].status, "inactive")
            save.assert_not_called()
            capture.release.assert_called_once()
            model.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
