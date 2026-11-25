from contextlib import ExitStack
from dataclasses import replace
import io
import types
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from scripts.cover import apply_cover
from scripts.hug_evidence import HugEvidenceConfig, HugEvidenceCalculator
from scripts.interaction import InteractionMachine, InteractionState
from scripts.perception import LostTrack
from scripts.operator_ui import (PRESETS, TRACKBAR, OperatorControls, OperatorTiming,
                                 operator_status, render_operator)
from scripts.pose_diagnostic import main, run_diagnostic
from tests.test_cover import confirmed, rectangle
from tests.test_hug_evidence import body_mask, observation, tracked
from tests.test_interaction import synthetic_pose_result


def scene(sequence=1, timestamp=0):
    tracking = tracked(sequence, timestamp, [replace(observation(), mask=rectangle()),
                                           replace(observation(2, 300), mask=rectangle(280))])
    interaction = confirmed(tracking)
    frame = np.full((480, 640, 3), 123, dtype=np.uint8)
    cover = apply_cover(frame, tracking.metadata, tracking, interaction)
    return frame, tracking, interaction, cover


class ControlsTest(unittest.TestCase):
    def test_presets_only_change_documented_geometry(self):
        for preset, values in zip(PRESETS, ((1.25, .4), (1.5, .5), (1.75, .6))):
            config = preset.evidence_config()
            self.assertEqual((config.proximity, config.arm_distance), values)
            self.assertEqual(replace(config, proximity=1.5, arm_distance=.5), HugEvidenceConfig())

    def test_queue_apply_ignore_duplicates_and_clamp(self):
        controls = OperatorControls()
        self.assertEqual(controls.preset.name, "Standard")
        self.assertFalse(controls.debug)
        self.assertFalse(controls.apply_pending())
        controls.request(2)
        self.assertEqual(controls.preset.name, "Standard")
        self.assertTrue(controls.apply_pending())
        self.assertEqual(controls.preset.name, "High")
        self.assertFalse(controls.apply_pending())
        controls.step(1)
        self.assertFalse(controls.apply_pending())
        controls.step(-20)
        self.assertTrue(controls.apply_pending())
        self.assertEqual(controls.sensitivity, 0)

    def test_real_evidence_inclusive_preset_boundaries_and_confidence_safeguards(self):
        for preset in PRESETS:
            config = preset.evidence_config()
            # Center separation and the contributing wrist are exactly at the cutoffs.
            second_x = 200 + preset.proximity * 100
            # A wide outline keeps the bodies touching, so only the preset distances are under test.
            first = observation(arms={15: (second_x - preset.arm_distance * 100, 220, 1, 1)},
                                mask=body_mask(200, half_width=180))
            second = observation(2, second_x, arms={})
            calculator = HugEvidenceCalculator(config)
            calculator.update(tracked(1, 0, [first, second]))
            for index in range(1, 6):
                result = calculator.update(tracked(index + 1, index / 10, [first, second])).pairs[0]
            self.assertEqual(result.status, "pass")
            outside = replace(second, torso_center=(second_x + .01, 220))
            result = calculator.update(tracked(7, .6, [first, outside])).pairs[0]
            self.assertEqual(result.proximity.status, "fail")
            low_confidence = observation(arms={15: (second_x, 220, .49, 1)})
            result = HugEvidenceCalculator(config).update(tracked(observations=[low_confidence, second])).pairs[0]
            self.assertEqual(result.arm.status, "unavailable")
            new_person = replace(first, status="new")
            self.assertNotEqual(HugEvidenceCalculator(config).update(
                tracked(observations=[new_person, second])).pairs[0].status, "pass")


class TimingTest(unittest.TestCase):
    def test_initial_na_distinct_frames_rate_window_and_app_age(self):
        _, _, _, cover = scene()
        timing = OperatorTiming()
        self.assertIsNone(timing.processed_rate)
        self.assertIn("N/A", timing.lines()[1])
        timing.submit(1, .9, 1, cover)
        self.assertIsNone(timing.processed_rate)
        self.assertFalse(timing.submit(1, .9, 1.1, cover))
        timing.submit(2, 1.1, 1.2, cover)
        self.assertAlmostEqual(timing.processed_rate, 5)
        self.assertAlmostEqual(timing.ages_ms[-1], 100)
        timing.submit(3, 3.3, 3.4, cover)
        self.assertEqual(list(timing.submissions), [3.4])
        self.assertIsNone(timing.processed_rate)

    def test_same_frame_confirmation_to_cover_and_no_repeat(self):
        _, _, interaction, cover = scene()
        interaction = replace(interaction, confirmation_event=Mock())
        timing = OperatorTiming()
        timing.observe(interaction, 10)
        timing.submit(1, 9.8, 10.03, cover)
        self.assertAlmostEqual(timing.cover_delays_ms[-1], 30)
        timing.observe(replace(interaction, confirmation_event=None), 10.1)
        timing.submit(2, 10.05, 10.12, cover)
        self.assertEqual(len(timing.cover_delays_ms), 1)

    def test_delayed_usable_cover_and_generation_invalidation(self):
        _, _, interaction, cover = scene()
        timing = OperatorTiming()
        timing.observe(replace(interaction, confirmation_event=Mock()), 10)
        empty = replace(cover, alpha=np.zeros_like(cover.alpha), status="unavailable")
        timing.submit(1, 9.9, 10.1, empty)
        self.assertFalse(timing.cover_delays_ms)
        timing.observe(interaction, 10.2)
        timing.submit(2, 10.1, 10.3, cover)
        self.assertAlmostEqual(timing.cover_delays_ms[-1], 300)
        timing.observe(replace(interaction, confirmation_event=Mock()), 11)
        timing.observe(replace(interaction, interaction_generation=4, state=InteractionState.IDLE), 11.1)
        timing.submit(3, 11.1, 11.2, replace(cover, interaction_generation=4))
        self.assertEqual(len(timing.cover_delays_ms), 1)
        self.assertIsNone(timing.pending)

    def test_pending_reset_bounded_samples_summary_and_invalid_clock(self):
        _, _, interaction, cover = scene()
        timing = OperatorTiming()
        for index in range(130):
            timing.observe(replace(interaction, interaction_generation=index, confirmation_event=Mock()), index + 1)
            timing.submit(index + 1, index + .9, index + 1.1, replace(cover, interaction_generation=index))
        self.assertEqual(len(timing.ages_ms), 120)
        self.assertEqual(len(timing.cover_delays_ms), 120)
        self.assertIn("p95=", timing.summary())
        timing.observe(replace(interaction, confirmation_event=Mock()), 132)
        timing.clear_pending()
        self.assertIsNone(timing.pending)
        for read, now in ((134, 133), (float("nan"), 133), (1, 1)):
            with self.assertRaises(ValueError):
                timing.submit(200, read, now, cover)


class RenderTest(unittest.TestCase):
    def test_equal_scale_clean_pixels_labels_help_and_bounded_layout(self):
        frame, tracking, interaction, cover = scene()
        with patch.object(cv2, "putText", wraps=cv2.putText) as draw:
            shown = render_operator(frame, tracking, interaction, cover, OperatorControls(), OperatorTiming())
        self.assertLessEqual(shown.shape[1], 1200)
        self.assertLessEqual(shown.shape[0], 760)
        width, height, gap = 560, 420, 16
        x = (1200 - 2 * width - gap) // 2
        expected = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
        filtered = cv2.resize(cover.frame, (width, height), interpolation=cv2.INTER_AREA)
        np.testing.assert_array_equal(shown[120:540, x:x + width], expected)
        np.testing.assert_array_equal(shown[120:540, x + width + gap:x + 2 * width + gap], filtered)
        labels = [call.args[1] for call in draw.call_args_list]
        for expected_label in ("ORIGINAL", "FILTERED", "EMOTIONAL THREAT DETECTED", "uncalibrated",
                               "Reconstruction not connected", "[ / ]"):
            self.assertTrue(any(expected_label in line for line in labels), expected_label)
        self.assertFalse(any("sensor buffering" in line for line in labels))
        controls = OperatorControls()
        controls.debug = True
        with patch.object(cv2, "putText", wraps=cv2.putText) as draw:
            detailed = render_operator(frame, tracking, interaction, cover, controls, OperatorTiming())
        self.assertEqual(detailed.shape, shown.shape)
        labels = [call.args[1] for call in draw.call_args_list]
        for expected_label in ("N/A", "sensor buffering", "mean torso lengths"):
            self.assertTrue(any(expected_label in line for line in labels), expected_label)
        for call in draw.call_args_list:
            line, (tx, ty), font, scale = call.args[1:5]
            self.assertLessEqual(tx + cv2.getTextSize(line, font, scale, 1)[0][0], detailed.shape[1])
            if not line.startswith("d defense"):
                self.assertLess(ty, detailed.shape[0] - 36)  # details never run into the key bar
        for call in draw.call_args_list:
            line, (tx, ty), font, scale = call.args[1:5]
            self.assertLessEqual(tx + cv2.getTextSize(line, font, scale, 1)[0][0], shown.shape[1])
            self.assertLess(ty, shown.shape[0])

    def test_status_variants_and_stale_metadata(self):
        frame, tracking, interaction, cover = scene()
        for state, expected in ((InteractionState.DISABLED, "DISABLED"), (InteractionState.IDLE, "PAIR TRACKED - IDs 1/2"),
                                (InteractionState.CANDIDATE, "CANDIDATE"), (InteractionState.RELEASING, "RELEASING")):
            self.assertIn(expected, operator_status(replace(interaction, state=state), cover, tracking))
        self.assertIn("TRACKING UNCERTAIN", operator_status(replace(interaction, identity_trusted=False), cover, tracking))
        self.assertIn("PARTIAL COVERAGE", operator_status(interaction, replace(cover, status="partial"), tracking))
        self.assertIn("COVER UNAVAILABLE", operator_status(interaction, replace(cover, status="unavailable"), tracking))
        uncertain = replace(tracking, observations=(replace(tracking.observations[0], status="ambiguous"),))
        self.assertIn("TRACKING UNCERTAIN", operator_status(replace(interaction, state=InteractionState.IDLE), cover, uncertain))
        with self.assertRaises(ValueError):
            render_operator(frame, tracked(2, .1), interaction, cover, OperatorControls(), OperatorTiming())

    def test_partner_visibility_states_never_designate_or_time_a_pair(self):
        frame, tracking, interaction, cover = scene()
        idle = replace(interaction, state=InteractionState.IDLE)
        first, second = tracking.observations
        third = observation(3, 500)
        crowd = replace(tracking, observations=(first, second, third))
        self.assertIn("3 PARTICIPANTS TRACKED - no partner pair designated", operator_status(idle, cover, crowd))
        bystander = replace(tracking, observations=(first, second, replace(third, track_id=None, status="ambiguous")))
        self.assertIn("no pair designated", operator_status(idle, cover, bystander))
        lost = replace(tracking, observations=(first,), lost_tracks=(LostTrack(2, 0.7, 0.3),))
        self.assertEqual(operator_status(idle, cover, lost),
                         "PARTNER TEMPORARILY LOST - ID 2 unseen 0.3s; tracking ID 1")
        unconfirmed = replace(tracking, observations=(first, replace(second, track_id=None, status="unavailable")))
        self.assertIn("TORSO NOT CONFIRMED", operator_status(
            idle, cover, replace(unconfirmed, observations=unconfirmed.observations[1:])))
        self.assertIn("another person seen, torso unconfirmed", operator_status(
            idle, cover, replace(unconfirmed, lost_tracks=lost.lost_tracks)))
        self.assertIn("ONE PARTICIPANT TRACKED (ID 1) - partner not detected",
                      operator_status(idle, cover, replace(tracking, observations=(first,))))
        self.assertIn("SEARCHING", operator_status(idle, cover, replace(tracking, observations=())))

    def test_two_people_standing_apart_or_together_are_evaluated_without_timing(self):
        for name, second_x in (("apart", 500), ("together", 300)):
            with self.subTest(name):
                calculator, machine = HugEvidenceCalculator(PRESETS[2].evidence_config()), InteractionMachine()
                frame = np.full((480, 640, 3), 123, dtype=np.uint8)
                for index in range(25):
                    # Arms hang down: no wrist/forearm reaches the partner's torso.
                    people = [observation(arms={15: (200, 320, 1, 1)}), observation(2, second_x, arms={})]
                    tracking = tracked(index + 1, index / 10, people)
                    result = machine.update(tracking, calculator.update(tracking), enabled=True)
                    cover = apply_cover(frame, tracking.metadata, tracking, result)
                    self.assertEqual(result.state, InteractionState.IDLE)
                    self.assertEqual(result.qualifying_duration, 0)
                    self.assertEqual(cover.status, "inactive")
                    self.assertEqual(operator_status(result, cover, tracking), "PAIR TRACKED - IDs 1/2 evaluating; no hug yet")

    def test_small_and_large_resolution_keep_text_readable(self):
        for width, height in ((80, 60), (320, 240), (1920, 1080)):
            frame, tracking, interaction, cover = scene()
            metadata = replace(tracking.metadata, width=width, height=height)
            frame = cv2.resize(frame, (width, height))
            tracking = replace(tracking, metadata=metadata)
            interaction = replace(interaction, metadata=metadata)
            cover = replace(cover, metadata=metadata, frame=frame.copy())
            with patch.object(cv2, "putText", wraps=cv2.putText) as draw:
                output = render_operator(frame, tracking, interaction, cover, OperatorControls(), OperatorTiming())
            for call in draw.call_args_list:
                line, (x, _), font, scale = call.args[1:5]
                self.assertLessEqual(x + cv2.getTextSize(line, font, scale, 1)[0][0], output.shape[1])


class IntegrationTest(unittest.TestCase):
    def run_mocked(self, keys, save_stills=False, visibility=None, slider=None, fail=None):
        with ExitStack() as stack:
            model, capture = Mock(), Mock()
            frame_number = [0]
            def result(_image, _time):
                value = synthetic_pose_result()
                frame_number[0] += 1
                # Moving but touching silhouettes: contact is required hug evidence.
                value.segmentation_masks = [rectangle(150 + frame_number[0] % 20, width=80), rectangle(240, width=80)]
                return value
            model.detect_for_video.side_effect = result
            capture.read.return_value = (True, np.full((480, 640, 3), 123, np.uint8))
            if fail == "read":
                capture.read.return_value = (False, None)
            for name, value in (("_sha256", "checksum"), ("_make_landmarker", model), ("_open_camera", capture)):
                stack.enter_context(patch("scripts.pose_diagnostic." + name, return_value=value))
            stack.enter_context(patch("scripts.pose_diagnostic.MODEL_PATHS", {"full": Mock()}))
            windows = stack.enter_context(patch.object(cv2, "namedWindow"))
            destroy = stack.enter_context(patch.object(cv2, "destroyWindow"))
            stack.enter_context(patch.object(cv2, "imshow"))
            callback = [None]
            def create(_name, _window, value, count, handler):
                callback[0] = handler
                self.assertEqual((value, count), (1, 2))
                handler(value)
            stack.enter_context(patch.object(cv2, "createTrackbar", side_effect=create))
            setter = stack.enter_context(patch.object(cv2, "setTrackbarPos", side_effect=lambda n, w, v: callback[0](v)))
            key_iterator = iter(keys)
            def wait(_delay):
                if slider is not None:
                    slider(frame_number[0], callback[0])
                value = next(key_iterator)
                if isinstance(value, BaseException):
                    raise value
                return value
            stack.enter_context(patch.object(cv2, "waitKey", side_effect=wait))
            stack.enter_context(patch.object(cv2, "getWindowProperty", side_effect=visibility or (lambda *_: 1)))
            renders = []
            def render(frame, tracking, interaction, cover, controls, timing):
                renders.append((tracking, interaction, cover, controls.sensitivity, controls.debug))
                return np.zeros((600, 1200, 3), np.uint8)
            stack.enter_context(patch("scripts.pose_diagnostic.render_operator", side_effect=render))
            save = stack.enter_context(patch("scripts.pose_diagnostic._save_still"))
            report = stack.enter_context(patch("scripts.pose_diagnostic._Interval.report"))
            output = stack.enter_context(patch("sys.stdout", new_callable=io.StringIO))
            stack.enter_context(patch("sys.stderr", new_callable=io.StringIO))
            counter = iter(range(10000))
            # Six calls per successful operator frame; approximately 100ms between reads.
            clock = lambda: 1_000_000_000 + next(counter) * 16_666_667
            mp = types.SimpleNamespace(Image=lambda **kw: kw, ImageFormat=types.SimpleNamespace(SRGB="rgb"))
            status = run_diagnostic(0, "full", save_stills, cv2, mp, np, clock_ns=clock,
                                    operator=True, cover=True, interaction=True)
            capture.release.assert_called_once()
            model.close.assert_called_once()
            return status, renders, setter.call_args_list, windows.call_args_list, destroy.call_args_list, save.call_count, report.call_count, output.getvalue()

    def test_cli_flag_and_saving_default(self):
        with patch.dict("sys.modules", {"mediapipe": Mock()}), patch(
                "scripts.pose_diagnostic.run_diagnostic", return_value=0) as runner:
            self.assertEqual(main(["--operator"]), 0)
        self.assertTrue(runner.call_args.kwargs["operator"])
        self.assertFalse(runner.call_args.args[2])

    def test_candidate_change_and_confirmed_change_reset_with_preserved_ids_and_generations(self):
        keys = [-1] * 9 + [ord("]")] + [-1] * 25 + [ord("[")] + [-1, 27]
        status, rows, setters, _, _, _, _, output = self.run_mocked(keys)
        self.assertEqual(status, 0)
        self.assertEqual(rows[9][1].state, InteractionState.CANDIDATE)
        self.assertEqual(rows[10][1].state, InteractionState.IDLE)
        self.assertEqual(rows[10][3], 2)
        self.assertEqual(rows[35][1].state, InteractionState.CONFIRMED)
        self.assertEqual(rows[36][1].state, InteractionState.IDLE)
        self.assertEqual(rows[36][3], 1)
        self.assertEqual(rows[36][2].status, "inactive")
        self.assertGreater(rows[36][1].interaction_generation, rows[35][1].interaction_generation)
        self.assertEqual({o.track_id for o in rows[0][0].observations}, {o.track_id for o in rows[-1][0].observations})
        self.assertEqual([call.args[2] for call in setters], [2, 1])
        self.assertIn("Operator timing", output)
        self.assertTrue(any(row[1].confirmation_event for row in rows))

    def test_slider_changes_next_frame_unchanged_value_does_not_reset(self):
        def slider(frame, callback):
            if frame in (9, 10):
                callback(0)
        status, rows, *_ = self.run_mocked([-1] * 12 + [ord("q")], slider=slider)
        self.assertEqual(status, 0)
        self.assertEqual(rows[8][3], 1)
        self.assertEqual(rows[9][3], 0)
        self.assertEqual(rows[9][1].state, InteractionState.IDLE)
        self.assertEqual(rows[10][1].interaction_generation, rows[9][1].interaction_generation)

    def test_debug_toggle_and_close_does_not_exit_main(self):
        counts = [0]
        def visible(name, _property):
            if "debug" in name:
                counts[0] += 1
                if counts[0] == 1:
                    raise cv2.error("native debug window closed")
            return 1
        status, rows, _, windows, destroy, *_ = self.run_mocked(
            [ord("g"), -1, ord("g"), -1, ord("g"), ord("q")], visibility=visible)
        self.assertEqual(status, 0)
        self.assertEqual(len(rows), 6)
        self.assertFalse(rows[2][4])
        self.assertEqual(sum("debug" in call.args[0] for call in windows), 2)
        self.assertTrue(any("debug" in call.args[0] for call in destroy))

    def test_reset_mode_scenarios_saving_and_no_automatic_capture(self):
        status, rows, _, _, _, saves, reports, _ = self.run_mocked(
            [-1] * 23 + [ord("r"), ord("d"), ord("d"), ord("3"), ord("s"), ord("q")])
        self.assertEqual(status, 0)
        self.assertEqual(rows[24][1].state, InteractionState.IDLE)
        self.assertEqual(rows[25][1].state, InteractionState.DISABLED)
        # Re-enabled mode starts a fresh candidate with zero time; nothing carries over.
        self.assertEqual(rows[26][1].state, InteractionState.CANDIDATE)
        self.assertEqual(rows[26][1].qualifying_duration, 0)
        self.assertEqual((saves, reports), (0, 1))
        self.assertEqual(self.run_mocked([ord("s"), ord("q")], save_stills=True)[5], 1)

    def test_exit_main_close_read_failure_interrupt_and_restart(self):
        for keys, visibility, fail, expected in (([27], None, None, 0),
                ([-1], lambda *_: -1, None, 0), ([], None, "read", 1),
                ([KeyboardInterrupt()], None, None, 0)):
            self.assertEqual(self.run_mocked(keys, visibility=visibility, fail=fail)[0], expected)
        # A second independent invocation starts at defaults with released resources.
        self.assertEqual(self.run_mocked([ord("q")])[1][0][3], 1)


if __name__ == "__main__":
    unittest.main()
