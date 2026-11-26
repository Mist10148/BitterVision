"""Circus dashboard: real-event counting, message decks, and every banner state on real snapshots."""

from dataclasses import replace
import os
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from scripts.interaction import ConfirmationEvent, InteractionState
from scripts.operator_ui import OperatorControls, OperatorTiming
from scripts.pose_diagnostic import SCENARIOS
from scripts.qt_bridge import OperatorBridge
from scripts.qt_circus import LoveOMeter, load_fonts
from scripts.qt_operator import SENSITIVITY_TITLES, OperatorWindow, presented_fps
from scripts.qt_stage import ALERT_MESSAGES, SAFE_MESSAGES, alert_message, announce, safe_message
from tests.test_operator_ui import scene

APP = QApplication.instance() or QApplication([])
load_fonts()


def confirmation(interaction):
    return replace(interaction, confirmation_event=ConfirmationEvent((1, 2), interaction.metadata,
                                                                     interaction.interaction_generation))


class DamageCounterTest(unittest.TestCase):
    def test_only_backend_confirmation_events_count_and_each_counts_once(self):
        now = [10.0]
        bridge = OperatorBridge(SCENARIOS, clock=lambda: now[0])
        frame, tracking, interaction, cover = scene()
        controls, timing = OperatorControls(), OperatorTiming()
        bridge.renderer(frame, tracking, interaction, cover, controls, timing)  # confirmed, but no new event
        self.assertEqual(bridge.view().confirmations, ())
        now[0] = 12.5
        bridge.renderer(frame, tracking, confirmation(interaction), cover, controls, timing)
        bridge.renderer(frame, tracking, interaction, cover, controls, timing)  # same hug continues
        self.assertEqual(bridge.view().confirmations, ((12.5, (1, 2)),))
        self.assertEqual(bridge.view().started_at, 10.0)


class MessageDeckTest(unittest.TestCase):
    def test_alert_headline_is_stable_per_event_and_from_the_deck(self):
        self.assertEqual(alert_message(3), alert_message(3))
        self.assertTrue(all(alert_message(n) in ALERT_MESSAGES for n in range(1, 40)))
        self.assertGreater(len({alert_message(n) for n in range(1, 40)}), 3)

    def test_safe_quip_rotates_slowly(self):
        self.assertEqual(safe_message(0), safe_message(11.9))
        self.assertNotEqual(safe_message(0), safe_message(12))
        self.assertIn(safe_message(1000), SAFE_MESSAGES)


def snap(tone, status="", cover_status="covering", progress=0.0):
    return SimpleNamespace(tone=tone, status=status, cover_status=cover_status, progress=progress, pair=(1, 2))


class AnnouncementTest(unittest.TestCase):
    def test_every_state_maps_to_one_honest_announcement(self):
        self.assertEqual(announce(None, 0, 0, 0)[0], "waiting")
        self.assertEqual(announce(snap("idle"), 0, 0, 0)[:2], ("safe", "DIGNITY SECURED"))
        self.assertEqual(announce(snap("candidate", progress=0.4), 0, 0, 0)[:2], ("candidate", "A SUSPICIOUS AFFAIR"))
        self.assertEqual(announce(snap("disabled"), 0, 0, 0)[0], "disabled")
        self.assertEqual(announce(snap("threat"), 2, 1, 0)[:2], ("alert", "ROMANCE DETECTED"))
        self.assertEqual(announce(snap("threat"), 1, 1, 0)[0], "covered")
        # A confirmed hug whose cover failed must not claim reality was corrected.
        self.assertEqual(announce(snap("threat", cover_status="unavailable"), 1, 1, 0)[0], "exposed")

    def test_performers_vanish_only_when_tracking_reports_them_lost(self):
        lost = snap("uncertain", "TRACKING UNCERTAIN - participants lost; searching")
        ambiguous = snap("uncertain", "TRACKING UNCERTAIN - identity ambiguous; no pair designated")
        self.assertEqual(announce(lost, 0, 0, 0)[1], "THE PERFORMERS HAVE VANISHED")
        self.assertEqual(announce(ambiguous, 0, 0, 0)[0], "uncertain")


class GaugeAndRateTest(unittest.TestCase):
    def test_preview_rate_is_measured_from_presented_frames(self):
        self.assertIsNone(presented_fps([]))
        self.assertIsNone(presented_fps([5.0]))
        self.assertAlmostEqual(presented_fps([0.0, 0.5, 1.0]), 2.0)

    def test_needle_eases_toward_the_real_value_and_snaps_when_calm(self):
        meter = LoveOMeter()
        meter.set_value(0.8, "80%")
        self.assertEqual(meter._value, 0.8)  # the real value is stored at once
        meter.step(True)
        self.assertTrue(0 < meter._shown < 0.8)
        meter.step(False)
        self.assertEqual(meter._shown, 0.8)


class WindowStateTest(unittest.TestCase):
    """Drive the real window with real snapshots; the worker is a stub so nothing runs."""

    def setUp(self):
        self.bridge = OperatorBridge(SCENARIOS)
        self.worker = Mock(is_alive=Mock(return_value=True))
        info = dict(index=0, model="lite", save_stills=False, reconstruct=False,
                    scenarios=[(key, name, expected) for key, (name, expected) in sorted(SCENARIOS.items())])
        self.window = OperatorWindow(self.bridge, self.worker, info)
        self.window._timer.stop()
        self.window._animation.stop()
        self.addCleanup(self.window.deleteLater)
        self.scene = scene()

    def show(self, interaction):
        frame, tracking, _, cover = self.scene
        self.bridge.renderer(frame, tracking, interaction, cover, OperatorControls(), OperatorTiming())
        self.window._tick()
        return self.window.banner._kind, self.window.banner._headline

    def test_each_backend_state_gets_its_banner_and_alerts_need_a_real_event(self):
        _, _, interaction, _ = self.scene
        self.assertEqual(self.show(replace(interaction, state=InteractionState.DISABLED))[0], "disabled")
        self.assertEqual(self.show(replace(interaction, state=InteractionState.CANDIDATE, progress=0.4))[0],
                         "candidate")
        self.assertEqual(self.window.meter._value, 0.4)
        # Confirmed without a counted event (e.g. dashboard opened mid-hug) is never a fake jumpscare.
        self.assertEqual(self.show(interaction), ("covered", "REALITY HAS BEEN CORRECTED"))
        kind, headline = self.show(confirmation(interaction))
        self.assertEqual((kind, headline), ("alert", "ROMANCE DETECTED"))
        self.assertIn(alert_message(1), self.window.banner._detail)
        self.assertEqual(self.window.damage_count.text(), "1")
        self.assertTrue(self.window.banner.dismiss.isVisibleTo(self.window.banner))
        self.window._dismiss_alert()
        self.assertEqual(self.show(interaction)[0], "covered")
        self.assertEqual(self.show(replace(interaction, state=InteractionState.IDLE))[0], "safe")

    def test_footer_shows_real_runtime_facts_and_booth_collapses(self):
        self.window._tick()
        self.assertIn("NO FRAME YET", self.window.footer.info.text())
        self.show(self.scene[2])
        text = self.window.footer.info.text()
        height, width = self.scene[0].shape[:2]
        self.assertIn("CAM 00", text)
        self.assertIn(f"{width}x{height}", text)
        self.assertIn("PREVIEW N/A", text)  # one presented frame is not a rate; nothing is invented
        self.window.show()
        self.window.toggle_booth()
        self.assertFalse(self.window.sidebar.isVisible())
        self.window.toggle_booth()
        self.assertTrue(self.window.sidebar.isVisible())

    def test_controls_send_existing_keys_and_reflect_backend_state(self):
        self.window.defense_button.click()
        self.window.sensitivity_buttons[2].click()
        keys = [self.bridge.control_source(0, None) for _ in range(3)]
        self.assertEqual(keys, [ord("d"), ord("]"), 255])
        self.show(self.scene[2])
        self.assertTrue(self.window.sensitivity_buttons[1]._active)
        self.assertEqual(self.window.sensitivity_buttons[2].text(), SENSITIVITY_TITLES["High"])
        self.assertIn("Abandon All Hope", self.window.defense_button.text())
        self.assertEqual(self.window.stats["Processed rate"].text(), "N/A")

    def test_closing_while_running_asks_the_loop_to_stop_instead_of_closing(self):
        self.window.show()
        self.window.close()
        self.assertTrue(self.bridge.closed.is_set())
        self.assertTrue(self.window.isVisible())
        self.worker.is_alive.return_value = False
        self.window._tick()
        self.assertFalse(self.window.isVisible())
