"""Circus dashboard: real-event counting, message decks, and every banner state on real snapshots."""

from dataclasses import replace
import os
import unittest
from unittest.mock import Mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from scripts.interaction import ConfirmationEvent, InteractionState
from scripts.operator_ui import OperatorControls, OperatorTiming
from scripts.pose_diagnostic import SCENARIOS
from scripts.qt_bridge import OperatorBridge
from scripts.qt_circus import load_fonts
from scripts.qt_operator import SENSITIVITY_TITLES, OperatorWindow
from scripts.qt_stage import ALERT_MESSAGES, SAFE_MESSAGES, alert_message, safe_message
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
        self.assertEqual(self.show(interaction), ("uncertain", "WARNING DISMISSED"))
        kind, headline = self.show(confirmation(interaction))
        self.assertEqual((kind, headline), ("alert", alert_message(1)))
        self.assertEqual(self.window.damage_count.text(), "1")
        self.assertTrue(self.window.banner.dismiss.isVisibleTo(self.window.banner))
        self.window._dismiss_alert()
        self.assertEqual(self.show(interaction)[0], "uncertain")
        self.assertEqual(self.show(replace(interaction, state=InteractionState.IDLE))[0], "safe")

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
