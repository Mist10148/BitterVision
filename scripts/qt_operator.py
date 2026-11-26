"""BitterVision's circus operator dashboard (PySide6). Presentation only.

The OpenCV pipeline runs unchanged in a worker thread; every state shown here comes from the
latest bridge snapshot, and every control only sends the keys the OpenCV loop already handles.

Launch: python scripts/pose_diagnostic.py --operator --ui qt [--reconstruct] [--save-stills]
"""

import threading
import time

import numpy as np
from PySide6.QtCore import QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtWidgets import (QApplication, QComboBox, QGridLayout, QHBoxLayout, QMainWindow, QPlainTextEdit,
                               QScrollArea, QSizePolicy, QToolButton, QVBoxLayout, QWidget)

try:
    from .operator_ui import PRESETS
    from .qt_bridge import ESC, OperatorBridge, tee_output
    from .qt_circus import (BLUE, CREAM, GOLD, INK, PLUM, RED, Backdrop, LoveOMeter, PaperCard, TicketButton,
                            font, ink_label, load_fonts, reduced_motion)
    from .qt_stage import AlertBanner, MarqueeHeader, StageView, alert_message, safe_message
except ImportError:
    from operator_ui import PRESETS
    from qt_bridge import ESC, OperatorBridge, tee_output
    from qt_circus import (BLUE, CREAM, GOLD, INK, PLUM, RED, Backdrop, LoveOMeter, PaperCard, TicketButton,
                           font, ink_label, load_fonts, reduced_motion)
    from qt_stage import AlertBanner, MarqueeHeader, StageView, alert_message, safe_message

REFRESH_MS = 33
ANIMATION_MS = 90
SHORTCUT_KEYS = set("drgqsci[]0123456")
MUTED = QColor("#5A4A60")
# Playful names for the three existing presets; values and order are unchanged (Low, Standard, High).
SENSITIVITY_TITLES = {"Low": "Slightly Bitter", "Standard": "Chronically Single", "High": "Certified Hater"}
STYLE = """
QScrollArea, QScrollArea > QWidget > QWidget { background: transparent; border: none; }
QScrollBar:vertical { background: #24152E; width: 10px; }
QScrollBar::handle:vertical { background: #FFCC33; border-radius: 5px; min-height: 30px; }
QScrollBar::add-line, QScrollBar::sub-line { height: 0; }
QComboBox { background: #FFF0D2; color: #1A0F21; border: 2px solid #1A0F21; border-radius: 6px;
            padding: 5px 8px; font-size: 14px; }
QComboBox QAbstractItemView { background: #FFF0D2; color: #1A0F21; selection-background-color: #FFCC33; }
QToolButton { border: none; color: #8E1B1B; padding: 2px 0; text-align: left; background: transparent; }
QPlainTextEdit { background: #FBE6C2; border: 1px solid #B8860B; border-radius: 6px; color: #3A2347;
                 font-family: 'Cascadia Mono', 'Consolas', monospace; font-size: 11px; }
QToolTip { background: #FFF0D2; color: #1A0F21; border: 2px solid #D62828; padding: 4px; }
"""


def _fmt(value, unit, digits=1):
    return "N/A" if value is None else f"{value:.{digits}f}{unit}"


def _clock(seconds):
    seconds = max(0, int(seconds))
    return f"{seconds // 3600}:{seconds // 60 % 60:02d}:{seconds % 60:02d}"


class FeedView(QWidget):
    """Plain aspect-correct image view for the secondary diagnostics and inspector windows."""

    def __init__(self):
        super().__init__()
        self._image, self._array = None, None
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def show_frame(self, bgr):
        self._array = None if bgr is None else np.ascontiguousarray(bgr)
        if self._array is None:
            self._image = None
        else:
            height, width = self._array.shape[:2]
            self._image = QImage(self._array.data, width, height, self._array.strides[0], QImage.Format_BGR888)
        self.update()

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)
        painter.fillRect(self.rect(), PLUM)
        if self._image is not None:
            area = QRectF(self.rect())
            scale = min(area.width() / self._image.width(), area.height() / self._image.height())
            width, height = self._image.width() * scale, self._image.height() * scale
            painter.drawImage(QRectF((area.width() - width) / 2, (area.height() - height) / 2, width, height),
                              self._image)
        painter.end()


class ImageWindow(QWidget):
    """Secondary window for the pipeline diagnostics (g) or the reconstruction inspector (i)."""

    def __init__(self, title, on_close):
        super().__init__()
        self.setWindowTitle(title)
        self.view = FeedView()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.view)
        self.resize(960, 620)
        self._on_close = on_close
        self._closing_from_code = False

    def show_image(self, image):
        self.view.show_frame(image)
        if not self.isVisible():
            self.show()

    def hide_from_code(self):
        self._closing_from_code = True
        self.hide()
        self._closing_from_code = False

    def closeEvent(self, event):
        if not self._closing_from_code:
            self._on_close()
        super().closeEvent(event)


class Collapsible(QWidget):
    def __init__(self, title, content, expanded=False):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.toggle = QToolButton(text=title, checkable=True, checked=expanded)
        self.toggle.setFont(font("serif", 16))
        self.toggle.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.toggle.setFocusPolicy(Qt.NoFocus)
        self.toggle.setArrowType(Qt.DownArrow if expanded else Qt.RightArrow)
        self.toggle.toggled.connect(self._toggled)
        layout.addWidget(self.toggle)
        layout.addWidget(content)
        self.content = content
        content.setVisible(expanded)

    def _toggled(self, expanded):
        self.toggle.setArrowType(Qt.DownArrow if expanded else Qt.RightArrow)
        self.content.setVisible(expanded)


class OperatorWindow(QMainWindow):
    """Every displayed value comes from the latest bridge snapshot; controls only send the existing keys."""

    def __init__(self, bridge, worker, info):
        super().__init__()
        self._bridge, self._worker, self._info = bridge, worker, info
        self._version, self._log_marker, self._requested = -1, None, 1
        self._stopping, self._phase, self._calm = False, 0, reduced_motion()
        self._shown_snapshot, self._shown_note, self._dismissed_event = None, None, 0
        self.setWindowTitle(f"BitterVision - The Greatest Show of Emotional Self-Defense (camera {info['index']})")
        self.setStyleSheet(STYLE)
        root = Backdrop()
        layout = QVBoxLayout(root)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.header = MarqueeHeader()
        self._build_header_buttons()
        layout.addWidget(self.header)
        body = QHBoxLayout()
        body.setContentsMargins(0, 6, 0, 0)
        body.setSpacing(0)
        body.addWidget(self._build_stage(), 1)
        self.sidebar = self._build_sidebar()
        body.addWidget(self.sidebar)
        layout.addLayout(body, 1)
        self.setCentralWidget(root)
        self.diagnostics = ImageWindow("Backstage Pass - pipeline diagnostics (g)", lambda: self._press("g"))
        self.reconstruction = ImageWindow("Reconstruction inspector (i)", bridge.dismiss_reconstruction)
        self.reconstruction.setAttribute(Qt.WA_ShowWithoutActivating, True)
        self.setMinimumSize(1180, 760)  # below this the marquee and the booth would overlap
        self.resize(1500, 920)
        self._timer = QTimer(self, interval=REFRESH_MS, timeout=self._tick)
        self._timer.start()
        # One slow timer drives every decoration; the vision loop never waits on it.
        self._animation = QTimer(self, interval=ANIMATION_MS, timeout=self._animate)
        self._animation.start()

    # Layout --------------------------------------------------------------
    def _build_header_buttons(self):
        self.calm_button = TicketButton("", self.toggle_calm, "Reduce or restore decorative animation", "plum", 38)
        self.calm_button.setFixedWidth(178)
        self.present_button = TicketButton("Showtime  F11", self.toggle_presentation,
                                           "Fullscreen stage for live demos (F11)", "gold", 38)
        self.present_button.setFixedWidth(170)
        self.header.buttons.addWidget(self.calm_button)
        self.header.buttons.addWidget(self.present_button)
        self._label_calm()

    def _build_stage(self):
        stage = QWidget()
        layout = QVBoxLayout(stage)
        layout.setContentsMargins(10, 0, 10, 12)
        layout.setSpacing(6)
        self.banner = AlertBanner(self._dismiss_alert)
        layout.addWidget(self.banner)
        self.notes = ink_label("", 13, "body", CREAM)
        self.notes.setContentsMargins(30, 0, 30, 0)
        self.notes.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        layout.addWidget(self.notes)
        self.stage = StageView()
        layout.addWidget(self.stage, 1)
        return stage

    def _build_sidebar(self):
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(8, 6, 16, 16)
        layout.setSpacing(14)
        for card in (self._booth_card(), self._sensitivity_card(), self._meter_card(), self._damage_card(),
                     self._backstage_card()):
            layout.addWidget(card)
        layout.addStretch(1)
        scroll = QScrollArea(widgetResizable=True, fixedWidth=420)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setWidget(panel)
        return scroll

    def _booth_card(self):
        card = PaperCard("The Bitter Booth", "monitoring controls")
        self.defense_button = TicketButton("Activate Singlehood Protection  d", lambda: self._press("d"),
                                           "Toggle Single Defense Mode (d)", "red", 46)
        card.body.addWidget(self.defense_button)
        grid = QGridLayout()
        grid.setSpacing(6)
        grid.addWidget(TicketButton("Wipe the Slate  r", lambda: self._press("r"),
                                    "Reset interaction and evidence; keeps settings (r)", "cream"), 0, 0)
        self.debug_button = TicketButton("Backstage Pass  g", lambda: self._press("g"),
                                         "Pipeline diagnostics window (g)", "blue")
        grid.addWidget(self.debug_button, 0, 1)
        self.still_button = TicketButton("Souvenir Photo  s", lambda: self._press("s"),
                                         "Saves only with --save-stills and consent from everyone visible", "pink")
        self.still_button.setEnabled(self._info["save_stills"])
        grid.addWidget(self.still_button, 1, 0)
        grid.addWidget(TicketButton("Abandon the Show  q", lambda: self._press("q"),
                                    "Exit and release the camera (q / Esc)", "plum"), 1, 1)
        if self._info["reconstruct"]:
            grid.addWidget(TicketButton("Reopen Camera  c", lambda: self._press("c"), "Reopen the camera (c)",
                                        "cream"), 2, 0)
            grid.addWidget(TicketButton("Inspect  i", lambda: self._press("i"),
                                        "Toggle reconstruction inspector (i)", "cream"), 2, 1)
        card.body.addLayout(grid)
        return card

    def _sensitivity_card(self):
        card = PaperCard("Ringmaster's Control Booth", "bitterness sensitivity  ·  [ / ]")
        row = QHBoxLayout()
        row.setSpacing(4)
        self.sensitivity_buttons = []
        for position, preset in enumerate(PRESETS):
            button = TicketButton(SENSITIVITY_TITLES.get(preset.name, preset.name),
                                  lambda _=False, p=position: self._set_sensitivity(p),
                                  f"{preset.name} preset: torso <= {preset.proximity:.2f}, arm <= "
                                  f"{preset.arm_distance:.2f} (uncalibrated)", "cream", 46)
            self.sensitivity_buttons.append(button)
            row.addWidget(button)
        card.body.addLayout(row)
        self.sensitivity_note = ink_label("", 12, "body", BLUE)
        card.body.addWidget(self.sensitivity_note)
        card.body.addWidget(ink_label("Rehearsal acts (test intervals)", 15, "serif", RED))
        self.scenario_box = QComboBox(focusPolicy=Qt.NoFocus)
        self.scenario_box.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        for key, name, expected in self._info["scenarios"]:
            self.scenario_box.addItem(f"Act {chr(key)}  ·  {name}  ({expected} performers)", key)
        card.body.addWidget(self.scenario_box)
        acts = QHBoxLayout()
        acts.addWidget(TicketButton("Begin Act", self._start_scenario, "Mark the selected scenario (1-6)", "gold"))
        acts.addWidget(TicketButton("End Act  0", lambda: self._press("0"), "Close the active interval (0)", "cream"))
        card.body.addLayout(acts)
        self.scenario_note = ink_label("", 12, "body", BLUE)
        card.body.addWidget(self.scenario_note)
        return card

    def _meter_card(self):
        card = PaperCard("The Love-O-Meter", "romance suspicion")
        self.meter = LoveOMeter()
        card.body.addWidget(self.meter)
        card.body.addWidget(ink_label("How much of the hug-confirmation timer has run for the pair on stage. "
                                      "Not a probability that anyone is in love.", 11, "body", MUTED))
        return card

    def _damage_card(self):
        card = PaperCard("Hall of Emotional Damage", "this session's damage report")
        row = QHBoxLayout()
        self.damage_count = ink_label("0", 54, "display", RED, wrap=False)
        row.addWidget(self.damage_count)
        column = QVBoxLayout()
        column.addWidget(ink_label("romance jumpscares survived", 14, "serif", INK))
        self.survival = ink_label("0:00:00", 22, "serif", BLUE, wrap=False)
        column.addWidget(self.survival)
        self.survival_caption = ink_label("singlehood survival timer", 11, "body", MUTED)
        column.addWidget(self.survival_caption)
        row.addLayout(column, 1)
        card.body.addLayout(row)
        self.damage_log = ink_label("No confirmed hugs yet. Your heart is intact.", 12, "body", INK)
        card.body.addWidget(self.damage_log)
        return card

    def _backstage_card(self):
        card = PaperCard("Backstage Numbers", "real measurements only  ·  N/A until measured")
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(4)
        self.stats = {}
        for row, name in enumerate(("Processed rate", "Read to display", "Confirm to cover", "Performers",
                                    "Landmark visibility", "Calibration", "Reconstruction")):
            grid.addWidget(ink_label(name, 12, "body", MUTED), row, 0)
            self.stats[name] = ink_label("N/A", 14, "serif", INK)
            grid.addWidget(self.stats[name], row, 1)
        grid.setColumnStretch(1, 1)
        card.body.addLayout(grid)
        self.advanced_text = ink_label("", 11, "body", INK)
        self.advanced_text.setTextInteractionFlags(Qt.TextSelectableByMouse)
        card.body.addWidget(Collapsible("Ringmaster's Fine Print", self.advanced_text))
        self.log_view = QPlainTextEdit(readOnly=True, maximumBlockCount=500, minimumHeight=170)
        self.log_view.setFocusPolicy(Qt.NoFocus)
        card.body.addWidget(Collapsible("Ringmaster's Logbook", self.log_view))
        return card

    # Actions -------------------------------------------------------------
    def _press(self, char_or_code):
        self._bridge.press(ord(char_or_code) if isinstance(char_or_code, str) else char_or_code)

    def _set_sensitivity(self, target):
        delta = target - self._requested
        for _ in range(abs(delta)):
            self._press("]" if delta > 0 else "[")
        self._requested = target

    def _start_scenario(self):
        self._press(self.scenario_box.currentData())

    def _dismiss_alert(self):
        self._dismissed_event = len(self._bridge.view().confirmations)
        self._version = -1  # redraw the banner on the next tick

    def _label_calm(self):
        self.calm_button.setText("Unleash the Circus" if self._calm else "Calm the Circus")

    def toggle_calm(self):
        self._calm = not self._calm
        self._label_calm()
        self._animate()

    def toggle_presentation(self):
        presenting = not self.isFullScreen()
        self.sidebar.setVisible(not presenting)
        if presenting:
            self.showFullScreen()
        else:
            self.showNormal()
        self.present_button.setText("Leave Showtime  F11" if presenting else "Showtime  F11")

    def keyPressEvent(self, event):
        if event.isAutoRepeat():
            return
        if event.key() == Qt.Key_F11:
            self.toggle_presentation()
        elif event.key() == Qt.Key_Escape:
            # Esc still exits like the OpenCV view; in presentation it first leaves fullscreen.
            if self.isFullScreen():
                self.toggle_presentation()
            else:
                self._press(ESC)
        elif event.text() and event.text().lower() in SHORTCUT_KEYS:
            self._press(event.text().lower())
        else:
            super().keyPressEvent(event)

    def closeEvent(self, event):
        if self._worker.is_alive():
            # Ask the loop to stop; the window closes once it has released camera and model.
            self._bridge.closed.set()
            self._stopping = True
            self.header.set_status("PACKING UP THE TENT", "releasing camera and model", GOLD)
            event.ignore()
            return
        self.diagnostics.hide_from_code()
        self.reconstruction.hide_from_code()
        super().closeEvent(event)

    # Refresh -------------------------------------------------------------
    def _animate(self):
        animate = not self._calm
        if animate:
            self._phase += 1
        self.header.tick(self._phase, animate)
        self.banner.tick(self._phase, animate)
        self.stage.tick(self._phase, animate)

    def _tick(self):
        if not self._worker.is_alive():
            self._timer.stop()
            self._animation.stop()
            self.close()
            return
        view = self._bridge.view()
        stale = self._bridge.is_stale(view.snapshot)
        self._refresh_feeds(view, stale)
        self._refresh_damage(view)
        self._refresh_logs()
        if view.version == self._version:
            return
        self._version = view.version
        self._refresh_windows(view)
        self._refresh_banner(view)
        if view.snapshot is not None:
            self._refresh_state(view.snapshot, view.scenario)

    def _refresh_feeds(self, view, stale):
        snapshot = view.snapshot
        if not self._stopping:
            if stale:
                self.header.set_status("INTERMISSION", "waiting for fresh frames", GOLD)
            elif snapshot.defense_on:
                self.header.set_status("PROTECTION ACTIVE", "ready to be bitter", RED)
            else:
                self.header.set_status("PROTECTION OFF", "all hope abandoned", BLUE)
        if snapshot is None:
            # Before the first processed frame the loop's own waiting screen carries the reason.
            self.stage.show_frames(view.fallback, None, "Waiting for fresh aligned perception"
                                   if view.fallback is not None else "")
            return
        note = "No fresh frame - showing last processed" if stale else ""
        if snapshot is not self._shown_snapshot or note != self._shown_note:
            self._shown_snapshot, self._shown_note = snapshot, note
            self.stage.show_frames(snapshot.original, snapshot.filtered, note,
                                   spotlight=snapshot.tone == "threat", live=not stale)

    def _refresh_banner(self, view):
        s, events = view.snapshot, len(view.confirmations)
        if s is None:
            self.banner.set_state("waiting", "THE SHOW IS ABOUT TO BEGIN", "Waiting for the first processed frame...")
            return
        pair = f"performers {s.pair[0]} & {s.pair[1]}" if s.pair else "the pair on stage"
        if s.tone == "threat" and events > self._dismissed_event:
            self.banner.set_state("alert", alert_message(events),
                                  f"Possible hug between {pair}. Not proof of a couple. Cover: {s.cover_status}.",
                                  stamp=f"DAMAGE #{events}")
        elif s.tone == "threat":
            self.banner.set_state("uncertain", "WARNING DISMISSED", "The cover stays on and monitoring continues.")
        elif s.tone == "candidate":
            self.banner.set_state("candidate", "SUSPICIOUS PROXIMITY!",
                                  f"{pair.capitalize()} under observation  ·  {s.progress:.0%} of the hug timer",
                                  s.progress)
        elif s.tone == "uncertain":
            self.banner.set_state("uncertain", "THE RINGMASTER IS SQUINTING", s.status.capitalize())
        elif s.tone == "disabled":
            self.banner.set_state("disabled", "ALL HOPE ABANDONED",
                                  "Singlehood protection is off. Press d or the booth button to resume.")
        else:
            self.banner.set_state("safe", "DIGNITY SECURED", safe_message(time.monotonic() - view.started_at))

    def _refresh_windows(self, view):
        if view.debug_image is not None and view.snapshot is not None and view.snapshot.debug:
            self.diagnostics.show_image(view.debug_image)
        elif self.diagnostics.isVisible():
            self.diagnostics.hide_from_code()
        if view.reconstruction_image is not None:
            self.reconstruction.show_image(view.reconstruction_image)
        elif self.reconstruction.isVisible():
            self.reconstruction.hide_from_code()

    def _refresh_state(self, s, scenario):
        self.notes.setText(f"Ringmaster's notes:  {s.status}  —  {s.reason}")
        on = s.defense_on
        self.defense_button.setText("Abandon All Hope  d" if on else "Activate Singlehood Protection  d")
        self.defense_button.set_style("plum" if on else "red")
        self._requested = s.requested_index
        for position, button in enumerate(self.sensitivity_buttons):
            button.set_active(position == s.sensitivity_index)
        pending = s.requested_index != s.sensitivity_index
        title = SENSITIVITY_TITLES.get(s.sensitivity_name, s.sensitivity_name)
        self.sensitivity_note.setText(
            f"Switching to {SENSITIVITY_TITLES.get(PRESETS[s.requested_index].name)} on the next frame..." if pending
            else f"{title} ({s.sensitivity_name}): torso <= {s.torso_limit:.2f} · arm <= {s.arm_limit:.2f} "
                 "mean torso lengths. Uncalibrated.")
        self.scenario_note.setText(f"Now performing: {scenario}" if scenario else "No act in progress.")
        self.debug_button.set_active(s.debug)
        engaged = s.tone in ("candidate", "threat")
        self.meter.set_value(s.progress if engaged else 0.0, f"{s.progress:.0%}" if engaged else "calm")
        self._refresh_stats(s)

    def _refresh_stats(self, s):
        people = sum(count for _, count in s.track_counts)
        breakdown = ", ".join(f"{count} {status}" for status, count in s.track_counts) or "none"
        values = {
            "Processed rate": _fmt(s.processed_rate, " frames/s"),
            "Read to display": _fmt(s.read_to_submit_ms, " ms"),
            "Confirm to cover": _fmt(s.confirmation_to_cover_ms, " ms"),
            "Performers": f"{people} ({breakdown}; {s.lost_tracks} lost)",
            "Landmark visibility": _fmt(s.mean_visibility, " mean", 2),
            "Calibration": "Uncalibrated presets",
            "Reconstruction": "Not connected" if s.reconstruction_state is None
            else f"{s.reconstruction_state.title()}: {s.reconstruction_detail}",
        }
        for name, value in values.items():
            self.stats[name].setText(value)
        identity = "trusted" if s.identity_trusted else "uncertain"
        self.advanced_text.setText(
            f"Frame {s.frame_id}  ·  pair {s.pair or 'none'}  ·  identity {identity}\n"
            f"Interaction state: {s.interaction_state}  ·  cover: {s.cover_status}\n"
            "Landmark visibility is MediaPipe's mean per-landmark value, not a tracking-confidence score.\n"
            "Timing excludes sensor buffering and physical screen latency.")

    def _refresh_damage(self, view):
        events = view.confirmations
        self.damage_count.setText(str(len(events)))
        since = events[-1][0] if events else view.started_at
        self.survival.setText(_clock(time.monotonic() - since))
        self.survival_caption.setText("since the last confirmed hug" if events else "since the show began")
        if events:
            recent = list(enumerate(events, 1))[-4:][::-1]
            self.damage_log.setText("\n".join(
                f"#{number}  ·  performers {pair[0]} & {pair[1]}  ·  {_clock(at - view.started_at)} into the show"
                for number, (at, pair) in recent))

    def _refresh_logs(self):
        logs = self._bridge.logs
        marker = (len(logs), logs[-1] if logs else None)
        if marker != self._log_marker:
            self._log_marker = marker
            self.log_view.setPlainText("\n".join(list(logs)[-300:]))
            bar = self.log_view.verticalScrollBar()
            bar.setValue(bar.maximum())


def run_qt_operator(run_diagnostic, cv2, mp, np_module, scenarios, index, model, save_stills, reconstruct,
                    **loop_kwargs):
    """Run the unchanged processing loop on a worker thread and the dashboard on this (UI) thread."""
    app = QApplication.instance() or QApplication([])
    load_fonts()
    bridge = OperatorBridge(scenarios)
    restore = tee_output(bridge)
    result = []

    def work():
        result.append(run_diagnostic(index, model, save_stills, bridge.highgui(cv2), mp, np_module,
                                     operator=True, reconstruct=reconstruct, control_source=bridge.control_source,
                                     operator_renderer=bridge.renderer, **loop_kwargs))

    worker = threading.Thread(target=work, name="bittervision-pipeline", daemon=True)
    info = dict(index=index, model=model, save_stills=save_stills, reconstruct=reconstruct,
                scenarios=[(key, name, expected) for key, (name, expected) in sorted(scenarios.items())])
    window = OperatorWindow(bridge, worker, info)
    worker.start()
    window.show()
    try:
        app.exec()
    finally:
        bridge.closed.set()
        worker.join(timeout=10)
        restore()
    return result[0] if result else 1
