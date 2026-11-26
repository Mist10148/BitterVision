"""BitterVision's gothic circus operator dashboard (PySide6). Presentation only.

The OpenCV pipeline runs unchanged in a worker thread; every state shown here comes from the
latest bridge snapshot, and every control only sends the keys the OpenCV loop already handles.

Launch: python scripts/pose_diagnostic.py --operator --ui qt [--reconstruct] [--save-stills]
"""

from collections import deque
import threading
import time

import numpy as np
from PySide6.QtCore import QRectF, Qt, QTimer
from PySide6.QtGui import QImage, QPainter
from PySide6.QtWidgets import (QApplication, QComboBox, QGridLayout, QHBoxLayout, QMainWindow, QPlainTextEdit,
                               QScrollArea, QSizePolicy, QToolButton, QVBoxLayout, QWidget)

try:
    from .operator_ui import PRESETS
    from .qt_bridge import ESC, OperatorBridge, tee_output
    from .qt_circus import (AMBER, BLOOD, EMERALD, FADED, GOLD, GOLD_LIGHT, MIDNIGHT, PARCHMENT, Backdrop,
                            CabinetSection, LoveOMeter, TicketButton, font, ink_label, load_fonts, reduced_motion)
    from .qt_stage import AnnouncementPlaque, MarqueeHeader, StageView, TechFooter, announce
except ImportError:
    from operator_ui import PRESETS
    from qt_bridge import ESC, OperatorBridge, tee_output
    from qt_circus import (AMBER, BLOOD, EMERALD, FADED, GOLD, GOLD_LIGHT, MIDNIGHT, PARCHMENT, Backdrop,
                           CabinetSection, LoveOMeter, TicketButton, font, ink_label, load_fonts, reduced_motion)
    from qt_stage import AnnouncementPlaque, MarqueeHeader, StageView, TechFooter, announce

REFRESH_MS = 33
ANIMATION_MS = 90
FPS_WINDOW_S = 2.0
SHORTCUT_KEYS = set("drgqsci[]0123456")
# Playful names for the three existing presets; values and order are unchanged (Low, Standard, High).
SENSITIVITY_TITLES = {"Low": "Slightly Bitter", "Standard": "Chronically Single", "High": "Certified Hater"}
SENSITIVITY_STYLES = ("emerald", "plum", "crimson")
STYLE = """
QScrollArea, QScrollArea > QWidget > QWidget { background: transparent; border: none; }
QScrollBar:vertical { background: #100D10; width: 8px; }
QScrollBar::handle:vertical { background: #6E5A33; border-radius: 4px; min-height: 30px; }
QScrollBar::add-line, QScrollBar::sub-line { height: 0; }
QComboBox { background: #191419; color: #E5D5B5; border: 1px solid #6E5A33; padding: 4px 8px; font-size: 13px; }
QComboBox:focus { border: 1px solid #DCC18A; }
QComboBox QAbstractItemView { background: #191419; color: #E5D5B5; selection-background-color: #48151F; }
QToolButton { border: none; color: #DCC18A; padding: 3px 0; text-align: left; background: transparent; }
QToolButton:focus { color: #F1DDAE; text-decoration: underline; }
QPlainTextEdit { background: #0E0B0E; border: 1px solid #3A2E22; color: #A79B89;
                 font-family: 'Cascadia Mono', 'Consolas', monospace; font-size: 11px; }
QToolTip { background: #191419; color: #E5D5B5; border: 1px solid #B99A5E; padding: 5px; }
"""


def _fmt(value, unit, digits=1):
    return "N/A" if value is None else f"{value:.{digits}f}{unit}"


def _clock(seconds):
    seconds = max(0, int(seconds))
    return f"{seconds // 3600}:{seconds // 60 % 60:02d}:{seconds % 60:02d}"


def presented_fps(times):
    """Frames per second actually presented, from the display times of recent new snapshots."""
    if len(times) < 2 or times[-1] - times[0] <= 0:
        return None
    return (len(times) - 1) / (times[-1] - times[0])


class FeedView(QWidget):
    """Plain aspect-correct image view for the diagnostics window and the backstage reconstruction view."""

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
        painter.fillRect(self.rect(), MIDNIGHT)
        if self._image is not None:
            area = QRectF(self.rect())
            scale = min(area.width() / self._image.width(), area.height() / self._image.height())
            width, height = self._image.width() * scale, self._image.height() * scale
            painter.drawImage(QRectF((area.width() - width) / 2, (area.height() - height) / 2, width, height),
                              self._image)
        painter.end()


class ImageWindow(QWidget):
    """Secondary window for the pipeline diagnostics, opened only by Backstage Pass (g)."""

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
    def __init__(self, title, content, expanded=False, size=13):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        self.toggle = QToolButton(text=title, checkable=True, checked=expanded)
        self.toggle.setFont(font("serif", size, bold=True, spacing=0.8))
        self.toggle.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.toggle.setFocusPolicy(Qt.TabFocus)
        self.toggle.setArrowType(Qt.DownArrow if expanded else Qt.RightArrow)
        self.toggle.toggled.connect(self._toggled)
        layout.addWidget(self.toggle)
        layout.addWidget(content)
        self.content = content
        content.setVisible(expanded)

    def _toggled(self, expanded):
        self.toggle.setArrowType(Qt.DownArrow if expanded else Qt.RightArrow)
        self.content.setVisible(expanded)


def _column(*widgets, spacing=4):
    holder = QWidget()
    layout = QVBoxLayout(holder)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(spacing)
    for widget in widgets:
        if isinstance(widget, QWidget):
            layout.addWidget(widget)
        else:
            layout.addLayout(widget)
    return holder


class OperatorWindow(QMainWindow):
    """Every displayed value comes from the latest bridge snapshot; controls only send the existing keys."""

    def __init__(self, bridge, worker, info):
        super().__init__()
        self._bridge, self._worker, self._info = bridge, worker, info
        self._version, self._log_marker, self._requested = -1, None, 1
        self._stopping, self._phase, self._calm = False, 0, reduced_motion()
        self._shown_snapshot, self._shown_note, self._dismissed_event = None, None, 0
        self._presented, self._booth_open = deque(maxlen=90), True
        self.setWindowTitle(f"BitterVision - The Greatest Show of Emotional Self-Defense (camera {info['index']})")
        self.setStyleSheet(STYLE)
        root = Backdrop()
        layout = QVBoxLayout(root)
        layout.setContentsMargins(14, 10, 14, 0)
        layout.setSpacing(8)
        self.header = MarqueeHeader()
        self._build_header_buttons()
        layout.addWidget(self.header)
        body = QHBoxLayout()
        body.setSpacing(12)
        body.addWidget(self._build_stage(), 1)
        self.sidebar = self._build_sidebar()
        body.addWidget(self.sidebar)
        layout.addLayout(body, 1)
        self.booth_button = TicketButton("Hide Booth", self.toggle_booth,
                                         "Collapse the control booth to give the stage more room (F9)",
                                         "charcoal", 24, "F9")
        self.booth_button.setFixedWidth(150)
        self.footer = TechFooter(self.booth_button)
        layout.addWidget(self.footer)
        self.setCentralWidget(root)
        self.diagnostics = ImageWindow("Backstage Pass - pipeline diagnostics (g)", lambda: self._press("g"))
        self._apply_compact(False)
        # Start with the stage focused so no ticket looks pre-selected; Tab still walks every control.
        self.stage.setFocusPolicy(Qt.ClickFocus)
        self.stage.setFocus()
        self.setMinimumSize(1024, 640)
        self.resize(1500, 920)
        self._timer = QTimer(self, interval=REFRESH_MS, timeout=self._tick)
        self._timer.start()
        # One slow timer drives every decoration; the vision loop never waits on it.
        self._animation = QTimer(self, interval=ANIMATION_MS, timeout=self._animate)
        self._animation.start()

    # Layout --------------------------------------------------------------
    def _build_header_buttons(self):
        self.calm_button = TicketButton("", self.toggle_calm, "Reduce or restore decorative animation",
                                        "plum", 36)
        self.calm_button.setFixedWidth(170)
        self.present_button = TicketButton("Showtime", self.toggle_presentation,
                                           "Fullscreen stage for live demos (F11)", "gold", 36, "F11")
        self.present_button.setFixedWidth(150)
        self.header.buttons.addWidget(self.calm_button)
        self.header.buttons.addWidget(self.present_button)
        self._label_calm()

    def _build_stage(self):
        stage = QWidget()
        layout = QVBoxLayout(stage)
        layout.setContentsMargins(0, 0, 0, 8)
        layout.setSpacing(6)
        self.banner = AnnouncementPlaque(self._dismiss_alert)
        layout.addWidget(self.banner)
        self.stage = StageView()
        layout.addWidget(self.stage, 1)
        return stage

    def _build_sidebar(self):
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 4, 8)
        layout.setSpacing(8)
        for section in (self._booth_section(), self._sensitivity_section(), self._meter_section(),
                        self._backstage_section()):
            layout.addWidget(section)
        layout.addStretch(1)
        scroll = QScrollArea(widgetResizable=True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setWidget(panel)
        scroll.setFixedWidth(360)
        return scroll

    def _booth_section(self):
        section = CabinetSection("The Bitter Booth", "Tools of emotional self-defense.")
        self.defense_button = TicketButton("Abandon All Hope", lambda: self._press("d"),
                                           "Turn Single Defense Mode on or off (d)", "crimson", 32, "D")
        self.debug_button = TicketButton("Backstage Pass", lambda: self._press("g"),
                                         "Open or close the pipeline diagnostics window (g)", "plum", 32, "G")
        self.still_button = TicketButton("Souvenir Photo", lambda: self._press("s"),
                                         "Save a still; only with --save-stills and consent from everyone visible (s)",
                                         "rose", 32, "S")
        self.still_button.setEnabled(self._info["save_stills"])
        tickets = [self.defense_button,
                   TicketButton("Wipe the Slate", lambda: self._press("r"),
                                "Reset interaction and hug evidence; keeps settings (r)", "parchment", 32, "R"),
                   self.debug_button, self.still_button]
        if self._info["reconstruct"]:
            tickets += [TicketButton("Reopen Camera", lambda: self._press("c"), "Reopen the camera (c)",
                                     "parchment", 32, "C"),
                        TicketButton("Inspect", lambda: self._press("i"),
                                     "Toggle the reconstruction inspector (i)", "parchment", 32, "I")]
        tickets.append(TicketButton("Abandon the Show", lambda: self._press("q"),
                                    "Exit and release the camera (q / Esc)", "crimson", 32, "Q"))
        self._booth_tickets, self._booth_grid, self._compact = tickets, QGridLayout(), None
        self._booth_grid.setSpacing(5)
        section.body.addLayout(self._booth_grid)
        return section

    def _apply_compact(self, compact):
        """Short windows: tickets pair up and the gauge shrinks so monitoring needs no scrolling."""
        if compact == self._compact:
            return
        self._compact = compact
        for index, ticket in enumerate(self._booth_tickets):
            ticket.setFixedHeight(28 if compact else 32)
            if not compact or index == 0:
                self._booth_grid.addWidget(ticket, index, 0, 1, 2)
            else:
                self._booth_grid.addWidget(ticket, 1 + (index - 1) // 2, (index - 1) % 2)
        self.meter.setFixedHeight(104 if compact else 132)

    def _sensitivity_section(self):
        section = CabinetSection("Bitterness Sensitivity", "Pick your admission  ·  [ and ] also work.")
        row = QHBoxLayout()
        row.setSpacing(5)
        self.sensitivity_buttons = []
        for position, preset in enumerate(PRESETS):
            button = TicketButton(SENSITIVITY_TITLES.get(preset.name, preset.name),
                                  lambda _=False, p=position: self._set_sensitivity(p),
                                  f"{preset.name} preset: torso <= {preset.proximity:.2f}, arm <= "
                                  f"{preset.arm_distance:.2f} mean torso lengths (uncalibrated)",
                                  SENSITIVITY_STYLES[position % 3], 46, caption=f"No. 0{position + 1}")
            self.sensitivity_buttons.append(button)
            row.addWidget(button)
        section.body.addLayout(row)
        self.sensitivity_note = ink_label("", 11, "body", FADED)
        section.body.addWidget(self.sensitivity_note)
        return section

    def _meter_section(self):
        section = CabinetSection("The Love-O-Meter")
        self.meter = LoveOMeter()
        section.body.addWidget(self.meter)
        section.body.addWidget(ink_label("Measures hug-confirmation progress, not anyone's feelings.",
                                         11, "body", FADED))
        row = QHBoxLayout()
        row.setSpacing(10)
        self.damage_count = ink_label("0", 30, "display", BLOOD, wrap=False)
        self.damage_count.setToolTip("Confirmed-hug events this session, counted once each from the backend")
        row.addWidget(self.damage_count)
        column = QVBoxLayout()
        column.setSpacing(0)
        column.addWidget(ink_label("romance jumpscares survived", 12, "serif", GOLD_LIGHT))
        self.survival = ink_label("0:00:00", 12, "mono", PARCHMENT, wrap=False)
        column.addWidget(self.survival)
        row.addLayout(column, 1)
        section.body.addLayout(row)
        self.survival_caption = ink_label("since the show began", 10, "body", FADED)
        section.body.addWidget(self.survival_caption)
        return section

    def _backstage_section(self):
        section = CabinetSection("Backstage Access", "For the ringmaster's eyes only.")
        self.notes = ink_label("", 11, "body", PARCHMENT)
        self.damage_log = ink_label("No confirmed hugs yet. Your heart is intact.", 11, "body", FADED)
        rehearsal = QVBoxLayout()
        rehearsal.setSpacing(5)
        self.scenario_box = QComboBox(focusPolicy=Qt.TabFocus)
        self.scenario_box.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        for key, name, expected in self._info["scenarios"]:
            self.scenario_box.addItem(f"Act {chr(key)}  ·  {name}  ({expected} performers)", key)
        rehearsal.addWidget(self.scenario_box)
        acts = QHBoxLayout()
        acts.setSpacing(5)
        acts.addWidget(TicketButton("Begin Act", self._start_scenario, "Mark the selected test scenario (1-6)",
                                    "gold", 30))
        acts.addWidget(TicketButton("End Act", lambda: self._press("0"), "Close the active test interval (0)",
                                    "parchment", 30, "0"))
        rehearsal.addLayout(acts)
        self.scenario_note = ink_label("", 11, "body", FADED)
        rehearsal.addWidget(self.scenario_note)
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(3)
        self.stats = {}
        for row, name in enumerate(("Processed rate", "Read to display", "Confirm to cover", "Performers",
                                    "Landmark visibility", "Calibration", "Reconstruction")):
            grid.addWidget(ink_label(name, 11, "body", FADED), row, 0)
            self.stats[name] = ink_label("N/A", 11, "mono", PARCHMENT)
            grid.addWidget(self.stats[name], row, 1)
        grid.setColumnStretch(1, 1)
        self.advanced_text = ink_label("", 10, "mono", FADED)
        self.advanced_text.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.reconstruction_view = FeedView()
        self.reconstruction_view.setMinimumHeight(170)
        self.reconstruction_note = ink_label("No reconstruction snapshot yet. Shown here, never in a pop-up.",
                                             11, "body", FADED)
        self.log_view = QPlainTextEdit(readOnly=True, maximumBlockCount=500, minimumHeight=170)
        self.log_view.setFocusPolicy(Qt.TabFocus)
        inner = _column(
            Collapsible("Ringmaster's Notes", _column(self.notes, self.damage_log), True),
            Collapsible("Rehearsal Acts", _column(rehearsal), True),
            Collapsible("Backstage Numbers", _column(grid, self.advanced_text)),
            Collapsible("Reconstruction", _column(self.reconstruction_note, self.reconstruction_view)),
            Collapsible("Ringmaster's Logbook", self.log_view), spacing=6)
        self.backstage = Collapsible("Open the Curtain", inner, False, 12)
        section.body.addWidget(self.backstage)
        return section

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
        self._version = -1  # redraw the plaque on the next tick

    def _label_calm(self):
        self.calm_button.setText("Unleash the Circus" if self._calm else "Calm the Circus")

    def toggle_calm(self):
        self._calm = not self._calm
        self._label_calm()
        self._animate()

    def toggle_booth(self):
        self._booth_open = not self._booth_open
        self.sidebar.setVisible(self._booth_open and not self.isFullScreen())
        self.booth_button.setText("Hide Booth" if self._booth_open else "Show Booth")

    def toggle_presentation(self):
        presenting = not self.isFullScreen()
        self.sidebar.setVisible(self._booth_open and not presenting)
        if presenting:
            self.showFullScreen()
        else:
            self.showNormal()
        self.present_button.setText("Leave Showtime" if presenting else "Showtime")

    def resizeEvent(self, event):
        # The stage keeps ~72-78% of the width; the booth gets the rest within readable limits.
        self.sidebar.setFixedWidth(max(300, min(400, int(self.width() * 0.25))))
        self._apply_compact(self.height() < 900)
        super().resizeEvent(event)

    def keyPressEvent(self, event):
        if event.isAutoRepeat():
            return
        if event.key() == Qt.Key_F11:
            self.toggle_presentation()
        elif event.key() == Qt.Key_F9:
            self.toggle_booth()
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
            self.header.set_status("PACKING UP THE TENT", "Releasing camera and model.", GOLD)
            event.ignore()
            return
        self.diagnostics.hide_from_code()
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
        self._refresh_footer(view.snapshot, stale)
        self.meter.step(not self._calm)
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
                self.header.set_status("INTERMISSION", "Waiting for fresh frames.", AMBER)
            elif snapshot.defense_on:
                self.header.set_status("PROTECTION ACTIVE", "The show is underway.", EMERALD.lighter(150))
            else:
                self.header.set_status("PROTECTION OFF", "All hope abandoned.", FADED)
        if snapshot is None:
            # Before the first processed frame the loop's own waiting screen carries the reason.
            self.stage.show_frames(view.fallback, None, "Waiting for fresh aligned perception"
                                   if view.fallback is not None else "")
            return
        note = "No fresh frame - showing last processed" if stale else ""
        if snapshot is not self._shown_snapshot or note != self._shown_note:
            if snapshot is not self._shown_snapshot:
                self._presented.append(time.monotonic())
            self._shown_snapshot, self._shown_note = snapshot, note
            self.stage.show_frames(snapshot.original, snapshot.filtered, note,
                                   spotlight=snapshot.tone == "threat", live=not stale)

    def _refresh_banner(self, view):
        events = len(view.confirmations)
        kind, headline, detail = announce(view.snapshot, events, self._dismissed_event,
                                          time.monotonic() - view.started_at)
        s = view.snapshot
        self.banner.set_state(kind, headline, detail, s.progress if kind == "candidate" else 0.0,
                              f"DAMAGE No. {events}" if kind == "alert" else "")

    def _refresh_windows(self, view):
        if view.debug_image is not None and view.snapshot is not None and view.snapshot.debug:
            self.diagnostics.show_image(view.debug_image)
        elif self.diagnostics.isVisible():
            self.diagnostics.hide_from_code()
        # Reconstruction snapshots stay backstage instead of opening a window over the show.
        image = view.reconstruction_image
        self.reconstruction_view.setVisible(image is not None)
        self.reconstruction_view.show_frame(image)
        self.reconstruction_note.setText("Latest reconstruction snapshot from the loop." if image is not None else
                                         "No reconstruction snapshot yet. Shown here, never in a pop-up.")

    def _refresh_state(self, s, scenario):
        self.notes.setText(f"{s.status}\n{s.reason}")
        on = s.defense_on
        self.defense_button.setText("Abandon All Hope" if on else "Activate Singlehood Protection")
        self.defense_button.set_style("crimson" if on else "emerald")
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
            f"Interaction: {s.interaction_state}  ·  cover: {s.cover_status}\n"
            "Landmark visibility is MediaPipe's mean per-landmark value,\nnot a tracking-confidence score. "
            "Timing excludes sensor\nbuffering and physical screen latency.")

    def _refresh_footer(self, s, stale):
        parts = [f"CAM {self._info['index']:02d}", self._info["model"].upper()]
        fps = None if stale else presented_fps(
            [t for t in self._presented if t >= time.monotonic() - FPS_WINDOW_S])
        parts.append(f"PREVIEW {_fmt(fps, ' FPS')}")
        if s is not None:
            height, width = s.original.shape[:2]
            parts.append(f"{width}x{height}")
            parts.append(f"PROCESSED {_fmt(s.processed_rate, '/s')}")
            parts.append(s.status.split(" - ")[0].split(" | ")[0])
            parts.append("RECONSTRUCTION " + (s.reconstruction_state.upper() if s.reconstruction_state else "OFF"))
        else:
            parts.append("NO FRAME YET")
        self.footer.set_text("  |  ".join(parts))

    def _refresh_damage(self, view):
        events = view.confirmations
        self.damage_count.setText(str(len(events)))
        since = events[-1][0] if events else view.started_at
        self.survival.setText(_clock(time.monotonic() - since))
        self.survival_caption.setText("since the last confirmed hug" if events else "since the show began")
        if events:
            recent = list(enumerate(events, 1))[-4:][::-1]
            self.damage_log.setText("\n".join(
                f"No. {number}  ·  performers {pair[0]} & {pair[1]}  ·  {_clock(at - view.started_at)} into the show"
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
