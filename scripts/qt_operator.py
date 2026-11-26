"""PySide6 operator dashboard. Presentation only: the OpenCV pipeline runs unchanged in a worker thread.

Launch: python scripts/pose_diagnostic.py --operator --ui qt [--reconstruct] [--save-stills]
"""

import threading

import numpy as np
from PySide6.QtCore import QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (QApplication, QComboBox, QFrame, QGridLayout, QHBoxLayout, QLabel, QMainWindow,
                               QPlainTextEdit, QProgressBar, QPushButton, QScrollArea, QSizePolicy, QToolButton,
                               QVBoxLayout, QWidget)

try:
    from .operator_ui import PRESETS
    from .qt_bridge import ESC, OperatorBridge, tee_output
except ImportError:
    from operator_ui import PRESETS
    from qt_bridge import ESC, OperatorBridge, tee_output

REFRESH_MS = 33
SHORTCUT_KEYS = set("drgqsci[]0123456")
TONES = {"idle": "#3fb950", "candidate": "#d29922", "threat": "#f85149", "uncertain": "#db6d28", "disabled": "#6e7681"}
STYLE = """
* { font-family: 'Segoe UI', 'Inter', sans-serif; color: #e6e8ec; }
QMainWindow, #root { background: #0f1115; }
#header { background: #13161c; border-bottom: 1px solid #242933; }
#brand { font-size: 19px; font-weight: 700; letter-spacing: 0.5px; }
#subtitle, .muted { color: #8b93a1; font-size: 12px; }
#sidebar { background: #13161c; border-left: 1px solid #242933; }
QScrollArea { border: none; background: transparent; }
#card { background: #171a21; border: 1px solid #262b35; border-radius: 8px; }
#cardTitle { color: #8b93a1; font-size: 11px; text-transform: uppercase; letter-spacing: 0.6px; }
#cardValue { font-size: 18px; font-weight: 600; }
#cardHint { color: #6e7681; font-size: 11px; }
#section { color: #8b93a1; font-size: 11px; font-weight: 600; letter-spacing: 0.8px; }
#statusStrip { background: #171a21; border: 1px solid #262b35; border-radius: 8px; }
#statusText { font-size: 14px; font-weight: 600; }
#chip { border-radius: 10px; padding: 3px 10px; font-size: 11px; font-weight: 600; }
QPushButton { background: #1e222b; border: 1px solid #2c323e; border-radius: 6px; padding: 6px 10px; }
QPushButton:hover { background: #252a35; }
QPushButton:pressed { background: #2c323e; }
QPushButton:disabled { color: #59606c; border-color: #22262f; }
QPushButton[active="true"] { background: #1f3a5f; border-color: #4c8dff; }
QComboBox { background: #1e222b; border: 1px solid #2c323e; border-radius: 6px; padding: 5px 8px; }
QToolButton { border: none; color: #8b93a1; font-weight: 600; padding: 4px 0; text-align: left; }
QPlainTextEdit { background: #0f1115; border: 1px solid #262b35; border-radius: 6px;
                 font-family: 'Cascadia Mono', 'Consolas', monospace; font-size: 11px; color: #aab2bf; }
QProgressBar { background: #0f1115; border: 1px solid #2c323e; border-radius: 4px; height: 8px; }
QProgressBar::chunk { background: #d29922; border-radius: 3px; }
"""


def _label(text="", name=None, parent_layout=None, shrink=False):
    label = QLabel(text)
    if shrink:
        label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
    if name:
        label.setObjectName(name)
    if parent_layout is not None:
        parent_layout.addWidget(label)
    return label


def _button(text, on_click, tip="", shrink=True):
    button = QPushButton(text)
    button.setFocusPolicy(Qt.NoFocus)  # keys always reach the window shortcuts
    button.setToolTip(tip)
    if shrink:  # sidebar grid buttons share the column width instead of widening the sidebar
        button.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
    button.clicked.connect(on_click)
    return button


def _rgba(hex_color, alpha):
    """QSS/QColor read 8-digit hex as #AARRGGBB, so translucency goes through rgba()."""
    color = QColor(hex_color)
    return f"rgba({color.red()}, {color.green()}, {color.blue()}, {alpha})"


def _chip(label, text, color):
    label.setText(text)
    label.setStyleSheet(f"background: {_rgba(color, 0.14)}; color: {color}; border: 1px solid {_rgba(color, 0.45)};")


def _fmt(value, unit, digits=1):
    return "N/A" if value is None else f"{value:.{digits}f}{unit}"


class FeedView(QWidget):
    """Aspect-correct camera feed in a rounded container; never stretches the frame."""

    def __init__(self, title):
        super().__init__()
        self._title, self._image, self._array, self._note = title, None, None, ""
        self._accent = QColor("#262b35")
        self.setMinimumSize(240, 180)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def show_frame(self, bgr, note="", accent=None):
        if bgr is None:
            self._array = self._image = None
        else:
            self._array = np.ascontiguousarray(bgr)
            height, width = self._array.shape[:2]
            self._image = QImage(self._array.data, width, height, self._array.strides[0], QImage.Format_BGR888)
        self._note = note
        self._accent = QColor(accent or "#262b35")
        self.update()

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        # The rounded container hugs the aspect-fitted frame; 4:3 until the first frame arrives.
        source_w, source_h = (self._image.width(), self._image.height()) if self._image is not None else (4, 3)
        area = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        scale = min(area.width() / source_w, area.height() / source_h)
        width, height = source_w * scale, source_h * scale
        frame = QRectF(area.x() + (area.width() - width) / 2, area.y() + (area.height() - height) / 2, width, height)
        path = QPainterPath()
        path.addRoundedRect(frame, 10, 10)
        painter.fillPath(path, QColor("#0b0d11"))
        if self._image is not None:
            painter.save()
            painter.setClipPath(path)
            painter.drawImage(frame, self._image)
            painter.restore()
        else:
            painter.setPen(QColor("#6e7681"))
            painter.drawText(frame, Qt.AlignCenter, "Waiting for camera frames")
        painter.setPen(QPen(self._accent, 2))
        painter.drawPath(path)
        if self._title:
            self._draw_badge(painter, frame.x() + 10, frame.y() + 10, self._title, QColor(15, 17, 21, 200), "#e6e8ec")
        if self._note:
            self._draw_badge(painter, frame.x() + 10, frame.bottom() - 32, self._note, QColor(219, 109, 40, 225),
                             "#0f1115")
        painter.end()

    @staticmethod
    def _draw_badge(painter, x, y, text, background, foreground):
        metrics = painter.fontMetrics()
        rect = QRectF(x, y, metrics.horizontalAdvance(text) + 18, 22)
        badge = QPainterPath()
        badge.addRoundedRect(rect, 5, 5)
        painter.fillPath(badge, background)
        painter.setPen(QColor(foreground))
        painter.drawText(rect, Qt.AlignCenter, text)


class Card(QFrame):
    def __init__(self, title):
        super().__init__()
        self.setObjectName("card")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(2)
        _label(title, "cardTitle", layout).setWordWrap(True)
        self.value = _label("N/A", "cardValue", layout)
        self.value.setWordWrap(True)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.hint = _label("", "cardHint", layout)
        self.hint.setWordWrap(True)

    def set(self, value, hint="", color=None):
        self.value.setText(value)
        self.value.setStyleSheet(f"color: {color};" if color else "")
        self.hint.setText(hint)


class Collapsible(QWidget):
    def __init__(self, title, content, expanded=False):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.toggle = QToolButton(text=title, checkable=True, checked=expanded)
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


class ImageWindow(QWidget):
    """Secondary window for the pipeline diagnostics or a reconstruction snapshot."""

    def __init__(self, title, on_close):
        super().__init__()
        self.setWindowTitle(title)
        self.setStyleSheet("background: #0f1115;")
        self.view = FeedView("")  # the window title already names it
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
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


class OperatorWindow(QMainWindow):
    """Every displayed value comes from the latest bridge snapshot; controls only send the existing keys."""

    def __init__(self, bridge, worker, info):
        super().__init__()
        self._bridge, self._worker, self._info = bridge, worker, info
        self._version, self._log_marker, self._requested = -1, None, 1
        self._stopping = False
        self._shown_snapshot, self._shown_note = None, None
        self.setWindowTitle(f"BitterVision operator - camera {info['index']}")
        self.setStyleSheet(STYLE)
        root = QWidget(objectName="root")
        layout = QVBoxLayout(root)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self._build_header())
        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        body.addWidget(self._build_stage(), 1)
        self.sidebar = self._build_sidebar()
        body.addWidget(self.sidebar)
        layout.addLayout(body, 1)
        self.setCentralWidget(root)
        self.diagnostics = ImageWindow("Pipeline diagnostics - g", lambda: self._press("g"))
        self.reconstruction = ImageWindow("Reconstruction snapshot", bridge.dismiss_reconstruction)
        self.reconstruction.setAttribute(Qt.WA_ShowWithoutActivating, True)
        self.resize(1440, 860)
        self._timer = QTimer(self, interval=REFRESH_MS, timeout=self._tick)
        self._timer.start()

    # Layout --------------------------------------------------------------
    def _build_header(self):
        header = QFrame(objectName="header")
        row = QHBoxLayout(header)
        row.setContentsMargins(20, 12, 20, 12)
        titles = QVBoxLayout()
        titles.setSpacing(0)
        _label("BitterVision", "brand", titles)
        _label(f"Operator console  ·  camera {self._info['index']}  ·  pose model {self._info['model']}", "subtitle", titles)
        row.addLayout(titles)
        row.addStretch(1)
        self.defense_chip = _label("", "chip", row)
        self.system_chip = _label("", "chip", row)
        self.present_button = _button("Presentation  F11", self.toggle_presentation, "Fullscreen feeds for live demos",
                                      shrink=False)
        row.addWidget(self.present_button)
        return header

    def _build_stage(self):
        stage = QWidget()
        layout = QVBoxLayout(stage)
        layout.setContentsMargins(20, 16, 20, 20)
        layout.setSpacing(12)
        strip = QFrame(objectName="statusStrip")
        row = QHBoxLayout(strip)
        row.setContentsMargins(14, 10, 14, 10)
        self.status_dot = _label("●", None, row)
        self.status_text = _label("Starting pipeline", "statusText", row, shrink=True)
        row.setStretch(1, 3)
        self.progress = QProgressBar(textVisible=False, maximum=100, fixedWidth=180)
        row.addWidget(self.progress)
        self.reason_text = _label("", "cardHint", row, shrink=True)
        row.setStretch(3, 2)
        layout.addWidget(strip)
        feeds = QHBoxLayout()
        feeds.setSpacing(14)
        self.original_view, self.filtered_view = FeedView("ORIGINAL"), FeedView("FILTERED")
        feeds.addWidget(self.original_view)
        feeds.addWidget(self.filtered_view)
        layout.addLayout(feeds, 1)
        return stage

    def _build_sidebar(self):
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(10)
        _label("CONTROLS", "section", layout)
        layout.addLayout(self._build_controls())
        _label("TELEMETRY", "section", layout)
        layout.addLayout(self._build_cards())
        self.advanced_text = _label("", "cardHint")
        self.advanced_text.setWordWrap(True)
        self.advanced_text.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(Collapsible("Advanced settings", self.advanced_text))
        self.log_view = QPlainTextEdit(readOnly=True, maximumBlockCount=500, minimumHeight=160)
        self.log_view.setFocusPolicy(Qt.NoFocus)
        layout.addWidget(Collapsible("Diagnostic log", self.log_view))
        layout.addStretch(1)
        scroll = QScrollArea(widgetResizable=True, objectName="sidebar", fixedWidth=380)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        for label in panel.findChildren(QLabel):
            label.setWordWrap(True)
        scroll.setWidget(panel)
        panel.setObjectName("sidebar")
        return scroll

    def _build_controls(self):
        grid = QGridLayout()
        grid.setSpacing(8)
        self.defense_button = _button("Defense", lambda: self._press("d"), "Toggle Single Defense Mode (d)")
        grid.addWidget(self.defense_button, 0, 0)
        grid.addWidget(_button("Reset  r", lambda: self._press("r"), "Reset interaction/evidence; keeps settings (r)"), 0, 1)
        self.sensitivity_buttons = []
        sensitivity = QHBoxLayout()
        sensitivity.setSpacing(4)
        for position, preset in enumerate(PRESETS):
            button = _button(preset.name, lambda _=False, p=position: self._set_sensitivity(p), "Sensitivity ( [ / ] )")
            self.sensitivity_buttons.append(button)
            sensitivity.addWidget(button)
        grid.addLayout(sensitivity, 1, 0, 1, 2)
        self.sensitivity_note = _label("", "cardHint")
        grid.addWidget(self.sensitivity_note, 2, 0, 1, 2)
        self.scenario_box = QComboBox(focusPolicy=Qt.NoFocus)
        self.scenario_box.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        for key, name, expected in self._info["scenarios"]:
            self.scenario_box.addItem(f"{chr(key)}  ·  {name}  ({expected} people)", key)
        grid.addWidget(self.scenario_box, 3, 0, 1, 2)
        grid.addWidget(_button("Start interval", self._start_scenario, "Mark the selected scenario (1-6)"), 4, 0)
        grid.addWidget(_button("End  0", lambda: self._press("0"), "Close the active interval (0)"), 4, 1)
        self.scenario_note = _label("", "cardHint")
        grid.addWidget(self.scenario_note, 5, 0, 1, 2)
        self.still_button = _button("Capture still  s", lambda: self._press("s"),
                                    "Saves only with --save-stills and consent from everyone visible")
        self.still_button.setEnabled(self._info["save_stills"])
        grid.addWidget(self.still_button, 6, 0)
        self.debug_button = _button("Diagnostics  g", lambda: self._press("g"), "Pipeline diagnostics window (g)")
        grid.addWidget(self.debug_button, 6, 1)
        if self._info["reconstruct"]:
            grid.addWidget(_button("Reopen camera  c", lambda: self._press("c"), "Reopen the camera (c)"), 7, 0)
            grid.addWidget(_button("Inspect  i", lambda: self._press("i"), "Toggle reconstruction inspector (i)"), 7, 1)
        return grid

    def _build_cards(self):
        grid = QGridLayout()
        grid.setSpacing(8)
        names = ("Processed rate", "Read to display", "Confirm to cover", "Tracking",
                 "Landmark visibility", "Calibration", "Interaction", "Reconstruction")
        self.cards = {name: Card(name) for name in names}
        for position, name in enumerate(names):
            grid.addWidget(self.cards[name], position // 2, position % 2)
        return grid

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

    def toggle_presentation(self):
        presenting = not self.isFullScreen()
        self.sidebar.setVisible(not presenting)
        if presenting:
            self.showFullScreen()
        else:
            self.showNormal()
        self.present_button.setText("Exit presentation  F11" if presenting else "Presentation  F11")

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
            _chip(self.system_chip, "STOPPING", TONES["disabled"])
            event.ignore()
            return
        self.diagnostics.hide_from_code()
        self.reconstruction.hide_from_code()
        super().closeEvent(event)

    # Refresh -------------------------------------------------------------
    def _tick(self):
        if not self._worker.is_alive():
            self._timer.stop()
            self.close()
            return
        view = self._bridge.view()
        stale = self._bridge.is_stale(view.snapshot)
        self._refresh_feeds(view, stale)
        self._refresh_logs()
        if view.version == self._version:
            return
        self._version = view.version
        self._refresh_windows(view)
        if view.snapshot is not None:
            self._refresh_state(view.snapshot, view.scenario)

    def _refresh_feeds(self, view, stale):
        snapshot = view.snapshot
        if not self._stopping:
            _chip(self.system_chip, "WAITING" if stale else "LIVE", TONES["candidate"] if stale else TONES["idle"])
        if snapshot is None:
            # Before the first processed frame the loop's own waiting screen carries the reason.
            note = "Waiting for fresh aligned perception" if view.fallback is not None else ""
            self.original_view.show_frame(view.fallback, note)
            self.filtered_view.show_frame(None)
            return
        note = "No fresh frame - showing last processed" if stale else ""
        if snapshot is not self._shown_snapshot or note != self._shown_note:
            self._shown_snapshot, self._shown_note = snapshot, note
            self.original_view.show_frame(snapshot.original, note)
            self.filtered_view.show_frame(snapshot.filtered, note, TONES.get(snapshot.tone))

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
        self.status_dot.setStyleSheet(f"color: {TONES[s.tone]}; font-size: 14px;")
        self.status_text.setText(s.status)
        self.progress.setVisible(s.tone == "candidate")
        self.progress.setValue(int(round(max(0.0, min(1.0, s.progress)) * 100)))
        self.reason_text.setText(s.reason)
        _chip(self.defense_chip, f"DEFENSE {'ON' if s.defense_on else 'OFF'}",
              TONES["idle"] if s.defense_on else TONES["disabled"])
        self.defense_button.setText(f"Defense {'ON' if s.defense_on else 'OFF'}  d")
        _set_checked(self.defense_button, s.defense_on)
        self._requested = s.requested_index
        for position, button in enumerate(self.sensitivity_buttons):
            _set_checked(button, position == s.sensitivity_index)
        pending = s.requested_index != s.sensitivity_index
        self.sensitivity_note.setText(f"Applying {PRESETS[s.requested_index].name} on the next frame" if pending
                                      else f"torso <= {s.torso_limit:.2f} · arm <= {s.arm_limit:.2f} mean torso lengths")
        self.scenario_note.setText(f"Active interval: {scenario}" if scenario else "No active interval")
        self.debug_button.setText(f"Diagnostics {'ON' if s.debug else 'OFF'}  g")
        self._refresh_cards(s)
        identity = "trusted" if s.identity_trusted else "uncertain"
        self.advanced_text.setText(
            f"Frame {s.frame_id}  ·  pair {s.pair or 'none'}  ·  identity {identity}\n"
            f"Interaction state: {s.interaction_state}  ·  cover: {s.cover_status}\n"
            f"Sensitivity {s.sensitivity_name}: torso <= {s.torso_limit:.2f}, arm <= {s.arm_limit:.2f}\n"
            "Timing excludes sensor buffering and physical screen latency.")

    def _refresh_cards(self, s):
        cards = self.cards
        cards["Processed rate"].set(_fmt(s.processed_rate, " /s"), "distinct frames · rolling 2 s")
        cards["Read to display"].set(_fmt(s.read_to_submit_ms, " ms"), "app read to display submit")
        cards["Confirm to cover"].set(_fmt(s.confirmation_to_cover_ms, " ms"), "latest confirmation to first cover")
        people = sum(count for _, count in s.track_counts)
        breakdown = " · ".join(f"{count} {status}" for status, count in s.track_counts) or "no people"
        uncertain = any(status in ("ambiguous", "unavailable") for status, _ in s.track_counts) or s.lost_tracks
        cards["Tracking"].set(f"{people} people", f"{breakdown} · {s.lost_tracks} lost",
                              TONES["uncertain"] if uncertain else None)
        cards["Landmark visibility"].set(_fmt(s.mean_visibility, "", 2), "mean MediaPipe visibility, tracked people")
        cards["Calibration"].set("Uncalibrated", "provisional presets; no measured accuracy", TONES["candidate"])
        cards["Interaction"].set(s.interaction_state.title(), f"pair {s.pair}" if s.pair else "no active pair",
                                 TONES[s.tone])
        if s.reconstruction_state is None:
            cards["Reconstruction"].set("Not connected", "start with --reconstruct")
        else:
            cards["Reconstruction"].set(s.reconstruction_state.title(), s.reconstruction_detail)

    def _refresh_logs(self):
        logs = self._bridge.logs
        marker = (len(logs), logs[-1] if logs else None)
        if marker != self._log_marker:
            self._log_marker = marker
            self.log_view.setPlainText("\n".join(list(logs)[-300:]))
            bar = self.log_view.verticalScrollBar()
            bar.setValue(bar.maximum())


def _set_checked(button, checked):
    button.setProperty("active", "true" if checked else "false")
    button.style().unpolish(button)
    button.style().polish(button)


def run_qt_operator(run_diagnostic, cv2, mp, np_module, scenarios, index, model, save_stills, reconstruct,
                    **loop_kwargs):
    """Run the unchanged processing loop on a worker thread and the dashboard on this (UI) thread."""
    app = QApplication.instance() or QApplication([])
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
