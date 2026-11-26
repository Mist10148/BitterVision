"""The big-top pieces of the Qt operator dashboard: marquee header, curtained stage, alert banner.

Presentation only. Frames arrive as finished numpy arrays from the bridge; animation is
driven by one slow UI timer (`tick`) and never by the OpenCV processing loop. Static
decoration is painted once into a cached Layer, so a repaint only blits it and draws the
few moving lights on top: Python paint work shares the interpreter with the vision thread.
"""

import math
import random

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFontMetricsF, QImage, QLinearGradient, QPainter, QPainterPath, QPen, QRadialGradient
from PySide6.QtWidgets import QHBoxLayout, QSizePolicy, QVBoxLayout, QWidget

try:
    from .qt_circus import (BLUE, CREAM, DEEP_RED, GOLD, GOLD_DARK, INK, PINK, PLUM_LIGHT, RED, Layer,
                            TicketButton, draw_broken_heart, draw_bulbs, draw_pennants, draw_star,
                            draw_stripes, font, outlined_text, perimeter_points, scallop_path, ticket_path)
except ImportError:
    from qt_circus import (BLUE, CREAM, DEEP_RED, GOLD, GOLD_DARK, INK, PINK, PLUM_LIGHT, RED, Layer,
                           TicketButton, draw_broken_heart, draw_bulbs, draw_pennants, draw_star,
                           draw_stripes, font, outlined_text, perimeter_points, scallop_path, ticket_path)

ALERT_MESSAGES = (
    "WARNING! PUBLIC DISPLAY OF AFFECTION DETECTED!", "ROMANCE JUMPSCARE!", "EMOTIONAL DAMAGE INCOMING!",
    "TWO PEOPLE. ONE HEART. ZERO CHANCES FOR YOU.", "AFFECTION LEVELS CRITICALLY HIGH!",
    "THE CIRCUS HAS FOUND ITS COUPLE!", "PROTECT YOUR REMAINING DIGNITY!", "LOOK AWAY, SOLDIER!",
    "IT SHOULD HAVE BEEN YOU!", "YOUR SINGLEHOOD IS UNDER ATTACK!")
SAFE_MESSAGES = (
    "The circus is currently romance-free.", "No emotional damage detected.",
    "Your singlehood remains intact.", "The coast is clear, fellow soldier.",
    "Everyone appears to be minding their own business.")


def alert_message(event_number):
    """One theatrical headline per confirmation event; stable for that event."""
    return random.Random(event_number).choice(ALERT_MESSAGES)


def safe_message(seconds):
    """Rotate the calm-state quip slowly (every 12 s) so it never flickers."""
    return SAFE_MESSAGES[int(seconds // 12) % len(SAFE_MESSAGES)]


def _fit(face, text, width, minimum=8):
    while QFontMetricsF(face).horizontalAdvance(text) > width and face.pixelSize() > minimum:
        face.setPixelSize(face.pixelSize() - 1)
    return face


class MarqueeHeader(QWidget):
    """Striped awning, pennants and an illuminated marquee sign with the show title."""

    HEIGHT = 150

    def __init__(self):
        super().__init__()
        self.setFixedHeight(self.HEIGHT)
        self._phase, self._intro, self._layer, self._points = 0, 0.0, Layer(), (None, [])
        self._status = ("READY TO BE BITTER", "warming up the spotlights", GOLD)
        row = QHBoxLayout(self)
        row.setContentsMargins(20, 96, 20, 8)
        row.addStretch(1)
        self.buttons = QHBoxLayout()
        self.buttons.setSpacing(8)
        row.addLayout(self.buttons)

    def set_status(self, title, detail, color):
        if (title, detail, color) != self._status:
            self._status = (title, detail, color)
            self.update()

    def tick(self, phase, animate):
        self._phase = phase
        self._intro = min(1.0, self._intro + (0.08 if animate else 1.0))
        self.update()

    def _sign(self):
        sign_w = max(280.0, min(620.0, self.width() - 2 * 400))
        return QRectF((self.width() - sign_w) / 2, 52, sign_w, 92)

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        sign = self._sign()
        if self._intro < 1:
            self._paint_static(painter)  # the one-second spring-in entrance is drawn live
        else:
            painter.drawPixmap(0, 0, self._layer.get(self, self._status, self._paint_static))
            if self._points[0] != sign:
                self._points = (sign, perimeter_points(sign.adjusted(5, 5, -5, -5), 17))
            draw_bulbs(painter, self._points[1], self._phase, 3.2)
            for x in (sign.left() - 18, sign.right() + 18):
                draw_star(painter, x, sign.center().y(), 13 + 3 * math.sin(self._phase * 0.7), GOLD)
        title, _, color = self._status
        blink = self._phase % 4 < 2 or color != RED
        painter.setPen(Qt.NoPen)
        painter.setBrush(color if blink else QColor(color.red(), color.green(), color.blue(), 80))
        painter.drawEllipse(QPointF(40, 117), 7, 7)
        painter.end()

    def _paint_static(self, painter):
        width = self.width()
        draw_stripes(painter, QRectF(0, 0, width, 46), 38, RED, CREAM)
        scallops = scallop_path(0, width, 46, 9, max(8, width // 38))
        painter.fillPath(scallops, RED)
        painter.setPen(QPen(INK, 2))
        painter.drawPath(scallops)
        draw_pennants(painter, 0, width, 66, 12, max(10, width // 46))
        self._paint_sign(painter, self._sign())
        self._paint_status_ticket(painter)

    def _paint_sign(self, painter, sign):
        # Overshoot ease for the entrance: the sign springs in once, then sits still.
        t = self._intro
        scale = 1.0 if t >= 1 else 0.55 + 0.45 * (1 - math.cos(t * math.pi * 1.5) * (1 - t))
        painter.save()
        painter.translate(sign.center())
        painter.scale(scale, scale)
        painter.translate(-sign.center())
        plate = QPainterPath()
        plate.addRoundedRect(sign, 16, 16)
        painter.fillPath(plate.translated(4, 5), QColor(0, 0, 0, 140))
        painter.fillPath(plate, DEEP_RED)
        painter.setPen(QPen(GOLD, 4))
        painter.drawPath(plate)
        painter.setPen(QPen(GOLD_DARK, 1.5))
        painter.drawRoundedRect(sign.adjusted(9, 9, -9, -9), 10, 10)
        title = QRectF(sign.left() + 30, sign.top() + 12, sign.width() - 60, 50)
        outlined_text(painter, title, "BitterVision", font("display", 46), GOLD, INK, INK, stroke=3.5)
        ribbon = QRectF(sign.left() + 46, sign.bottom() - 30, sign.width() - 92, 20)
        painter.fillRect(ribbon, CREAM)
        tagline = "THE GREATEST SHOW OF EMOTIONAL SELF-DEFENSE"
        painter.setPen(RED)
        painter.setFont(_fit(font("serif", 13), tagline, ribbon.width() - 8))
        painter.drawText(ribbon, Qt.AlignCenter, tagline)
        painter.restore()

    def _paint_status_ticket(self, painter):
        title, detail, _ = self._status
        rect = QRectF(18, 92, min(290, self.width() * 0.24), 50)
        shape = ticket_path(rect, notch=8)
        painter.fillPath(shape.translated(3, 4), QColor(0, 0, 0, 120))
        painter.fillPath(shape, CREAM)
        painter.setPen(QPen(INK, 2))
        painter.drawPath(shape)
        painter.setPen(INK)
        painter.setFont(font("serif", 15))
        painter.drawText(QRectF(rect.left() + 36, rect.top() + 5, rect.width() - 46, 22),
                         Qt.AlignLeft | Qt.AlignVCenter, title)
        painter.setFont(font("body", 11))
        painter.setPen(BLUE)
        painter.drawText(QRectF(rect.left() + 36, rect.top() + 25, rect.width() - 46, 18),
                         Qt.AlignLeft | Qt.AlignVCenter, detail)


class StageView(QWidget):
    """The main attraction: two gold-framed feeds on a curtained stage. Frames are never stretched."""

    def __init__(self):
        super().__init__()
        self.setMinimumSize(420, 260)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._images = [None, None]
        self._arrays = [None, None]
        self._note, self._spotlight, self._live = "", False, False
        self._phase, self._cover, self._layer, self._bulbs = 0, 1.0, Layer(), (None, [])

    def show_frames(self, original, filtered, note="", spotlight=False, live=False):
        for index, frame in enumerate((original, filtered)):
            if frame is None:
                self._arrays[index] = self._images[index] = None
                continue
            array = np.ascontiguousarray(frame)
            self._arrays[index] = array  # keeps the buffer alive for the QImage view
            height, width = array.shape[:2]
            self._images[index] = QImage(array.data, width, height, array.strides[0], QImage.Format_BGR888)
        self._note, self._spotlight, self._live = note, spotlight, live
        self.update()

    def tick(self, phase, animate):
        """Curtains part once the first frame is in; afterwards only the lights move."""
        self._phase = phase
        if self._images[0] is not None and self._cover > 0:
            self._cover = max(0.0, self._cover - (0.07 if animate else 1.0))
        self.update()

    # Geometry ----------------------------------------------------------------
    def _curtain(self):
        return max(34.0, self.width() * 0.055)

    def _frames(self):
        curtain = self._curtain()
        stage = QRectF(curtain, 46, self.width() - 2 * curtain, self.height() - 46 - 18)
        gap, half = 26, (stage.width() - 26 - 24) / 2
        frames = []
        for index in range(2):
            slot = QRectF(stage.left() + 12 + index * (half + gap), stage.top() + 10, half, stage.height() - 20)
            image = self._images[index]
            ratio = (image.width() / image.height()) if image is not None else 4 / 3
            area = slot.adjusted(10, 42, -10, -10)
            frame_w = min(area.width(), area.height() * ratio)
            frames.append(QRectF(area.center().x() - frame_w / 2, area.center().y() - frame_w / ratio / 2,
                                 frame_w, frame_w / ratio))
        return stage, frames

    def _ratios(self):
        return tuple(None if image is None else (image.width(), image.height()) for image in self._images)

    # Painting ----------------------------------------------------------------
    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        stage, frames = self._frames()
        painter.drawPixmap(0, 0, self._layer.get(self, (self._ratios(), self._live), self._paint_static))
        if self._spotlight:
            frame = frames[1]
            glow = QRadialGradient(frame.center(), max(frame.width(), frame.height()) * 0.8)
            glow.setColorAt(0, QColor(255, 220, 120, 110))
            glow.setColorAt(1, QColor(255, 220, 120, 0))
            painter.fillRect(frame.adjusted(-60, -60, 60, 60), glow)
        for frame, image in zip(frames, self._images):
            self._paint_image(painter, frame, image)
        if self._cover > 0:
            cover = self._curtain() + (self.width() / 2 - self._curtain()) * self._cover
            self._paint_curtain(painter, QRectF(0, 0, cover, self.height()), left=True)
            self._paint_curtain(painter, QRectF(self.width() - cover, 0, cover, self.height()), left=False)
            self._paint_valance(painter)
        if self._bulbs[0] != self.width():
            self._bulbs = (self.width(), [QPointF(x, 14) for x in range(18, self.width(), 26)])
        draw_bulbs(painter, self._bulbs[1], self._phase, 3.0, 2)
        on = self._live and self._phase % 6 < 4
        painter.setPen(Qt.NoPen)
        painter.setBrush(RED if on else QColor("#6B2A2A"))
        painter.drawEllipse(QPointF(stage.right() - 114, stage.top() + 9), 5, 5)
        painter.end()

    def _paint_static(self, painter):
        width, height = self.width(), self.height()
        stage, frames = self._frames()
        painter.fillRect(QRectF(0, 0, width, height), QColor("#170D1D"))
        labels = (("ACT I", "REALITY"), ("ACT II", "BITTERVISION"))
        for frame, label in zip(frames, labels):
            self._paint_frame(painter, frame)
            self._paint_label(painter, QRectF(frame.left(), frame.top() - 40, frame.width(), 30), *label)
        curtain = self._curtain()
        self._paint_curtain(painter, QRectF(0, 0, curtain, height), left=True)
        self._paint_curtain(painter, QRectF(width - curtain, 0, curtain, height), left=False)
        self._paint_valance(painter)
        floor = QRectF(0, height - 18, width, 18)
        gradient = QLinearGradient(floor.topLeft(), floor.bottomLeft())
        gradient.setColorAt(0, GOLD)
        gradient.setColorAt(1, GOLD_DARK)
        painter.fillRect(floor, gradient)
        pill = QRectF(stage.right() - 132, stage.top() - 4, 120, 26)
        shape = ticket_path(pill, 5)
        painter.fillPath(shape, INK)
        painter.setPen(QPen(GOLD, 1.4))
        painter.drawPath(shape)
        painter.setPen(CREAM)
        painter.setFont(font("serif", 13))
        painter.drawText(pill.adjusted(30, 0, -8, 0), Qt.AlignVCenter | Qt.AlignLeft,
                         "LIVE SHOW" if self._live else "INTERMISSION")

    def _paint_frame(self, painter, frame):
        outer = frame.adjusted(-9, -9, 9, 9)
        border = QPainterPath()
        border.addRoundedRect(outer, 10, 10)
        painter.fillPath(border.translated(4, 6), QColor(0, 0, 0, 150))
        gradient = QLinearGradient(outer.topLeft(), outer.bottomRight())
        for stop, color in ((0, GOLD), (0.5, QColor("#FFE69A")), (1, GOLD_DARK)):
            gradient.setColorAt(stop, color)
        painter.fillPath(border, gradient)
        painter.setPen(QPen(INK, 2))
        painter.drawPath(border)
        for corner in (outer.topLeft(), outer.topRight(), outer.bottomLeft(), outer.bottomRight()):
            draw_star(painter, corner.x(), corner.y(), 12, RED)
            draw_star(painter, corner.x(), corner.y(), 6, CREAM)

    def _paint_image(self, painter, frame, image):
        clip = QPainterPath()
        clip.addRoundedRect(frame, 5, 5)
        painter.fillPath(clip, QColor("#0B070E"))
        if image is not None:
            painter.save()
            painter.setClipPath(clip)
            painter.drawImage(frame, image)
            painter.restore()
        else:
            painter.setPen(CREAM)
            painter.setFont(font("serif", 18))
            painter.drawText(frame, Qt.AlignCenter, "The performers are getting ready...")
        painter.setPen(QPen(INK, 2))
        painter.setBrush(Qt.NoBrush)
        painter.drawPath(clip)
        if self._note:
            note = QRectF(frame.left() + 10, frame.bottom() - 34, min(frame.width() - 20, 330), 24)
            painter.fillRect(note, PINK)
            painter.setPen(INK)
            painter.setFont(font("body", 11, bold=True))
            painter.drawText(note, Qt.AlignCenter, self._note)

    @staticmethod
    def _paint_label(painter, rect, act, name):
        rect = QRectF(rect.left(), rect.top(), min(rect.width(), 330), rect.height())
        shape = ticket_path(rect, 7)
        painter.fillPath(shape.translated(2, 3), QColor(0, 0, 0, 120))
        painter.fillPath(shape, CREAM)
        painter.setPen(QPen(INK, 1.6))
        painter.drawPath(shape)
        outlined_text(painter, QRectF(rect.left() + 12, rect.top(), 80, rect.height()), act,
                      font("display", 17), RED, INK, None, Qt.AlignLeft, stroke=1.6)
        painter.setPen(BLUE)
        painter.setFont(font("serif", 15))
        painter.drawText(QRectF(rect.left() + 86, rect.top(), rect.width() - 96, rect.height()),
                         Qt.AlignLeft | Qt.AlignVCenter, name)

    @staticmethod
    def _paint_curtain(painter, rect, left):
        if rect.width() <= 0:
            return
        fold, x = 16.0, rect.left()
        while x < rect.right():
            band = QRectF(x, rect.top(), min(fold, rect.right() - x), rect.height())
            gradient = QLinearGradient(band.topLeft(), band.topRight())
            gradient.setColorAt(0, DEEP_RED)
            gradient.setColorAt(0.5, RED)
            gradient.setColorAt(1, QColor("#5E1010"))
            painter.fillRect(band, gradient)
            x += fold
        edge = rect.right() if left else rect.left()
        painter.setPen(QPen(GOLD, 3))
        painter.drawLine(QPointF(edge, rect.top()), QPointF(edge, rect.bottom()))
        tie_y = rect.height() * 0.62
        painter.setPen(QPen(GOLD, 5, Qt.SolidLine, Qt.RoundCap))
        painter.drawLine(QPointF(rect.left(), tie_y - 6), QPointF(rect.right(), tie_y + 6))
        draw_star(painter, edge, tie_y, 9, GOLD)

    def _paint_valance(self, painter):
        width = self.width()
        painter.fillRect(QRectF(0, 0, width, 30), DEEP_RED)
        fringe = scallop_path(0, width, 30, 8, max(8, int(width // 44)))
        painter.fillPath(fringe, RED)
        painter.setPen(QPen(GOLD, 2.5))
        painter.drawPath(fringe)
        painter.drawLine(QPointF(0, 29), QPointF(width, 29))


class AlertBanner(QWidget):
    """The emergency broadcast ribbon. Non-blocking: it sits above the stage and never covers it."""

    KINDS = {"alert": (RED, GOLD, CREAM), "candidate": (GOLD, RED, INK), "safe": (CREAM, BLUE, INK),
             "disabled": (PLUM_LIGHT, CREAM, CREAM), "uncertain": (PINK, INK, INK),
             "waiting": (PLUM_LIGHT, GOLD, CREAM)}

    def __init__(self, on_dismiss):
        super().__init__()
        self.setFixedHeight(124)
        self._kind, self._headline, self._detail, self._progress = "waiting", "", "", 0.0
        self._stamp, self._phase, self._stamp_age = "", 0, 99
        self._layer, self._bulbs = Layer(), (None, [])
        self.dismiss = TicketButton("Dismiss", on_dismiss, "Hide this warning; monitoring continues", "cream", 34)
        self.dismiss.setFixedWidth(118)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 40, 18)
        layout.addStretch(1)
        layout.addWidget(self.dismiss, 0, Qt.AlignRight)

    def set_state(self, kind, headline, detail, progress=0.0, stamp=""):
        if stamp and stamp != self._stamp:
            self._stamp_age = 0  # a new confirmation event: stamp the ticket again
        state = (kind, headline, detail, round(progress, 2), stamp)
        changed = state != (self._kind, self._headline, self._detail, round(self._progress, 2), self._stamp)
        self._kind, self._headline, self._detail, self._progress, self._stamp = kind, headline, detail, progress, stamp
        self.dismiss.setVisible(kind == "alert")
        if changed:
            self.update()

    def tick(self, phase, animate):
        self._phase = phase
        self._stamp_age = self._stamp_age + 1 if animate else 99
        if animate and self._kind in ("alert", "candidate") or self._stamp_age < 10:
            self.update()

    def _ribbon_rect(self):
        return QRectF(28, 8, self.width() - 56, self.height() - 18)

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        key = (self._kind, self._headline, self._detail, round(self._progress, 2))
        painter.drawPixmap(0, 0, self._layer.get(self, key, self._paint_static))
        rect = self._ribbon_rect()
        if self._kind in ("alert", "candidate"):
            if self._bulbs[0] != rect:
                self._bulbs = (rect, perimeter_points(rect.adjusted(14, 4, -14, -4), 22))
            draw_bulbs(painter, self._bulbs[1], self._phase, 3.0)
            bounce = 6 * abs(math.sin(self._phase * 0.9)) if self._kind == "alert" else 0
            draw_broken_heart(painter, rect.left() + 78, rect.center().y() - bounce, 64,
                              0.12 if self._kind == "alert" else 0.0, CREAM if self._kind == "alert" else RED)
        if self._stamp and self._kind == "alert":
            self._paint_stamp(painter, QPointF(rect.right() - 210, rect.top() + 40))
        painter.end()

    def _paint_static(self, painter):
        fill, accent, text = self.KINDS[self._kind]
        rect = self._ribbon_rect()
        ribbon = self._ribbon_path(rect)
        painter.fillPath(ribbon.translated(4, 6), QColor(0, 0, 0, 140))
        painter.fillPath(ribbon, fill)
        painter.setPen(QPen(INK, 2.5))
        painter.drawPath(ribbon)
        painter.setPen(QPen(accent, 2, Qt.DashLine))
        painter.drawRoundedRect(rect.adjusted(26, 8, -26, -8), 8, 8)
        if self._kind not in ("alert", "candidate"):
            center = QPointF(rect.left() + 78, rect.center().y())
            draw_star(painter, center.x(), center.y(), 34, GOLD if self._kind != "safe" else BLUE)
            draw_star(painter, center.x(), center.y(), 14, CREAM if self._kind != "safe" else GOLD)
        reserve = 300 if self._kind == "alert" else (260 if self._kind == "candidate" else 30)
        text_rect = QRectF(rect.left() + 130, rect.top() + 12, rect.width() - 130 - reserve - 30, 50)
        outlined_text(painter, text_rect, self._headline, font("display", 34),
                      BLUE if self._kind == "safe" else accent, INK, None if self._kind == "safe" else INK,
                      Qt.AlignLeft, stroke=2.4)
        detail_rect = QRectF(text_rect.left(), text_rect.bottom() + 2, text_rect.width(), 26)
        face = _fit(font("serif", 16), self._detail, detail_rect.width(), 11)
        painter.setPen(text)
        painter.setFont(face)
        painter.drawText(detail_rect, Qt.AlignLeft | Qt.AlignVCenter,
                         QFontMetricsF(face).elidedText(self._detail, Qt.ElideRight, detail_rect.width()))
        if self._kind == "candidate":
            self._paint_progress(painter, QRectF(rect.right() - 250, rect.center().y() - 9, 200, 18))

    @staticmethod
    def _ribbon_path(rect):
        notch = 24
        path = QPainterPath(QPointF(rect.left() - 20, rect.top()))
        for x, y in ((rect.right() + 20, rect.top()), (rect.right() + 20 - notch, rect.center().y()),
                     (rect.right() + 20, rect.bottom()), (rect.left() - 20, rect.bottom()),
                     (rect.left() - 20 + notch, rect.center().y())):
            path.lineTo(x, y)
        path.closeSubpath()
        return path

    def _paint_progress(self, painter, rect):
        body = QPainterPath()
        body.addRoundedRect(rect, 9, 9)
        painter.fillPath(body, CREAM)
        clip = QPainterPath()
        clip.addRect(QRectF(rect.left(), rect.top(), rect.width() * max(0.0, min(1.0, self._progress)),
                            rect.height()))
        painter.fillPath(body.intersected(clip), RED)
        painter.setPen(QPen(INK, 2))
        painter.drawPath(body)

    def _paint_stamp(self, painter, center):
        grow = max(0.0, 1.0 - self._stamp_age / 6)
        painter.save()
        painter.translate(center)
        painter.rotate(-12)
        painter.scale(1 + grow, 1 + grow)
        box = QRectF(-62, -20, 124, 40)
        painter.setPen(QPen(QColor(26, 15, 33, int(255 * (1 - grow * 0.6))), 3))
        painter.setBrush(Qt.NoBrush)
        painter.drawRoundedRect(box, 5, 5)
        painter.setFont(font("display", 15))
        painter.drawText(box, Qt.AlignCenter, self._stamp)
        painter.restore()
