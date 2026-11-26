"""The theatre itself: marquee sign, announcement plaque, velvet-curtained proscenium and the tech footer.

Presentation only. Frames arrive as finished numpy arrays from the bridge; animation is
driven by one slow UI timer (`tick`) and never by the OpenCV processing loop. Static
decoration (curtains, swags, frames, plates) is painted once per size into a cached Layer,
so a frame repaint only blits it and draws the two images plus a pulsing dot.
"""

import math
import random

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFontMetricsF, QImage, QLinearGradient, QPainter, QPainterPath, QPen, QRadialGradient
from PySide6.QtWidgets import QHBoxLayout, QSizePolicy, QWidget

try:
    from .qt_circus import (AMBER, BLOOD, BRASS_DARK, CHERRY, EMERALD, FADED, GOLD, GOLD_LIGHT, INK, PARCHMENT,
                            ROSE, VELVET, Layer, TicketButton, alpha, draw_broken_heart, draw_bulbs, draw_diamond,
                            draw_star, engraved_frame, fit, font, ink_label, ornament_rule, ribbon_path, ticket_path)
except ImportError:
    from qt_circus import (AMBER, BLOOD, BRASS_DARK, CHERRY, EMERALD, FADED, GOLD, GOLD_LIGHT, INK, PARCHMENT,
                           ROSE, VELVET, Layer, TicketButton, alpha, draw_broken_heart, draw_bulbs, draw_diamond,
                           draw_star, engraved_frame, fit, font, ink_label, ornament_rule, ribbon_path, ticket_path)

ALERT_MESSAGES = (
    "How terribly unfortunate.", "Avert your eyes, brave soul.", "The circus regrets to inform you.",
    "Affection has entered the ring.", "Your dignity has been placed under guard.",
    "It should have been you.", "Two people. One hug. Zero chances for you.",
    "The ringmaster is appalled.", "Look away, soldier.", "Your singlehood is under attack.")
SAFE_MESSAGES = (
    "No emotional damage detected.", "The circus is currently romance-free.",
    "Your singlehood remains intact.", "The coast is clear, fellow soldier.",
    "Everyone appears to be minding their own business.")

# Every backend state maps to exactly one plaque kind; this is the only place that mapping lives.
# kind: (accent colour, emblem)
PLAQUE_KINDS = {"safe": (EMERALD, "star"), "candidate": (AMBER, "eye"), "alert": (BLOOD, "heart"),
                "covered": (GOLD, "star"), "exposed": (BLOOD, "heart"), "vanished": (ROSE, "eye"),
                "uncertain": (ROSE, "eye"), "disabled": (FADED, "star"), "waiting": (GOLD, "star")}


def alert_message(event_number):
    """One theatrical aside per confirmation event; stable for that event."""
    return random.Random(event_number).choice(ALERT_MESSAGES)


def safe_message(seconds):
    """Rotate the calm-state quip slowly (every 12 s) so it never flickers."""
    return SAFE_MESSAGES[int(seconds // 12) % len(SAFE_MESSAGES)]


def announce(snapshot, events, dismissed_event, seconds):
    """(kind, headline, detail) for the plaque, from the real backend state only.

    An alert needs a counted backend confirmation event that has not been dismissed; a confirmed
    state without one (dashboard opened mid-hug, or dismissed) reports the cover instead.
    """
    if snapshot is None:
        return "waiting", "THE SHOW IS ABOUT TO BEGIN", "Waiting for the first processed frame..."
    s = snapshot
    pair = f"performers {s.pair[0]} & {s.pair[1]}" if s.pair else "the pair on stage"
    if s.tone == "threat" and events > dismissed_event:
        return ("alert", "ROMANCE DETECTED",
                f"{alert_message(events)} Possible hug between {pair}; not proof of a couple.")
    if s.tone == "threat":
        if s.cover_status in ("covering", "partial"):
            return ("covered", "REALITY HAS BEEN CORRECTED",
                    f"You're welcome. Cover: {s.cover_status}; monitoring continues.")
        return "exposed", "THE CURTAIN IS STUCK", f"Cover {s.cover_status}; monitoring continues."
    if s.tone == "candidate":
        return ("candidate", "A SUSPICIOUS AFFAIR",
                f"The ringmaster is watching closely  ·  {pair}  ·  {s.progress:.0%} of the hug timer")
    if s.tone == "uncertain":
        if "lost" in s.status.lower():
            return "vanished", "THE PERFORMERS HAVE VANISHED", "Searching for our unfortunate stars."
        return "uncertain", "A CASE OF MISTAKEN IDENTITY", s.status.capitalize()
    if s.tone == "disabled":
        return "disabled", "ALL HOPE ABANDONED", "Protection is off. Press D or Abandon All Hope to resume."
    return "safe", "DIGNITY SECURED", safe_message(seconds)


# Marquee -------------------------------------------------------------------
class MarqueeHeader(QWidget):
    """Status ticket, the engraved BITTERVISION sign, and the header tickets."""

    HEIGHT = 92

    def __init__(self):
        super().__init__()
        self.setFixedHeight(self.HEIGHT)
        self._phase, self._layer, self._points = 0, Layer(), (None, [])
        self._status = ("READY TO BE BITTER", "Warming up the spotlights.", GOLD)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.addStretch(1)
        self.buttons = QHBoxLayout()
        self.buttons.setSpacing(8)
        row.addLayout(self.buttons)

    def set_status(self, title, detail, color):
        if (title, detail, color) != self._status:
            self._status = (title, detail, color)
            self.update()

    def tick(self, phase, animate):
        if animate:
            self._phase = phase
            self.update(self._sign().adjusted(-4, -4, 4, 4).toRect())

    def _sign(self):
        sign_w = max(300.0, min(640.0, self.width() - 2 * 340))
        return QRectF((self.width() - sign_w) / 2, 2, sign_w, self.HEIGHT - 6)

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.drawPixmap(0, 0, self._layer.get(self, self._status, self._paint_static))
        sign = self._sign()
        if self._points[0] != sign:
            top, bottom = sign.top() + 4, sign.bottom() - 4
            xs = range(int(sign.left() + 26), int(sign.right() - 20), 18)
            self._points = (sign, [QPointF(x, y) for y in (top, bottom) for x in xs])
        draw_bulbs(painter, self._points[1], self._phase // 2, 1.8, 5)
        painter.end()

    def _paint_static(self, painter):
        self._paint_sign(painter, self._sign())
        self._paint_status(painter)

    @staticmethod
    def _paint_sign(painter, sign):
        painter.fillRect(sign.translated(0, 3), QColor(0, 0, 0, 120))
        plate = QLinearGradient(sign.topLeft(), sign.bottomLeft())
        plate.setColorAt(0, QColor("#3A1119"))
        plate.setColorAt(1, QColor("#1E0A0F"))
        painter.fillRect(sign, plate)
        glow = QRadialGradient(sign.center(), sign.width() * 0.5)
        glow.setColorAt(0, QColor(220, 193, 138, 28))
        glow.setColorAt(1, QColor(220, 193, 138, 0))
        painter.fillRect(sign, glow)
        engraved_frame(painter, sign, GOLD, corner=14, inset=5)
        for x in (sign.left() + 16, sign.right() - 16):
            draw_star(painter, x, sign.center().y(), 6, GOLD_LIGHT)
        title = "BITTERVISION"
        title_rect = QRectF(sign.left() + 34, sign.top() + 12, sign.width() - 68, 46)
        face = fit(font("display", 40, spacing=3), title, title_rect.width(), 18)
        path = QPainterPath()
        metrics = QFontMetricsF(face)
        x = title_rect.center().x() - metrics.horizontalAdvance(title) / 2
        y = title_rect.center().y() + (metrics.ascent() - metrics.descent()) / 2
        path.addText(QPointF(x, y), face, title)
        painter.fillPath(path.translated(0, 2), QColor(0, 0, 0, 160))
        foil = QLinearGradient(title_rect.topLeft(), title_rect.bottomLeft())
        foil.setColorAt(0, QColor("#F1DDAE"))
        foil.setColorAt(0.55, GOLD_LIGHT)
        foil.setColorAt(1, GOLD)
        painter.fillPath(path, foil)
        tagline = "THE GREATEST SHOW OF EMOTIONAL SELF-DEFENSE"
        line_rect = QRectF(sign.left() + 40, title_rect.bottom() + 2, sign.width() - 80, 16)
        painter.setPen(alpha(PARCHMENT, 210))
        painter.setFont(fit(font("serif", 11, bold=True, spacing=1.6), tagline, line_rect.width() - 40, 7))
        painter.drawText(line_rect, Qt.AlignCenter, tagline)

    def _paint_status(self, painter):
        title, detail, color = self._status
        rect = QRectF(2, (self.HEIGHT - 52) / 2, min(250.0, self._sign().left() - 16), 52)
        shape = ticket_path(rect, 6)
        painter.fillPath(shape, QColor("#161216"))
        painter.setPen(QPen(alpha(color, 200), 1.3))
        painter.drawPath(shape)
        painter.setPen(QPen(alpha(color, 80), 0.8))
        painter.drawPath(ticket_path(rect.adjusted(3, 3, -3, -3), 4))
        painter.setPen(QPen(INK, 1))
        painter.setBrush(color)
        painter.drawEllipse(QPointF(rect.left() + 18, rect.top() + 18), 5, 5)
        painter.setPen(PARCHMENT)
        painter.setFont(fit(font("serif", 13, bold=True, spacing=0.6), title, rect.width() - 46, 9))
        painter.drawText(QRectF(rect.left() + 32, rect.top() + 7, rect.width() - 40, 22),
                         Qt.AlignLeft | Qt.AlignVCenter, title)
        painter.setPen(FADED)
        painter.setFont(font("body", 11))
        painter.drawText(QRectF(rect.left() + 32, rect.top() + 27, rect.width() - 40, 18),
                         Qt.AlignLeft | Qt.AlignVCenter,
                         QFontMetricsF(font("body", 11)).elidedText(detail, Qt.ElideRight, rect.width() - 40))


# Announcement plaque ---------------------------------------------------------
class AnnouncementPlaque(QWidget):
    """The theatrical announcement. Non-blocking: it sits above the stage and never covers it."""

    HEIGHT = 70

    def __init__(self, on_dismiss):
        super().__init__()
        self.setFixedHeight(self.HEIGHT)
        self._kind, self._headline, self._detail, self._progress = "waiting", "", "", 0.0
        self._stamp, self._phase, self._flash = "", 0, 0
        self._layer = Layer()
        self.dismiss = TicketButton("Dismiss", on_dismiss, "Hide this warning; the cover and monitoring continue",
                                    "crimson", 32)
        self.dismiss.setParent(self)
        self.dismiss.setFixedWidth(108)

    def resizeEvent(self, event):
        self.dismiss.move(self.width() - 34 - self.dismiss.width(), (self.height() - self.dismiss.height()) // 2)
        super().resizeEvent(event)

    def set_state(self, kind, headline, detail, progress=0.0, stamp=""):
        if stamp and stamp != self._stamp:
            self._flash = 4  # a new confirmation event: one brief lighting cue, never per frame
        state = (kind, headline, detail, round(progress, 2), stamp)
        changed = state != (self._kind, self._headline, self._detail, round(self._progress, 2), self._stamp)
        self._kind, self._headline, self._detail, self._progress, self._stamp = kind, headline, detail, progress, stamp
        self.dismiss.setVisible(kind == "alert")
        if changed:
            self.update()

    def tick(self, phase, animate):
        self._phase = phase
        if not animate:
            self._flash = 0
        if self._flash:
            self._flash -= 1
            self.update()
        elif animate and self._kind in ("alert", "candidate"):
            self.update(QRectF(0, 0, 70, self.height()).toRect())

    def _plate(self):
        return QRectF(4, 3, self.width() - 8, self.height() - 7)

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        key = (self._kind, self._headline, self._detail, round(self._progress, 2), self._stamp)
        painter.drawPixmap(0, 0, self._layer.get(self, key, self._paint_static))
        plate = self._plate()
        accent, emblem = PLAQUE_KINDS[self._kind]
        center = QPointF(plate.left() + 46, plate.center().y())
        if self._kind in ("alert", "candidate"):
            pulse = 0.5 + 0.5 * math.sin(self._phase * 0.6)
            glow = QRadialGradient(center, 26)
            glow.setColorAt(0, alpha(accent, 60 + 70 * pulse))
            glow.setColorAt(1, alpha(accent, 0))
            painter.fillRect(QRectF(center.x() - 28, center.y() - 28, 56, 56), glow)
            self._paint_emblem(painter, center, emblem, accent)
        if self._flash:
            painter.fillPath(ribbon_path(plate, 16), alpha(BLOOD, 22 * self._flash))
        painter.end()

    def _paint_static(self, painter):
        accent, emblem = PLAQUE_KINDS[self._kind]
        plate = self._plate()
        shape = ribbon_path(plate, 16)
        painter.fillPath(shape.translated(0, 3), QColor(0, 0, 0, 120))
        fill = QLinearGradient(plate.topLeft(), plate.bottomLeft())
        fill.setColorAt(0, QColor("#1E171C"))
        fill.setColorAt(1, QColor("#141014"))
        painter.fillPath(shape, fill)
        wash = QLinearGradient(plate.topLeft(), plate.topRight())
        wash.setColorAt(0, alpha(accent, 70))
        wash.setColorAt(0.35, alpha(accent, 0))
        painter.fillPath(shape, wash)
        strong = self._kind in ("alert", "candidate", "exposed")
        painter.setPen(QPen(GOLD_LIGHT if strong else GOLD, 1.6 if strong else 1.1))
        painter.drawPath(shape)
        painter.setPen(QPen(alpha(GOLD, 90), 0.8))
        painter.drawPath(ribbon_path(plate.adjusted(5, 4, -5, -4), 12))
        if self._kind not in ("alert", "candidate"):
            self._paint_emblem(painter, QPointF(plate.left() + 46, plate.center().y()), emblem, accent)
        reserve = 290 if self._kind == "alert" else (190 if self._kind == "candidate" else 40)
        text = QRectF(plate.left() + 82, plate.top() + 6, plate.width() - 82 - reserve, 34)
        painter.setPen(GOLD_LIGHT if self._kind != "alert" else QColor("#F0D9C8"))
        painter.setFont(fit(font("serif", 26, bold=True, spacing=1.5), self._headline, text.width(), 14))
        painter.drawText(text, Qt.AlignLeft | Qt.AlignVCenter, self._headline)
        detail = QRectF(text.left(), text.bottom(), text.width(), 20)
        face = font("body", 13)
        painter.setPen(PARCHMENT if self._kind in ("alert", "candidate") else FADED)
        painter.setFont(face)
        painter.drawText(detail, Qt.AlignLeft | Qt.AlignVCenter,
                         QFontMetricsF(face).elidedText(self._detail, Qt.ElideRight, detail.width()))
        if self._kind == "candidate":
            self._paint_progress(painter, QRectF(plate.right() - 190, plate.center().y() - 4, 150, 8))
        if self._stamp and self._kind == "alert":
            painter.setPen(alpha(BLOOD, 230))
            painter.setFont(font("serif", 11, bold=True, spacing=1.2))
            painter.drawText(QRectF(plate.right() - 290, plate.top(), 140, plate.height()), Qt.AlignCenter,
                             self._stamp)

    @staticmethod
    def _paint_emblem(painter, center, emblem, accent):
        painter.setPen(QPen(alpha(GOLD, 160), 1))
        painter.setBrush(QColor("#120E12"))
        painter.drawEllipse(center, 22, 22)
        if emblem == "heart":
            draw_broken_heart(painter, center.x(), center.y() + 2, 17, 0.1, accent)
        elif emblem == "eye":
            eye = QPainterPath(QPointF(center.x() - 13, center.y()))
            eye.quadTo(center.x(), center.y() - 11, center.x() + 13, center.y())
            eye.quadTo(center.x(), center.y() + 11, center.x() - 13, center.y())
            painter.setPen(QPen(GOLD_LIGHT, 1.3))
            painter.setBrush(Qt.NoBrush)
            painter.drawPath(eye)
            painter.setPen(Qt.NoPen)
            painter.setBrush(accent)
            painter.drawEllipse(center, 4.5, 4.5)
        else:
            draw_star(painter, center.x(), center.y(), 13, GOLD_LIGHT)
            painter.setPen(Qt.NoPen)
            painter.setBrush(accent)
            painter.drawEllipse(center, 3.5, 3.5)

    def _paint_progress(self, painter, rect):
        painter.setPen(QPen(alpha(GOLD, 160), 1))
        painter.setBrush(QColor("#0E0B0E"))
        painter.drawRect(rect)
        painter.fillRect(QRectF(rect.left() + 1, rect.top() + 1,
                                (rect.width() - 2) * max(0.0, min(1.0, self._progress)), rect.height() - 2), AMBER)
        painter.setPen(FADED)
        painter.setFont(font("mono", 10))
        painter.drawText(QRectF(rect.left(), rect.bottom() + 2, rect.width(), 14), Qt.AlignRight,
                         f"hug timer {self._progress:.0%}")



# Stage ----------------------------------------------------------------------
def _curtain_reach(fraction):
    """How far a tied-back curtain reaches toward centre, from top (0) to floor (1)."""
    tie = 0.58
    if fraction <= tie:
        t = fraction / tie
        return 1.0 - 0.58 * (1 - math.cos(t * math.pi)) / 2
    t = (fraction - tie) / (1 - tie)
    return 0.42 + 0.4 * math.sin(t * math.pi / 2)


def paint_velvet(painter, outer_x, inner_x_at, top, bottom, folds):
    """Heavy velvet hanging between `outer_x` and `inner_x_at(y)`, drawn as warped vertical folds.

    Sliced horizontally so every fold follows the drape; only ever drawn into a cached layer.
    """
    painter.save()
    painter.setPen(Qt.NoPen)
    step = 2.0
    y = top
    while y < bottom:
        inner = inner_x_at(y)
        gradient = QLinearGradient(QPointF(outer_x, 0), QPointF(inner, 0))
        for fold in range(folds):
            base = fold / folds
            span = 1 / folds
            gradient.setColorAt(base, QColor("#3A0C14"))
            gradient.setColorAt(base + span * 0.42, QColor("#9A2636"))
            gradient.setColorAt(base + span * 0.62, VELVET)
            gradient.setColorAt(min(1.0, base + span * 0.97), QColor("#45101A"))
        left, right = sorted((outer_x, inner))
        painter.fillRect(QRectF(left, y, right - left + 0.5, step + 0.5), gradient)
        y += step
    shade = QLinearGradient(QPointF(0, top), QPointF(0, bottom))
    shade.setColorAt(0, QColor(0, 0, 0, 120))
    shade.setColorAt(0.25, QColor(0, 0, 0, 0))
    shade.setColorAt(0.85, QColor(0, 0, 0, 30))
    shade.setColorAt(1, QColor(0, 0, 0, 140))
    painter.setCompositionMode(QPainter.CompositionMode_SourceAtop)
    left = min(outer_x, inner_x_at(top))
    painter.fillRect(QRectF(left, top, abs(inner_x_at(top) - outer_x) + 1, bottom - top), shade)
    painter.restore()


class StageView(QWidget):
    """The main attraction: two brass-framed acts inside a velvet proscenium. Frames are never stretched."""

    ACTS = ("ACT I  ·  THE ORIGINAL REALITY", "ACT II  ·  THE BITTERVISION")
    REVEAL_STEP = 0.14  # ~0.65 s at the 90 ms decoration tick

    def __init__(self):
        super().__init__()
        self.setMinimumSize(480, 300)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._images = [None, None]
        self._arrays = [None, None]
        self._note, self._spotlight, self._live = "", False, False
        self._phase, self._cover = 0, 1.0
        self._layer, self._closed = Layer(), Layer()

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
        """Curtains part once the first frame is in; afterwards only the live dot pulses."""
        self._phase = phase
        if self._images[0] is not None and self._cover > 0:
            self._cover = max(0.0, self._cover - (self.REVEAL_STEP if animate else 1.0))
            self.update()
        elif self._live and animate:
            self.update(self._live_rect().adjusted(-4, -4, 4, 4).toRect())

    # Geometry ----------------------------------------------------------------
    def _metrics(self):
        width, height = self.width(), self.height()
        pillar = max(12.0, min(30.0, width * 0.022))
        curtain = max(30.0, min(96.0, width * 0.065))
        valance = max(46.0, min(96.0, height * 0.12))
        return pillar, curtain, valance, 34.0

    def _frames(self):
        pillar, curtain, valance, apron = self._metrics()
        side = pillar + curtain * 0.8  # clear of the tied-back curtains, so no drape sits behind footage
        stage = QRectF(side, valance, self.width() - 2 * side, self.height() - valance - apron)
        area = stage.adjusted(8, 34, -8, -8)
        gap = 22.0
        half = (area.width() - gap) / 2
        frames = []
        for index in range(2):
            slot = QRectF(area.left() + index * (half + gap), area.top(), half, area.height())
            image = self._images[index]
            ratio = (image.width() / image.height()) if image is not None else 16 / 9
            frame_w = min(slot.width(), slot.height() * ratio)
            # Spare height goes mostly below, keeping the acts close under their plates and the swags.
            frames.append(QRectF(slot.center().x() - frame_w / 2, slot.top() + (slot.height() - frame_w / ratio) * 0.3,
                                 frame_w, frame_w / ratio))
        return stage, frames

    def _live_rect(self):
        return QRectF(self.width() / 2 - 110, self.height() - 26, 220, 20)

    def _ratios(self):
        return tuple(None if image is None else (image.width(), image.height()) for image in self._images)

    # Painting ----------------------------------------------------------------
    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        _, frames = self._frames()
        painter.drawPixmap(0, 0, self._layer.get(self, (self._ratios(), self._live), self._paint_static))
        if self._spotlight:
            frame = frames[1]
            glow = QRadialGradient(frame.center(), max(frame.width(), frame.height()) * 0.75)
            glow.setColorAt(0, QColor(185, 54, 62, 70))
            glow.setColorAt(1, QColor(185, 54, 62, 0))
            painter.fillRect(frame.adjusted(-40, -40, 40, 40), glow)
        for frame, image in zip(frames, self._images):
            self._paint_image(painter, frame, image)
        live = self._live_rect()
        on = 0.55 + 0.45 * math.sin(self._phase * 0.5) if self._live else 0.0
        painter.setPen(Qt.NoPen)
        painter.setBrush(alpha(BLOOD, 90 + 165 * on) if self._live else alpha(FADED, 120))
        painter.drawEllipse(QPointF(live.left() + 40, live.center().y()), 4.5, 4.5)
        if self._cover > 0:
            self._paint_closed_curtains(painter)
        painter.end()

    def _paint_static(self, painter):
        width, height = self.width(), self.height()
        pillar, curtain, valance, apron = self._metrics()
        stage, frames = self._frames()
        painter.fillRect(QRectF(0, 0, width, height), QColor("#0D0A0D"))
        spot = QRadialGradient(QPointF(width / 2, valance), max(width, height) * 0.7)
        spot.setColorAt(0, QColor(220, 193, 138, 30))
        spot.setColorAt(1, QColor(220, 193, 138, 0))
        painter.fillRect(QRectF(0, 0, width, height), spot)
        self._paint_floor(painter, width, stage, max(frame.bottom() for frame in frames) + 16, height - apron)
        for frame, act in zip(frames, self.ACTS):
            self._paint_frame(painter, frame)
            self._paint_plate(painter, frame, act)
        floor_top = height - apron
        for left in (True, False):
            outer = pillar if left else width - pillar
            reach = curtain * (1 if left else -1)
            paint_velvet(painter, outer, lambda y, o=outer, r=reach: o + r * _curtain_reach(
                (y - valance * 0.4) / max(1.0, floor_top - valance * 0.4)), valance * 0.4, floor_top,
                max(4, int(curtain / 13)))
            self._paint_tieback(painter, outer, reach, valance * 0.4, floor_top)
        self._paint_pillars(painter, width, pillar, floor_top)
        self._paint_valance(painter, valance)
        self._paint_apron(painter, floor_top)
        engraved_frame(painter, QRectF(0.5, 0.5, width - 1, height - 1), BRASS_DARK, corner=16, inset=3)

    @staticmethod
    def _paint_floor(painter, width, stage, top, bottom):
        """Perspective planks in the space the feeds leave free, so it reads as stage, not emptiness."""
        if bottom - top < 24:
            return
        rect = QRectF(0, top, width, bottom - top)
        wood = QLinearGradient(rect.topLeft(), rect.bottomLeft())
        wood.setColorAt(0, QColor("#140D0C"))
        wood.setColorAt(1, QColor("#2A1B15"))
        painter.fillRect(rect, wood)
        center = stage.center().x()
        painter.setPen(QPen(QColor(0, 0, 0, 120), 1))
        planks = 18
        for index in range(planks + 1):
            x = stage.left() - stage.width() * 0.2 + stage.width() * 1.4 * index / planks
            painter.drawLine(QPointF(center + (x - center) * 0.62, top), QPointF(x, bottom))
        for fraction in (0.18, 0.42, 0.72):
            y = top + (bottom - top) * fraction
            painter.drawLine(QPointF(0, y), QPointF(rect.width(), y))
        pool = QRadialGradient(QPointF(center, top + (bottom - top) * 0.35), stage.width() * 0.35)
        pool.setColorAt(0, QColor(220, 193, 138, 34))
        pool.setColorAt(1, QColor(220, 193, 138, 0))
        painter.fillRect(rect, pool)
        painter.setPen(QPen(alpha(GOLD, 60), 1))
        painter.drawLine(QPointF(0, top), QPointF(rect.width(), top))

    def _paint_tieback(self, painter, outer, reach, top, bottom):
        y = top + (bottom - top) * 0.58
        inner = outer + reach * 0.42
        painter.setPen(QPen(GOLD, 3, Qt.SolidLine, Qt.RoundCap))
        rope = QPainterPath(QPointF(outer, y - 10))
        rope.quadTo(QPointF((outer + inner) / 2, y + 8), QPointF(inner, y))
        painter.setBrush(Qt.NoBrush)
        painter.drawPath(rope)
        painter.setPen(QPen(BRASS_DARK, 1))
        painter.drawPath(rope.translated(0, 2))
        tassel = QPainterPath(QPointF(inner, y))
        tassel.lineTo(inner - 5, y + 18)
        tassel.lineTo(inner + 5, y + 18)
        tassel.closeSubpath()
        painter.fillPath(tassel, GOLD)
        painter.setPen(Qt.NoPen)
        painter.setBrush(GOLD_LIGHT)
        painter.drawEllipse(QPointF(inner, y), 3.5, 3.5)

    @staticmethod
    def _paint_pillars(painter, width, pillar, floor_top):
        for left in (0.0, width - pillar):
            rect = QRectF(left, 0, pillar, floor_top)
            wood = QLinearGradient(rect.topLeft(), rect.topRight())
            wood.setColorAt(0, QColor("#120C0D"))
            wood.setColorAt(0.5, QColor("#2C1F1C"))
            wood.setColorAt(1, QColor("#120C0D"))
            painter.fillRect(rect, wood)
            painter.setPen(QPen(alpha(GOLD, 120), 0.8))
            for x in (rect.left() + pillar * 0.33, rect.left() + pillar * 0.67):
                painter.drawLine(QPointF(x, 30), QPointF(x, floor_top - 16))
            for y in (8, floor_top - 10):
                painter.fillRect(QRectF(rect.left() + 1, y, pillar - 2, 4), alpha(GOLD, 170))

    def _paint_valance(self, painter, valance):
        width = self.width()
        band = valance * 0.42
        drape = QLinearGradient(QPointF(0, 0), QPointF(0, band))
        drape.setColorAt(0, QColor("#2A0A10"))
        drape.setColorAt(1, VELVET)
        painter.fillRect(QRectF(0, 0, width, band), drape)
        count = max(3, round(width / 300))
        span = width / count
        depth = valance - band
        for index in range(count):
            x0, x1 = index * span, (index + 1) * span
            swag = QPainterPath(QPointF(x0, band - 2))
            swag.lineTo(x1, band - 2)
            swag.quadTo(QPointF((x0 + x1) / 2, band + depth * 1.9), QPointF(x0, band - 2))
            fill = QLinearGradient(QPointF(0, band), QPointF(0, band + depth))
            fill.setColorAt(0, QColor("#5A121E"))
            fill.setColorAt(0.6, QColor("#9A2636"))
            fill.setColorAt(1, QColor("#5E1420"))
            painter.fillPath(swag.translated(0, 3), QColor(0, 0, 0, 110))
            painter.fillPath(swag, fill)
            painter.setPen(QPen(QColor(40, 8, 14, 150), 1.2))
            painter.setBrush(Qt.NoBrush)
            for fold in (0.35, 0.6, 0.82):
                crease = QPainterPath(QPointF(x0 + 6, band))
                crease.quadTo(QPointF((x0 + x1) / 2, band + depth * 1.9 * fold), QPointF(x1 - 6, band))
                painter.drawPath(crease)
            trim = QPainterPath(QPointF(x0, band - 2))
            trim.quadTo(QPointF((x0 + x1) / 2, band + depth * 1.9), QPointF(x1, band - 2))
            painter.setPen(QPen(GOLD, 2))
            painter.drawPath(trim)
        for index in range(count + 1):
            x = index * span
            painter.setPen(QPen(GOLD, 1.4))
            painter.drawLine(QPointF(x, band - 2), QPointF(x, band + depth * 0.55))
            tassel = QPainterPath(QPointF(x, band + depth * 0.5))
            tassel.lineTo(x - 4, band + depth * 0.5 + 14)
            tassel.lineTo(x + 4, band + depth * 0.5 + 14)
            tassel.closeSubpath()
            painter.fillPath(tassel, GOLD)
            draw_diamond(painter, x, band + depth * 0.5, 3, GOLD_LIGHT)
        painter.setPen(QPen(GOLD, 1.2))
        painter.drawLine(QPointF(0, band - 2), QPointF(width, band - 2))
        for x in range(int(span / 2), width, int(span)):
            draw_star(painter, x, band * 0.5, 4, alpha(GOLD_LIGHT, 200))

    def _paint_apron(self, painter, floor_top):
        width, height = self.width(), self.height()
        rect = QRectF(0, floor_top, width, height - floor_top)
        wood = QLinearGradient(rect.topLeft(), rect.bottomLeft())
        wood.setColorAt(0, QColor("#241815"))
        wood.setColorAt(1, QColor("#0E0909"))
        painter.fillRect(rect, wood)
        painter.setPen(QPen(GOLD, 1.4))
        painter.drawLine(QPointF(0, floor_top), QPointF(width, floor_top))
        painter.setPen(QPen(alpha(GOLD, 90), 0.8))
        painter.drawLine(QPointF(0, floor_top + 4), QPointF(width, floor_top + 4))
        live = self._live_rect()
        painter.setPen(GOLD_LIGHT if self._live else FADED)
        painter.setFont(font("serif", 11, bold=True, spacing=1.6))
        painter.drawText(live.adjusted(52, 0, 0, 0), Qt.AlignLeft | Qt.AlignVCenter,
                         "LIVE PERFORMANCE" if self._live else "INTERMISSION")
        ornament_rule(painter, width / 2, floor_top + 4, min(width * 0.3, 260.0))

    @staticmethod
    def _paint_frame(painter, frame):
        outer = frame.adjusted(-7, -7, 7, 7)
        painter.fillRect(outer.translated(0, 4), QColor(0, 0, 0, 140))
        painter.fillRect(outer, QColor("#18120F"))
        engraved_frame(painter, outer, GOLD, corner=14, inset=3)

    @staticmethod
    def _paint_plate(painter, frame, act):
        width = min(frame.width() * 0.8, 320.0)
        plate = QRectF(frame.center().x() - width / 2, frame.top() - 33, width, 22)
        shape = ribbon_path(plate, 8)
        fill = QLinearGradient(plate.topLeft(), plate.bottomLeft())
        fill.setColorAt(0, QColor("#3A1119"))
        fill.setColorAt(1, CHERRY)
        painter.fillPath(shape, fill)
        painter.setPen(QPen(GOLD, 1))
        painter.drawPath(shape)
        painter.setPen(GOLD_LIGHT)
        painter.setFont(fit(font("serif", 11, bold=True, spacing=1.2), act, plate.width() - 30, 7))
        painter.drawText(plate, Qt.AlignCenter, act)

    def _paint_image(self, painter, frame, image):
        painter.fillRect(frame, QColor("#060406"))
        if image is not None:
            painter.drawImage(frame, image)
        else:
            painter.setPen(FADED)
            painter.setFont(font("serif", 13, bold=True, spacing=1))
            painter.drawText(frame, Qt.AlignCenter, "The performers are getting ready...")
        painter.setPen(QPen(INK, 1))
        painter.setBrush(Qt.NoBrush)
        painter.drawRect(frame)
        if self._note:
            note = QRectF(frame.left() + 8, frame.bottom() - 30, min(frame.width() - 16, 340), 22)
            painter.fillRect(note, QColor(16, 13, 16, 220))
            painter.setPen(QPen(AMBER, 1))
            painter.drawRect(note)
            painter.setPen(PARCHMENT)
            painter.setFont(font("body", 11))
            painter.drawText(note, Qt.AlignCenter, self._note)

    def _paint_closed_curtains(self, painter):
        """Startup reveal: two full curtain panels sliding apart (cached, blitted with an offset)."""
        half = self.width() / 2
        pixmap = self._closed.get(self, "closed", lambda p: (
            paint_velvet(p, 0, lambda _y: half, 0, self.height(), max(6, int(half / 26))),
            paint_velvet(p, self.width(), lambda _y: half, 0, self.height(), max(6, int(half / 26)))))
        shift = half * (1 - self._cover)
        painter.save()
        painter.setClipRect(QRectF(0, 0, half - shift, self.height()))
        painter.drawPixmap(QPointF(-shift, 0), pixmap)
        painter.setClipRect(QRectF(half + shift, 0, half, self.height()))
        painter.drawPixmap(QPointF(shift, 0), pixmap)
        painter.restore()


# Footer ---------------------------------------------------------------------
class TechFooter(QWidget):
    """Ticket fine print: real runtime facts on the left, the booth toggle and motto on the right."""

    MOTTO = "EST. THE CIRCUS OF BROKEN HEARTS"

    def __init__(self, booth_button):
        super().__init__()
        self.setFixedHeight(30)
        self._motto_font = font("serif", 10, bold=True, spacing=1.4)
        self._motto_w = QFontMetricsF(self._motto_font).horizontalAdvance(self.MOTTO) + 1.4 * len(self.MOTTO)
        self.info = ink_label("", 11, "mono", FADED, wrap=False)
        self.info.setParent(self)
        self._button = booth_button
        booth_button.setParent(self)

    def resizeEvent(self, event):
        button_x = int(self.width() - self._motto_w - 28 - self._button.width())
        self._button.move(button_x, (self.height() - self._button.height()) // 2)
        self.info.setGeometry(12, 0, max(0, button_x - 24), self.height())
        super().resizeEvent(event)

    def set_text(self, text):
        if text != self.info.text():
            self.info.setText(text)

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(10, 8, 10, 230))
        painter.setPen(QPen(alpha(GOLD, 120), 1))
        painter.drawLine(0, 0, self.width(), 0)
        painter.setPen(GOLD)
        painter.setFont(self._motto_font)
        painter.drawText(QRectF(0, 0, self.width() - 12, self.height()), Qt.AlignRight | Qt.AlignVCenter, self.MOTTO)
        painter.end()

