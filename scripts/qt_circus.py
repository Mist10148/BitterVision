"""Circus design tokens, fonts and hand-painted decorations for the Qt operator dashboard.

Everything here is presentation only. Painting is cheap vector work on the UI thread;
nothing touches the OpenCV processing loop.
"""

import math
from pathlib import Path
import sys

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (QBrush, QColor, QFont, QFontDatabase, QFontMetricsF, QLinearGradient, QPainter,
                           QPainterPath, QPen, QPixmap, QRadialGradient)
from PySide6.QtWidgets import QFrame, QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget

FONT_DIR = Path(__file__).resolve().parents[1] / "assets" / "fonts"

# Design tokens ------------------------------------------------------------
RED, GOLD, BLUE, CREAM = QColor("#D62828"), QColor("#FFCC33"), QColor("#1648A6"), QColor("#FFF0D2")
PLUM, PINK, INK, DEEP_RED = QColor("#24152E"), QColor("#FF579F"), QColor("#1A0F21"), QColor("#8E1B1B")
PAPER_EDGE, GOLD_DARK, PLUM_LIGHT = QColor("#E9D3A6"), QColor("#B8860B"), QColor("#3A2347")
FONTS = {"display": "Georgia", "serif": "Georgia", "body": "Segoe UI"}


def load_fonts():
    """Register the bundled OFL fonts; fall back to installed faces if they are missing."""
    for key, filename, fallback in (("display", "Rye-Regular.ttf", "Impact"),
                                    ("serif", "DMSerifDisplay-Regular.ttf", "Georgia")):
        font_id = QFontDatabase.addApplicationFont(str(FONT_DIR / filename))
        families = QFontDatabase.applicationFontFamilies(font_id) if font_id >= 0 else []
        FONTS[key] = families[0] if families else fallback
    return FONTS


def font(kind, size, bold=False):
    face = QFont(FONTS[kind])
    face.setPixelSize(int(size))
    face.setBold(bold)
    return face


def reduced_motion():
    """Honour the Windows 'Show animations' accessibility setting (off means reduce motion)."""
    if sys.platform != "win32":
        return False
    try:
        import ctypes
        enabled = ctypes.c_bool(True)
        # SPI_GETCLIENTAREAANIMATION = 0x1042
        ctypes.windll.user32.SystemParametersInfoW(0x1042, 0, ctypes.byref(enabled), 0)
        return not enabled.value
    except (AttributeError, OSError):
        return False


# Painting helpers ---------------------------------------------------------
def star_path(cx, cy, radius, inner=0.3):
    """A four-pointed sparkle star."""
    path = QPainterPath()
    for index in range(8):
        r = radius if index % 2 == 0 else radius * inner
        angle = math.pi / 4 * index - math.pi / 2
        point = QPointF(cx + r * math.cos(angle), cy + r * math.sin(angle))
        if index == 0:
            path.moveTo(point)
        else:
            path.lineTo(point)
    path.closeSubpath()
    return path


def draw_star(painter, cx, cy, radius, color=GOLD):
    painter.fillPath(star_path(cx, cy, radius), color)


def heart_path(cx, cy, size):
    path = QPainterPath(QPointF(cx, cy + size * 0.42))
    path.cubicTo(cx - size * 0.95, cy - size * 0.05, cx - size * 0.45, cy - size * 0.75, cx, cy - size * 0.25)
    path.cubicTo(cx + size * 0.45, cy - size * 0.75, cx + size * 0.95, cy - size * 0.05, cx, cy + size * 0.42)
    return path


_SPRITES = {}


def _sprite(key, size, draw):
    """Render a small decoration once and reuse it; path boolean ops are too slow to redo per frame."""
    if key not in _SPRITES:
        pixmap = QPixmap(int(size * 2), int(size * 2))
        pixmap.fill(Qt.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.Antialiasing)
        draw(painter, size)
        painter.end()
        _SPRITES[key] = pixmap
    return _SPRITES[key]


def draw_broken_heart(painter, cx, cy, size, split=0.0, color=RED):
    """A heart cracked down the middle (cached sprite); `split` pushes the halves apart."""
    extent = size * 1.4
    sprite = _sprite(("heart", round(size), round(split, 2), color.rgba()), extent,
                     lambda p, e: _paint_broken_heart(p, e, e, size, split, color))
    painter.drawPixmap(QPointF(cx - extent, cy - extent), sprite)


def _paint_broken_heart(painter, cx, cy, size, split, color):
    heart = heart_path(cx, cy, size)
    crack = QPainterPath(QPointF(cx, cy - size * 0.3))
    for dx, dy in ((-0.12, -0.08), (0.1, 0.06), (-0.08, 0.2), (0.0, 0.45)):
        crack.lineTo(cx + size * dx, cy + size * dy)
    crack.lineTo(cx + size, cy + size)
    crack.lineTo(cx + size, cy - size)
    crack.closeSubpath()
    right, left = heart.intersected(crack), heart.subtracted(crack)
    painter.save()
    painter.setRenderHint(QPainter.Antialiasing)
    painter.setPen(QPen(INK, max(1.5, size * 0.07)))
    painter.setBrush(color)
    for half, dx in ((left, -split), (right, split)):
        painter.save()
        painter.translate(cx + dx * size, cy + abs(dx) * size * 0.3)
        painter.rotate(dx * 60)
        painter.translate(-cx, -cy)
        painter.drawPath(half)
        painter.restore()
    painter.restore()


def outlined_text(painter, rect, text, face, fill, outline=INK, shadow=None, align=Qt.AlignCenter, stroke=3.0):
    """Poster lettering: drop shadow, thick outline, solid fill. Shrinks to fit `rect`."""
    metrics = QFontMetricsF(face)
    while metrics.horizontalAdvance(text) > rect.width() - stroke * 2 and face.pixelSize() > 9:
        face.setPixelSize(face.pixelSize() - 1)
        metrics = QFontMetricsF(face)
    width = metrics.horizontalAdvance(text)
    if align & Qt.AlignLeft:
        x = rect.left() + stroke
    elif align & Qt.AlignRight:
        x = rect.right() - width - stroke
    else:
        x = rect.center().x() - width / 2
    y = rect.center().y() + (metrics.ascent() - metrics.descent()) / 2
    path = QPainterPath()
    path.addText(QPointF(x, y), face, text)
    painter.save()
    painter.setRenderHint(QPainter.Antialiasing)
    if shadow is not None:
        painter.fillPath(path.translated(stroke * 0.9, stroke * 0.9), shadow)
    painter.strokePath(path, QPen(outline, stroke, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    painter.fillPath(path, fill)
    painter.restore()


def ticket_path(rect, notch=8.0, corner=6.0):
    """Carnival admit-one ticket: rounded corners and round notches in the side middles."""
    outer = QPainterPath()
    outer.addRoundedRect(rect, corner, corner)
    for x in (rect.left(), rect.right()):
        bite = QPainterPath()
        bite.addEllipse(QPointF(x, rect.center().y()), notch, notch)
        outer = outer.subtracted(bite)
    return outer


def scallop_path(left, right, top, depth, count):
    """A row of downward scallops hanging from `top`, closed along the top edge."""
    path = QPainterPath(QPointF(left, top))
    width = (right - left) / max(1, count)
    for index in range(count):
        x = left + index * width
        path.quadTo(QPointF(x + width / 2, top + depth * 2), QPointF(x + width, top))
    path.closeSubpath()
    return path


def draw_stripes(painter, rect, width, first=RED, second=CREAM, slant=0.0):
    painter.save()
    painter.setClipRect(rect)
    x, index = rect.left() - abs(slant), 0
    while x < rect.right() + abs(slant):
        stripe = QPainterPath(QPointF(x, rect.top()))
        stripe.lineTo(x + width, rect.top())
        stripe.lineTo(x + width + slant, rect.bottom())
        stripe.lineTo(x + slant, rect.bottom())
        stripe.closeSubpath()
        painter.fillPath(stripe, first if index % 2 == 0 else second)
        x, index = x + width, index + 1
    painter.restore()


def perimeter_points(rect, spacing):
    points = []
    for start, end in ((rect.topLeft(), rect.topRight()), (rect.topRight(), rect.bottomRight()),
                       (rect.bottomRight(), rect.bottomLeft()), (rect.bottomLeft(), rect.topLeft())):
        length = math.hypot(end.x() - start.x(), end.y() - start.y())
        steps = max(1, int(length // spacing))
        for step in range(steps):
            t = step / steps
            points.append(QPointF(start.x() + (end.x() - start.x()) * t, start.y() + (end.y() - start.y()) * t))
    return points


def draw_bulbs(painter, points, phase, radius=3.5, every=3, lit=GOLD, dim=QColor("#6B4A1F")):
    """Marquee bulbs: every third bulb lit, chasing as `phase` advances."""
    extent = radius * 3
    sprites = [_sprite(("bulb", radius, on, (lit if on else dim).rgba()), extent,
                       lambda p, e, on=on: _paint_bulb(p, e, radius, on, lit if on else dim)) for on in (False, True)]
    for index, point in enumerate(points):
        painter.drawPixmap(QPointF(point.x() - extent, point.y() - extent), sprites[(index + phase) % every == 0])


def _paint_bulb(painter, extent, radius, on, color):
    center = QPointF(extent, extent)
    painter.setPen(Qt.NoPen)
    if on:
        glow = QRadialGradient(center, extent)
        glow.setColorAt(0, QColor(255, 220, 120, 150))
        glow.setColorAt(1, QColor(255, 220, 120, 0))
        painter.setBrush(glow)
        painter.drawEllipse(center, extent, extent)
    painter.setBrush(color)
    painter.drawEllipse(center, radius, radius)


def draw_pennants(painter, left, right, top, sag, count, colors=(RED, GOLD, BLUE, PINK, CREAM)):
    """A sagging string of triangular carnival flags."""
    painter.save()
    painter.setRenderHint(QPainter.Antialiasing)
    painter.setPen(QPen(INK, 1.4))
    painter.setBrush(Qt.NoBrush)
    rope = QPainterPath(QPointF(left, top))
    rope.quadTo(QPointF((left + right) / 2, top + sag * 2), QPointF(right, top))
    painter.drawPath(rope)
    for index in range(count):
        t = (index + 0.5) / count
        x = left + (right - left) * t
        y = top + sag * 4 * t * (1 - t)
        flag = QPainterPath(QPointF(x - 9, y))
        flag.lineTo(x + 9, y)
        flag.lineTo(x, y + 20)
        flag.closeSubpath()
        painter.setBrush(colors[index % len(colors)])
        painter.drawPath(flag)
    painter.restore()


def harlequin_backdrop(width, height):
    """Plum harlequin diamonds with faint sparkles; cached by the caller per window size."""
    pixmap = QPixmap(max(1, width), max(1, height))
    pixmap.fill(PLUM)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing)
    size = 46
    for row in range(-1, height // (size // 2) + 2):
        for col in range(-1, width // size + 2):
            cx = col * size + (size / 2 if row % 2 else 0)
            cy = row * size / 2
            diamond = QPainterPath(QPointF(cx, cy - size / 2))
            for px, py in ((cx + size / 2, cy), (cx, cy + size / 2), (cx - size / 2, cy)):
                diamond.lineTo(px, py)
            diamond.closeSubpath()
            painter.fillPath(diamond, PLUM_LIGHT if row % 2 else QColor("#2C1A38"))
    for index in range(width * height // 26000):
        x = (index * 977) % max(1, width)
        y = (index * 541) % max(1, height)
        draw_star(painter, x, y, 3 + index % 4, QColor(255, 204, 51, 70))
    painter.end()
    return pixmap


def paper_texture(width, height, base=CREAM):
    """Retro paper: cream base with a soft vignette and speckles; cached by the caller per size."""
    pixmap = QPixmap(max(1, width), max(1, height))
    pixmap.fill(base)
    painter = QPainter(pixmap)
    vignette = QRadialGradient(QPointF(width / 2, height / 2), max(width, height) * 0.75)
    vignette.setColorAt(0, QColor(255, 255, 255, 0))
    vignette.setColorAt(1, QColor(160, 110, 40, 60))
    painter.fillRect(0, 0, width, height, vignette)
    painter.setPen(QColor(120, 80, 30, 28))
    for index in range(width * height // 180):
        painter.drawPoint((index * 7919) % max(1, width), (index * 104729) % max(1, height))
    painter.end()
    return pixmap


class Layer:
    """Static decoration rendered once per key into a transparent, DPI-aware pixmap."""

    def __init__(self):
        self._key, self._pixmap = None, None

    def get(self, widget, key, draw):
        ratio = widget.devicePixelRatioF()
        key = (key, widget.width(), widget.height(), ratio)
        if key != self._key:
            pixmap = QPixmap(max(1, int(widget.width() * ratio)), max(1, int(widget.height() * ratio)))
            pixmap.setDevicePixelRatio(ratio)
            pixmap.fill(Qt.transparent)
            painter = QPainter(pixmap)
            painter.setRenderHints(QPainter.Antialiasing | QPainter.TextAntialiasing)
            draw(painter)
            painter.end()
            self._key, self._pixmap = key, pixmap
        return self._pixmap


# Widgets -----------------------------------------------------------------
class Backdrop(QWidget):
    """Root widget: harlequin backdrop, cached so resizes are the only repaint cost."""

    def __init__(self):
        super().__init__()
        self._cache = None

    def paintEvent(self, _event):
        if self._cache is None or self._cache.size() != self.size():
            self._cache = harlequin_backdrop(self.width(), self.height())
        painter = QPainter(self)
        painter.drawPixmap(0, 0, self._cache)
        painter.end()


class TicketButton(QPushButton):
    """A carnival-ticket button that tilts on hover and squashes when pressed."""

    STYLES = {"red": (RED, CREAM), "gold": (GOLD, INK), "blue": (BLUE, CREAM), "cream": (CREAM, INK),
              "pink": (PINK, INK), "plum": (PLUM_LIGHT, CREAM)}

    def __init__(self, text, on_click, tip="", style="cream", height=40):
        super().__init__(text)
        self._style, self._active, self._hover = style, False, False
        self.setFocusPolicy(Qt.NoFocus)  # keys always reach the window shortcuts
        self.setToolTip(tip)
        self.setCursor(Qt.PointingHandCursor)
        self.setFixedHeight(height)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.clicked.connect(on_click)

    def set_style(self, style):
        if style != self._style:
            self._style = style
            self.update()

    def set_active(self, active):
        if active != self._active:
            self._active = active
            self.update()

    def enterEvent(self, event):
        self._hover = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event):
        self._hover = False
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, _event):
        background, foreground = self.STYLES["gold" if self._active else self._style]
        if not self.isEnabled():
            background, foreground = QColor("#5A4A60"), QColor("#B9ABBE")
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        rect = QRectF(self.rect()).adjusted(4, 3, -5, -5)
        painter.translate(rect.center())
        if self.isDown():
            painter.scale(0.96, 0.9)
        elif self._hover and self.isEnabled():
            painter.rotate(-1.5)
        painter.translate(-rect.center())
        shape = ticket_path(rect, notch=6)
        painter.fillPath(shape.translated(2, 3), QColor(0, 0, 0, 100))
        painter.fillPath(shape, background)
        painter.setPen(QPen(INK, 1.6))
        painter.drawPath(shape)
        inner = rect.adjusted(9, 4, -9, -4)
        painter.setPen(QPen(foreground, 1, Qt.DashLine))
        painter.drawRoundedRect(inner, 3, 3)
        painter.setPen(foreground)
        face = font("serif", 15)
        while QFontMetricsF(face).horizontalAdvance(self.text()) > inner.width() - 6 and face.pixelSize() > 10:
            face.setPixelSize(face.pixelSize() - 1)
        painter.setFont(face)
        painter.drawText(inner, Qt.AlignCenter, self.text())
        painter.end()


class PaperCard(QFrame):
    """Cream poster card with a gold double border and a theatrical title plate."""

    def __init__(self, title, subtitle=""):
        super().__init__()
        self._title, self._subtitle, self._layer = title, subtitle, Layer()
        self.body = QVBoxLayout(self)
        self.body.setContentsMargins(18, 64 if subtitle else 50, 18, 16)
        self.body.setSpacing(8)

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.drawPixmap(0, 0, self._layer.get(self, self._title, self._paint_card))
        painter.end()

    def _paint_card(self, painter):
        rect = QRectF(self.rect()).adjusted(3, 3, -5, -6)
        shape = QPainterPath()
        shape.addRoundedRect(rect, 10, 10)
        painter.fillPath(shape.translated(3, 4), QColor(0, 0, 0, 120))
        painter.save()
        painter.setClipPath(shape)
        painter.drawPixmap(0, 0, paper_texture(self.width(), self.height()))
        painter.restore()
        painter.setPen(QPen(GOLD_DARK, 3))
        painter.drawPath(shape)
        painter.setPen(QPen(GOLD_DARK, 1))
        painter.drawRoundedRect(rect.adjusted(6, 6, -6, -6), 6, 6)
        for x, y in ((rect.left() + 6, rect.top() + 6), (rect.right() - 6, rect.top() + 6),
                     (rect.left() + 6, rect.bottom() - 6), (rect.right() - 6, rect.bottom() - 6)):
            draw_star(painter, x, y, 7, RED)
        plate = QRectF(rect.left() + 20, rect.top() + 12, rect.width() - 40, 30)
        outlined_text(painter, plate, self._title, font("display", 21), RED, INK, GOLD, stroke=2.2)
        if self._subtitle:
            painter.setPen(BLUE)
            painter.setFont(font("serif", 14))
            painter.drawText(QRectF(rect.left() + 12, plate.bottom() + 1, rect.width() - 24, 18), Qt.AlignCenter,
                             self._subtitle)


class LoveOMeter(QWidget):
    """Carnival strength-tester: the fill is the backend's real hug-evidence progress (0..1)."""

    def __init__(self):
        super().__init__()
        self._value, self._label = 0.0, "N/A"
        self.setFixedHeight(66)

    def set_value(self, value, label):
        if (value, label) != (self._value, self._label):
            self._value, self._label = value, label
            self.update()

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        tube = QRectF(44, 16, self.width() - 56, 22)
        body = QPainterPath()
        body.addRoundedRect(tube, 11, 11)
        painter.fillPath(body, QColor("#F6DDB0"))
        if self._value > 0:
            fill = QRectF(tube.left(), tube.top(), tube.width() * min(1.0, self._value), tube.height())
            gradient = QLinearGradient(tube.topLeft(), tube.topRight())
            gradient.setColorAt(0, BLUE)
            gradient.setColorAt(0.55, PINK)
            gradient.setColorAt(1, RED)
            clip = QPainterPath()
            clip.addRect(fill)
            painter.fillPath(body.intersected(clip), QBrush(gradient))
        painter.setPen(QPen(INK, 2))
        painter.setBrush(Qt.NoBrush)
        painter.drawPath(body)
        for tick in range(1, 10):
            x = tube.left() + tube.width() * tick / 10
            painter.drawLine(QPointF(x, tube.bottom() - 6), QPointF(x, tube.bottom()))
        draw_broken_heart(painter, 20, 30, 30, 0.12 if self._value >= 1 else 0.0, RED if self._value else PINK)
        painter.setPen(INK)
        painter.setFont(font("body", 11))
        labels = QRectF(tube.left(), tube.bottom() + 4, tube.width(), 20)
        painter.drawText(labels, Qt.AlignLeft, "mild yearning")
        painter.setFont(font("serif", 14))
        painter.drawText(labels, Qt.AlignRight, self._label)
        painter.end()


def ink_label(text="", size=13, kind="body", color=INK, wrap=True):
    label = QLabel(text)
    label.setFont(font(kind, size))
    label.setStyleSheet(f"color: {color.name()}; background: transparent;")
    label.setWordWrap(wrap)
    return label
