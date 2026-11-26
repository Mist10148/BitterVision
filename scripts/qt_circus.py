"""Gothic circus design system for the Qt operator dashboard: tokens, fonts, tickets, cabinet panels, gauge.

Everything here is presentation only. Expensive decoration is painted once into cached
pixmaps (`Layer`); nothing touches the OpenCV processing loop.
"""

import math
from pathlib import Path
import sys

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (QColor, QFont, QFontDatabase, QFontMetricsF, QLinearGradient, QPainter, QPainterPath,
                           QPen, QPixmap, QRadialGradient)
from PySide6.QtWidgets import QFrame, QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget

FONT_DIR = Path(__file__).resolve().parents[1] / "assets" / "fonts"

# Design tokens ------------------------------------------------------------
MIDNIGHT, CHARCOAL = QColor("#100D10"), QColor("#191419")
VELVET, CHERRY = QColor("#861E2D"), QColor("#48151F")
GOLD, GOLD_LIGHT = QColor("#B99A5E"), QColor("#DCC18A")
PARCHMENT, FADED = QColor("#E5D5B5"), QColor("#A79B89")
PLUM, EMERALD, ROSE, BLOOD = QColor("#302039"), QColor("#315747"), QColor("#9E526D"), QColor("#B9363E")
AMBER, BRASS_DARK, INK = QColor("#B5843E"), QColor("#6E5A33"), QColor("#0A070A")
FONTS = {"display": "Georgia", "serif": "Georgia", "body": "Segoe UI", "mono": "Consolas"}


def load_fonts():
    """Register the bundled OFL fonts; fall back to installed faces if they are missing."""
    for key, filename, fallback in (("display", "Rye-Regular.ttf", "Georgia"),
                                    ("serif", "Cinzel-Variable.ttf", "Georgia")):
        font_id = QFontDatabase.addApplicationFont(str(FONT_DIR / filename))
        families = QFontDatabase.applicationFontFamilies(font_id) if font_id >= 0 else []
        FONTS[key] = families[0] if families else fallback
    installed = set(QFontDatabase.families())
    FONTS["mono"] = next((f for f in ("Cascadia Mono", "Consolas", "Courier New") if f in installed), "monospace")
    return FONTS


def font(kind, size, bold=False, spacing=0.0):
    face = QFont(FONTS[kind])
    face.setPixelSize(max(1, int(size)))
    face.setBold(bold)
    if spacing:
        face.setLetterSpacing(QFont.AbsoluteSpacing, spacing)
    return face


def fit(face, text, width, minimum=8):
    """Shrink `face` until `text` fits in `width`."""
    while QFontMetricsF(face).horizontalAdvance(text) > width and face.pixelSize() > minimum:
        face.setPixelSize(face.pixelSize() - 1)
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


def alpha(color, value):
    tinted = QColor(color)
    tinted.setAlpha(int(value))
    return tinted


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


def draw_diamond(painter, cx, cy, radius, color=GOLD):
    path = QPainterPath(QPointF(cx, cy - radius))
    for x, y in ((cx + radius, cy), (cx, cy + radius), (cx - radius, cy)):
        path.lineTo(x, y)
    path.closeSubpath()
    painter.fillPath(path, color)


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


def draw_broken_heart(painter, cx, cy, size, split=0.0, color=BLOOD):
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
    painter.setPen(QPen(GOLD, max(1.0, size * 0.06)))
    painter.setBrush(color)
    for half, dx in ((left, -split), (right, split)):
        painter.save()
        painter.translate(cx + dx * size, cy + abs(dx) * size * 0.3)
        painter.rotate(dx * 60)
        painter.translate(-cx, -cy)
        painter.drawPath(half)
        painter.restore()


def ticket_path(rect, cut=6.0, stub_x=None, notch=3.5):
    """Admission ticket: clipped corners, plus half-moon perforation bites where the stub tears off."""
    path = QPainterPath(QPointF(rect.left() + cut, rect.top()))
    for x, y in ((rect.right() - cut, rect.top()), (rect.right(), rect.top() + cut),
                 (rect.right(), rect.bottom() - cut), (rect.right() - cut, rect.bottom()),
                 (rect.left() + cut, rect.bottom()), (rect.left(), rect.bottom() - cut),
                 (rect.left(), rect.top() + cut)):
        path.lineTo(x, y)
    path.closeSubpath()
    if stub_x is not None:
        for y in (rect.top(), rect.bottom()):
            bite = QPainterPath()
            bite.addEllipse(QPointF(stub_x, y), notch, notch)
            path = path.subtracted(bite)
    return path


def ribbon_path(rect, notch=14.0):
    """A plaque with swallow-tail notched ends."""
    path = QPainterPath(QPointF(rect.left(), rect.top()))
    for x, y in ((rect.right(), rect.top()), (rect.right() - notch, rect.center().y()),
                 (rect.right(), rect.bottom()), (rect.left(), rect.bottom()),
                 (rect.left() + notch, rect.center().y())):
        path.lineTo(x, y)
    path.closeSubpath()
    return path


def engraved_frame(painter, rect, color=GOLD, corner=10.0, inset=4.0):
    """Thin double brass rule with engraved corner brackets and diamonds."""
    painter.save()
    painter.setBrush(Qt.NoBrush)
    painter.setPen(QPen(alpha(color, 220), 1.2))
    painter.drawRect(rect)
    painter.setPen(QPen(alpha(color, 110), 0.8))
    painter.drawRect(rect.adjusted(inset, inset, -inset, -inset))
    painter.setPen(QPen(GOLD_LIGHT, 1.6))
    for x, y, sx, sy in ((rect.left(), rect.top(), 1, 1), (rect.right(), rect.top(), -1, 1),
                         (rect.left(), rect.bottom(), 1, -1), (rect.right(), rect.bottom(), -1, -1)):
        painter.drawLine(QPointF(x, y + sy * corner), QPointF(x, y))
        painter.drawLine(QPointF(x, y), QPointF(x + sx * corner, y))
        draw_diamond(painter, x + sx * inset, y + sy * inset, 2.4, GOLD_LIGHT)
    painter.restore()


def ornament_rule(painter, cx, y, half_width, color=GOLD):
    """Line, diamond, line: the cabinet's engraved divider."""
    painter.save()
    painter.setPen(QPen(alpha(color, 150), 1))
    painter.drawLine(QPointF(cx - half_width, y), QPointF(cx - 8, y))
    painter.drawLine(QPointF(cx + 8, y), QPointF(cx + half_width, y))
    draw_diamond(painter, cx, y, 3.5, color)
    draw_diamond(painter, cx - half_width, y, 1.8, color)
    draw_diamond(painter, cx + half_width, y, 1.8, color)
    painter.restore()


def draw_bulbs(painter, points, phase, radius=2.4, every=4, lit=GOLD_LIGHT, dim=QColor("#4A3A26")):
    """Restrained marquee bulbs: a slow chase of warm points, no big glow."""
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
        glow.setColorAt(0, QColor(220, 193, 138, 110))
        glow.setColorAt(1, QColor(220, 193, 138, 0))
        painter.setBrush(glow)
        painter.drawEllipse(center, extent, extent)
    painter.setBrush(color)
    painter.drawEllipse(center, radius, radius)


def wallpaper(width, height):
    """Midnight damask: a faint diamond lattice, sparse star glints and a vignette. Cached per size."""
    pixmap = QPixmap(max(1, width), max(1, height))
    pixmap.fill(MIDNIGHT)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing)
    painter.setPen(QPen(QColor(185, 154, 94, 11), 1))
    size = 56
    for offset in range(-height, width + height, size):
        painter.drawLine(QPointF(offset, 0), QPointF(offset + height, height))
        painter.drawLine(QPointF(offset, height), QPointF(offset + height, 0))
    for index in range(width * height // 60000):
        draw_star(painter, (index * 977) % max(1, width), (index * 541) % max(1, height), 2 + index % 3,
                  QColor(220, 193, 138, 26))
    vignette = QRadialGradient(QPointF(width / 2, height * 0.4), max(width, height) * 0.75)
    vignette.setColorAt(0, QColor(48, 32, 57, 40))
    vignette.setColorAt(1, QColor(0, 0, 0, 120))
    painter.fillRect(0, 0, width, height, vignette)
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
    """Root widget: midnight damask wallpaper, cached so resizes are the only repaint cost."""

    def __init__(self):
        super().__init__()
        self._cache = None

    def paintEvent(self, _event):
        if self._cache is None or self._cache.size() != self.size():
            self._cache = wallpaper(self.width(), self.height())
        painter = QPainter(self)
        painter.drawPixmap(0, 0, self._cache)
        painter.end()


class TicketButton(QPushButton):
    """A vintage admission ticket: dark cardstock, coloured border, a torn-off stub holding the shortcut.

    The label stays the button's text; `shortcut` and `caption` are printed decoration only.
    """

    # style: (cardstock, border)
    STYLES = {"crimson": (QColor("#2B0F16"), QColor("#8E3A46")), "parchment": (QColor("#28231B"), QColor("#8C7A55")),
              "plum": (QColor("#21172B"), QColor("#6B4C7C")), "rose": (QColor("#28151E"), ROSE),
              "emerald": (QColor("#13211B"), QColor("#4E7F69")), "gold": (QColor("#2A2214"), GOLD),
              "charcoal": (CHARCOAL, QColor("#5C4C3C"))}

    def __init__(self, text, on_click, tip="", style="parchment", height=34, shortcut="", caption=""):
        super().__init__(text)
        self._style, self._active, self._hover = style, False, False
        self._shortcut, self._caption, self._layer = shortcut, caption, Layer()
        # Tab reaches every ticket; letter keys still fall through to the window's shortcuts.
        self.setFocusPolicy(Qt.TabFocus)
        self.setToolTip(tip)
        self.setAccessibleName(f"{text} ({shortcut})" if shortcut else text)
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
        state = (self.text(), self._style, self._active, self._hover and self.isEnabled(), self.isDown(),
                 self.isEnabled(), self.hasFocus())
        painter = QPainter(self)
        painter.drawPixmap(0, 0, self._layer.get(self, state, self._paint_ticket))
        painter.end()

    def _paint_ticket(self, painter):
        card, border = self.STYLES[self._style]
        hover, down, enabled = self._hover and self.isEnabled(), self.isDown(), self.isEnabled()
        rect = QRectF(self.rect()).adjusted(2, 2, -2, -3)
        if down:
            rect = rect.adjusted(1.5, 1.5, -1.5, -0.5)
        elif hover:
            rect = rect.translated(0, -1)
        narrow = rect.width() < 200
        stub = (24.0 if narrow else 34.0) if self._shortcut else 0.0
        stub_x = rect.right() - stub if stub else None
        shape = ticket_path(rect, 5.0, stub_x)
        if not down:
            painter.fillPath(shape.translated(0, 2), QColor(0, 0, 0, 110 if hover else 80))
        top = card.lighter(135 if self._active else (122 if hover else 112))
        gradient = QLinearGradient(rect.topLeft(), rect.bottomLeft())
        gradient.setColorAt(0, top)
        gradient.setColorAt(1, card)
        painter.fillPath(shape, gradient)
        edge = GOLD_LIGHT if (self._active or hover) else border
        if not enabled:
            edge = alpha(border, 90)
        painter.setPen(QPen(edge, 1.8 if self._active else 1.1))
        painter.setBrush(Qt.NoBrush)
        painter.drawPath(shape)
        painter.setPen(QPen(alpha(edge, 70), 0.8))
        painter.drawPath(ticket_path(rect.adjusted(3, 3, -3, -3), 3.5))
        text_color = PARCHMENT if enabled else alpha(FADED, 150)
        if stub:
            painter.setPen(QPen(alpha(edge, 150), 1, Qt.DotLine))
            painter.drawLine(QPointF(stub_x, rect.top() + 5), QPointF(stub_x, rect.bottom() - 5))
            painter.setPen(GOLD_LIGHT if enabled else alpha(FADED, 150))
            painter.setFont(font("serif", 11, bold=True))
            painter.drawText(QRectF(stub_x, rect.top(), stub, rect.height()), Qt.AlignCenter, self._shortcut.upper())
        if self._active:
            # The punched hole of an admitted ticket.
            painter.setPen(QPen(GOLD_LIGHT, 1.2))
            painter.setBrush(MIDNIGHT)
            painter.drawEllipse(QPointF(rect.left() + 9, rect.top() + 9), 3.2, 3.2)
        pad = 5 if narrow else 8
        label = QRectF(rect.left() + pad, rect.top(), rect.width() - stub - 2 * pad, rect.height())
        text = self.text().upper()
        if self._caption:
            painter.setPen(alpha(GOLD, 220) if enabled else alpha(FADED, 140))
            painter.setFont(font("mono", 9, spacing=1.0))
            painter.drawText(QRectF(label.left(), rect.top() + 3, label.width(), 13), Qt.AlignCenter, self._caption)
            # Narrow collectible tickets wrap their name; size to the longest word.
            label = QRectF(label.left(), rect.top() + 15, label.width(), rect.height() - 17)
            face = fit(font("serif", 11, bold=True, spacing=0.4), max(text.split(), key=len), label.width(), 7)
            painter.setPen(text_color)
            painter.setFont(face)
            painter.drawText(label, Qt.AlignCenter | Qt.TextWordWrap, text)
        else:
            painter.setPen(text_color)
            painter.setFont(fit(font("serif", 12, bold=True, spacing=0.0 if narrow else 0.6), text, label.width(), 7))
            painter.drawText(label, Qt.AlignCenter, text)
        if self.hasFocus():
            painter.setPen(QPen(GOLD_LIGHT, 1, Qt.DashLine))
            painter.setBrush(Qt.NoBrush)
            painter.drawRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5))


class CabinetSection(QFrame):
    """One compartment of the ringmaster's cabinet: dark panel, brass hairline, engraved title."""

    HEADER = 50

    def __init__(self, title, subtitle=""):
        super().__init__()
        self._title, self._subtitle, self._layer = title, subtitle, Layer()
        self.body = QVBoxLayout(self)
        self.body.setContentsMargins(12, self.HEADER + (14 if subtitle else 0), 12, 12)
        self.body.setSpacing(5)

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.drawPixmap(0, 0, self._layer.get(self, self._title, self._paint_panel))
        painter.end()

    def _paint_panel(self, painter):
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        gradient = QLinearGradient(rect.topLeft(), rect.bottomLeft())
        gradient.setColorAt(0, QColor(30, 23, 29, 235))
        gradient.setColorAt(1, QColor(20, 15, 19, 235))
        painter.fillRect(rect, gradient)
        engraved_frame(painter, rect, BRASS_DARK, corner=9, inset=3)
        painter.setPen(GOLD_LIGHT)
        painter.setFont(fit(font("serif", 17, bold=True, spacing=0.8), self._title, rect.width() - 30, 11))
        painter.drawText(QRectF(rect.left(), rect.top() + 8, rect.width(), 26), Qt.AlignCenter, self._title)
        ornament_rule(painter, rect.center().x(), rect.top() + 40, min(90.0, rect.width() / 3))
        if self._subtitle:
            painter.setPen(FADED)
            face = font("body", 11)
            face.setItalic(True)
            painter.setFont(face)
            painter.drawText(QRectF(rect.left() + 10, rect.top() + 45, rect.width() - 20, 18), Qt.AlignCenter,
                             self._subtitle)


ZONES = ((0.25, "Blissfully Unaware"), (0.5, "Mild Yearning"), (0.75, "Suspiciously Close"),
         (1.01, "Tragically Romantic"))
ZONE_COLORS = (EMERALD, AMBER, ROSE, BLOOD)


def zone_name(value):
    """Theatrical name for a hug-timer fraction. Presentation only, not a measure of feeling."""
    return next(name for limit, name in ZONES if value < limit)


class LoveOMeter(QWidget):
    """Brass pressure gauge: the needle is the backend's real hug-confirmation progress (0..1).

    `set_value` stores the real value at once; `step` only eases the drawn needle toward it.
    """

    def __init__(self):
        super().__init__()
        self._value, self._label, self._shown = 0.0, "calm", 0.0
        self._layer = Layer()
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setFixedHeight(132)

    def set_value(self, value, label):
        if (value, label) != (self._value, self._label):
            self._value, self._label = value, label
            self.update()

    def step(self, animate):
        target = max(0.0, min(1.0, self._value))
        if abs(target - self._shown) < 0.002:
            return
        self._shown = self._shown + (target - self._shown) * 0.35 if animate else target
        self.update()

    def _geometry(self):
        radius = max(30.0, min(self.width() / 2 - 40, self.height() - 46))
        return QPointF(self.width() / 2, radius + 8), radius

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.drawPixmap(0, 0, self._layer.get(self, "gauge", self._paint_face))
        center, radius = self._geometry()
        angle = math.pi * (1 - self._shown)
        tip = QPointF(center.x() + math.cos(angle) * radius * 0.78, center.y() - math.sin(angle) * radius * 0.78)
        tail = QPointF(center.x() - math.cos(angle) * 9, center.y() + math.sin(angle) * 9)
        painter.setPen(QPen(QColor(0, 0, 0, 120), 4, Qt.SolidLine, Qt.RoundCap))
        painter.drawLine(tail + QPointF(1, 2), tip + QPointF(1, 2))
        painter.setPen(QPen(GOLD_LIGHT, 2.2, Qt.SolidLine, Qt.RoundCap))
        painter.drawLine(tail, tip)
        hub = QRadialGradient(center - QPointF(2, 2), 9)
        hub.setColorAt(0, GOLD_LIGHT)
        hub.setColorAt(1, BRASS_DARK)
        painter.setPen(QPen(INK, 1))
        painter.setBrush(hub)
        painter.drawEllipse(center, 6.5, 6.5)
        engaged = self._label != "calm"
        readout = f"{zone_name(self._value)}  ·  {self._label}" if engaged else "Blissfully Unaware  ·  calm"
        painter.setPen(GOLD_LIGHT if engaged else FADED)
        painter.setFont(fit(font("serif", 12, bold=True), readout, self.width() - 10, 9))
        painter.drawText(QRectF(0, center.y() + 18, self.width(), 20), Qt.AlignCenter, readout)
        painter.end()

    def _paint_face(self, painter):
        center, radius = self._geometry()
        outer = QRectF(center.x() - radius, center.y() - radius, radius * 2, radius * 2)
        face = QPainterPath(center)
        face.arcTo(outer, 0, 180)
        face.closeSubpath()
        shade = QRadialGradient(center, radius)
        shade.setColorAt(0, QColor("#241A20"))
        shade.setColorAt(1, QColor("#120D11"))
        painter.fillPath(face, shade)
        rim = QLinearGradient(outer.topLeft(), outer.bottomRight())
        rim.setColorAt(0, GOLD_LIGHT)
        rim.setColorAt(0.5, GOLD)
        rim.setColorAt(1, BRASS_DARK)
        painter.setPen(QPen(rim, 4.5, Qt.SolidLine, Qt.FlatCap))
        painter.setBrush(Qt.NoBrush)
        painter.drawArc(outer, 0, 180 * 16)
        painter.drawLine(QPointF(outer.left() - 2, center.y()), QPointF(outer.right() + 2, center.y()))
        band = outer.adjusted(9, 9, -9, -9)
        for index, color in enumerate(ZONE_COLORS):
            painter.setPen(QPen(color, 7, Qt.SolidLine, Qt.FlatCap))
            painter.drawArc(band, int((180 - 45 * (index + 1)) * 16) + 8, 45 * 16 - 16)
        for tick in range(21):
            angle = math.pi * tick / 20
            major = tick % 5 == 0
            r0, r1 = radius - 17, radius - (25 if major else 21)
            painter.setPen(QPen(GOLD_LIGHT if major else alpha(GOLD, 150), 1.4 if major else 0.8))
            painter.drawLine(QPointF(center.x() + math.cos(angle) * r0, center.y() - math.sin(angle) * r0),
                             QPointF(center.x() + math.cos(angle) * r1, center.y() - math.sin(angle) * r1))
        draw_broken_heart(painter, center.x(), center.y() - radius * 0.42, max(7.0, radius * 0.16), 0.1,
                          alpha(BLOOD, 200))
        painter.setPen(FADED)
        painter.setFont(font("serif", 9, bold=True, spacing=0.8))
        painter.drawText(QRectF(outer.left() - 40, center.y() - 13, 36, 14), Qt.AlignRight | Qt.AlignVCenter,
                         "CALM")
        painter.drawText(QRectF(outer.right() + 4, center.y() - 13, 40, 14), Qt.AlignLeft | Qt.AlignVCenter,
                         "TRAGIC")


def ink_label(text="", size=13, kind="body", color=PARCHMENT, wrap=True):
    label = QLabel(text)
    label.setFont(font(kind, size))
    label.setStyleSheet(f"color: {color.name()}; background: transparent;")
    label.setWordWrap(wrap)
    return label
