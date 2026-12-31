"""Paginated, searchable Qt print layout shared by preview, PDF and printers."""

from functools import lru_cache
from math import floor

from gui.qt import Qt
from gui.qt import QtCore as C
from gui.qt import QtGui as G

INK = "#143445"
TEAL = "#006c65"
GRAY = "#476374"
LIGHT = "#eef4f6"
ALERT = "#9b351d"
LEFT, WIDTH, PAPER = 78, 1044, 1200


@lru_cache(maxsize=48)
def font(size, bold=False, mono=False):
    f = (
        G.QFontDatabase.systemFont(G.QFontDatabase.SystemFont.FixedFont)
        if mono
        else G.QFont("Arial")
    )
    f.setPixelSize(size)
    f.setBold(bold)
    f.setHintingPreference(G.QFont.HintingPreference.PreferNoHinting)
    return f


def wrapped(value, width, size, bold=False, mono=False):
    """Split long identifiers and preserve explicit newlines in solver output."""
    metrics = G.QFontMetricsF(font(size, bold, mono))
    lines = []
    for line in str(value).expandtabs(4).split("\n"):
        while metrics.horizontalAdvance(line) > width:
            lo, hi = 1, len(line)
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if metrics.horizontalAdvance(line[:mid]) <= width:
                    lo = mid
                else:
                    hi = mid - 1
            cut = line.rfind(" ", 1, lo + 1)
            cut = cut if cut > lo // 2 else lo
            lines.append(line[:cut])
            line = line[cut:].lstrip()
        lines.append(line)
    return lines


class Book:
    """Layout in fixed design coordinates, independent of printer DPI."""

    def __init__(self, title, revision, date, paper):
        self.paper = G.QPageSize(getattr(G.QPageSize.PageSizeId, paper))
        mm = self.paper.size(G.QPageSize.Unit.Millimeter)
        self.height = round(PAPER * mm.height() / mm.width())
        self.bottom = self.height - 108
        self.title = title
        self.revision = revision
        self.date = date
        self.pages = []
        self.titles = []

    def page(self, heading, section=""):
        self.ops = []
        self.pages.append(self.ops)
        self.titles.append(
            f"{section}   /   {heading}" if section.startswith("Stage") else heading
        )
        self.section = section
        self.heading = heading
        self.rect(LEFT, 54, WIDTH, 5, TEAL)
        self.text(LEFT, 95, "GEO  /  FREEWARE", 19, TEAL, True)
        self.text(LEFT + 238, 95, self.title, 18, GRAY, limit=550)
        self.text(LEFT + 819, 95, self.date, 17, GRAY)
        self.text(LEFT, 151, section.upper(), 17, TEAL, True, limit=WIDTH)
        self.y = 205
        for line in wrapped(heading, WIDTH, 36, True):
            self.text(LEFT, self.y, line, 36, INK, True)
            self.y += 45
        self.y += 5

    def more(self):
        self.page(
            self.heading,
            self.section + "  /  continued"
            if not self.section.endswith("continued")
            else self.section,
        )

    def ensure(self, height):
        if self.y + height > self.bottom:
            self.more()

    def rect(self, x, y, w, h, color):
        self.ops.append(("box", x, y, w, h, color))

    def text(self, x, y, value, size=19, color=INK, bold=False, mono=False, limit=None):
        value = str(value).replace("\n", " ")
        if limit:
            value = G.QFontMetricsF(font(size, bold, mono)).elidedText(
                value, Qt.TextElideMode.ElideRight, limit
            )
        self.ops.append(("text", x, y, value, size, color, bold, mono))

    def sub(self, value, keep=95):
        self.ensure(55 + keep)
        self.text(LEFT, self.y + 27, value, 23, TEAL, True, limit=WIDTH)
        self.y += 49

    def paragraph(self, value, *, alert=False, mono=False):
        size = 17 if mono else 20
        step = 24 if mono else 29
        for text in wrapped(value, WIDTH - 15, size, False, mono):
            self.ensure(step)
            self.text(
                LEFT, self.y + size, text, size, ALERT if alert else INK, False, mono
            )
            self.y += step
        self.y += 16

    def table(self, labels, rows, shares=None):
        widths = (
            [WIDTH * x for x in shares]
            if shares
            else [WIDTH / len(labels)] * len(labels)
        )

        def cells(row, bold):
            return [
                wrapped(v, w - 24, 18, bold) for v, w in zip(row, widths, strict=True)
            ]

        def draw(values, height, color, header=False):
            self.rect(LEFT, self.y, WIDTH, height, color)
            x = LEFT
            for lines, width in zip(values, widths):
                for j, text in enumerate(lines):
                    self.text(
                        x + 10,
                        self.y + 24 + j * 24,
                        text,
                        18,
                        "white" if header else INK,
                        header,
                    )
                x += width
            self.y += height
            self.rect(LEFT, self.y, WIDTH, 1, "#cfdee3")

        heads = cells(labels, True)
        hh = max(map(len, heads)) * 24 + 12
        need_header = True
        for i, row in enumerate(rows):
            grid = cells(row, False)
            while max(map(len, grid)):
                n = max(map(len, grid))
                if (
                    self.y + (hh if need_header else 0) + min(n, 16) * 24 + 12
                    > self.bottom
                ):
                    self.more()
                    need_header = True
                if need_header:
                    draw(heads, hh, INK, True)
                    need_header = False
                count = min(n, floor((self.bottom - self.y - 12) / 24))
                if count < 1:
                    raise ValueError("A heading is too long to fit a printable table.")
                draw(
                    [a[:count] for a in grid],
                    count * 24 + 12,
                    LIGHT if i % 2 == 0 else "#ffffff",
                )
                grid = [a[count:] for a in grid]
        self.y += 22

    def image(self, image, title, max_height=515):
        scale = min(WIDTH / image.width(), max_height / image.height())
        w, h = image.width() * scale, image.height() * scale
        self.ensure(h + 68)
        self.sub(title, h + 12)
        # Store plates compressed. A many-stage report can contain hundreds of maps.
        buf = C.QBuffer()
        buf.open(C.QIODevice.OpenModeFlag.WriteOnly)
        if not image.save(buf, "PNG"):
            raise OSError("Could not prepare a report illustration.")
        self.ops.append(("image", LEFT + (WIDTH - w) / 2, self.y, w, h, buf.data()))
        self.y += h + 19

    def paint(self, painter, index, area):
        painter.save()
        scale = min(area.width() / PAPER, area.height() / self.height)
        painter.translate(
            area.x() + (area.width() - PAPER * scale) / 2,
            area.y() + (area.height() - self.height * scale) / 2,
        )
        painter.scale(scale, scale)
        painter.setRenderHint(G.QPainter.RenderHint.SmoothPixmapTransform)
        painter.setRenderHint(G.QPainter.RenderHint.TextAntialiasing)
        for op in self.pages[index]:
            if op[0] == "box":
                painter.fillRect(C.QRectF(*op[1:5]), G.QColor(op[5]))
            elif op[0] == "image":
                painter.drawImage(C.QRectF(*op[1:5]), G.QImage.fromData(op[5], "PNG"))
            else:
                _, x, y, text, size, color, bold, mono = op
                painter.setFont(font(size, bold, mono))
                painter.setPen(G.QColor(color))
                painter.drawText(C.QPointF(x, y), text)
        y = self.height - 75
        painter.fillRect(C.QRectF(LEFT, y, WIDTH, 2), G.QColor("#d2dfe4"))
        painter.setPen(G.QColor(GRAY))
        painter.setFont(font(16, True))
        label = "CALCULATION REVIEW     /     " + (
            self.revision or "REVISION UNSPECIFIED"
        )
        painter.drawText(
            C.QPointF(LEFT, y + 33),
            G.QFontMetricsF(font(16, True)).elidedText(
                label, Qt.TextElideMode.ElideRight, 830
            ),
        )
        painter.drawText(
            C.QPointF(LEFT + 866, y + 33), f"PAGE   {index + 1}   /   {len(self.pages)}"
        )
        painter.restore()

    def print_to(self, device, first=1, last=None):
        painter = G.QPainter()
        if not painter.begin(device):
            raise OSError("Cannot open the selected output device.")
        try:
            for i in range(first - 1, min(last or len(self.pages), len(self.pages))):
                if i != first - 1 and not device.newPage():
                    raise OSError("Unable to start a new page.")
                self.paint(painter, i, painter.viewport())
        finally:
            painter.end()

    def pdf(self):
        buf = C.QBuffer()
        buf.open(C.QIODevice.OpenModeFlag.WriteOnly)
        writer = G.QPdfWriter(buf)
        writer.setTitle(self.title + " · Calculation review")
        writer.setCreator("geo freeware")
        writer.setPageSize(self.paper)
        writer.setPageMargins(C.QMarginsF(0, 0, 0, 0))
        writer.setResolution(300)
        self.print_to(writer)
        del writer
        return bytes(buf.data())
