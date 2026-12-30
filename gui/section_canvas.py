"""Native, equal-scale section editor. Drag previews stay separate until release."""

import itertools
import math
from copy import deepcopy

from gui import cad
from gui.qt import Qt, Signal
from gui.qt import QtCore as C
from gui.qt import QtGui as G
from gui.qt import QtWidgets as W
from gui.site_model import COLORS, at, insert_station, lines, validate
from soil_regions import material_index

P = C.QPointF
R = C.QRectF
INK = "#183B48"
TEAL = "#007D73"
WATER = "#027AE2"


def ramp():
    stops = [
        (33, 66, 123),
        (36, 130, 168),
        (77, 186, 182),
        (223, 232, 187),
        (251, 192, 93),
        (217, 93, 54),
        (147, 39, 61),
    ]
    return [
        G.QColor(*(round(a + (b - a) * j / 32) for a, b in zip(left, right)), 229)
        for left, right in itertools.pairwise(stops)
        for j in range(32)
    ]


RAMP = ramp()


class SectionCanvas(W.QWidget):
    entityPicked = Signal(str, int)
    completed = Signal(object)
    cancelled = Signal()
    drafting = Signal()
    edited = Signal(object)
    picked = Signal(int, int)
    objectPicked = Signal(str)
    message = Signal(str)
    cursorAt = Signal(str)

    def __init__(self, site):
        super().__init__()
        self.site = site
        self.active = 0
        self.station = 2
        self.tool = "move"
        self.drag = None
        self.pan = None
        self.snap = True
        self.objects = True
        self.draft = []
        self.hover = None
        self.selection = None
        self.focus_key = None
        self.result = None
        self.targets = []
        self.bore_depths = {}
        self.preview_mesh = None
        self.setMinimumSize(380, 300)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.fit()

    def fit(self):
        self.zoom = 1.0
        self.offset = P()
        self.update()

    def transform(self):
        s = self.site
        lo, hi = s["x"][0], s["x"][-1]
        top = max(s["ground"])
        bottom = min(s["layers"][-1]["bottom"])
        for b in s["conditions"]:
            if b["kind"] == "pond":
                top = max(top, b["value"])
        if self.objects:
            for name, on in s["enabled"].items():
                d = {"pile": "length", "wall": "height", "footing": "depth"}.get(
                    cad.kind(name)
                )
                if on and d:
                    obj = s[name]
                    bottom = min(bottom, at(s, s["ground"], obj["x"]) - obj[d])
        if self.result and "slip" in self.result:
            bottom = min(bottom, min(z for _, z in self.result["slip"]))
        # Reserve space for dimensions and the object labels above grade.
        self.frame = R(49, 12, self.width() - 67, self.height() - 63)
        f = self.frame
        self.scale = (
            min((f.width() - 28) / (hi - lo), (f.height() - 100) / (top - bottom))
            * self.zoom
        )
        self.origin = (
            f.center()
            + P(-self.scale * (lo + hi) / 2, 32 + self.scale * (top + bottom) / 2)
            + self.offset
        )

    def pt(self, x, y):
        return self.origin + P(x * self.scale, -y * self.scale)

    def coords(self, pos):
        d = (pos - self.origin) / self.scale
        return d.x(), -d.y()

    def paintEvent(self, event):
        self.transform()
        p = G.QPainter(self)
        p.setRenderHint(G.QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), G.QColor("#ffffff"))
        s = self.preview if self.drag else self.site
        f = self.frame

        def pen(color, w=1, style=Qt.PenStyle.SolidLine):
            p.setPen(G.QPen(G.QColor(color), w, style))

        def label(pt, t, color=INK, size=11, bg=None, bold=False):
            font = G.QFont(self.font())
            font.setPixelSize(size)
            font.setBold(bold)
            p.setFont(font)
            box = R(0, 0, p.fontMetrics().horizontalAdvance(t) + 14, size + 10)
            box.moveCenter(pt)
            if bg:
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(G.QColor(bg))
                p.drawRoundedRect(box, 4, 4)
            pen(color)
            p.drawText(box, Qt.AlignmentFlag.AlignCenter, t)
            return box

        def points(ys):
            return [self.pt(x, z) for x, z in zip(s["x"], ys)]

        def line(a, b, col, w=1):
            pen(col, w)
            p.drawLine(a, b)

        # Metric spacing on screen follows a 1, 2, 5 sequence in model feet.
        tick = 10 ** math.floor(math.log10(58 / self.scale))
        tick *= next(m for m in [1, 2, 5, 10] if tick * m * self.scale >= 58)
        left, top = self.coords(f.topLeft())
        right, bottom = self.coords(f.bottomRight())
        p.fillRect(f, G.QColor("#f7fafc"))
        for axis, lo, hi in [(0, left, right), (1, bottom, top)]:
            for j in range(math.ceil(2 * lo / tick), math.floor(2 * hi / tick) + 1):
                v = j * tick / 2
                col = "#dce6ec" if j % 2 == 0 else "#eaf0f4"
                if axis == 0:
                    x = self.pt(v, 0).x()
                    line(P(x, f.top()), P(x, f.bottom()), col)
                    if j % 2 == 0:
                        label(P(x, f.bottom() + 14), f"{v:g}", "#607987")
                else:
                    y = self.pt(0, v).y()
                    line(P(f.left(), y), P(f.right(), y), col)
                    if j % 2 == 0:
                        label(P(30, y), f"{v:g}", "#607987")
        label(P(f.center().x(), f.bottom() + 36), "Station (ft)", "#506A78", 12)
        p.save()
        p.translate(9, f.center().y())
        p.rotate(-90)
        label(P(), "Elevation (ft)", "#506A78", 12)
        p.restore()
        p.setClipRect(f)
        ground = s["ground"]
        self.targets = []
        above = ground
        for i, lay in enumerate(s["layers"]):
            below = lay["bottom"]
            poly = G.QPolygonF(points(above) + points(below)[::-1])
            pen("#694C3F48", 1.1)
            p.setBrush(G.QColor(COLORS[lay["color"]]))
            p.drawPolygon(poly)
            # Geological textures distinguish sand from clay even without color.
            path = G.QPainterPath()
            path.addPolygon(poly)
            p.save()
            p.setClipPath(path, Qt.ClipOperation.IntersectClip)
            pen("#4553392A" if lay["kind"] == "sand" else "#48415B75", 1.5)
            clay = lay["kind"] == "clay"
            for y in range(0, self.height(), 12 if clay else 10):
                for x in range(
                    (y // (12 if clay else 10) % 2) * 9,
                    self.width(),
                    27 if clay else 16,
                ):
                    if clay:
                        p.drawLine(x, y, x + 10, y)
                    else:
                        p.drawPoint(x, y)
            p.restore()
            above = below
        for i, r in enumerate(s["regions"]):
            m = cad.palette(s)[r["material"]]
            poly = G.QPolygonF([self.pt(*v) for v in r["points"]])
            p.setBrush(G.QColor(COLORS[m["color"]]))
            pen(TEAL if self.selection == ("regions", i) else INK, 1.8)
            p.drawPolygon(poly)
            center = poly.boundingRect().center()
            if poly.containsPoint(center, Qt.FillRule.OddEvenFill) and not (
                self.result and "flow" in self.result
            ):
                label(
                    center, f"R{i + 1}  ·  {m['name'][:18]}", INK, 11, "#DFFFFFFF", True
                )
        if self.result and "flow" in self.result:
            self.flow_map(p)
        if self.preview_mesh is not None:
            mesh=self.preview_mesh
            pts=[self.pt(*v) for v in mesh.xy]
            pen("#80173248",.7)
            p.setBrush(Qt.BrushStyle.NoBrush)
            for cell in mesh.cells:
                p.drawPolygon(G.QPolygonF([pts[i] for i in cell[:3]]))
        pen(INK, 2.5)
        p.drawPolyline(G.QPolygonF(points(ground)))
        all_lines = lines(s)
        if not self.result or "flow" not in self.result:
            pen(WATER, 2.3, Qt.PenStyle.DashLine)
            p.drawPolyline(G.QPolygonF(points(s["water"])))
        self.draw_conditions(p, s, line, label, pen)
        if self.objects:
            self.draw_objects(p, s, line, label, pen)
        # Material labels follow the centerline of each band.
        above = ground
        for i, lay in enumerate(s["layers"]):
            x = s["x"][0] + 0.40 * (s["x"][-1] - s["x"][0])
            a = at(s, above, x)
            b = at(s, lay["bottom"], x)
            if (
                (a - b) * self.scale > 27
                and material_index(s["regions"], x, (a + b) / 2) is None
                and not (self.result and "flow" in self.result)
            ):
                label(
                    self.pt(x, (a + b) / 2),
                    lay["name"][:22],
                    INK,
                    11,
                    "#DFFFFFFF",
                    True,
                )
            above = lay["bottom"]
        if self.active >= 0 and not (
            self.result and "flow" in self.result and self.active == 1
        ):
            color = WATER if self.active == 1 else TEAL
            pen(color, 2)
            pts = points(all_lines[self.active])
            p.drawPolyline(G.QPolygonF(pts))
            for j, pt in enumerate(pts):
                selected = self.station == j
                pen(color, 2)
                p.setBrush(G.QColor(color if selected else "#FFFFFF"))
                p.drawEllipse(pt, 5.0, 5.0)
                if selected:
                    pen("#ffffff", 1.5)
                    p.drawEllipse(pt, 2.4, 2.4)
                    if self.drag:
                        label(
                            pt + P(0, -22),
                            "{:g}, {:g} ft".format(*self.coords(pt)),
                            "white",
                            11,
                            INK,
                        )
        if self.result and not self.drag:
            self.draw_result(p, s, line, label, pen)
        if self.selection:
            group, i = self.selection
            pen(TEAL, 2)
            p.setBrush(G.QColor("white"))
            for point in self.handles(s, group, i):
                p.drawEllipse(point, 5.0, 5.0)
        if self.draft:
            pts = [self.pt(*v) for v in self.draft]
            if self.hover:
                pts.append(self.pt(*self.hover))
            pen(TEAL, 2, Qt.PenStyle.DashLine)
            p.setBrush(G.QColor("#33007D73"))
            if self.tool == "region" and len(pts) >= 3:
                p.drawPolygon(G.QPolygonF(pts))
            else:
                p.drawPolyline(G.QPolygonF(pts))
            pen(TEAL, 2)
            p.setBrush(G.QColor("white"))
            for pt in pts:
                p.drawEllipse(pt, 4.0, 4.0)
        p.end()

    def draw_objects(self, p, s, line, label, pen):
        g = s["ground"]

        def body(x, depth, width, height, color):
            pt = self.pt(x, at(s, g, x) - depth)
            w = max(4, width * self.scale)
            rect = R(
                pt.x() - w / 2, pt.y() - height * self.scale, w, height * self.scale
            )
            pen(INK, 1.6)
            p.setBrush(G.QColor(color))
            p.drawRect(rect)
            return rect

        for key, on in s["enabled"].items():
            k = cad.kind(key)
            if not on or k == "anchor":
                continue
            title = cad.title(key)
            item = s[key]
            x = item["x"]
            z = at(s, g, x)
            pt = self.pt(x, z)
            if k == "wall":
                h = item["height"]
                rect = body(x, h, item["width"], h, "#D4DDE3")
                anchor = key.replace("wall", "anchor")
                if s["enabled"][anchor]:
                    a = s[anchor]
                    start = self.pt(x, z - h * 0.32)
                    angle = math.radians(a["angle"])
                    end = start + P(math.cos(angle), math.sin(angle)) * (
                        a["length"] * self.scale
                    )
                    line(start, end, INK, 3)
                    label(end + P(0, 12), "Bond", INK, 10, "#CFFFFFFF")
                    self.targets.append(
                        (anchor, R(start, end).normalized().adjusted(-2, -3, 2, 3))
                    )
            elif k == "pile":
                rect = body(
                    x, item["length"], item["diameter"], item["length"], "#E9F0F3"
                )
                line(pt - P(9, 0), pt + P(9, 0), INK, 4)
            else:
                load = item["q"]
                width = item["width"] * self.scale
                if k == "footing":
                    rect = body(x, item["depth"], item["width"], 1, "#ECF2F4")
                    line(pt, rect.center(), INK, 5)
                else:
                    rect = R(pt.x() - width / 2, pt.y() - 20, width, 20)
                    if not load:
                        continue
                    title = f"{load:g} psf"
                if load:
                    color = "#CC5728"
                    for j in range(5):
                        a = pt + P(width * (j / 4 - 0.5), -3)
                        line(a, a - P(0, 17), color, 1.7)
                        for d in [-3, 3]:
                            line(a, a + P(d, -5), color, 1.5)
                    line(pt + P(-width / 2, -20), pt + P(width / 2, -20), color, 1.5)
            labelbox = label(
                pt - P(0, 36 if k in ("footing", "strip") else 17),
                title,
                "white" if key == self.focus_key else INK,
                11,
                TEAL if key == self.focus_key else "#ECFFFFFF",
                True,
            )
            self.targets.extend([(key, labelbox), (key, rect.adjusted(-3, 0, 3, 0))])
        for bid, x in s["borings"].items():
            z = at(s, g, x)
            pt = self.pt(x, z)
            depths = self.bore_depths.get(bid, [])
            end = self.pt(x, z - (max(depths) if depths else 2))
            line(pt, end, "#69419A", 2)
            pen("#69419A", 1.6)
            p.setBrush(G.QColor("#fffaff"))
            for d in depths:
                p.drawEllipse(self.pt(x, z - d), 3.0, 3.0)
            box = label(pt - P(0, 17), bid, "#ffffff", 11, "#69419A", True)
            self.targets.extend([(bid, box), (bid, R(pt - P(4, 0), end + P(4, 0)))])

    def begin(self, what):
        self.drag = what
        self.preview = deepcopy(self.site)

    def mousePressEvent(self, e):
        pos = e.position()
        if e.button() == Qt.MouseButton.MiddleButton or self.tool == "pan":
            self.pan = pos - self.offset
            return
        if e.button() != Qt.MouseButton.LeftButton or not self.frame.contains(pos):
            return
        s = self.site
        x, y = self.coords(pos)
        if self.tool in ("region", "bc"):
            if (
                self.tool == "region"
                and len(self.draft) >= 3
                and (pos - self.pt(*self.draft[0])).manhattanLength() < 12
            ):
                self.completed.emit(self.draft)
            else:
                self.draft.append([self.round_coord(x), self.round_coord(y)])
                if self.tool == "bc" and len(self.draft) == 2:
                    self.completed.emit(self.draft)
                else:
                    self.drafting.emit()
            self.update()
            return
        if self.tool == "insert":
            trial = deepcopy(s)
            try:
                i = insert_station(trial, round(x) if self.snap else round(x, 3))
                validate(trial)
            except ValueError as err:
                self.message.emit(str(err))
                return
            self.station = i
            self.edited.emit(trial)
            return
        for group in ("conditions", "regions"):
            for i in reversed(range(len(s[group]))):
                for j, pt in enumerate(self.handles(s, group, i)):
                    if (pos - pt).manhattanLength() < 10 and (
                        group == "regions" or self.selection == (group, i)
                    ):
                        self.entityPicked.emit(group, i)
                        self.begin((group, i, j))
                        return
        # Prefer an active handle at a coincident object.
        matches = []
        for k, row in enumerate(lines(s)):
            for i, (a, b) in enumerate(zip(s["x"], row)):
                d = (pos - self.pt(a, b)).manhattanLength()
                if d < 12:
                    matches.append((k != self.active, d, k, i))
        if matches:
            _, _, k, i = min(matches)
            self.picked.emit(k, i)
            self.begin(("vertex", k, i))
            return
        for k, box in reversed(self.targets):
            if box.contains(pos) and isinstance(k, tuple):
                self.entityPicked.emit(*k)
                return
            if box.contains(pos) and (k in s["borings"] or k in s["enabled"]):
                self.objectPicked.emit(k)
                if cad.kind(k) != "anchor":
                    old = s["borings"][k] if k in s["borings"] else s[k]["x"]
                    self.begin(("object", k, old - x))
                return
        for i in reversed(range(len(s["regions"]))):
            poly = G.QPolygonF([self.pt(*v) for v in s["regions"][i]["points"]])
            if poly.containsPoint(pos, Qt.FillRule.OddEvenFill):
                self.entityPicked.emit("regions", i)
                return
        if s["x"][0] <= x <= s["x"][-1]:
            k = min(range(len(lines(s))), key=lambda j: abs(y - at(s, lines(s)[j], x)))
            if abs(y - at(s, lines(s)[k], x)) * self.scale > 9:
                if y > at(s, s["ground"], x):
                    return
                k = next(
                    (
                        j + 2
                        for j, l in enumerate(s["layers"])
                        if y >= at(s, l["bottom"], x)
                    ),
                    0,
                )
            self.picked.emit(
                k, min(range(len(s["x"])), key=lambda j: abs(s["x"][j] - x))
            )

    def mouseMoveEvent(self, e):
        pos = e.position()
        x, y = self.coords(pos)
        probe = ""
        if self.result and "probe" in self.result:
            val = self.result["probe"](x, y)
            if not val.mask:
                if self.result.get("field", "head") == "head":
                    probe = f"H {float(val):.2f}   ·   ψ {float(val) - y:.2f}   |   "
                else:
                    probe = f"{float(val):.5g} {self.result['unit']}    |   "
        self.cursorAt.emit(f"{probe}X  {x:.2f}    EL  {y:.2f} ft")
        if self.pan is not None:
            self.offset = pos - self.pan
            self.update()
        elif self.tool in ("region", "bc"):
            self.hover = [self.round_coord(x), self.round_coord(y)]
            self.update()
        elif self.drag:
            mode, k, i = self.drag
            snap = self.round_coord
            if mode == "regions":
                self.preview[mode][k]["points"][i] = [snap(x), snap(y)]
            elif mode == "conditions":
                self.preview[mode][k]["left" if i == 0 else "right"] = snap(x)
            elif mode == "vertex":
                lines(self.preview)[k][i] = snap(y)
            elif k in self.preview["borings"]:
                self.preview["borings"][k] = snap(x + i)
            else:
                self.preview[k]["x"] = snap(x + i)
            self.update()

    def mouseReleaseEvent(self, e):
        self.pan = None
        if self.drag:
            self.drag = None
            self.edited.emit(self.preview)
            self.update()

    def keyPressEvent(self, e):
        if self.draft and e.key() == Qt.Key.Key_Backspace:
            self.draft.pop()
            self.drafting.emit()
            self.update()
        elif self.tool == "region" and e.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            if len(self.draft) >= 3:
                self.completed.emit(self.draft)
        elif e.key() == Qt.Key.Key_Escape:
            self.cancelled.emit()
            self.drag = self.pan = None
            self.update()
        else:
            super().keyPressEvent(e)

    def wheelEvent(self, e):
        pos = e.position()
        xy = self.coords(pos)
        self.zoom = min(
            15, max(1, self.zoom * (1.2 if e.angleDelta().y() > 0 else 1 / 1.2))
        )
        self.transform()
        self.offset += pos - self.pt(*xy)
        if self.zoom == 1:
            self.offset = P()
        self.update()

    def round_coord(self, v):
        return round(v) if self.snap else round(v, 3)

    def handles(self, s, group, i):
        obj = s[group][i]
        if group == "regions":
            return [self.pt(*v) for v in obj["points"]]
        return [self.pt(x, at(s, s["ground"], x)) for x in (obj["left"], obj["right"])]

    def draw_conditions(self, p, s, line, label, pen):
        for i, b in enumerate(s["conditions"]):
            k = b["kind"]
            a, d = b["left"], b["right"]
            v = b["value"]
            color = {
                "load": "#B04C19",
                "pond": "#146EC5",
                "head": "#2349AC",
                "flux": "#057674",
            }[k]
            if d <= a:
                continue
            xs = [a] + [x for x in s["x"] if a < x < d] + [d]
            ground = [self.pt(x, at(s, s["ground"], x)) for x in xs]
            pt = self.pt((a + d) / 2, at(s, s["ground"], (a + d) / 2))
            if k == "pond":
                crossings = []
                for l, r in itertools.pairwise(xs):
                    yl, yr = at(s, s["ground"], l), at(s, s["ground"], r)
                    if min(yl, yr) < v < max(yl, yr):
                        crossings.append(l + (v - yl) * (r - l) / (yr - yl))
                xs = sorted(xs + crossings)
                ground = [self.pt(x, at(s, s["ground"], x)) for x in xs]
                top = [self.pt(x, max(v, at(s, s["ground"], x))) for x in xs]
                pen(color, 1.5)
                p.setBrush(G.QColor("#56148BFF"))
                p.drawPolygon(G.QPolygonF(ground + top[::-1]))
                title = f"Pool {v:g} ft"
                pt.setY(min(pt.y(), self.pt(a, v).y()))
            elif k == "head":
                pen(color, 4)
                p.drawPolyline(G.QPolygonF(ground))
                for q in ground:
                    p.setBrush(G.QColor("white"))
                    p.drawEllipse(q, 4.0, 4.0)
                title = f"H {v:g} ft"
            else:
                for n in range(9):
                    u = n / 8
                    x = a + (d - a) * u
                    t = self.pt(x, at(s, s["ground"], x)) - P(0, 3)
                    h = (
                        20
                        if k == "flux"
                        else 23 * (v + (b["end"] - v) * u) / max(1, v, b["end"])
                    )
                    q = t - P(0, h)
                    if v < 0:
                        t, q = q, t
                    if h and (v != 0 or k == "load"):
                        line(t, q, color, 1.7)
                        for dx in (-3, 3):
                            line(t, t + P(dx, -min(h, 5) if v >= 0 else 5), color, 1.5)
                title = f"{v:g} → {b['end']:g} psf" if k == "load" else f"{v:g} ft/day"
            box = label(
                pt
                - P(
                    0,
                    41
                    if k in ("load", "flux") or (k == "head" and self.objects)
                    else 20,
                ),
                title,
                "white",
                11,
                color,
                True,
            )
            self.targets.append((("conditions", i), box))

    def flow_map(self, p):
        mesh, h = self.result["flow"]
        lo, hi = h.min(), h.max()
        span = max(hi - lo, 1e-8)
        points = [self.pt(x, z) for x, z in mesh.xy]
        p.save()
        p.setRenderHint(G.QPainter.RenderHint.Antialiasing, False)
        p.setPen(Qt.PenStyle.NoPen)
        field = h if self.result.get("cellwise") else h[mesh.cells].mean(axis=1)
        for cell, value in zip(mesh.cells, field):
            color = RAMP[
                max(0, min(len(RAMP) - 1, round((value - lo) / span * (len(RAMP) - 1))))
            ]
            p.setBrush(color)
            p.drawPolygon(G.QPolygonF([points[j] for j in cell]))
        p.restore()
        p.setPen(G.QPen(G.QColor("#A1FFFFFF"), 1.5))
        for a, b in self.result["contours"]:
            p.drawLine(self.pt(*a), self.pt(*b))

    def draw_result(self, p, s, line, label, pen):
        result = self.result
        color = "#B11F48"
        if "slip" in result:
            pts = [self.pt(*v) for v in result["slip"]]
            surface = [self.pt(x, at(s, s["ground"], x)) for x, _ in result["slip"]]
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(G.QColor("#29CE1743"))
            p.drawPolygon(G.QPolygonF(pts + surface[::-1]))
            for x, y in result["slices"]:
                line(self.pt(x, y), self.pt(x, at(s, s["ground"], x)), "#65A52343")
            pen(color, 3.2)
            p.drawPolyline(G.QPolygonF(pts))
            p.setBrush(G.QColor("white"))
            for pt in (pts[0], pts[-1]):
                p.drawEllipse(pt, 4.0, 4.0)
        if "at" in result:
            x, y = result["at"]
            anchor = self.pt(x, y)
            pen(color, 2)
            p.setBrush(G.QColor("white"))
            p.drawEllipse(anchor, 6.0, 6.0)
            cx = min(self.frame.right() - 150, max(self.frame.left() + 150, anchor.x()))
            shoulder = P(anchor.x(), self.frame.top() + 44)
            line(anchor, shoulder, color, 1.4)
            line(shoulder, P(cx, self.frame.top() + 27), color, 1.4)
            if "profile" in result:
                profile = result["profile"]
                maximum = max([1e-12] + [abs(v) for _, v in profile])
                sign = 1 if anchor.x() < self.frame.center().x() else -1
                pts = [
                    self.pt(x, y - d) + P(48 * sign * v / maximum, 0)
                    for d, v in profile
                ]
                pen(color, 2.5)
                p.drawPolyline(G.QPolygonF(pts))
                tx = min(
                    self.frame.right() - 70, max(self.frame.left() + 70, pts[-1].x())
                )
                direction = "→" if sign > 0 else "←"
                label(
                    P(tx, pts[-1].y() + 15),
                    f"Normalized  ·  + {direction}",
                    color,
                    10,
                    "white",
                )
            for d, fs in result.get("samples", []):
                label(
                    self.pt(x, y - d) + P(-28, 0),
                    f"{fs:.2f}",
                    "white",
                    10,
                    color if fs < 1 else TEAL,
                )
        if "flow" in result:
            color = INK
            _, h = result["flow"]
            y = self.frame.bottom() - 11
            left = self.frame.left()
            label(P(left + 31, y), f"{h.min():.4g}", INK, 10, "white", True)
            label(
                P(left + 194, y),
                f"{h.max():.4g} {result.get('unit', 'ft')}",
                INK,
                10,
                "white",
                True,
            )
            for j in range(100):
                p.fillRect(
                    R(self.frame.left() + 57 + j, self.frame.bottom() - 15, 1, 8),
                    RAMP[j * len(RAMP) // 100],
                )
        if "at" not in result:
            cx = self.frame.center().x()
        label(P(cx, self.frame.top() + 17), result["label"], "white", 12, color, True)
