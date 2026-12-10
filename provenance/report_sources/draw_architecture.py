"""Draw report-only SVG/PNG architecture figures. No model import or training."""
from pathlib import Path
import json
import math

from reportlab.graphics.shapes import Drawing, Line, Polygon, Circle, String, Rect
from reportlab.graphics import renderPDF, renderSVG
from reportlab.lib.colors import HexColor, Color, white
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
import pypdfium2 as pdfium

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]
TEMP = REPO / "tmp/report_09_figures"
FONT = "ReportArial"
pdfmetrics.registerFont(TTFont(FONT, r"C:\Windows\Fonts\arial.ttf"))
INK, MUTED = HexColor("#243447"), HexColor("#526273")
ORANGE, BLUE, GREEN = HexColor("#c77818"), HexColor("#1676b5"), HexColor("#258450")


class Figure:
    def __init__(self, width, height):
        self.w, self.h = width, height
        self.drawing = Drawing(width, height)
        self.drawing.add(Rect(0, 0, width, height, fillColor=white, strokeColor=None))

    def text(self, x, top, value, size=21, anchor="start", color=INK):
        for i, line in enumerate(value.split("\n")):
            width = pdfmetrics.stringWidth(line, FONT, size)
            left = x - width / 2 if anchor == "middle" else x - width if anchor == "end" else x
            assert left >= 0 and left + width <= self.w + .1, (line, left, width)
            assert 0 <= top + i * size * 1.3 and top + (i + 1) * size * 1.3 <= self.h, line
            self.drawing.add(String(x, self.h - top - size - i * size * 1.3, line,
                                    fontName=FONT, fontSize=size, fillColor=color, textAnchor=anchor))

    def line(self, points, arrow=False, color=MUTED, width=1.8):
        for (x0, y0), (x1, y1) in zip(points, points[1:]):
            self.drawing.add(Line(x0, self.h - y0, x1, self.h - y1,
                                  strokeColor=color, strokeWidth=width))
        if arrow:
            (x0, y0), (x1, y1) = points[-2:]
            angle = math.atan2(y1 - y0, x1 - x0)
            length, spread = 10, 4
            ux, uy = math.cos(angle), math.sin(angle)
            triangle = [(x1, y1), (x1 - length * ux + spread * uy, y1 - length * uy - spread * ux),
                        (x1 - length * ux - spread * uy, y1 - length * uy + spread * ux)]
            self.drawing.add(Polygon([c for x, y in triangle for c in (x, self.h - y)],
                                     strokeColor=None, fillColor=color))

    def feature(self, center, top, width, height, color=BLUE, stack=1):
        skew = 22
        x = center - (width + skew) / 2
        for k in reversed(range(stack)):
            dx, dy = k * 5, -k * 5
            coords = [(x + skew + dx, top + dy), (x + width + skew + dx, top + dy),
                      (x + width + dx, top + height + dy), (x + dx, top + height + dy)]
            fill = Color(.94 + .04 * color.red, .94 + .04 * color.green, .94 + .04 * color.blue)
            self.drawing.add(Polygon([c for xx, yy in coords for c in (xx, self.h - yy)],
                                     fillColor=fill, strokeColor=color, strokeWidth=1.8))
        return x, x + width + skew, top + height / 2

    def plus(self, x, y, label, color=BLUE):
        self.drawing.add(Circle(x, self.h - y, 12, strokeColor=color, fillColor=white, strokeWidth=1.8))
        self.line([(x - 7, y), (x + 7, y)], color=color)
        self.line([(x, y - 7), (x, y + 7)], color=color)
        if label:
            self.text(x - 40, y - 40, label, size=20, anchor="middle")

    def save(self, name):
        TEMP.mkdir(parents=True, exist_ok=True)
        svg = ROOT / (name + ".svg")
        pdf = TEMP / (name + ".pdf")
        renderSVG.drawToFile(self.drawing, str(svg))
        svg.write_text(svg.read_text(encoding="utf-8").replace("font-family: ReportArial;",
                       "font-family: Arial, sans-serif;"), encoding="utf-8")
        renderPDF.drawToFile(self.drawing, str(pdf))
        doc = pdfium.PdfDocument(pdf)
        page = doc[0]
        bitmap = page.render(scale=2)
        bitmap.to_pil().save(ROOT / (name + ".png"), optimize=True)
        bitmap.close()
        page.close()
        doc.close()
        print("Saved", name, (self.w * 2, self.h * 2))


def bottom_up():
    f = Figure(1340, 345)
    f.text(670, 8, "Bottom-up pathway — ResNet50", size=26, anchor="middle")
    f.feature(82, 140, 95, 90, color=ORANGE)
    f.text(82, 241, "Input", anchor="middle")
    f.text(82, 270, "3 × H × W", size=19, anchor="middle")
    f.line([(145, 185), (340, 185)], arrow=True)
    f.text(240, 112, "Stem", anchor="middle")
    f.text(240, 140, "Conv 7×7, stride 2\nMaxPool, stride 2", size=18, anchor="middle")
    centers = [440, 685, 930, 1175]
    widths, heights = [160, 130, 100, 75], [100, 80, 60, 42]
    channels, strides, blocks = [256, 512, 1024, 2048], [4, 8, 16, 32], [3, 4, 6, 3]
    previous_right = None
    for i, (cx, w, h, channels_, stride, count) in enumerate(zip(centers, widths, heights, channels, strides, blocks)):
        left, right, _ = f.feature(cx, 185 - h / 2, w, h, color=ORANGE, stack=3)
        if previous_right is not None:
            f.line([(previous_right + 18, 185), (left - 8, 185)], arrow=True)
        previous_right = right
        f.text(cx, 61, f"Stage {i + 2} / layer{i + 1}", size=20, anchor="middle")
        f.text(cx, 90, f"{count} bottleneck blocks", size=18, anchor="middle", color=MUTED)
        f.text(cx, 241, f"C{i + 2}: {channels_} kênh", size=21, anchor="middle")
        f.text(cx, 270, f"H/{stride} × W/{stride}", size=19, anchor="middle")
    f.text(670, 309, "H × W: kích thước input sau padding. Lấy C2–C5 trước global average pooling và lớp phân loại.",
           size=18, anchor="middle", color=MUTED)
    f.save("bottom_up_resnet50")


def top_down():
    f = Figure(1120, 750)
    f.text(160, 12, "Đặc trưng ResNet50", size=24, anchor="middle")
    f.text(560, 12, "Top-down", size=24, anchor="middle")
    f.text(950, 12, "Đầu ra FPN", size=24, anchor="middle")
    rows = [100, 270, 440, 610]
    for n, (y, level, channels, stride, width) in enumerate(zip(rows, [5, 4, 3, 2], [2048, 1024, 512, 256], [32, 16, 8, 4], [90, 115, 140, 165])):
        _, cright, _ = f.feature(160, y - 25, width, 50, color=ORANGE)
        pleft, _, _ = f.feature(950, y - 25, width, 50, color=BLUE)
        f.line([(cright + 10, y), (548, y)], arrow=True)
        f.text(390, y - 40, "Conv 1×1 → 256", size=21, anchor="middle")
        f.line([(572, y), (pleft - 10, y)], arrow=True)
        f.text(745, y - 40, "Conv 3×3", size=21, anchor="middle")
        f.text(160, y + 39, f"C{level}: {channels} kênh", size=21, anchor="middle")
        f.text(160, y + 68, f"H/{stride} × W/{stride}", size=19, anchor="middle", color=MUTED)
        f.text(950, y + 39, f"P{level}: 256 kênh", size=21, anchor="middle")
        f.text(950, y + 68, f"H/{stride} × W/{stride}", size=19, anchor="middle", color=MUTED)
        if n == 0:
            f.drawing.add(Circle(560, f.h - y, 4, fillColor=BLUE, strokeColor=None))
            f.text(560, y - 40, "M5", size=20, anchor="middle")
        else:
            previous_y = rows[n - 1]
            f.line([(560, previous_y + 13), (560, y - 14)], arrow=True, color=BLUE)
            f.text(583, (previous_y + y) / 2 - 26, "×2\nnearest-neighbor", size=18, color=BLUE)
            f.plus(560, y, f"M{level}")
    f.text(560, 716, "Kết nối ngang dùng Conv 1×1; các nút tròn thực hiện phép cộng từng phần tử.",
           size=18, anchor="middle", color=MUTED)
    f.save("top_down_lateral")


def semantic():
    f = Figure(1360, 790)
    f.text(140, 12, "Đầu vào FPN", size=24, anchor="middle")
    f.text(520, 12, "Các nhánh semantic", size=24, anchor="middle")
    f.text(900, 12, "Cùng tỷ lệ 1/4", size=24, anchor="middle")
    f.text(1160, 12, "Cộng", size=24, anchor="middle")
    rows = [100, 245, 390, 535]
    ops = ["Conv → ×2 → Conv → ×2 → Conv → ×2", "Conv → ×2 → Conv → ×2", "Conv → ×2", "Conv"]
    for n, (y, level, stride, width, operations) in enumerate(zip(rows, [5, 4, 3, 2], [32, 16, 8, 4], [70, 95, 120, 145], ops)):
        _, pright, _ = f.feature(140, y - 25, width, 50, color=BLUE)
        gleft, gright, _ = f.feature(900, y - 25, 180, 50, color=GREEN)
        f.line([(pright + 12, y), (gleft - 10, y)], arrow=True)
        f.text(520, y - 40, operations, size=21, anchor="middle")
        f.text(140, y + 40, f"P{level}: 256 kênh, 1/{stride}", size=20, anchor="middle")
        f.text(900, y + 40, "128 kênh, 1/4", size=20, anchor="middle", color=GREEN)
        f.line([(gright + 10, y), (1146, y)], arrow=True)
        if n == 0:
            f.drawing.add(Circle(1160, f.h - y, 4, fillColor=GREEN, strokeColor=None))
        else:
            f.line([(1160, rows[n - 1] + 13), (1160, y - 14)], arrow=True, color=GREEN)
            f.plus(1160, y, "", color=GREEN)
    f.line([(1160, 549), (1160, 692), (1048, 692)], arrow=True)
    f.text(1190, 576, "Conv 1×1\n128 → 7 kênh\nBilinear ×4", size=18)
    f.feature(920, 665, 220, 55, color=INK)
    f.text(920, 680, "7 kênh, H × W", size=21, anchor="middle")
    f.text(920, 732, "Argmax → mask H × W", size=20, anchor="middle")
    f.text(40, 681, "Conv: 3×3 + GroupNorm + ReLU\n×2: bilinear upsampling", size=20)
    f.text(40, 747, "Cộng 4 nhánh: vẫn 128 kênh.", size=19, color=GREEN)
    f.save("semantic_multiscale")


def main():
    bottom_up()
    top_down()
    semantic()
    path = ROOT / "sources.json"
    metadata = json.loads(path.read_text(encoding="utf-8"))
    for number, file, title in ((3, "bottom_up_resnet50", "ResNet50 bottom-up pathway"),
                                (4, "top_down_lateral", "FPN top-down pathway and lateral connections"),
                                (5, "semantic_multiscale", "Semantic branch, seven-class adaptation")):
        metadata[f"figure_{number}"] = dict(file=file + ".png", editable=file + ".svg", title=title,
            method_source="https://arxiv.org/abs/1901.02446", method_section="3.1 Model Architecture",
            implementation="09_semantic_fpn_coco/semantic_model.py", provenance="Original drawing from paper design and project code",
            generator="draw_architecture.py")
    path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
