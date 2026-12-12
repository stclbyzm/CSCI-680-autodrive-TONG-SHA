"""Plot image distance and detection disagreement for two paired driving clips."""

import argparse
import csv
from pathlib import Path

from reportlab.lib.colors import HexColor, white
from reportlab.pdfgen.canvas import Canvas

INK = HexColor("#142836")
GRID = HexColor("#DEE7ED")
EARLIER = HexColor("#345A9B")
RAINY = HexColor("#AF521B")


def measurements(source):
    with source.open(newline="") as rows:
        return [
            (1.0 - float(row["ssim_rgb"]), float(row["lpips_alex"]),
             float(row["detection_disagreement"]))
            for row in csv.DictReader(rows) if row["detection_disagreement"] != ""
        ]


def panel(canvas, left, right, bottom, top, sets, index, label):
    values = [point[index] for rows, *_ in sets for point in rows]
    low, high = min(values), max(values)
    if low == high:
        low, high = low - 0.01, high + 0.01
    margin = (high - low) * 0.055
    low -= margin
    high += margin
    width, height = right - left, top - bottom

    canvas.setLineWidth(0.45)
    canvas.setFont("Helvetica", 7.5)
    for tick in (0, 0.25, 0.50, 0.75, 1.0):
        y = bottom + height * (0.04 + 0.92 * tick)
        canvas.setStrokeColor(GRID)
        canvas.line(left, y, right, y)
        if index == 0:
            canvas.setFillColor(INK)
            canvas.drawRightString(left - 4, y - 2.4, f"{tick:.2g}")
    for k in range(5):
        x = left + k * width / 4
        display_value = low + k * (high - low) / 4
        canvas.setStrokeColor(GRID)
        canvas.line(x, bottom, x, top)
        canvas.setFillColor(INK)
        canvas.drawCentredString(x, bottom - 12, f"{display_value:.2f}")

    for rows, color, _ in sets:
        canvas.setFillColor(color)
        canvas.setFillAlpha(0.32)
        for point in rows:
            x = left + (point[index] - low) / (high - low) * width
            y = bottom + height * (0.04 + 0.92 * point[2])
            canvas.circle(x, y, 1.4, stroke=0, fill=1)
    canvas.setFillAlpha(1)
    canvas.setStrokeColor(INK)
    canvas.rect(left, bottom, width, height)
    canvas.setFillColor(INK)
    canvas.setFont("Helvetica", 8.5)
    canvas.drawCentredString((left + right) / 2, bottom - 26, label)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("earlier", type=Path, help="Earlier clip per_frame.csv")
    parser.add_argument("rainy", type=Path, help="Rainy clip per_frame.csv")
    parser.add_argument("figure", type=Path, help="Output PDF figure")
    args = parser.parse_args()
    datasets = [
        (measurements(args.earlier), EARLIER, "Earlier clip"),
        (measurements(args.rainy), RAINY, "Rainy clip"),
    ]
    if not all(dataset[0] for dataset in datasets):
        raise ValueError("Each clip needs at least one frame with a detection.")
    canvas = Canvas(str(args.figure), pagesize=(498, 222))
    canvas.setTitle("Image difference and detection disagreement")
    canvas.setFillColor(white)
    canvas.rect(0, 0, 498, 222, fill=1, stroke=0)
    panel(canvas, 43, 236, 46, 194, datasets, 0, "1 - SSIM")
    panel(canvas, 278, 471, 46, 194, datasets, 1, "LPIPS")
    canvas.saveState()
    canvas.translate(12, 120)
    canvas.rotate(90)
    canvas.setFont("Helvetica", 8.5)
    canvas.drawCentredString(0, 0, "Detection disagreement")
    canvas.restoreState()

    for (rows, color, label), x in zip(datasets, (117, 290)):
        canvas.setFillColor(color)
        canvas.circle(x, 207, 2.6, stroke=0, fill=1)
        canvas.setFillColor(INK)
        canvas.setFont("Helvetica", 8.5)
        canvas.drawString(x + 6, 204, f"{label} (n = {len(rows)})")

    canvas.setFont("Helvetica", 7.5)
    canvas.drawCentredString(249, 7, "One dot per frame pair with a detection. Points can overlap.")
    canvas.save()


if __name__ == "__main__":
    main()
