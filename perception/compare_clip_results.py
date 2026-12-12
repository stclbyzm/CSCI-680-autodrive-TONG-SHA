#!/usr/bin/env python3
"""Check the two clip result bundles and optionally draw rainy-clip detections."""

import argparse
import csv
import json
import math
from collections import Counter
from itertools import groupby
from pathlib import Path
from statistics import mean


EARLIER_ID = "000da9de-0ee5-465a-9a2d-e7e91d3016bb"
RAINY_ID = "028508ba-ef59-48d3-a95b-94eb92e3b063"
SAMPLE_INDICES = (0, 149, 299, 449, 598)
BOX_FIELDS = ("real_boxes", "rendered_boxes", "matched_boxes", "real_only", "render_only")
PROTOCOL_FIELDS = ("camera", "width", "height", "detector", "weights", "min_score", "classes")


def ranks(values):
    """Use average ranks when values tie."""
    result = [0.0] * len(values)
    order = sorted(range(len(values)), key=values.__getitem__)
    for _, members in groupby(enumerate(order, start=1), key=lambda item: values[item[1]]):
        group = list(members)
        rank = mean(number for number, _ in group)
        for _, index in group:
            result[index] = rank
    return result


def spearman(values, disagreements):
    if len(set(values)) < 2 or len(set(disagreements)) < 2:
        return None
    x, y = ranks(values), ranks(disagreements)
    mx, my = mean(x), mean(y)
    a = [v - mx for v in x]
    b = [v - my for v in y]
    return sum(i * j for i, j in zip(a, b)) / math.sqrt(
        sum(i * i for i in a) * sum(j * j for j in b)
    )


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_number(actual, reported, label):
    if actual is None:
        require(reported is None, f"{label}: expected an undefined statistic")
    else:
        require(reported is not None and math.isclose(actual, reported, rel_tol=1e-8, abs_tol=1e-10),
                f"{label}: calculated {actual}, reported {reported}")


def read_clip(root, clip_id):
    # The earlier SCP download puts all four metadata files at the top level.
    pilot = root / "detection_pilot" if (root / "detection_pilot").is_dir() else root
    analysis = root / "detection_analysis" if (root / "detection_analysis").is_dir() else root
    run = json.loads((pilot / "run.json").read_text(encoding="utf-8"))
    summary = json.loads((analysis / "summary.json").read_text(encoding="utf-8"))
    with (analysis / "per_frame.csv").open(encoding="utf-8", newline="") as stream:
        frames = list(csv.DictReader(stream))
    with (pilot / "detections.jsonl").open(encoding="utf-8") as stream:
        detections = [json.loads(line) for line in stream]
    require(clip_id in Path(run["manifest"]).name and clip_id in Path(run["video"]).name,
            f"{root}: manifest and render must belong to clip {clip_id}")
    require(len(frames) == len(detections) == run["frame_pairs"] == summary["frame_pairs"] == 599,
            f"{root}: expected 599 paired records")
    require((summary["camera"], summary["detector"], summary["detector_weights"],
             summary["min_confidence"]) ==
            (run["camera"], run["detector"], run["weights"], run["min_score"]),
            f"{root}: run and analysis disagree on detector settings")
    counts = Counter()
    active = []
    class_counts = {"real": Counter(), "rendered": Counter()}
    first = detections[0]["exposure_start_us"]
    previous = first - 1
    for index, (frame, detection) in enumerate(zip(frames, detections)):
        label = f"{root}, frame {index}"
        require(int(frame["frame_index"]) == detection["frame_index"] == index,
                f"{label}: out-of-order frame")
        start = detection["exposure_start_us"]
        require(previous < start <= detection["exposure_end_us"], f"{label}: invalid exposure")
        previous = start
        check_number((start - first) / 1e6, float(frame["time_s"]), f"{label}: relative time")
        real, neural, matched, only_real, only_neural = map(int, (frame[key] for key in BOX_FIELDS))
        require(real == len(detection["real"]) and neural == len(detection["rendered"]),
                f"{label}: CSV and JSONL box counts differ")
        require(0 <= matched <= min(real, neural) and
                (only_real, only_neural) == (real - matched, neural - matched),
                f"{label}: inconsistent matching counts")
        for side in ("real", "rendered"):
            for box in detection[side]:
                x1, y1, x2, y2 = box["xyxy"]
                require(box["class"] in run["classes"] and run["min_score"] <= box["score"] <= 1
                        and 0 <= x1 < x2 <= run["width"] and 0 <= y1 < y2 <= run["height"],
                        f"{label}: invalid {side} detection")
                class_counts[side][box["class"]] += 1
        counts.update({key: int(frame[key]) for key in BOX_FIELDS})
        check_number((only_real + only_neural) / (real + neural - matched) if real + neural else None,
                     float(frame["detection_disagreement"]) if frame["detection_disagreement"] else None,
                     f"{label}: detection disagreement")
        if real + neural:
            active.append(frame)
    require(dict(counts) == summary["box_counts"], f"{root}: summary box counts differ from CSV")
    for side, observed in class_counts.items():
        reported = {category: totals[side] for category, totals in summary["box_counts_by_class"].items()}
        # Counter equality began treating missing keys as zero in Python 3.10.
        # Normalize the explicit zero classes so the audit also works on 3.9.
        reported_nonzero = Counter({category: count for category, count in reported.items() if count != 0})
        require(observed == reported_nonzero, f"{root}: {side} class totals differ from JSONL")
    score_rows = [float(frame["detection_disagreement"]) for frame in active]
    correlation = summary["descriptive_within_clip_spearman"]
    require(len(active) == correlation["frame_pairs_with_any_boxes"] and
            len(frames) - len(active) == summary["both_empty_frame_pairs"] and
            sum(score > 0 for score in score_rows) == summary["frame_pairs_with_unmatched_boxes"],
            f"{root}: summary frame counts differ from CSV")
    check_number(mean(float(row["ssim_rgb"]) for row in frames), summary["mean_ssim_rgb"], "Mean RGB SSIM")
    check_number(mean(float(row["lpips_alex"]) for row in frames), summary["mean_lpips_alex"], "Mean LPIPS")
    check_number(spearman([1 - float(row["ssim_rgb"]) for row in active], score_rows),
                 correlation["one_minus_ssim_vs_disagreement"], "Spearman with 1 - SSIM")
    check_number(spearman([float(row["lpips_alex"]) for row in active], score_rows),
                 correlation["lpips_vs_disagreement"], "Spearman with LPIPS")
    return run, summary, frames, detections, pilot


def print_comparison(old, rainy):
    def values(summary):
        def fmt(value):
            return f"{value:.4f}" if value is not None else "undefined"

        n = summary["frame_pairs"]
        active = summary["descriptive_within_clip_spearman"]
        unmatched = summary["frame_pairs_with_unmatched_boxes"]
        return (
            n, fmt(summary["mean_ssim_rgb"]), fmt(summary["mean_lpips_alex"]),
            summary["both_empty_frame_pairs"], active["frame_pairs_with_any_boxes"],
            f"{unmatched}/{n} ({unmatched / n:.1%})",
            *(summary["box_counts"][k] for k in BOX_FIELDS),
            fmt(summary["mean_matched_iou"]),
            fmt(active["one_minus_ssim_vs_disagreement"]),
            fmt(active["lpips_vs_disagreement"]),
        )

    labels = ("Frame pairs", "Mean RGB SSIM", "Mean LPIPS (AlexNet)", "Both panels have no boxes",
              "At least one box", "Pairs with unmatched boxes", "Real boxes", "Neural boxes",
              "Matched pairs", "Real-only boxes", "Neural-only boxes", "Mean matched IoU",
              "Spearman (1 - SSIM vs disagreement)", "Spearman (LPIPS vs disagreement)")
    print(f"{'Measure':<39} {'Earlier clip':>18} {'Rainy clip':>18}")
    for label, before, after in zip(labels, values(old), values(rainy)):
        print(f"{label:<39} {before!s:>18} {after!s:>18}")
    print("Correlations exclude both-empty pairs. Results are within-clip descriptions.")
    print("Predictions can differ without identifying false positives or missed detections.")


def draw_overlays(output, pilot, run, frames, detections):
    from PIL import Image, ImageDraw, ImageFont

    def font(size):
        for name in ("DejaVuSans.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf"):
            try:
                return ImageFont.truetype(name, size)
            except OSError:
                continue
        return ImageFont.load_default(size=size)

    width, height = run["width"], run["height"]
    header = 75
    gutter = 12
    panel_colors = ("#55dce7", "#ffc269")
    title_font, text_font, label_font = font(24), font(19), font(15)
    output.mkdir(parents=True, exist_ok=True)
    for index in SAMPLE_INDICES:
        frame = frames[index]
        canvas = Image.new("RGB", (2 * width + gutter, header + height + 33), "#101820")
        draw = ImageDraw.Draw(canvas)
        title = (f"Rainy clip | Frame {index} | {float(frame['time_s']):.3f} s"
                 f" | SSIM {float(frame['ssim_rgb']):.3f} | LPIPS {float(frame['lpips_alex']):.3f}")
        draw.text((12, 8), title, fill="white", font=title_font)
        for column, (side, name, color) in enumerate(zip(
                ("real", "rendered"), ("Real camera", "InstantNuRec"), panel_colors)):
            x_offset = column * (width + gutter)
            boxes = detections[index][side]
            label = f"{name} | {len(boxes)} predicted box{'es' if len(boxes) != 1 else ''}"
            draw.text((x_offset + 12, 43), label, fill=color, font=text_font)
            with Image.open(pilot / side / f"{index:06d}.png") as source:
                require(source.size == (width, height), f"Unexpected dimensions in {side} frame {index}")
                panel = source.convert("RGB")
            panel_draw = ImageDraw.Draw(panel)
            for box in reversed(boxes):
                bounds = tuple(min(round(coord), limit - 1)
                               for coord, limit in zip(box["xyxy"], (width, height, width, height)))
                panel_draw.rectangle(bounds, outline="#101820", width=5)
                panel_draw.rectangle(bounds, outline=color, width=2)
            for box in reversed(boxes):
                left, top, _, _ = (round(v) for v in box["xyxy"])
                text = f"{box['class']} {box['score']:.2f}"
                label_width = math.ceil(panel_draw.textlength(text, font=label_font)) + 10
                x, y = min(left, width - label_width - 1), min(max(top - 22, 0), height - 24)
                panel_draw.rectangle((x, y, x + label_width, y + 21), fill="#101820", outline=color)
                panel_draw.text((x + 5, y + 2), text, fill=color, font=label_font)
            canvas.paste(panel, (x_offset, header))
        draw.text((12, header + height + 6),
                  f"Matched predictions: {frame['matched_boxes']}  |  "
                  f"Real only: {frame['real_only']}  |  InstantNuRec only: {frame['render_only']}  |  "
                  "Labels show detector confidence.", fill="#e1e7ec", font=text_font)
        canvas.save(output / f"rainy_detection_{index:06d}.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("earlier", type=Path, help="Directory containing the four earlier download files")
    parser.add_argument("rainy", type=Path, help="Root of the extracted rainy-clip result bundle")
    parser.add_argument("--overlays", type=Path, help="Directory for annotated PNGs (requires Pillow)")
    args = parser.parse_args()
    try:
        old_run, old, *_ = read_clip(args.earlier, EARLIER_ID)
        run, rainy, frames, detections, pilot = read_clip(args.rainy, RAINY_ID)
        for field in PROTOCOL_FIELDS:
            require(run[field] == old_run[field], f"Clip protocols differ in {field}")
        for field in ("same_class_min_iou", "lpips_version"):
            require(rainy[field] == old[field], f"Clip protocols differ in {field}")
        print_comparison(old, rainy)
        if args.overlays is not None:
            draw_overlays(args.overlays, pilot, run, frames, detections)
            print(f"Saved five annotated preview pairs to {args.overlays}")
    except (OSError, KeyError, ValueError, ImportError) as error:
        parser.exit(1, f"Could not verify clip bundles: {error}\n")


if __name__ == "__main__":
    main()
