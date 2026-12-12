#!/usr/bin/env python3
"""Recompute descriptive detector agreement under alternative operating points."""

import argparse
import csv
import importlib.util
import json
import sys
from pathlib import Path
from statistics import mean


SETTINGS = ((0.30, 0.30), (0.30, 0.40), (0.30, 0.50), (0.30, 0.70),
            (0.40, 0.50), (0.50, 0.50))
BLOCKS = ((0, 200), (200, 400), (400, 599))


def load_reader():
    source = Path(__file__).resolve().with_name("compare_clip_results.py")
    spec = importlib.util.spec_from_file_location("clip_comparison", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def iou(left, right):
    a, b, c, d = left["xyxy"]
    e, f, g, h = right["xyxy"]
    intersection = max(0, min(c, g) - max(a, e)) * max(0, min(d, h) - max(b, f))
    return intersection / ((c - a) * (d - b) + (g - e) * (h - f) - intersection)


def count_matches(real, neural, threshold):
    """Find maximum same-class match count using augmenting paths."""
    eligible = [[j for j, other in enumerate(neural)
                 if box["class"] == other["class"] and iou(box, other) >= threshold]
                for box in real]
    owners = {}

    def augment(i, seen):
        for j in eligible[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in owners or augment(owners[j], seen):
                owners[j] = i
                return True
        return False

    for i in range(len(real)):
        augment(i, set())
    return len(owners)


def observations(detections, frames, confidence, overlap):
    rows = []
    for detection, frame in zip(detections, frames):
        real = [box for box in detection["real"] if box["score"] >= confidence]
        neural = [box for box in detection["rendered"] if box["score"] >= confidence]
        matched = count_matches(real, neural, overlap)
        union = len(real) + len(neural) - matched
        disagreement = ((union - matched) / union) if union else None
        rows.append({
            "frame_index": int(frame["frame_index"]),
            "time_s": float(frame["time_s"]),
            "ssim": float(frame["ssim_rgb"]),
            "lpips": float(frame["lpips_alex"]),
            "real": len(real),
            "neural": len(neural),
            "matched": matched,
            "disagreement": disagreement,
        })
    return rows


def describe(rows, correlation):
    active = [row for row in rows if row["disagreement"] is not None]
    response = [row["disagreement"] for row in active]
    return {
        "pairs": len(rows),
        "active_pairs": len(active),
        "unmatched_pairs": sum(value > 0 for value in response),
        "real_boxes": sum(row["real"] for row in rows),
        "neural_boxes": sum(row["neural"] for row in rows),
        "matched_pairs": sum(row["matched"] for row in rows),
        "mean_ssim": mean(row["ssim"] for row in rows),
        "mean_lpips": mean(row["lpips"] for row in rows),
        "rho_ssim": correlation([1 - row["ssim"] for row in active], response),
        "rho_lpips": correlation([row["lpips"] for row in active], response),
    }


def evaluate(root, clip_id, reader):
    run, summary, frames, detections, _ = reader.read_clip(root, clip_id)
    if run["min_score"] != 0.30 or summary["same_class_min_iou"] != 0.50:
        raise ValueError("Expected retained predictions at confidence >= 0.30 and base IoU 0.50")
    sensitivity = []
    for confidence, overlap in SETTINGS:
        rows = observations(detections, frames, confidence, overlap)
        result = describe(rows, reader.spearman)
        sensitivity.append({"confidence": confidence, "iou": overlap, **result})
        if (confidence, overlap) == (0.30, 0.50):
            # Matching ties at a fixed cardinality leave the disagreement metric unchanged.
            if any(row["matched"] != int(src["matched_boxes"]) for row, src in zip(rows, frames)):
                raise ValueError(f"Baseline matching disagrees with the original analysis for {clip_id}")
            blocks = [
                {"start_frame": a, "end_frame": b - 1, **describe(rows[a:b], reader.spearman)}
                for a, b in BLOCKS
            ]
    return {"clip": clip_id, "settings": sensitivity, "blocks": blocks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("earlier", type=Path)
    parser.add_argument("rainy", type=Path)
    parser.add_argument("output", type=Path, help="Output JSON with all sensitivity and segment results")
    args = parser.parse_args()
    reader = load_reader()
    result = {
        "earlier": evaluate(args.earlier, reader.EARLIER_ID, reader),
        "rainy": evaluate(args.rainy, reader.RAINY_ID, reader),
    }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for name, record in result.items():
        print(f"\n{name}: {record['clip']}")
        writer = csv.DictWriter(sys.stdout, fieldnames=list(record["settings"][0]))
        writer.writeheader()
        writer.writerows(record["settings"])
        writer = csv.DictWriter(sys.stdout, fieldnames=list(record["blocks"][0]))
        writer.writeheader()
        writer.writerows(record["blocks"])


if __name__ == "__main__":
    main()
