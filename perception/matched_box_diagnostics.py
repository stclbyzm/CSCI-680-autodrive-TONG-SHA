"""Recompute the matched-box high-confidence, median, and quartile summaries."""

import argparse
from functools import lru_cache
import json
from pathlib import Path
from statistics import mean, median, quantiles

from compare_clip_results import EARLIER_ID, RAINY_ID, read_clip
from detection_sensitivity import iou


def matched_boxes(real, neural, threshold):
    """Find maximum eligible match count, breaking ties by total overlap."""
    eligible = []
    for box in real:
        candidates = []
        for j, other in enumerate(neural):
            if other["class"] == box["class"]:
                overlap = iou(box, other)
                if overlap >= threshold:
                    candidates.append((j, overlap))
        eligible.append(candidates)

    @lru_cache(maxsize=None)
    def assign(i, used):
        if i == len(real):
            return 0, 0.0, ()
        best = assign(i + 1, used)
        for j, overlap in eligible[i]:
            bit = 1 << j
            if not used & bit:
                count, total, pairs = assign(i + 1, used | bit)
                candidate = count + 1, total + overlap, ((i, j, overlap),) + pairs
                if candidate[:2] > best[:2]:
                    best = candidate
        return best

    return assign(0, 0)[2]


def summarize(root, clip_id):
    _, summary, frames, detections, _ = read_clip(root, clip_id)
    deltas = []
    overlaps = []
    if len(detections) != len(frames):
        raise ValueError("Detection and frame counts differ")
    for detection, frame in zip(detections, frames):
        real, neural = detection["real"], detection["rendered"]
        pairs = matched_boxes(real, neural, summary["same_class_min_iou"])
        if len(pairs) != int(frame["matched_boxes"]):
            raise ValueError(f"Match count differs at frame {detection['frame_index']}")
        for i, j, overlap in pairs:
            deltas.append(neural[j]["score"] - real[i]["score"])
            overlaps.append(overlap)
    if abs(mean(deltas) - summary["mean_matched_confidence_change_render_minus_real"]) > 1e-10:
        raise ValueError("Matched confidence differences disagree with the original analysis")
    q1, _, q3 = quantiles(deltas, n=4, method="inclusive")
    return {
        "matched": len(deltas),
        "median_iou": median(overlaps),
        "mean_confidence_difference": mean(deltas),
        "median_confidence_difference": median(deltas),
        "confidence_difference_q1_q3": [q1, q3],
        "higher_neural_confidence": sum(delta > 0 for delta in deltas),
        "class_counts": summary["box_counts_by_class"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("earlier", type=Path)
    parser.add_argument("rainy", type=Path)
    args = parser.parse_args()
    print(json.dumps({"earlier": summarize(args.earlier, EARLIER_ID),
                      "rainy": summarize(args.rainy, RAINY_ID)}, indent=2))


if __name__ == "__main__":
    main()
