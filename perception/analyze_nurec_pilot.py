"""Summarize paired detections and image similarity for one InstantNuRec clip."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean


IOU_THRESHOLD = 0.50


def match_boxes(real, rendered):
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    if not real or not rendered:
        return []
    a = np.asarray([item["xyxy"] for item in real], dtype=np.float64)
    b = np.asarray([item["xyxy"] for item in rendered], dtype=np.float64)
    top_left = np.maximum(a[:, None, :2], b[None, :, :2])
    bottom_right = np.minimum(a[:, None, 2:], b[None, :, 2:])
    intersection = (bottom_right - top_left).clip(0).prod(axis=2)
    area_a = (a[:, 2:] - a[:, :2]).clip(0).prod(axis=1)
    area_b = (b[:, 2:] - b[:, :2]).clip(0).prod(axis=1)
    union = area_a[:, None] + area_b[None, :] - intersection
    iou = np.divide(intersection, union, out=np.zeros_like(union), where=union > 0)

    labels_a = np.asarray([item["class"] for item in real])
    labels_b = np.asarray([item["class"] for item in rendered])
    eligible = (labels_a[:, None] == labels_b[None, :]) & (iou >= IOU_THRESHOLD)
    # Maximize the number of eligible matches first, then total matched IoU.
    reward = np.where(eligible, min(len(real), len(rendered)) + 1 + iou, 0.0)
    rows, columns = linear_sum_assignment(reward, maximize=True)
    return [(i, j, float(iou[i, j])) for i, j in zip(rows, columns) if eligible[i, j]]


def spearman_or_none(x, y):
    from scipy.stats import spearmanr

    if len(set(x)) < 2 or len(set(y)) < 2:
        return None
    return float(spearmanr(x, y).statistic)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path, help="Directory produced by compare_nurec_detection.py")
    parser.add_argument("output", type=Path, help="New directory for the summary and per-frame CSV")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output directory already exists: {args.output}")

    import lpips
    import numpy as np
    from PIL import Image
    from skimage.metrics import structural_similarity
    import torch
    from tqdm import tqdm

    metadata = json.loads((args.pilot / "run.json").read_text(encoding="utf-8"))
    with (args.pilot / "detections.jsonl").open(encoding="utf-8") as source:
        detections = [json.loads(line) for line in source]
    if not detections or [row["frame_index"] for row in detections] != list(range(metadata["frame_pairs"])):
        raise ValueError("Detection records must contain one row per frame in source order")

    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    perceptual_distance = lpips.LPIPS(net="alex", version="0.1").to(device).eval()
    class_counts = defaultdict(Counter)
    matched_ious = []
    confidence_changes = []
    frames = []
    first_timestamp = detections[0]["exposure_start_us"]
    with torch.inference_mode():
        for row in tqdm(detections, unit="pair"):
            index = row["frame_index"]
            pixels = []
            for side in ("real", "rendered"):
                with Image.open(args.pilot / side / f"{index:06d}.png") as image:
                    if image.size != (metadata["width"], metadata["height"]):
                        raise ValueError(f"Unexpected {side} image size for frame {index}: {image.size}")
                    pixels.append(np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0)
                for item in row[side]:
                    class_counts[item["class"]][side] += 1

            ssim = structural_similarity(
                *pixels, channel_axis=-1, data_range=1.0,
                gaussian_weights=True, sigma=1.5, use_sample_covariance=False,
            )
            tensors = [torch.from_numpy(image).permute(2, 0, 1)[None].to(device) for image in pixels]
            distance = perceptual_distance(*tensors, normalize=True).item()

            real, rendered = row["real"], row["rendered"]
            matches = match_boxes(real, rendered)
            for i, j, iou in matches:
                class_counts[real[i]["class"]]["matched"] += 1
                matched_ious.append(iou)
                confidence_changes.append(rendered[j]["score"] - real[i]["score"])
            real_only = len(real) - len(matches)
            render_only = len(rendered) - len(matches)
            union_count = len(matches) + real_only + render_only
            frames.append({
                "frame_index": index,
                "time_s": (row["exposure_start_us"] - first_timestamp) / 1e6,
                "ssim_rgb": float(ssim),
                "lpips_alex": float(distance),
                "real_boxes": len(real),
                "rendered_boxes": len(rendered),
                "matched_boxes": len(matches),
                "real_only": real_only,
                "render_only": render_only,
                "detection_disagreement": (real_only + render_only) / union_count if union_count else None,
            })

    active = [frame for frame in frames if frame["detection_disagreement"] is not None]
    disagreement = [frame["detection_disagreement"] for frame in active]
    summary = {
        "camera": metadata["camera"],
        "detector": metadata["detector"],
        "detector_weights": metadata["weights"],
        "min_confidence": metadata["min_score"],
        "same_class_min_iou": IOU_THRESHOLD,
        "lpips_version": "0.1 (AlexNet)",
        "frame_pairs": len(frames),
        "both_empty_frame_pairs": len(frames) - len(active),
        "frame_pairs_with_unmatched_boxes": sum(d > 0 for d in disagreement),
        "box_counts": {key: sum(frame[key] for frame in frames) for key in (
            "real_boxes", "rendered_boxes", "matched_boxes", "real_only", "render_only",
        )},
        "box_counts_by_class": {
            label: {key: counts[key] for key in ("real", "rendered", "matched")}
            for label, counts in sorted(class_counts.items())
        },
        "mean_matched_iou": mean(matched_ious) if matched_ious else None,
        "mean_matched_confidence_change_render_minus_real": mean(confidence_changes) if confidence_changes else None,
        "mean_ssim_rgb": mean(frame["ssim_rgb"] for frame in frames),
        "mean_lpips_alex": mean(frame["lpips_alex"] for frame in frames),
        "descriptive_within_clip_spearman": {
            "frame_pairs_with_any_boxes": len(active),
            "one_minus_ssim_vs_disagreement": spearman_or_none(
                [1.0 - frame["ssim_rgb"] for frame in active], disagreement,
            ),
            "lpips_vs_disagreement": spearman_or_none(
                [frame["lpips_alex"] for frame in active], disagreement,
            ),
        },
    }

    args.output.mkdir(parents=True)
    with (args.output / "per_frame.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(frames[0]))
        writer.writeheader()
        writer.writerows(frames)
    report = json.dumps(summary, indent=2, allow_nan=False)
    (args.output / "summary.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
