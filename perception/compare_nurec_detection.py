"""Pair a pa-front InstantNuRec video with its NCore frames and detect objects."""

import argparse
import json
import subprocess
from pathlib import Path


CAMERA = "camera_front_wide_120fov"
IMAGE_SIZE = (784, 448)
CLASSES = {"person", "bicycle", "car", "motorcycle", "bus", "truck"}
MIN_SCORE = 0.30


def detections(prediction, categories):
    rows = []
    for box, label, score in zip(
        prediction["boxes"].tolist(),
        prediction["labels"].tolist(),
        prediction["scores"].tolist(),
    ):
        category = categories[label]
        if score >= MIN_SCORE and category in CLASSES:
            rows.append({"class": category, "score": score, "xyxy": box})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="NCore clip JSON used for rendering")
    parser.add_argument("video", type=Path, help="InstantNuRec pa-front .render.mp4")
    parser.add_argument("output", type=Path, help="New directory for frames and detections")
    args = parser.parse_args()

    import ncore.data
    import numpy as np
    from PIL import Image
    import torch
    import torchvision
    from torchvision.models.detection import (
        SSDLite320_MobileNet_V3_Large_Weights,
        ssdlite320_mobilenet_v3_large,
    )
    from tqdm import tqdm
    from upath import UPath

    from instant_nurec.datasets.instantnurec_base import CameraSubsampler
    from instant_nurec.utils.ncore_utils import create_sequence_loader, parse_sequence_meta_file

    manifest = args.manifest.resolve(strict=True)
    video = args.video.resolve(strict=True)
    _, _, stores = parse_sequence_meta_file(UPath(str(manifest)))
    loader = create_sequence_loader(stores, True, "default", "default", "default", "default")
    camera = loader.get_camera_sensor(CAMERA)
    start_us = np.asarray(camera.get_frames_timestamps_us(ncore.data.FrameTimepoint.START), dtype=np.int64)
    end_us = np.asarray(camera.get_frames_timestamps_us(ncore.data.FrameTimepoint.END), dtype=np.int64)
    if start_us.ndim != 1 or not start_us.size or start_us.shape != end_us.shape:
        raise ValueError("Expected nonempty source exposure timestamp arrays of the same length")
    if np.any(np.diff(start_us) <= 0) or np.any(end_us < start_us):
        raise ValueError("Invalid source exposure timestamps")

    args.output.mkdir(parents=True, exist_ok=False)
    real_dir = args.output / "real"
    render_dir = args.output / "rendered"
    real_dir.mkdir()
    render_dir.mkdir()
    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
            "-i", str(video), "-map", "0:v:0", "-fps_mode", "passthrough",
            "-threads", "2", "-start_number", "0", str(render_dir / "%06d.png"),
        ],
        check=True,
    )
    rendered_frames = sorted(render_dir.glob("*.png"))
    expected_names = [f"{index:06d}.png" for index in range(len(start_us))]
    if [frame.name for frame in rendered_frames] != expected_names:
        raise ValueError(f"Expected {len(start_us)} sequential render frames, got {len(rendered_frames)}")
    print(f"Matched {len(rendered_frames)} frames in source order for {CAMERA}", flush=True)

    torch.set_num_threads(4)
    sampler = CameraSubsampler(frame_width=IMAGE_SIZE[0], frame_height=IMAGE_SIZE[1])
    weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
    categories = weights.meta["categories"]
    preprocess = weights.transforms()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ssdlite320_mobilenet_v3_large(weights=weights).to(device).eval()
    print(f"Running SSDLite320 MobileNetV3 on {device} at confidence >= {MIN_SCORE}", flush=True)

    temporary_results = args.output / "detections.jsonl.partial"
    with temporary_results.open("w", encoding="utf-8") as results, torch.inference_mode():
        for index, render_path in enumerate(tqdm(rendered_frames, unit="pair")):
            real_pixels = camera.get_frame_image_array(index).astype(np.float32) / 255.0
            real_pixels = sampler.apply_frame_data(real_pixels)
            real = Image.fromarray(np.rint(real_pixels * 255.0).clip(0, 255).astype(np.uint8))
            with Image.open(render_path) as encoded_render:
                rendered = encoded_render.convert("RGB")
            if real.size != IMAGE_SIZE or rendered.size != IMAGE_SIZE:
                raise ValueError(f"Frame {index}: expected {IMAGE_SIZE}, got {real.size} and {rendered.size}")

            real.save(real_dir / render_path.name)
            real_predictions, render_predictions = model(
                [preprocess(image).to(device) for image in (real, rendered)]
            )
            row = {
                "frame_index": index,
                "exposure_start_us": int(start_us[index]),
                "exposure_end_us": int(end_us[index]),
                "real": detections(real_predictions, categories),
                "rendered": detections(render_predictions, categories),
            }
            results.write(json.dumps(row, allow_nan=False) + "\n")

    (args.output / "run.json").write_text(
        json.dumps(
            {
                "manifest": str(manifest),
                "video": str(video),
                "camera": CAMERA,
                "width": IMAGE_SIZE[0],
                "height": IMAGE_SIZE[1],
                "frame_pairs": len(rendered_frames),
                "detector": "ssdlite320_mobilenet_v3_large",
                "weights": weights.name,
                "torch": torch.__version__,
                "torchvision": torchvision.__version__,
                "device": str(device),
                "min_score": MIN_SCORE,
                "classes": sorted(CLASSES),
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    final_results = args.output / "detections.jsonl"
    temporary_results.rename(final_results)
    print(f"Saved {len(rendered_frames)} paired detection records to {final_results.resolve()}")


if __name__ == "__main__":
    main()
