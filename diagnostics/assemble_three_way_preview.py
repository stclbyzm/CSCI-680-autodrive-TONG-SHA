"""Label three-camera geometry checks; no similarity or safety scores."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preview", type=Path)
    args = parser.parse_args()
    from PIL import Image, ImageDraw, ImageFont

    root = args.preview.resolve(strict=True)
    projection = json.loads((root / "projection.json").read_text())
    plan = json.loads((root / "native_camera_plan.json").read_text())
    native = json.loads((root / "native_capture/summary.json").read_text())
    if native.get("status") != "ok":
        raise ValueError("Native capture did not succeed.")
    width, height = plan["image_size"]
    target = projection["target"]
    if (target["width"], target["height"]) != (width, height) or abs(target["horizontal_fov_degrees"] - plan["horizontal_fov_degrees"]) > 1e-8:
        raise ValueError("Native and rectified cameras have different intrinsics.")
    if max(abs(target["K"][i][j] - plan["target_K"][i][j]) for i in range(3) for j in range(3)) > 1e-8:
        raise ValueError("Native and rectified pinhole matrices differ.")
    if native.get("map_sha256") != plan["source_map_sha256"]:
        raise ValueError("Native camera plan and rendered map hashes differ.")
    mask = Image.open(root / "common_valid_mask.png").convert("L")
    if mask.size != (width, height):
        raise ValueError("Common mask has a different size.")
    pairs = root / "three_way_pairs"
    pairs.mkdir(exist_ok=False)
    font = ImageFont.load_default()
    for path in ("DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            font = ImageFont.truetype(path, 23)
            break
        except OSError:
            pass
    row_height = height + 48
    sheet = Image.new("RGB", (width * 3, row_height * len(plan["samples"])), "#171b23")
    for row, sample in enumerate(plan["samples"]):
        index = sample["frame_index"]
        filenames = (root / "real_pinhole" / f"{index:06d}.png",
                     root / "instant_pinhole" / f"{index:06d}.png",
                     root / "native_capture" / f"native_{index:06d}.png")
        panel = Image.new("RGB", (width * 3, row_height), "#171b23")
        draw = ImageDraw.Draw(panel)
        for col, (label, filename) in enumerate(zip(("REAL", "InstantNuRec", "CARLA road geometry"), filenames)):
            with Image.open(filename) as encoded:
                frame = encoded.convert("RGB")
            if frame.size != (width, height):
                raise ValueError(f"Unexpected size: {filename}")
            display = Image.composite(frame, Image.new("RGB", frame.size, "#606060"), mask)
            panel.paste(display, (width * col, 48))
            draw.text((width * col + 10, 10), f"{label} | frame {index}", font=font, fill="white")
        panel.save(pairs / f"{index:06d}.png")
        sheet.paste(panel, (0, row * row_height))
    sheet.save(root / "three_way_sheet.png")
    report = {
        "status": "geometry_preview_ready", "preview": str(root),
        "source_frame_indices": [s["frame_index"] for s in plan["samples"]],
        "horizontal_fov_degrees": plan["horizontal_fov_degrees"],
        "image_size": [width, height], "native_capture_status": native["status"],
        "projection_metadata": "projection.json", "pose_metadata": "native_camera_plan.json",
        "notes": ["Three-way geometric checks, not a full-scene rendering comparison.",
                  "CARLA contains daylight road geometry, without reconstructed background or traffic replay.",
                  "Real and InstantNuRec retain rolling shutter; CARLA uses an exposure-midpoint static pose.",
                  "Gray display regions are outside the shared geometric projection mask.",
                  "The mask does not remove rain, wipers, ego vehicle or occluded objects.",
                  "InstantNuRec samples were decoded from a lossy MP4; final metric inputs should use lossless renders."],
    }
    (root / "three_way_preview.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Three-way geometry preview ready:", root / "three_way_sheet.png", flush=True)


if __name__ == "__main__":
    main()
