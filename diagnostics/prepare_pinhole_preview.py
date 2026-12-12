"""Rectify five existing NCore/InstantNuRec preview pairs to a shared pinhole view."""

import argparse
from enum import Enum
import json
import math
from pathlib import Path


CAMERA = "camera_front_wide_120fov"
SOURCE_SIZE = (784, 448)
REFERENCE = "https://github.com/NVIDIA/instant-nurec/blob/main/docs/camera_rectification.md"


def pinhole_intrinsics(width, height, fov):
    if width < 2 or height < 2 or not math.isfinite(fov) or not 0 < fov < 180:
        raise ValueError("Width/height must be >=2 and horizontal FOV must be between 0 and 180 degrees")
    focal = width / (2 * math.tan(math.radians(fov) / 2))
    return [[focal, 0.0, width / 2], [0.0, focal, height / 2], [0.0, 0.0, 1.0]]


def verify_alignment(meta, alignment, starts, ends):
    if not starts or len(starts) != len(ends):
        raise ValueError("Expected nonempty exposure arrays of equal length")
    if any(b <= a for a, b in zip(starts, starts[1:])) or any(b <= a for a, b in zip(ends, ends[1:])):
        raise ValueError("Source exposure timestamps must increase strictly")
    if any(end < start for start, end in zip(starts, ends)):
        raise ValueError("Source exposure end precedes start")
    sequence_id, clip_id = meta.get("sequence_id"), meta.get("generic_meta_data", {}).get("source_clip_id")
    if not sequence_id or not clip_id or alignment.get("sequence_id") != sequence_id or alignment.get("source_clip_id") != clip_id:
        raise ValueError("Alignment sequence_id/source_clip_id does not match the source manifest")
    if alignment.get("camera_selector") != CAMERA or alignment.get("image_size") != list(SOURCE_SIZE):
        raise ValueError("Alignment camera selector or source preview resolution does not match")
    if alignment.get("source_frame_count") != len(starts) or alignment.get("video_probe", {}).get("decoded_frame_count") != len(starts):
        raise ValueError("Alignment source/video frame counts do not match the source camera")
    samples = alignment.get("samples", [])
    expected = sorted({0, len(starts) // 4, len(starts) // 2, 3 * len(starts) // 4, len(starts) - 1})
    if len(samples) != 5 or [row.get("frame_index") for row in samples] != expected:
        raise ValueError("Alignment must contain the five default ordered sample indices")
    for row in samples:
        index = row["frame_index"]
        if row.get("exposure_start_us") != starts[index] or row.get("exposure_end_us") != ends[index]:
            raise ValueError(f"Frame {index}: alignment exposure timestamps do not match the source camera")
    return samples


def safe_value(value):
    if isinstance(value, Enum):
        return value.name
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, (list, tuple)):
        return [safe_value(item) for item in value]
    if isinstance(value, dict):
        return {str(key): safe_value(item) for key, item in value.items()}
    if hasattr(value, "tolist"):
        return safe_value(value.tolist())
    return {"type": type(value).__name__}


def camera_parameters(parameters):
    names = ("resolution", "shutter_type", "external_distortion_parameters", "principal_point", "reference_poly",
             "pixeldist_to_angle_poly", "angle_to_pixeldist_poly", "max_angle", "linear_cde", "focal_length", "radial_coeffs")
    return {"type": type(parameters).__name__, **{name: safe_value(getattr(parameters, name)) for name in names if hasattr(parameters, name)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("alignment_preview", type=Path, help="Directory containing alignment.json plus real/ and rendered/ PNGs")
    parser.add_argument("output", type=Path, help="New directory; must not already exist")
    parser.add_argument("--fov", type=float, default=90.0, help="Target horizontal FOV in degrees")
    parser.add_argument("--width", type=int, default=784)
    parser.add_argument("--height", type=int, default=448)
    args = parser.parse_args()
    intrinsic = pinhole_intrinsics(args.width, args.height, args.fov)
    manifest, preview = args.manifest.resolve(strict=True), args.alignment_preview.resolve(strict=True)
    meta = json.loads(manifest.read_text(encoding="utf-8"))
    alignment = json.loads((preview / "alignment.json").read_text(encoding="utf-8"))

    import ncore.data
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    import torch
    import torch.nn.functional as functional
    from upath import UPath
    from ncore.impl.sensors.camera import CameraModel
    from instant_nurec.datasets.instantnurec_base import CameraSubsampler
    from instant_nurec.utils.ncore_utils import create_sequence_loader, parse_sequence_meta_file

    torch.set_num_threads(4)
    _, _, stores = parse_sequence_meta_file(UPath(str(manifest)))
    loader = create_sequence_loader(stores, True, "default", "default", "default", "default")
    camera = loader.get_camera_sensor(CAMERA)
    starts = np.asarray(camera.get_frames_timestamps_us(ncore.data.FrameTimepoint.START))
    ends = np.asarray(camera.get_frames_timestamps_us(ncore.data.FrameTimepoint.END))
    if starts.ndim != 1 or ends.ndim != 1:
        raise ValueError("Expected one-dimensional source timestamp arrays")
    samples = verify_alignment(meta, alignment, starts.tolist(), ends.tolist())
    original_parameters_metadata = camera_parameters(camera.model_parameters)
    source_parameters = CameraSubsampler(frame_width=784, frame_height=448).apply_camera_parameters(camera.model_parameters)
    if tuple(int(value) for value in source_parameters.resolution) != SOURCE_SIZE:
        raise ValueError("Subsampled calibration resolution must match the 784x448 preview PNGs")
    source_model = CameraModel.from_parameters(source_parameters, device="cpu")
    ys, xs = torch.meshgrid(torch.arange(args.height, dtype=torch.float32), torch.arange(args.width, dtype=torch.float32), indexing="ij")
    rays = torch.stack(((xs.reshape(-1) - intrinsic[0][2]) / intrinsic[0][0],
                        (ys.reshape(-1) - intrinsic[1][2]) / intrinsic[1][1], torch.ones(args.width * args.height)), dim=-1)
    rays = functional.normalize(rays, dim=-1)
    projection = source_model.camera_rays_to_image_points(rays)
    points = projection.image_points.reshape(-1, 2).to(device="cpu", dtype=torch.float32)
    valid = projection.valid_flag.reshape(-1).to(device="cpu").bool()
    if points.shape[0] != args.width * args.height or valid.numel() != points.shape[0]:
        raise ValueError("SDK projection returned an unexpected point/validity shape")
    valid &= torch.isfinite(points).all(dim=-1)
    valid &= (points[:, 0] >= 0) & (points[:, 0] <= SOURCE_SIZE[0] - 1)
    valid &= (points[:, 1] >= 0) & (points[:, 1] <= SOURCE_SIZE[1] - 1)
    grid = torch.stack((2 * points[:, 0] / (SOURCE_SIZE[0] - 1) - 1, 2 * points[:, 1] / (SOURCE_SIZE[1] - 1) - 1), dim=-1)
    grid = torch.where(valid[:, None], grid, torch.full_like(grid, 2.0)).reshape(1, args.height, args.width, 2)
    mask = valid.reshape(args.height, args.width).cpu().numpy()
    if not mask.any():
        raise ValueError("The target pinhole view has no valid source pixels")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    for name in ("real_pinhole", "instant_pinhole"):
        (output / name).mkdir()
    Image.fromarray(mask.astype(np.uint8) * 255).save(output / "common_valid_mask.png")
    font = ImageFont.load_default()
    for path in ("DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            font = ImageFont.truetype(path, 24)
            break
        except OSError:
            pass
    sheet = Image.new("RGB", (args.width * 2, (args.height + 48) * len(samples)), "#171b23")
    with torch.inference_mode():
        for row_index, row in enumerate(samples):
            index = row["frame_index"]
            for column, (source_dir, target_dir, label) in enumerate((("real", "real_pinhole", "REAL pinhole"), ("rendered", "instant_pinhole", "InstantNuRec pinhole"))):
                with Image.open(preview / source_dir / f"{index:06d}.png") as encoded:
                    image = encoded.convert("RGB")
                if image.size != SOURCE_SIZE:
                    raise ValueError(f"Unexpected source PNG size: {image.size}")
                pixels = torch.from_numpy(np.array(image).copy()).permute(2, 0, 1).float()[None] / 255.0
                warped = functional.grid_sample(pixels, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
                array = warped[0].permute(1, 2, 0).mul(255).round().clamp(0, 255).byte().cpu().numpy()
                array[~mask] = 0
                Image.fromarray(array).save(output / target_dir / f"{index:06d}.png")
                array[~mask] = 64
                x, y = column * args.width, row_index * (args.height + 48)
                sheet.paste(Image.fromarray(array), (x, y + 48))
                seconds = (row["exposure_start_us"] - int(starts[0])) / 1_000_000
                ImageDraw.Draw(sheet).text((x + 10, y + 10), f"{label} | frame {index} | {seconds:.3f}s", fill="white", font=font)
    sheet.save(output / "pinhole_sheet.png")
    report = {"manifest": str(manifest), "alignment_preview": str(preview), "sequence_id": meta["sequence_id"],
              "source_clip_id": meta["generic_meta_data"]["source_clip_id"], "camera_selector": CAMERA, "samples": samples,
              "source_frame_count": len(starts), "source_parameters_original": original_parameters_metadata,
              "source_parameters_subsampled": camera_parameters(source_parameters), "source_image_size": list(SOURCE_SIZE),
              "target": {"width": args.width, "height": args.height, "horizontal_fov_degrees": args.fov, "K": intrinsic,
                         "ray_coordinates": "x right, y down, z forward; normalized ((u-cx)/fx,(v-cy)/fy,1)"},
              "method": f"{type(source_parameters).__name__} -> pinhole inverse warp; cropped field of view",
              "interpolation": "torch grid_sample bilinear, align_corners=True; no added photometric adjustment",
              "common_valid_mask": {"file": "common_valid_mask.png", "valid_pixels": int(mask.sum()), "total_pixels": int(mask.size),
                                    "meaning": "SDK projection validity plus finite coordinates and source pixel bounds; not an occlusion mask"},
              "reference": REFERENCE, "notes": ["No inpainting. Saved invalid pixels are zero; sheet displays them gray.",
              "2D rectification only; no native CARLA capture, coordinate alignment, perception metric or accuracy claim.",
              "2D reprojection preserves the source rolling-shutter timing pattern; it does not create a true global-shutter frame.",
              "InstantNuRec input was decoded from a lossy MP4; source trajectory preview is not a held-out test."]}
    (output / "projection.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved pinhole pairs, common_valid_mask.png and pinhole_sheet.png to {output}")


if __name__ == "__main__":
    main()
