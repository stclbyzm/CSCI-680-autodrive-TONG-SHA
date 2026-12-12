"""Sample source NCore and InstantNuRec frames for a visual temporal/order check."""

import argparse
from fractions import Fraction
import json
from pathlib import Path
import shutil
import subprocess
import tempfile


CAMERA = "camera_front_wide_120fov"
IMAGE_SIZE = (784, 448)


def sample_indices(count):
    if count < 1:
        raise ValueError("Source camera has no frames")
    return sorted({0, count // 4, count // 2, 3 * count // 4, count - 1})


def validate_timestamps(starts, ends):
    if not starts or len(starts) != len(ends):
        raise ValueError("Expected nonempty exposure start/end arrays of equal length")
    if any(b <= a for a, b in zip(starts, starts[1:])):
        raise ValueError("Exposure starts must be strictly increasing")
    if any(b <= a for a, b in zip(ends, ends[1:])):
        raise ValueError("Exposure ends must be strictly increasing")
    if any(end < start for start, end in zip(starts, ends)):
        raise ValueError("Exposure end precedes exposure start")


def require_tool(name):
    executable = shutil.which(name)
    if executable is None:
        raise RuntimeError(f"{name} is required. Install ffmpeg (including ffprobe), then add its bin directory to PATH.")
    return executable


def probe_video(video):
    result = subprocess.run(
        [require_tool("ffprobe"), "-v", "error", "-select_streams", "v:0", "-count_frames",
         "-show_entries", "stream=width,height,avg_frame_rate,r_frame_rate,nb_frames,nb_read_frames,duration",
         "-of", "json", str(video)], capture_output=True, text=True, check=True, timeout=120,
    )
    streams = json.loads(result.stdout).get("streams", [])
    if len(streams) != 1:
        raise ValueError("Expected one selected video stream")
    stream = streams[0]
    count = stream.get("nb_read_frames", "")
    if not str(count).isdigit() or int(count) < 1:
        raise ValueError("ffprobe could not count decoded video frames")
    if (stream.get("width"), stream.get("height")) != IMAGE_SIZE:
        raise ValueError(f"Expected video dimensions {IMAGE_SIZE}, got {stream.get('width')}x{stream.get('height')}")
    fps = Fraction(stream.get("avg_frame_rate", "0/1"))
    if fps <= 0:
        raise ValueError("Video has no valid average frame rate")
    return dict(stream, decoded_frame_count=int(count), average_fps=float(fps))


def extract_frames(video, indices, destination, output):
    selection = "+".join(f"eq(n\\,{index})" for index in indices)
    with tempfile.TemporaryDirectory(prefix="selected_", dir=output) as temporary:
        temporary = Path(temporary)
        subprocess.run(
            [require_tool("ffmpeg"), "-hide_banner", "-loglevel", "error", "-nostdin",
             "-i", str(video), "-map", "0:v:0", "-vf", "select=" + selection,
             "-fps_mode", "passthrough", "-threads", "2", "-start_number", "0",
             str(temporary / "%06d.png")], check=True, timeout=120,
        )
        frames = sorted(temporary.glob("*.png"))
        if len(frames) != len(indices):
            raise ValueError(f"Expected {len(indices)} selected video frames, got {len(frames)}")
        for index, frame in zip(indices, frames):
            frame.rename(destination / f"{index:06d}.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="NCore clip JSON used by InstantNuRec")
    parser.add_argument("video", type=Path, help="InstantNuRec pa-front .render.mp4")
    parser.add_argument("output", type=Path, help="New output directory; must not already exist")
    args = parser.parse_args()
    manifest, video = args.manifest.resolve(strict=True), args.video.resolve(strict=True)
    video_info = probe_video(video)
    require_tool("ffmpeg")

    import ncore.data
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    from upath import UPath
    from instant_nurec.datasets.instantnurec_base import CameraSubsampler
    from instant_nurec.utils.ncore_utils import create_sequence_loader, parse_sequence_meta_file

    manifest_meta = json.loads(manifest.read_text(encoding="utf-8"))
    _, _, stores = parse_sequence_meta_file(UPath(str(manifest)))
    loader = create_sequence_loader(stores, True, "default", "default", "default", "default")
    camera = loader.get_camera_sensor(CAMERA)
    starts = np.asarray(camera.get_frames_timestamps_us(ncore.data.FrameTimepoint.START))
    ends = np.asarray(camera.get_frames_timestamps_us(ncore.data.FrameTimepoint.END))
    if starts.ndim != 1 or ends.ndim != 1:
        raise ValueError("Expected one-dimensional source exposure timestamp arrays")
    starts, ends = starts.tolist(), ends.tolist()
    validate_timestamps(starts, ends)
    if video_info["decoded_frame_count"] != len(starts):
        raise ValueError(f"Source has {len(starts)} frames; video decodes to {video_info['decoded_frame_count']}")
    indices = sample_indices(len(starts))
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    for name in ("real", "rendered", "pairs"):
        (output / name).mkdir()
    extract_frames(video, indices, output / "rendered", output)
    font = ImageFont.load_default()
    for font_path in ("DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            font = ImageFont.truetype(font_path, 24)
            break
        except OSError:
            pass
    sampler = CameraSubsampler(frame_width=IMAGE_SIZE[0], frame_height=IMAGE_SIZE[1])
    row_height = IMAGE_SIZE[1] + 48
    sheet = Image.new("RGB", (IMAGE_SIZE[0] * 2, row_height * len(indices)), "#171b23")
    samples = []
    for row, index in enumerate(indices):
        pixels = camera.get_frame_image_array(index).astype(np.float32) / 255.0
        pixels = sampler.apply_frame_data(pixels)
        real = Image.fromarray(np.rint(pixels * 255.0).clip(0, 255).astype(np.uint8)).convert("RGB")
        with Image.open(output / "rendered" / f"{index:06d}.png") as encoded:
            rendered = encoded.convert("RGB")
        if real.size != IMAGE_SIZE or rendered.size != IMAGE_SIZE:
            raise ValueError(f"Frame {index}: expected {IMAGE_SIZE}, got {real.size} and {rendered.size}")
        real.save(output / "real" / f"{index:06d}.png")
        pair = Image.new("RGB", (IMAGE_SIZE[0] * 2, row_height), "#171b23")
        pair.paste(real, (0, 48))
        pair.paste(rendered, (IMAGE_SIZE[0], 48))
        draw = ImageDraw.Draw(pair)
        relative_s = (starts[index] - starts[0]) / 1_000_000
        label = f"frame {index} | t={relative_s:.3f}s"
        draw.text((10, 10), "REAL | " + label, font=font, fill="white")
        draw.text((IMAGE_SIZE[0] + 10, 10), "InstantNuRec | " + label, font=font, fill="white")
        pair.save(output / "pairs" / f"{index:06d}.png")
        sheet.paste(pair, (0, row * row_height))
        samples.append({"frame_index": index, "relative_start_s": relative_s,
                        "exposure_start_us": starts[index], "exposure_end_us": ends[index]})
    sheet.save(output / "alignment_sheet.png")
    generic_meta = manifest_meta.get("generic_meta_data", {})
    report = {
        "manifest": str(manifest), "video": str(video), "camera_selector": CAMERA,
        "camera_uuid": None, "camera_uuid_note": "No confirmed SDK UUID accessor used; selector is the SDK logical camera name.",
        "sequence_id": manifest_meta.get("sequence_id"), "source_clip_id": generic_meta.get("source_clip_id"),
        "calibration_type": generic_meta.get("calibration_type"),
        "calibration_note": "Real frames use the existing CameraSubsampler(784,448) pipeline; numeric calibration is not exported.",
        "real_pixel_processing": "Source uint8 /255 -> CameraSubsampler(784,448) -> round*255 and clip to uint8; RGB PNG, no added photometric adjustment.",
        "render_pixel_processing": "ffmpeg select by decoded ordinal; RGB PNG decoded from MP4 without a resize filter.",
        "source_frame_count": len(starts), "video_probe": video_info,
        "source_first": {"exposure_start_us": starts[0], "exposure_end_us": ends[0]},
        "source_last": {"exposure_start_us": starts[-1], "exposure_end_us": ends[-1]},
        "image_size": list(IMAGE_SIZE), "samples": samples,
        "notes": ["Frame counts match and source timestamps increase. Pairing by ordinal index still requires visual temporal/order review.",
                  "This visual temporal/order check is not a ground-truth accuracy test.",
                  "Rendered PNGs are decoded from a lossy MP4.",
                  "This uses the source trajectory, not a held-out test."],
    }
    (output / "alignment.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved frames {indices} and alignment_sheet.png to {output}", flush=True)


if __name__ == "__main__":
    main()
