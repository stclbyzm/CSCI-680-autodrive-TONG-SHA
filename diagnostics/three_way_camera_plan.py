#!/usr/bin/env python3
"""Create native CARLA camera poses from extracted NuRec metadata, without CARLA.

Usage: three_way_camera_plan.py fixed_carla_input alignment.json output_plan.json
Only Python's standard library is required. Existing output files are refused.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

PROJECTION_SOURCE = "https://github.com/carla-simulator/carla/blob/0.9.16/PythonAPI/examples/nvidia/nurec/projection_functions.py"
ROTATION_SOURCE = "https://github.com/carla-simulator/carla/blob/0.9.16/LibCarla/source/carla/geom/Transform.h#L81-L100"


def identity():
    return [[float(i == j) for j in range(4)] for i in range(4)]


def multiply(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(len(b))) for j in range(len(b[0]))] for i in range(len(a))]


def rotation_quality(matrix):
    r = [row[:3] for row in matrix[:3]]
    det = (r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
           - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
           + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0]))
    error = max(abs(sum(r[k][i] * r[k][j] for k in range(3)) - float(i == j)) for i in range(3) for j in range(3))
    return {"determinant": det, "max_orthogonality_error": error}


def validate_transform(matrix, name):
    if len(matrix) != 4 or any(len(row) != 4 for row in matrix):
        raise ValueError(f"{name}: expected a 4x4 matrix")
    if not all(isinstance(x, (int, float)) and math.isfinite(x) for row in matrix for x in row):
        raise ValueError(f"{name}: non-finite or non-numeric matrix value")
    if max(abs(matrix[3][i] - float(i == 3)) for i in range(4)) > 1e-8:
        raise ValueError(f"{name}: invalid homogeneous last row")
    quality = rotation_quality(matrix)
    if abs(quality["determinant"] - 1.0) > 1e-5 or quality["max_orthogonality_error"] > 1e-5:
        raise ValueError(f"{name}: rotation is not proper/orthogonal: {quality}")
    return quality


def quaternion_from_matrix(matrix):
    """Return normalized (w,x,y,z); choose a stable diagonal branch."""
    r = matrix
    trace = r[0][0] + r[1][1] + r[2][2]
    if trace > 0:
        s = 2 * math.sqrt(trace + 1)
        q = [s / 4, (r[2][1] - r[1][2]) / s, (r[0][2] - r[2][0]) / s, (r[1][0] - r[0][1]) / s]
    else:
        i = max(range(3), key=lambda k: r[k][k])
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2 * math.sqrt(max(0.0, 1 + r[i][i] - r[j][j] - r[k][k]))
        q = [0.0] * 4
        q[0], q[i + 1] = (r[k][j] - r[j][k]) / s, s / 4
        q[j + 1], q[k + 1] = (r[j][i] + r[i][j]) / s, (r[k][i] + r[i][k]) / s
    norm = math.sqrt(sum(v * v for v in q))
    return [v / norm for v in q]


def slerp(a, b, fraction):
    dot = sum(x * y for x, y in zip(a, b))
    if dot < 0:
        b, dot = [-v for v in b], -dot
    dot = min(1.0, max(-1.0, dot))
    if dot > 0.9995:
        result = [(1 - fraction) * x + fraction * y for x, y in zip(a, b)]
    else:
        angle = math.acos(dot)
        wa, wb = math.sin((1 - fraction) * angle) / math.sin(angle), math.sin(fraction * angle) / math.sin(angle)
        result = [wa * x + wb * y for x, y in zip(a, b)]
    norm = math.sqrt(sum(v * v for v in result))
    return [v / norm for v in result]


def matrix_from_quaternion(q):
    w, x, y, z = q
    result = identity()
    result[:3] = [[1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w), 0.0],
                  [2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w), 0.0],
                  [2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y), 0.0]]
    return result


def midpoint_pose(start, end):
    validate_transform(start, "exposure-start rig pose")
    validate_transform(end, "exposure-end rig pose")
    result = matrix_from_quaternion(slerp(quaternion_from_matrix(start), quaternion_from_matrix(end), 0.5))
    for i in range(3):
        result[i][3] = (start[i][3] + end[i][3]) / 2
    return result


def carla_rotation_matrix(pitch, yaw, roll):
    p, y, r = map(math.radians, (pitch, yaw, roll))
    cp, sp, cy, sy, cr, sr = math.cos(p), math.sin(p), math.cos(y), math.sin(y), math.cos(r), math.sin(r)
    return [[cp*cy, cy*sp*sr-sy*cr, -cy*sp*cr-sy*sr],
            [cp*sy, sy*sp*sr+cy*cr, -sy*sp*cr+cy*sr], [sp, -cp*sr, cp*cr]]


def carla_euler(matrix):
    cp = math.hypot(matrix[0][0], matrix[1][0])
    if cp < 1e-8:
        raise ValueError("Camera pitch is at Euler gimbal lock; explicit handling required.")
    return dict(pitch=math.degrees(math.atan2(matrix[2][0], cp)),
                yaw=math.degrees(math.atan2(matrix[1][0], matrix[0][0])),
                roll=math.degrees(math.atan2(-matrix[2][1], matrix[2][2])))


def georeference(root):
    node = root.find(".//{*}geoReference")
    if node is None or not node.text:
        raise ValueError("map.xodr has no geoReference")
    values = {key: [] for key in ("lat", "lon", "alt")}
    for token in node.text.split():
        for key, prefixes in {"lat": ("+lat_0=",), "lon": ("+lon_0=",), "alt": ("+alt_0=", "+=alt_0=")}.items():
            for prefix in prefixes:
                if token.startswith(prefix):
                    values[key].append(float(token[len(prefix):]))
    if any(len(v) != 1 or not math.isfinite(v[0]) for v in values.values()):
        raise ValueError("Require exactly one finite lat_0, lon_0 and alt_0 in geoReference")
    lat, lon, alt = (values[key][0] for key in ("lat", "lon", "alt"))
    if not -90 <= lat <= 90 or not -180 <= lon <= 180:
        raise ValueError("Invalid geoReference latitude/longitude")
    return {"text": node.text.strip(), "latitude": lat, "longitude": lon, "altitude": alt}


def ecef_to_enu(reference):
    lat, lon = map(math.radians, (reference["latitude"], reference["longitude"]))
    alt, a, flattening = reference["altitude"], 6378137.0, 1 / 298.257223563
    b = a * (1 - flattening)
    n = a / math.sqrt(1 - ((a*a - b*b) / (a*a)) * math.sin(lat)**2)
    origin = [(n + alt) * math.cos(lat) * math.cos(lon), (n + alt) * math.cos(lat) * math.sin(lon),
              (n * b*b / (a*a) + alt) * math.sin(lat)]
    rotation = [[-math.sin(lon), math.cos(lon), 0.0],
                [-math.sin(lat)*math.cos(lon), -math.sin(lat)*math.sin(lon), math.cos(lat)],
                [math.cos(lat)*math.cos(lon), math.cos(lat)*math.sin(lon), math.sin(lat)]]
    return [row + [-sum(row[k] * origin[k] for k in range(3))] for row in rotation] + [[0.0, 0.0, 0.0, 1.0]]


def sampled_reference_lines(root):
    """One-meter line/arc samples for a height sanity check, not lane surfaces."""
    points, skipped = [], []
    for road in root.findall("{*}road"):
        elevations = sorted(road.findall("{*}elevationProfile/{*}elevation"), key=lambda e: float(e.get("s")))
        for geometry in road.findall("{*}planView/{*}geometry"):
            x, y, heading, length, s0 = (float(geometry.get(k)) for k in ("x", "y", "hdg", "length", "s"))
            line, arc = geometry.find("{*}line"), geometry.find("{*}arc")
            if line is None and arc is None:
                skipped.append(road.get("id")); continue
            curvature = float(arc.get("curvature")) if arc is not None else 0.0
            for i in range(max(1, math.ceil(length)) + 1):
                u = length * i / max(1, math.ceil(length))
                if abs(curvature) < 1e-12:
                    px, py = x + u*math.cos(heading), y + u*math.sin(heading)
                else:
                    px = x + (math.sin(heading + curvature*u) - math.sin(heading)) / curvature
                    py = y - (math.cos(heading + curvature*u) - math.cos(heading)) / curvature
                s = s0 + u
                eligible = [e for e in elevations if float(e.get("s")) <= s + 1e-9]
                if not eligible:
                    continue
                elevation = eligible[-1]; ds = s - float(elevation.get("s"))
                z = sum(float(elevation.get(key, "0")) * ds**power for power, key in enumerate(("a", "b", "c", "d")))
                points.append({"road_id": road.get("id"), "s": s, "x": px, "y": py, "z": z})
    return points, sorted(set(skipped))


def create_plan(input_dir, alignment_path):
    xodr_path = input_dir / "map.xodr"
    xodr_bytes = xodr_path.read_bytes(); root = ET.fromstring(xodr_bytes)
    rig_path = input_dir / "rig_trajectories.json"
    metadata = json.loads(rig_path.read_text(encoding="utf-8"))
    alignment = json.loads(alignment_path.read_text(encoding="utf-8"))
    matches = [r for r in metadata["rig_trajectories"] if r["sequence_id"] == alignment["sequence_id"]]
    cameras = [(key, c) for key, c in metadata["camera_calibrations"].items()
               if c["logical_sensor_name"] == alignment["camera_selector"] and c["sequence_id"] == alignment["sequence_id"]]
    if len(matches) != 1 or len(cameras) != 1:
        raise ValueError("Expected exactly one matching sequence and camera")
    rig, (camera_key, camera) = matches[0], cameras[0]
    timestamps = rig["cameras_frame_timestamps_us"][camera_key]
    frame_poses = rig["cameras_frame_T_rig_worlds"][camera_key]
    if len(timestamps) != alignment["source_frame_count"] or len(frame_poses) != len(timestamps):
        raise ValueError("Camera frame counts do not match alignment.json")
    reference = georeference(root)
    validate_transform(metadata["T_world_base"], "T_world_base")
    validate_transform(camera["T_sensor_rig"], "T_sensor_rig")
    base_to_enu = multiply(ecef_to_enu(reference), metadata["T_world_base"])
    if math.sqrt(sum(base_to_enu[i][3]**2 for i in range(3))) > 10000:
        raise ValueError("ENU translation exceeds 10 km; refuse uncertain alignment")
    world_flip = identity(); world_flip[1][1] = -1.0
    ue_camera_to_cv = [[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
    samples = []
    for sample in alignment["samples"]:
        index = sample["frame_index"]
        expected = [sample["exposure_start_us"], sample["exposure_end_us"]]
        if not isinstance(index, int) or index < 0 or index >= len(timestamps) or timestamps[index] != expected:
            raise ValueError(f"Frame {index}: exposure timestamps do not exactly match NuRec metadata")
        pair = frame_poses[index]
        if len(pair) != 2:
            raise ValueError(f"Frame {index}: expected start/end rig pose pair")
        mid = midpoint_pose(pair[0], pair[1])
        optical_to_enu = multiply(multiply(base_to_enu, mid), camera["T_sensor_rig"])
        carla_matrix = multiply(multiply(world_flip, optical_to_enu), ue_camera_to_cv)
        quality = validate_transform(carla_matrix, f"frame {index} CARLA pose")
        angles = carla_euler(carla_matrix)
        reconstructed = carla_rotation_matrix(**angles)
        roundtrip = max(abs(reconstructed[i][j] - carla_matrix[i][j]) for i in range(3) for j in range(3))
        if roundtrip > 1e-5:
            raise ValueError(f"Frame {index}: CARLA Euler roundtrip error {roundtrip}")
        samples.append({"frame_index": index, "exposure_start_us": expected[0], "exposure_end_us": expected[1],
                        "mid_exposure_us": sum(expected) / 2, "timestamp_match_exact": True,
                        "carla_transform": {"location": dict(zip(("x", "y", "z"), [carla_matrix[i][3] for i in range(3)])), "rotation": angles},
                        "carla_matrix4x4": carla_matrix, "optical_camera_to_enu_matrix4x4": optical_to_enu,
                        "ncore_mid_exposure_rig_pose4x4": mid, "rotation_quality": quality,
                        "euler_matrix_roundtrip_max_error": roundtrip})
    if not samples:
        raise ValueError("No alignment samples")
    points, skipped = sampled_reference_lines(root)
    sanity = {"method": "nearest 1m-sampled road reference line in XY; not lane-surface clearance", "unsupported_geometry_road_ids": skipped}
    if points:
        first = samples[0]["optical_camera_to_enu_matrix4x4"]
        closest = min(points, key=lambda p: (p["x"]-first[0][3])**2 + (p["y"]-first[1][3])**2)
        sanity.update(nearest_reference_line_sample=closest,
                      horizontal_distance_m=math.hypot(closest["x"]-first[0][3], closest["y"]-first[1][3]),
                      first_camera_height_above_reference_line_m=first[2][3]-closest["z"])
    return {"image_size": [784, 448], "horizontal_fov_degrees": 90.0,
            "target_K": [[392.0, 0.0, 392.0], [0.0, 392.0, 224.0], [0.0, 0.0, 1.0]],
            "sequence_id": alignment["sequence_id"], "camera_key": camera_key, "source_camera_model": camera["camera_model"],
            "source_frame_count": len(timestamps), "sample_count": len(samples), "samples": samples,
            "source_map_sha256": hashlib.sha256(xodr_bytes).hexdigest(), "rig_json_sha256": hashlib.sha256(rig_path.read_bytes()).hexdigest(),
            "alignment_sha256": hashlib.sha256(alignment_path.read_bytes()).hexdigest(), "map_georeference": reference,
            "base_to_enu_matrix4x4": base_to_enu, "first_camera_road_height_sanity_check": sanity,
            "sources": [PROJECTION_SOURCE, ROTATION_SOURCE],
            "notes": ["Uses official WGS84 ENU origin from map geoReference, including alt_0; does not use pose_record altitude as origin.",
                      "world_to_nurec is not applied: camera poses are derived from T_world_base and NCore per-frame rig poses.",
                      "One global-shutter pose approximates each rolling-shutter exposure: shortest-path quaternion SLERP at 0.5 plus midpoint translation.",
                      "Native target is a symmetric 784x448, 90-degree horizontal-FOV pinhole camera; real/neural images require matching reprojection.",
                      "Only camera geometry is planned. Bare OpenDRIVE roads do not reconstruct the full real scene."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("carla_input", type=Path)
    parser.add_argument("alignment_json", type=Path)
    parser.add_argument("output_plan", type=Path)
    args = parser.parse_args()
    if args.output_plan.exists():
        parser.error(f"Refusing to overwrite existing plan: {args.output_plan}")
    try:
        plan = create_plan(args.carla_input, args.alignment_json)
        args.output_plan.parent.mkdir(parents=True, exist_ok=True)
        with args.output_plan.open("x", encoding="utf-8") as stream:
            json.dump(plan, stream, indent=2); stream.write("\n")
    except (OSError, ValueError, KeyError, TypeError, ET.ParseError) as error:
        parser.exit(1, f"Camera plan failed: {error}\n")
    print(f"Saved {len(plan['samples'])} verified camera poses: {args.output_plan}")
    for sample in plan["samples"]:
        print(json.dumps({"frame_index": sample["frame_index"], **sample["carla_transform"]}))
    print(json.dumps(plan["first_camera_road_height_sanity_check"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
