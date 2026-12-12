#!/usr/bin/env python3
"""Run a bounded, isolated native CARLA map diagnostic from one terminal.

The supervisor uses only Python's standard library. CARLA is imported only by
workers launched with --python. No recorded camera/actor coordinate alignment
is applied. Only process groups created by this script are stopped.
"""

import argparse
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import signal
import socket
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

MAP_PARAMETERS = dict(vertex_distance=2.0, max_road_length=50.0, wall_height=0.0,
                      additional_width=0.6, smooth_junctions=True,
                      enable_mesh_visibility=True, enable_pedestrian_navigation=False)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def crash_records(carla_root):
    roots = [carla_root / "CarlaUE4/Saved", Path("~/.config/Epic/CarlaUE4/Saved").expanduser(),
             Path("~/.config/Epic/CarlaUnreal/Saved").expanduser()]
    candidates = {}
    for root in roots:
        for path in (root / "Crashes").glob("*/CrashContext.runtime-xml"):
            try:
                candidates[path] = path.stat().st_mtime
            except OSError:
                pass
    records = []
    keys = {"ErrorMessage", "CallStack", "PCallStack", "ProcessId", "SecondsSinceStart", "CrashType", "MemoryStats.bIsOOM"}
    for path in sorted(candidates, key=candidates.get, reverse=True)[:3]:
        record = {"path": str(path), "mtime": candidates[path]}
        try:
            if path.stat().st_size > 2_000_000:
                record["error"] = "XML exceeds 2 MB; not read."
            else:
                root = ET.fromstring(path.read_text(encoding="utf-8", errors="replace"))
                record["fields"] = {element.tag: (element.text or "")[:10000]
                                    for element in root.iter() if element.tag in keys or element.tag.startswith("RHI.")}
        except (OSError, ET.ParseError) as error:
            record["error"] = str(error)
        records.append(record)
    return records


def stop_owned_group(process):
    """Each supplied Popen was created here with start_new_session=True."""
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        process.poll()
        return
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        process.poll()
        try:
            os.killpg(process.pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.1)
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=1.0)
    except subprocess.TimeoutExpired:
        pass


def available_ports(port):
    held, failures = [], []
    try:
        for number in range(port, port + 3):
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            held.append(sock)
            try:
                sock.bind(("0.0.0.0", number))
            except OSError as error:
                failures.append({"port": number, "error": str(error)})
        return failures
    finally:
        for sock in held:
            sock.close()


def capture_camera_plan(carla, world, plan, directory, event):
    """Capture stationary geometric checks at recorded camera midpoint poses."""
    width, height = plan["image_size"]
    samples = plan["samples"]
    if not samples or not 0 < plan["horizontal_fov_degrees"] < 180:
        raise ValueError("Invalid camera plan.")
    blueprint = world.get_blueprint_library().find("sensor.camera.rgb")
    attributes = {"image_size_x": str(width), "image_size_y": str(height),
                  "fov": str(plan["horizontal_fov_degrees"]), "sensor_tick": "0.0",
                  "lens_k": "0.0", "lens_kcube": "0.0", "lens_circle_multiplier": "0.0",
                  "motion_blur_intensity": "0.0", "bloom_intensity": "0.0",
                  "lens_flare_intensity": "0.0"}
    applied = {}
    for key, value in attributes.items():
        if blueprint.has_attribute(key):
            blueprint.set_attribute(key, value)
            applied[key] = value
        elif key in ("image_size_x", "image_size_y", "fov", "lens_k", "lens_kcube"):
            raise ValueError(f"Camera blueprint lacks required attribute {key}.")
    # Deliberately visible daylight geometry, not an estimate of recorded weather.
    world.set_weather(carla.WeatherParameters.ClearNoon)
    event("camera_plan", sample_count=len(samples), camera_attributes=applied,
          scene_scope="Daylight road geometry only; no traffic replay or scene completion.")
    sensor = None
    records = []
    images = queue.Queue()
    try:
        for sample in samples:
            item = sample["carla_transform"]
            transform = carla.Transform(carla.Location(**item["location"]), carla.Rotation(**item["rotation"]))
            actual, expected = transform.get_matrix(), sample["carla_matrix4x4"]
            error = max(abs(actual[i][j] - expected[i][j]) for i in range(4) for j in range(4))
            if error > 1e-4:
                raise ValueError(f"CARLA transform roundtrip failed at frame {sample['frame_index']}: {error}")
            if sensor is None:
                sensor = world.spawn_actor(blueprint, transform)
                sensor.listen(images.put)
            else:
                sensor.set_transform(transform)
            for _ in range(4):
                snapshot = world.wait_for_tick(10.0)
            deadline = time.monotonic() + 15.0
            image = None
            while time.monotonic() < deadline:
                try:
                    candidate = images.get(timeout=max(0.01, deadline - time.monotonic()))
                except queue.Empty:
                    break
                if candidate.frame >= snapshot.frame:
                    image = candidate
                    break
            if image is None:
                raise RuntimeError(f"No RGB frame for source frame {sample['frame_index']}.")
            if (image.width, image.height) != (width, height):
                raise ValueError("Native camera image size differs from the plan.")
            image_path = directory / f"native_{sample['frame_index']:06d}.png"
            image.save_to_disk(str(image_path))
            if not image_path.is_file() or image_path.stat().st_size == 0:
                raise RuntimeError("Native PNG was not saved.")
            record = {"source_frame_index": sample["frame_index"], "image_path": str(image_path),
                      "native_image_frame": image.frame, "transform_roundtrip_max_error": error}
            waypoint = world.get_map().get_waypoint(transform.location, project_to_road=True)
            if waypoint is not None:
                lane = waypoint.transform
                record["nearest_driving_waypoint"] = {
                    "road_id": waypoint.road_id, "lane_id": waypoint.lane_id,
                    "camera_to_lane_center_xy_m": math.hypot(transform.location.x - lane.location.x,
                                                               transform.location.y - lane.location.y),
                    "camera_minus_lane_yaw_degrees": (transform.rotation.yaw - lane.rotation.yaw + 180) % 360 - 180,
                    "camera_z_minus_lane_z_m": transform.location.z - lane.location.z,
                    "note": "Nearest centerline diagnostic, not an alignment ground truth."}
            records.append(record)
            event("camera_plan_image_saved", images=records)
    finally:
        if sensor is not None:
            try:
                sensor.stop()
            finally:
                sensor.destroy()
    return records


def worker(args):
    result = {"stage": args.worker, "status": "running"}

    def event(phase, **details):
        result.update(phase=phase, **details)
        write_json(args.worker_report, result)
        print(json.dumps({"phase": phase, **details}), flush=True)

    sensor, world, original_settings = None, None, None
    changed_settings = False
    try:
        event("import_carla")
        import carla
        if args.worker == "parse":
            event("parse_opendrive")
            road_map = carla.Map("diagnostic", (args.carla_input / "map.xodr").read_text(encoding="utf-8"))
            waypoints = road_map.generate_waypoints(5.0)
            if not waypoints:
                raise RuntimeError("OpenDRIVE parsed but has no drivable waypoints.")
            event("parsed", waypoint_count=len(waypoints))
        else:
            client = carla.Client("127.0.0.1", args.port)
            client.set_timeout(5.0 if args.worker == "baseline" else 150.0)
            event("connect")
            versions = {"client_version": client.get_client_version(), "server_version": client.get_server_version()}
            if args.worker == "baseline":
                world = client.get_world()
                event("baseline_read", **versions, map_name=world.get_map().name, frame=world.get_snapshot().frame)
            else:
                parameters = MAP_PARAMETERS
                event("map_load", **versions, parameters=parameters)
                xodr = (args.carla_input / "map.xodr").read_text(encoding="utf-8")
                if args.camera_plan:
                    plan = json.loads(args.camera_plan.read_text(encoding="utf-8"))
                    if plan.get("source_map_sha256") != hashlib.sha256((args.carla_input / "map.xodr").read_bytes()).hexdigest():
                        raise ValueError("Camera plan and map hashes differ.")
                world = client.generate_opendrive_world(xodr, carla.OpendriveGenerationParameters(**parameters))
                event("map_loaded", map_name=world.get_map().name)
                original_settings = world.get_settings()
                settings = world.get_settings()
                changed_settings = settings.synchronous_mode or settings.no_rendering_mode
                if changed_settings:
                    settings.synchronous_mode = False
                    settings.no_rendering_mode = False
                    world.apply_settings(settings)
                waypoints = world.get_map().generate_waypoints(5.0)
                if not waypoints:
                    raise RuntimeError("Loaded map has no drivable waypoints.")
                event("waypoints", waypoint_count=len(waypoints))
                if args.camera_plan:
                    plan = json.loads(args.camera_plan.read_text(encoding="utf-8"))
                    records = capture_camera_plan(carla, world, plan, args.worker_report.parent, event)
                    event("camera_plan_complete", images=records)
                    result["status"] = "ok"
                    return_code = 0
                    return return_code
                waypoint = waypoints[len(waypoints) // 2]
                location = waypoint.transform.location
                blueprint = world.get_blueprint_library().find("sensor.camera.rgb")
                for key, value in {"image_size_x": "800", "image_size_y": "450", "fov": "90", "sensor_tick": "0.0"}.items():
                    blueprint.set_attribute(key, value)
                transform = carla.Transform(carla.Location(x=location.x, y=location.y, z=location.z + 30.0),
                                            carla.Rotation(pitch=-75.0, yaw=waypoint.transform.rotation.yaw))
                event("camera_spawn")
                sensor = world.spawn_actor(blueprint, transform)
                images = queue.Queue()
                sensor.listen(images.put)
                event("camera_warmup")
                for _ in range(4):
                    snapshot = world.wait_for_tick(5.0)
                deadline = time.monotonic() + 15.0
                image = None
                while time.monotonic() < deadline:
                    try:
                        candidate = images.get(timeout=max(0.01, deadline - time.monotonic()))
                    except queue.Empty:
                        break
                    if candidate.frame >= snapshot.frame:
                        image = candidate
                        break
                if image is None:
                    raise RuntimeError("No RGB frame arrived after warmup.")
                image_path = args.worker_report.parent / "native_map_preview.png"
                image.save_to_disk(str(image_path))
                if not image_path.is_file() or image_path.stat().st_size == 0:
                    raise RuntimeError("RGB PNG was not saved.")
                event("image_saved", image_path=str(image_path), image_size=[image.width, image.height], image_frame=image.frame)
        result["status"] = "ok"
        return_code = 0
    except Exception as error:
        result.update(status="failed", error=f"{type(error).__name__}: {error}")
        print(json.dumps({"error": result["error"]}), flush=True)
        return_code = 1
    finally:
        try:
            if sensor is not None:
                try:
                    sensor.stop()
                finally:
                    sensor.destroy()
        except Exception as error:
            result["sensor_cleanup_error"] = str(error)
        try:
            if changed_settings and world is not None:
                world.apply_settings(original_settings)
        except Exception as error:
            result["settings_restore_error"] = str(error)
        write_json(args.worker_report, result)
    return return_code


def run_worker(args, mode, directory, timeout, server=None):
    report_path, log_path = directory / f"{mode}.json", directory / f"{mode}.log"
    report_path.unlink(missing_ok=True)
    command = [str(args.python), str(Path(__file__).resolve()), str(args.carla_input),
               "--port", str(args.port), "--worker", mode, "--worker-report", str(report_path)]
    if args.camera_plan:
        command.extend(["--camera-plan", str(args.camera_plan)])
    started = time.monotonic()
    status, process = "failed", None
    try:
        with log_path.open("a", encoding="utf-8") as log, log_path.open(encoding="utf-8") as reader:
            reader.seek(0, 2)
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            while True:
                for line in reader:
                    print(f"[{mode}] {line.rstrip()}", flush=True)
                if server is not None and server.poll() is not None:
                    status = "server_exited"
                    break
                if process.poll() is not None:
                    status = "ok" if process.returncode == 0 else "worker_failed"
                    break
                if time.monotonic() - started >= timeout:
                    status = "timeout"
                    break
                time.sleep(0.2)
    finally:
        if process is not None:
            stop_owned_group(process)
    details = {}
    if report_path.exists():
        try:
            details = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    return {"status": status, "seconds": round(time.monotonic() - started, 2),
            "worker_returncode": process.returncode if process is not None else None,
            "log": str(log_path), "details": details}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("carla_input", type=Path)
    parser.add_argument("--carla-root", type=Path, default=Path("~/ad-rendering/carla-0.9.16"))
    parser.add_argument("--python", type=Path, default=Path("~/ad-rendering/.venv/bin/python"))
    parser.add_argument("--port", type=int, default=26120)
    parser.add_argument("--camera-plan", type=Path, help="Optional recorded-camera geometry plan JSON")
    parser.add_argument("--output-dir", type=Path, help="New diagnostic output directory")
    parser.add_argument("--worker", choices=["parse", "baseline", "map"], help=argparse.SUPPRESS)
    parser.add_argument("--worker-report", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    for name in ("carla_input", "carla_root"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    args.python = Path(os.path.abspath(args.python.expanduser()))  # Keep the virtualenv symlink path.
    if args.camera_plan:
        args.camera_plan = args.camera_plan.expanduser().resolve(strict=True)
    if args.worker:
        if args.worker_report is None:
            parser.error("Internal worker requires --worker-report.")
        return worker(args)
    if not 1 <= args.port <= 65533:
        parser.error("--port must be between 1 and 65533.")
    for path in (args.carla_input / "map.xodr", args.carla_root / "CarlaUE4.sh", args.python):
        if not path.is_file():
            parser.error(f"Required file missing: {path}")
    failures = available_ports(args.port)
    if failures:
        print(json.dumps({"status": "ports_unavailable", "ports": failures,
                          "message": "Nothing launched or changed. Choose an unused group of three ports."}, indent=2))
        return 2
    directory = args.output_dir.expanduser().resolve() if args.output_dir else args.carla_input / ("diagnostic_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    directory.mkdir(parents=True, exist_ok=False)
    server_log = directory / "server.log"
    summary = {"status": "running", "input": str(args.carla_input), "directory": str(directory),
               "started_unix": time.time(),
               "recorded_pose_alignment_applied": False, "ports": list(range(args.port, args.port + 3)), "stages": {},
               "map_sha256": hashlib.sha256((args.carla_input / "map.xodr").read_bytes()).hexdigest(),
               "map_parameters": MAP_PARAMETERS,
               "environment": {key: os.environ.get(key) for key in ("LD_LIBRARY_PATH", "LD_PRELOAD", "CONDA_PREFIX",
                                "CUDA_HOME", "DISPLAY", "VK_ICD_FILENAMES", "VK_DRIVER_FILES")},
               "crash_records_before": crash_records(args.carla_root)}
    server, exit_code = None, 1
    print(f"Diagnostics: {directory}", flush=True)
    try:
        summary["stages"]["parse"] = run_worker(args, "parse", directory, 30.0)
        if summary["stages"]["parse"]["status"] != "ok":
            raise RuntimeError("Client-side OpenDRIVE parse failed; server was not launched.")
        command = [str(args.carla_root / "CarlaUE4.sh"), "-RenderOffScreen", "-nosound", "-quality-level=Low",
                   f"-carla-rpc-port={args.port}", f"-carla-streaming-port={args.port + 1}",
                   f"-carla-secondary-port={args.port + 2}", "-stdout", "-FullStdOutLogOutput"]
        summary["server_command"] = command
        with server_log.open("w", encoding="utf-8") as log:
            server = subprocess.Popen(command, cwd=args.carla_root, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            summary["server_pid"] = server.pid
            print(f"Server launched (owned process group {server.pid}); waiting for baseline reads.", flush=True)
            deadline, attempts = time.monotonic() + 90.0, 0
            while time.monotonic() < deadline:
                attempts += 1
                baseline = run_worker(args, "baseline", directory, min(12.0, max(0.1, deadline - time.monotonic())), server)
                summary["stages"]["baseline"] = baseline
                baseline["attempts"] = attempts
                if baseline["status"] == "ok":
                    break
                if server.poll() is not None:
                    raise RuntimeError("Server exited before a successful baseline read.")
                time.sleep(min(1.0, max(0.0, deadline - time.monotonic())))
            else:
                raise RuntimeError("No successful baseline read within 90 seconds.")
            print("Baseline passed; requesting the OpenDRIVE map once.", flush=True)
            summary["stages"]["map"] = run_worker(args, "map", directory, 180.0, server)
            if summary["stages"]["map"]["status"] != "ok":
                raise RuntimeError("Map/image worker failed; inspect its last phase and server.log.")
            summary["status"], exit_code = "ok", 0
    except KeyboardInterrupt:
        summary.update(status="interrupted", error="Interrupted by user.")
        exit_code = 130
    except Exception as error:
        summary.update(status="failed", error=f"{type(error).__name__}: {error}")
    finally:
        try:
            summary["crash_records_before_cleanup"] = crash_records(args.carla_root)
            if server_log.exists():
                with server_log.open("rb") as log:
                    log.seek(0, 2)
                    log.seek(max(0, log.tell() - 65536))
                    summary["server_log_tail"] = log.read().decode("utf-8", errors="replace").splitlines()[-40:]
        except Exception as error:
            summary["diagnostic_collection_error"] = str(error)
        finally:
            if server is not None:
                summary["server_returncode_before_cleanup"] = server.poll()
                try:
                    stop_owned_group(server)
                except OSError as error:
                    summary["server_cleanup_error"] = str(error)
                summary["server_returncode_after_cleanup"] = server.poll()
        failed = [(name, stage) for name, stage in summary["stages"].items() if stage["status"] != "ok"]
        if failed:
            summary["failed_stage"] = failed[-1][0]
            summary["last_phase"] = failed[-1][1].get("details", {}).get("phase", "unknown")
        write_json(directory / "summary.json", summary)
    print(f"Status: {summary['status']}. Summary: {directory / 'summary.json'}", flush=True)
    if exit_code:
        print(f"Error: {summary.get('error', 'unknown')}")
        print(f"Failed stage: {summary.get('failed_stage', 'supervisor')}; last phase: {summary.get('last_phase', 'unknown')}")
        print("Last server output before cleanup:\n" + "\n".join(summary.get("server_log_tail", []))[-4000:])
        for crash in summary.get("crash_records_before_cleanup", [])[:1]:
            age = "NEW DURING RUN" if crash["mtime"] >= summary["started_unix"] else "OLD RECORD"
            print(f"{age}, not a confirmed cause: {crash['path']}")
            print(crash.get("fields", {}).get("ErrorMessage", "No ErrorMessage field.")[:2000])
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
