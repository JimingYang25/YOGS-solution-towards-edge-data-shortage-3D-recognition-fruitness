import argparse
import csv
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path


LOCKED_PROPS = ("AUTO_EXPOSURE", "EXPOSURE", "GAIN", "AUTO_WB", "WB_TEMPERATURE", "AUTOFOCUS", "FOCUS",
                "BACKLIGHT", "BRIGHTNESS", "CONTRAST", "GAMMA", "SATURATION")


def read_props(camera, cv2):
    values = {name.lower(): camera.get(getattr(cv2, f"CAP_PROP_{name}")) for name in LOCKED_PROPS}
    return {key: value for key, value in values.items() if math.isfinite(value) and value != -1}


def lock_camera(camera, cv2, args):
    """Let auto controls settle, then freeze them so the mesh looks the same in every frame.

    Auto exposure/gain/white balance re-tone each frame, which changes how dark the lens mesh
    appears; autofocus changes how blurred it is. Values left as None keep the settled auto value.
    """
    for _ in range(args.lock_warmup):
        camera.read()
    settled = read_props(camera, cv2)
    exposure = args.exposure if args.exposure is not None else settled.get("exposure")
    gain = args.gain if args.gain is not None else settled.get("gain")
    wb = args.wb_temperature if args.wb_temperature is not None else settled.get("wb_temperature")
    focus = args.focus if args.focus is not None else settled.get("focus")
    # DirectShow/MSMF: AUTO_EXPOSURE 0.25 = manual, 0.75 = auto. Set auto flags off before values.
    camera.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
    camera.set(cv2.CAP_PROP_AUTO_WB, 0)
    camera.set(cv2.CAP_PROP_AUTOFOCUS, 0)
    camera.set(cv2.CAP_PROP_BACKLIGHT, 0)
    for prop, value in ((cv2.CAP_PROP_EXPOSURE, exposure), (cv2.CAP_PROP_GAIN, gain),
                        (cv2.CAP_PROP_WB_TEMPERATURE, wb), (cv2.CAP_PROP_FOCUS, focus)):
        if value is not None:
            camera.set(prop, value)
    for _ in range(5):  # let the new settings reach the sensor
        camera.read()
    locked = read_props(camera, cv2)
    requested = {"exposure": exposure, "gain": gain, "wb_temperature": wb, "focus": focus}
    ignored = [k for k, v in requested.items() if v is not None and k in locked and abs(locked[k] - v) > 1e-3]
    if locked.get("auto_exposure") not in (None, 0.25) or locked.get("auto_wb") not in (None, 0.0):
        ignored.append("auto flags")
    if ignored:
        print(f"Warning: driver did not accept {', '.join(ignored)}; try --camera-dialog to set them by hand.")
    print("Camera locked: " + ", ".join(f"{k}={v:g}" for k, v in locked.items()), flush=True)
    return {"settled_auto": settled, "requested": requested, "read_back": locked, "not_applied": ignored}


def main():
    parser = argparse.ArgumentParser(description="Capture USB-camera PNG frames and AVI video.")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--backend", choices=("dshow", "msmf"), default="dshow")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, help="Enable asynchronous calibrated capture guidance")
    parser.add_argument("--model", type=Path, default=Path("models/yolo11n-seg.pt"))
    parser.add_argument("--guidance-backend", choices=("orbslam3", "custom"), default="orbslam3")
    parser.add_argument("--lock", action="store_true",
                        help="Freeze exposure, gain, white balance and focus after auto settles (needed for mesh removal)")
    parser.add_argument("--lock-warmup", type=int, default=60, help="Frames to let auto controls settle before locking")
    parser.add_argument("--exposure", type=float, help="With --lock: exposure in driver units (DirectShow: log2 seconds, e.g. -6)")
    parser.add_argument("--gain", type=float, help="With --lock: sensor gain")
    parser.add_argument("--wb-temperature", type=float, help="With --lock: white balance in kelvin")
    parser.add_argument("--focus", type=float, help="With --lock: manual focus position")
    parser.add_argument("--camera-dialog", action="store_true", help="Open the driver's settings dialog (DirectShow)")
    args = parser.parse_args()
    if args.camera < 0 or min(args.width, args.height) <= 0 or not math.isfinite(args.fps) or args.fps <= 0:
        parser.error("Camera index must be nonnegative; width, height, and FPS must be positive.")
    if not args.lock and any(v is not None for v in (args.exposure, args.gain, args.wb_temperature, args.focus)):
        parser.error("--exposure/--gain/--wb-temperature/--focus need --lock.")

    import cv2

    backend = cv2.CAP_DSHOW if args.backend == "dshow" else cv2.CAP_MSMF
    camera = cv2.VideoCapture(args.camera, backend)
    video = None
    video_file = None
    session = None
    guidance = None
    window = "USB capture - SPACE/S photo | V video | Q/ESC quit"
    try:
        if not camera.isOpened():
            raise RuntimeError("Cannot open camera. Try another --camera index or --backend msmf; close other camera apps.")
        camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        camera.set(cv2.CAP_PROP_FPS, args.fps)
        if args.camera_dialog:
            camera.set(cv2.CAP_PROP_SETTINGS, 1)
        camera_controls = lock_camera(camera, cv2, args) if args.lock else {"locked": False, "values": read_props(camera, cv2)}
        ok, frame = camera.read()
        received_ns, unix_ns = time.perf_counter_ns(), time.time_ns()
        if not ok or frame is None:
            raise RuntimeError("The camera opened but did not return an image.")
        height, width = frame.shape[:2]
        if (width, height) != (args.width, args.height):
            raise RuntimeError(
                f"Camera returned {width}x{height}, not {args.width}x{args.height}. "
                "Choose a supported resolution and matching camera calibration; images are not resized."
            )
        reported_fps = camera.get(cv2.CAP_PROP_FPS)
        video_fps = reported_fps if math.isfinite(reported_fps) and reported_fps > 0 else args.fps
        session = args.output / datetime.now().strftime("session_%Y%m%d_%H%M%S_%f")
        session.mkdir(parents=True, exist_ok=False)
        frames_dir = session / "frames"
        videos_dir = session / "videos"
        frames_dir.mkdir()
        videos_dir.mkdir()
        metadata = {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "camera_index": args.camera,
            "backend": args.backend,
            "image_size_px": [width, height],
            "requested_fps": args.fps,
            "reported_fps": reported_fps if math.isfinite(reported_fps) else None,
            "video_nominal_fps": video_fps,
            "video_codec": "MJPG",
            "opencv_version": cv2.__version__,
            "timestamp_source": "Host time immediately after camera.read(), not sensor exposure time",
            "image_processing": "None: no resize, mirror, undistortion, or preview text in saved images",
            "camera_controls": camera_controls,
        }
        if args.calibration is not None:
            from ..capture_guidance import CaptureGuidance, capture_advice
            from ..io import sha256
            guidance = CaptureGuidance(args.calibration, args.model, session / "guidance.jsonl", args.guidance_backend, video_fps)
            if guidance.size != (width, height):
                raise ValueError("Capture dimensions do not match guidance calibration")
            metadata["guidance"] = {
                "calibration": str(args.calibration.resolve()), "calibration_sha256": sha256(args.calibration),
                "target_model": str(args.model.resolve()), "target_model_sha256": sha256(args.model),
                "protocol": "latest_frame_capture_advice_v1", "mapping_approved": False,
                "pending_frame_capacity": 1, **guidance.metadata,
                "limits": "Asynchronous sampled candidate geometry; raw frames all retained; target unapproved",
                "code_sha256": {name: sha256(Path(__file__).parents[1] / name) for name in
                                ("capture_guidance.py", "native_tracking.py", "frontend.py", "frontend_geometry.py", "keyframes.py")},
            }
            guidance.start()
        (session / "session.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        print(f"Session: {session}", flush=True)
        print(f"Resolution: {width}x{height}; video nominal FPS: {video_fps:g}")
        print("Click the preview window, then SPACE/S = photo; V = start/stop video; Q/ESC = quit.")
        cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
        photo_count = 0
        clip_count = 0
        source_index = 0
        clip_frames = 0
        with (session / "frames.csv").open("w", newline="", encoding="utf-8") as photos_file:
            photos = csv.writer(photos_file)
            photos.writerow(["filename", "capture_frame_index", "host_monotonic_ns", "host_unix_ns"])
            while True:
                preview = frame.copy()
                status = f"Photos: {photo_count} | Video: {'REC' if video is not None else 'OFF'}"
                cv2.putText(preview, status, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                            (0, 0, 255) if video is not None else (0, 255, 0), 2)
                if guidance is not None:
                    guidance.submit(source_index, received_ns, frame)
                    row, error = guidance.snapshot()
                    age = None if row is None else (time.perf_counter_ns()-row["host_monotonic_ns"]) / 1e9
                    advice, color, quality = capture_advice(frame, row, age, error)
                    cv2.rectangle(preview, (0, height-80), (width, height), (0, 0, 0), -1)
                    cv2.putText(preview, advice, (8, height-57), cv2.FONT_HERSHEY_SIMPLEX, .48, color, 1)
                    detail = f"Sharpness {quality['sharpness']:.0f} | clipped {quality['clipped_fraction']:.0%}"
                    if row is not None:
                        detail += f" | {row.get('backend', 'custom')} frame {row['frame_id']} age {age:.1f}s"
                        if row.get("backend") == "orbslam3":
                            detail += f" | map {row['map_id']}:{row['map_generation']} v{row['map_change_index']}"
                    cv2.putText(preview, detail, (8, height-33), cv2.FONT_HERSHEY_SIMPLEX, .43, (255, 255, 255), 1)
                    cv2.putText(preview, "Diagnostic only - target masks not approved", (8, height-10),
                                cv2.FONT_HERSHEY_SIMPLEX, .43, (255, 255, 255), 1)
                cv2.imshow(window, preview)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if key in (ord("s"), ord("S"), 32):
                    path = frames_dir / f"frame_{photo_count + 1:04d}.png"
                    if not cv2.imwrite(str(path), frame):
                        raise OSError(f"Could not save {path}")
                    photos.writerow([path.relative_to(session).as_posix(), source_index, received_ns, unix_ns])
                    photos_file.flush()
                    photo_count += 1
                    print(f"Saved: {path.name}", flush=True)
                elif key in (ord("v"), ord("V")):
                    if video is None:
                        clip_count += 1
                        path = videos_dir / f"video_{clip_count:03d}.avi"
                        video = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), video_fps, (width, height))
                        if not video.isOpened():
                            raise RuntimeError(f"Cannot create video: {path}")
                        video_file = path.with_suffix(".timestamps.csv").open("w", newline="", encoding="utf-8")
                        video_rows = csv.writer(video_file)
                        video_rows.writerow(["video_frame_index", "capture_frame_index", "host_monotonic_ns", "host_unix_ns"])
                        clip_frames = 0
                        print(f"Recording: {path.name}", flush=True)
                    else:
                        video.release()
                        video = None
                        video_file.close()
                        video_file = None
                        print(f"Video stopped: {clip_frames} frames", flush=True)
                if video is not None:
                    video.write(frame)
                    video_rows.writerow([clip_frames, source_index, received_ns, unix_ns])
                    clip_frames += 1
                ok, frame = camera.read()
                received_ns, unix_ns = time.perf_counter_ns(), time.time_ns()
                if not ok or frame is None:
                    raise RuntimeError("Camera stopped returning frames; capture is ending.")
                if frame.shape[:2] != (height, width):
                    raise RuntimeError("Camera resolution changed during capture; capture is ending.")
                source_index += 1
        print(f"Saved {photo_count} photos and {clip_count} video clips in {session}")
    finally:
        if video is not None:
            video.release()
        if video_file is not None:
            video_file.close()
        camera.release()
        cv2.destroyAllWindows()
        if guidance is not None:
            stopped = guidance.close()
            (session / "guidance_summary.json").write_text(json.dumps(guidance.statistics(), indent=2), encoding="utf-8")
            _, error = guidance.snapshot()
            if error or not stopped:
                problem = error or "Guidance worker did not stop within its cleanup deadline"
                print(f"Guidance warning: {problem}", flush=True)
                (session / "guidance_error.json").write_text(json.dumps({"error": problem}), encoding="utf-8")


if __name__ == "__main__":
    main()
