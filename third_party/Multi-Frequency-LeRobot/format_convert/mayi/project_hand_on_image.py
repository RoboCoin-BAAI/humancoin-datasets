"""Project Mayi raw hand 3D landmarks onto the left rectified video for QC.

Assumes ``observation.raw_hand_*_points`` are already in the left/main camera
frame (as recorded in convert metadata). Videos are treated as already
rectified, so projection uses the pinhole K from
``calibrations/dataset_manifest.json`` with no extra distortion term.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from format_convert.field_naming import HAND_LANDMARK_NAMES

CHAINS = (
    (0, 1, 2, 3, 4),
    (0, 5, 6, 7, 8),
    (0, 9, 10, 11, 12),
    (0, 13, 14, 15, 16),
    (0, 17, 18, 19, 20),
)
COLORS = {
    "left": "#00ff88",
    "right": "#ff9f1c",
}
RGB = {
    "left": (0, 255, 136),
    "right": (255, 159, 28),
}


def read_frame_rgb(video: Path, frame: int, fps: float, ffmpeg: str) -> np.ndarray:
    ffprobe = shutil.which("ffprobe") or "ffprobe"
    probe = subprocess.check_output(
        [ffprobe, "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height", "-of", "csv=p=0", str(video)],
        text=True).strip()
    width, height = (int(value) for value in probe.split(",")[:2])
    # Prefer exact frame via select filter; fall back to timestamp seek.
    cmd = [
        ffmpeg, "-v", "error", "-i", str(video),
        "-vf", f"select=eq(n\\,{int(frame)})", "-vsync", "vfr",
        "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
    ]
    raw = subprocess.run(cmd, check=False, capture_output=True).stdout
    if len(raw) != width * height * 3:
        stamp = float(frame) / float(fps if fps > 0 else 30.0)
        cmd = [
            ffmpeg, "-v", "error", "-ss", f"{stamp:.6f}", "-i", str(video),
            "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
        ]
        raw = subprocess.check_output(cmd)
    if len(raw) != width * height * 3:
        raise RuntimeError(f"Unexpected frame bytes from {video}: got {len(raw)}")
    return np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3).copy()


def load_xyz(table, index: int) -> np.ndarray:
    points = np.array(
        [[table[f"{name}_{axis}"][index].as_py() for axis in ("x", "y", "z")]
         for name in HAND_LANDMARK_NAMES],
        dtype=np.float64)
    return points


def project_pinhole(xyz: np.ndarray, intrinsics: dict) -> tuple[np.ndarray, np.ndarray]:
    fx, fy = float(intrinsics["fx"]), float(intrinsics["fy"])
    cx, cy = float(intrinsics["cx"]), float(intrinsics["cy"])
    z = xyz[:, 2]
    valid = np.isfinite(xyz).all(axis=1) & (z > 1e-6)
    uv = np.full((len(xyz), 2), np.nan, dtype=np.float64)
    uv[valid, 0] = fx * (xyz[valid, 0] / z[valid]) + cx
    uv[valid, 1] = fy * (xyz[valid, 1] / z[valid]) + cy
    return uv, valid


def nearest_row(timestamps: np.ndarray, target: float) -> int:
    return int(np.argmin(np.abs(timestamps - float(target))))


def draw_hand(ax, uv, valid, color, label):
    for chain in CHAINS:
        pts = [(uv[i, 0], uv[i, 1]) for i in chain if valid[i] and np.isfinite(uv[i]).all()]
        if len(pts) >= 2:
            xs, ys = zip(*pts)
            ax.plot(xs, ys, "-", color=color, linewidth=2, alpha=0.95)
        for x, y in pts:
            ax.plot([x], [y], "o", color=color, markersize=4)
    if valid.any():
        ax.plot([], [], "-o", color=color, label=label)


def load_hand_tables(data: Path):
    hands = {}
    for side, feature in (("left", "observation.raw_hand_left_points"),
                          ("right", "observation.raw_hand_right_points")):
        path = data / f"{feature}.parquet"
        if not path.is_file():
            continue
        table = pq.read_table(path)
        stamps = table.column("timestamp").to_numpy()
        cols = []
        for name in HAND_LANDMARK_NAMES:
            cols.extend([
                table.column(f"{name}_x").to_numpy(),
                table.column(f"{name}_y").to_numpy(),
                table.column(f"{name}_z").to_numpy(),
            ])
        xyz = np.stack(cols, axis=1).reshape(table.num_rows, len(HAND_LANDMARK_NAMES), 3)
        hands[side] = dict(feature=feature, timestamps=stamps, xyz=xyz)
    return hands


def draw_hand_pil(draw, uv, valid, color, width=3, radius=4):
    from PIL import ImageDraw
    assert isinstance(draw, ImageDraw.ImageDraw)
    for chain in CHAINS:
        pts = [(float(uv[i, 0]), float(uv[i, 1]))
               for i in chain if valid[i] and np.isfinite(uv[i]).all()]
        if len(pts) >= 2:
            draw.line(pts, fill=color, width=width)
        for x, y in pts:
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)


def render_overlay_video(dataset: Path, ffmpeg: str, output: Path | None = None,
                         stride: int = 1, max_frames: int | None = None):
    """Write left-camera video with both hands projected onto every sampled frame."""
    from PIL import Image, ImageDraw, ImageFont

    dataset = Path(dataset).expanduser().resolve()
    data = dataset / "data/chunk-000/episode_000000"
    video = dataset / "videos/chunk-000/observation.images.head_left_rectified/episode_000000.mp4"
    if not video.is_file():
        raise FileNotFoundError(video)
    manifest = json.loads((dataset / "calibrations/dataset_manifest.json").read_text(encoding="utf-8"))
    info = json.loads((dataset / "meta/info.json").read_text(encoding="utf-8"))
    fps = float((info.get("features") or {}).get(
        "observation.images.head_left_rectified", {}).get("fps") or info.get("fps") or 30.0)
    intrinsics = manifest["intrinsics"]["left"]
    width, height = int(intrinsics["width"]), int(intrinsics["height"])
    cam_ts = pq.read_table(data / "observation.images.head_left_rectified.parquet").column(
        "timestamp").to_numpy()
    hands = load_hand_tables(data)
    if not hands:
        raise ValueError(f"No raw hand point tables under {data}")

    preview = dataset / "preview"
    preview.mkdir(parents=True, exist_ok=True)
    output = Path(output) if output else preview / "hand_projected_left.mp4"
    output.parent.mkdir(parents=True, exist_ok=True)
    stride = max(1, int(stride))
    frame_count = len(cam_ts)
    if max_frames is not None:
        frame_count = min(frame_count, max(0, int(max_frames)))
    out_fps = fps / stride
    expected = (frame_count + stride - 1) // stride

    decoder = subprocess.Popen(
        [ffmpeg, "-v", "error", "-i", str(video),
         "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    # Even dims + yuv420p + faststart keep VLC/mpv happy with non-1080p egocentric video.
    enc_w, enc_h = width - (width % 2), height - (height % 2)
    encoder = subprocess.Popen(
        [ffmpeg, "-y", "-v", "error",
         "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{width}x{height}", "-r", f"{out_fps:.6f}", "-i", "pipe:0",
         "-an", "-vf", f"scale={enc_w}:{enc_h}:flags=neighbor,format=yuv420p",
         "-c:v", "libx264", "-profile:v", "main", "-level", "4.0",
         "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart",
         str(output)],
        stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert decoder.stdout is not None and encoder.stdin is not None

    try:
        font = ImageFont.load_default()
    except Exception:
        font = None
    written = 0
    frame_bytes = width * height * 3
    try:
        for index in range(frame_count):
            raw = decoder.stdout.read(frame_bytes)
            if len(raw) != frame_bytes:
                raise RuntimeError(f"Decode stopped early at frame {index}: got {len(raw)} bytes")
            if index % stride != 0:
                continue
            image = np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3).copy()
            t = float(cam_ts[index])
            canvas = Image.fromarray(image, mode="RGB")
            draw = ImageDraw.Draw(canvas)
            labels = []
            for side, payload in hands.items():
                hand_index = nearest_row(payload["timestamps"], t)
                xyz = payload["xyz"][hand_index]
                uv, valid = project_pinhole(xyz, intrinsics)
                draw_hand_pil(draw, uv, valid, RGB[side])
                in_frame = int((valid & (uv[:, 0] >= 0) & (uv[:, 0] < width)
                                & (uv[:, 1] >= 0) & (uv[:, 1] < height)).sum())
                labels.append(f"{side}:{in_frame}/21")
            text = f"f={index} t={t:.2f}s " + " ".join(labels)
            draw.rectangle((8, 8, 8 + 8 * len(text), 28), fill=(0, 0, 0))
            draw.text((12, 10), text, fill=(255, 255, 255), font=font)
            encoder.stdin.write(canvas.tobytes())
            written += 1
            if written == 1 or written % 100 == 0 or written == expected:
                print(f"overlay frames {written}/{expected}", flush=True)
        encoder.stdin.close()
        enc_err = encoder.stderr.read() if encoder.stderr is not None else b""
        enc_code = encoder.wait()
        # Drop any unread source frames and stop the decoder cleanly.
        if decoder.stdout is not None:
            decoder.stdout.read()
            decoder.stdout.close()
        decoder.kill()
        dec_err = decoder.stderr.read() if decoder.stderr is not None else b""
        decoder.wait()
        if enc_code != 0:
            raise RuntimeError(f"ffmpeg encode failed: {enc_err[-1000:]}")
    finally:
        if decoder.poll() is None:
            decoder.kill()
        if encoder.poll() is None:
            encoder.kill()

    report = dict(
        dataset=str(dataset), output=str(output), source_video=str(video),
        frames_written=written, stride=stride, fps=out_fps,
        projection="pinhole from dataset_manifest intrinsics.left",
        coordinate_assumption="raw_hand_* in left/main camera optical frame",
        hands={side: payload["feature"] for side, payload in hands.items()},
    )
    output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def project_frame(dataset: Path, frame: int, ffmpeg: str, output: Path | None = None):
    dataset = Path(dataset).expanduser().resolve()
    data = dataset / "data/chunk-000/episode_000000"
    video = dataset / "videos/chunk-000/observation.images.head_left_rectified/episode_000000.mp4"
    manifest = json.loads((dataset / "calibrations/dataset_manifest.json").read_text(encoding="utf-8"))
    info = json.loads((dataset / "meta/info.json").read_text(encoding="utf-8"))
    fps = float((info.get("features") or {}).get(
        "observation.images.head_left_rectified", {}).get("fps") or info.get("fps") or 30.0)
    intrinsics = manifest["intrinsics"]["left"]
    cam = pq.read_table(data / "observation.images.head_left_rectified.parquet")
    cam_ts = cam.column("timestamp").to_numpy()
    if not 0 <= frame < len(cam_ts):
        raise ValueError(f"Frame {frame} outside [0, {len(cam_ts)})")
    t = float(cam_ts[frame])
    image = read_frame_rgb(video, frame, fps, ffmpeg)

    overlays = {}
    for side, feature in (("left", "observation.raw_hand_left_points"),
                          ("right", "observation.raw_hand_right_points")):
        path = data / f"{feature}.parquet"
        if not path.is_file():
            continue
        table = pq.read_table(path)
        index = nearest_row(table.column("timestamp").to_numpy(), t)
        xyz = load_xyz(table, index)
        uv, valid = project_pinhole(xyz, intrinsics)
        width, height = int(intrinsics["width"]), int(intrinsics["height"])
        in_frame = valid & (uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] >= 0) & (uv[:, 1] < height)
        overlays[side] = dict(
            feature=feature, hand_index=index, hand_time_s=float(table.column("timestamp")[index].as_py()),
            xyz=xyz, uv=uv, valid=valid, in_frame=in_frame,
            z_min=float(np.nanmin(xyz[valid, 2])) if valid.any() else None,
            z_max=float(np.nanmax(xyz[valid, 2])) if valid.any() else None,
            in_frame_count=int(in_frame.sum()),
        )

    fig, axes = plt.subplots(1, 2, figsize=(18, 8), gridspec_kw=dict(width_ratios=[1.35, 1]))
    for ax in axes:
        ax.imshow(image)
        for side, payload in overlays.items():
            draw_hand(ax, payload["uv"], payload["valid"], COLORS[side], f"{side} hand")
        ax.axis("off")
    if overlays:
        axes[0].legend(loc="upper right")
    # detail crop around projected points
    all_uv = np.concatenate([payload["uv"][payload["valid"]] for payload in overlays.values()]) if overlays else np.zeros((0, 2))
    if len(all_uv):
        lo, hi = all_uv.min(0) - 80, all_uv.max(0) + 100
        axes[1].set_xlim(lo[0], hi[0])
        axes[1].set_ylim(hi[1], lo[1])
    axes[0].set_title("Left rectified video + projected hands")
    axes[1].set_title("Detail crop")
    summary = []
    for side, payload in overlays.items():
        summary.append(f"{side}: {payload['in_frame_count']}/21 in-frame, "
                       f"z∈[{payload['z_min']:.3f},{payload['z_max']:.3f}]m")
    fig.suptitle(
        f"{dataset.name} | frame={frame} | t={t:.3f}s | pinhole K from manifest\n"
        + " | ".join(summary)
        + "\nassumption: raw_hand_* already in left/main camera coordinates")
    fig.tight_layout()

    preview = dataset / "preview"
    preview.mkdir(parents=True, exist_ok=True)
    output = Path(output) if output else preview / f"hand_projected_{frame:06d}.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=140)
    plt.close(fig)

    report = dict(
        dataset=str(dataset), frame=frame, camera_time_s=t, fps=fps,
        video=str(video.relative_to(dataset)),
        intrinsics=intrinsics,
        coordinate_assumption="raw_hand_* interpreted in left/main camera optical frame; no extrinsic",
        projection="pinhole from dataset_manifest intrinsics.left (no distortion term)",
        hands={side: dict(
            feature=payload["feature"], hand_index=payload["hand_index"],
            hand_time_s=payload["hand_time_s"], in_frame_count=payload["in_frame_count"],
            z_min=payload["z_min"], z_max=payload["z_max"],
            projected_uv=payload["uv"].tolist(),
            valid=payload["valid"].astype(bool).tolist(),
            in_frame=payload["in_frame"].astype(bool).tolist(),
        ) for side, payload in overlays.items()},
        output=str(output),
    )
    output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True,
                        help="Converted Mayi segment directory")
    parser.add_argument("--frame", type=int, action="append", default=None,
                        help="Frame index; repeatable. Default: 0, mid, last")
    parser.add_argument("--video", action="store_true",
                        help="Also write an overlay mp4 on the left rectified video")
    parser.add_argument("--stride", type=int, default=1,
                        help="Keep every Nth frame when writing --video (default 1)")
    parser.add_argument("--max-frames", type=int,
                        help="Optional cap on source frames when writing --video")
    parser.add_argument("--ffmpeg", default=shutil.which("ffmpeg") or "ffmpeg")
    parser.add_argument("--output-dir", type=Path,
                        help="Optional directory for png/json/mp4 (default: <dataset>/preview)")
    args = parser.parse_args(argv)
    dataset = args.dataset.expanduser().resolve()
    if args.video and args.frame is None:
        output = None
        if args.output_dir is not None:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            output = args.output_dir / "hand_projected_left.mp4"
        report = render_overlay_video(
            dataset, args.ffmpeg, output=output, stride=args.stride, max_frames=args.max_frames)
        print(report["output"], flush=True)
        print(json.dumps({k: report[k] for k in (
            "frames_written", "stride", "fps", "hands", "output")}, ensure_ascii=False), flush=True)
        return 0

    cam = pq.read_table(dataset / "data/chunk-000/episode_000000/observation.images.head_left_rectified.parquet")
    count = cam.num_rows
    frames = args.frame if args.frame is not None else sorted({0, count // 2, max(0, count - 1)})
    reports = []
    for frame in frames:
        output = None
        if args.output_dir is not None:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            output = args.output_dir / f"hand_projected_{frame:06d}.png"
        report = project_frame(dataset, int(frame), args.ffmpeg, output)
        reports.append(report)
        print(report["output"], flush=True)
        print(json.dumps({k: report[k] for k in ("frame", "camera_time_s", "hands")
                          if k != "hands"} | {
            "hands": {side: {kk: vv for kk, vv in payload.items()
                             if kk not in ("projected_uv", "valid", "in_frame")}
                      for side, payload in report["hands"].items()}
        }, ensure_ascii=False), flush=True)
    if args.video:
        output = None
        if args.output_dir is not None:
            output = args.output_dir / "hand_projected_left.mp4"
        report = render_overlay_video(
            dataset, args.ffmpeg, output=output, stride=args.stride, max_frames=args.max_frames)
        print(report["output"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
