"""Experiment: undistort Mayi stereo, then project raw hands onto the left view.

Source Mayi metadata only provides per-camera KB intrinsics. There is **no**
left↔right extrinsic / baseline, so this script:

1. Declares that the published ``head_*_rectified`` name is HumanCOIN naming only.
2. Runs **mono fisheye undistortion** on left/right (OpenCV KB / equidistant).
3. **Skips stereo rectification** unless ``--rotation`` and ``--translation`` are given.
4. Projects ``observation.raw_hand_*_points`` onto the undistorted left video with
   the new pinhole K (3D points stay in the left camera frame).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from format_convert.field_naming import HAND_LANDMARK_NAMES
from format_convert.mayi.project_hand_on_image import (  # noqa: E402
    CHAINS, RGB, load_hand_tables, nearest_row, project_pinhole, draw_hand_pil,
)


def camera_matrix(model: dict) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    k = np.array([[model["fx"], 0, model["cx"]],
                  [0, model["fy"], model["cy"]],
                  [0, 0, 1]], dtype=np.float64)
    d = np.array([[model["k1"]], [model["k2"]], [model["k3"]], [model["k4"]]],
                 dtype=np.float64)
    size = (int(model["width"]), int(model["height"]))
    return k, d, size


def undistort_maps(k, d, size, balance: float = 0.0):
    width, height = size
    r = np.eye(3, dtype=np.float64)
    new_k = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
        k, d, size, r, balance=float(balance))
    map1, map2 = cv2.fisheye.initUndistortRectifyMap(
        k, d, r, new_k, size, cv2.CV_16SC2)
    return map1, map2, new_k


def stereo_maps(left_k, left_d, right_k, right_d, size, rotation, translation, balance=0.0):
    r1, r2, p1, p2, q = cv2.fisheye.stereoRectify(
        left_k, left_d, right_k, right_d, size, rotation, translation.reshape(3, 1),
        flags=cv2.fisheye.CALIB_ZERO_DISPARITY, balance=float(balance), fov_scale=1.0)
    left_maps = cv2.fisheye.initUndistortRectifyMap(
        left_k, left_d, r1, p1, size, cv2.CV_16SC2)
    right_maps = cv2.fisheye.initUndistortRectifyMap(
        right_k, right_d, r2, p2, size, cv2.CV_16SC2)
    return dict(R1=r1, R2=r2, P1=p1, P2=p2, Q=q,
                left_maps=left_maps, right_maps=right_maps,
                left_k=p1[:3, :3], right_k=p2[:3, :3],
                baseline_m=float(-p2[0, 3] / p2[0, 0]) if abs(p2[0, 0]) > 1e-9 else None)


def remap_video(src: Path, dst: Path, maps, ffmpeg: str, max_frames: int | None = None,
                stride: int = 1):
    map1, map2 = maps
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {src}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    out_fps = fps / max(1, int(stride))
    dst.parent.mkdir(parents=True, exist_ok=True)
    encoder = subprocess.Popen(
        [ffmpeg, "-y", "-v", "error",
         "-f", "rawvideo", "-pix_fmt", "bgr24",
         "-s", f"{width}x{height}", "-r", f"{out_fps:.6f}", "-i", "pipe:0",
         "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
         "-movflags", "+faststart", str(dst)],
        stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert encoder.stdin is not None
    written = 0
    index = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if max_frames is not None and index >= max_frames:
                break
            if index % max(1, int(stride)) == 0:
                remapped = cv2.remap(frame, map1, map2, interpolation=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_CONSTANT)
                encoder.stdin.write(remapped.tobytes())
                written += 1
            index += 1
        encoder.stdin.close()
        err = encoder.stderr.read() if encoder.stderr is not None else b""
        code = encoder.wait()
        if code != 0:
            raise RuntimeError(f"ffmpeg encode failed for {dst}: {err[-1000:]}")
    finally:
        cap.release()
        if encoder.poll() is None:
            encoder.kill()
    return dict(frames=written, fps=out_fps, width=width, height=height, path=str(dst))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True,
                        help="Converted Mayi segment (has videos/ + raw_hand parquets)")
    parser.add_argument("--output-dir", type=Path,
                        help="Default: <dataset>/preview/undistort_experiment")
    parser.add_argument("--balance", type=float, default=0.0)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--frame", type=int, default=900, help="Compare PNG frame index")
    parser.add_argument("--ffmpeg", default=shutil.which("ffmpeg") or "ffmpeg")
    parser.add_argument("--rotation", type=Path,
                        help="Optional 3x3 JSON/npy left->right rotation for stereoRectify")
    parser.add_argument("--translation", type=Path,
                        help="Optional 3-vector JSON/npy left->right translation in meters")
    args = parser.parse_args(argv)

    dataset = args.dataset.expanduser().resolve()
    out = (args.output_dir or (dataset / "preview/undistort_experiment")).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((dataset / "calibrations/dataset_manifest.json").read_text(encoding="utf-8"))
    left_model = dict(manifest["intrinsics"]["left"])
    right_model = dict(manifest["intrinsics"]["right"])
    # Prefer full KB coeffs from source_geometry / models already copied into manifest.
    if not left_model.get("distortion_coeffs") or len(left_model["distortion_coeffs"]) != 4:
        raise ValueError("Left intrinsics missing 4 KB distortion coeffs")
    if not right_model.get("distortion_coeffs") or len(right_model["distortion_coeffs"]) != 4:
        raise ValueError("Right intrinsics missing 4 KB distortion coeffs")

    def as_kb(model):
        k1, k2, k3, k4 = model["distortion_coeffs"]
        return dict(fx=model["fx"], fy=model["fy"], cx=model["cx"], cy=model["cy"],
                    width=model["width"], height=model["height"], k1=k1, k2=k2, k3=k3, k4=k4)

    left_kb, right_kb = as_kb(left_model), as_kb(right_model)
    left_k, left_d, size = camera_matrix(left_kb)
    right_k, right_d, right_size = camera_matrix(right_kb)
    if size != right_size:
        raise ValueError(f"Stereo resolution mismatch: {size} vs {right_size}")

    declaration = dict(
        local_pipeline_undistortion=False,
        local_pipeline_stereo_rectification=False,
        naming_note=("Published feature names use head_*_rectified for HumanCOIN alignment only; "
                     "source Mayi fields are observation.images.main / head_right."),
        source_claim="Source meta has no rectification / undistortion flag.",
        visual_note="By eye the footage may already look mild/rectified, but that is not a source label.",
        stereo_extrinsics_in_source=False,
    )

    left_video = dataset / "videos/chunk-000/observation.images.head_left_rectified/episode_000000.mp4"
    right_video = dataset / "videos/chunk-000/observation.images.head_right_rectified/episode_000000.mp4"
    info = json.loads((dataset / "meta/info.json").read_text(encoding="utf-8"))
    fps = float((info.get("features") or {}).get(
        "observation.images.head_left_rectified", {}).get("fps") or info.get("fps") or 30.0)

    stereo_result = None
    hand_rotation = None
    if args.rotation and args.translation:
        rotation = np.asarray(json.loads(Path(args.rotation).read_text())
                              if Path(args.rotation).suffix == ".json"
                              else np.load(args.rotation), dtype=np.float64).reshape(3, 3)
        translation = np.asarray(json.loads(Path(args.translation).read_text())
                                 if Path(args.translation).suffix == ".json"
                                 else np.load(args.translation), dtype=np.float64).reshape(3)
        stereo_result = stereo_maps(left_k, left_d, right_k, right_d, size,
                                    rotation, translation, balance=args.balance)
        left_maps = stereo_result["left_maps"]
        right_maps = stereo_result["right_maps"]
        new_left_k = stereo_result["left_k"]
        hand_rotation = stereo_result["R1"]
        mode = "fisheye_stereo_rectify"
    else:
        map1, map2, new_left_k = undistort_maps(left_k, left_d, size, balance=args.balance)
        right_map1, right_map2, new_right_k = undistort_maps(
            right_k, right_d, size, balance=args.balance)
        left_maps = (map1, map2)
        right_maps = (right_map1, right_map2)
        mode = "fisheye_mono_undistort_only"
        print("STEREO SKIPPED: Mayi source has no left↔right extrinsics/baseline. "
              "Pass --rotation/--translation to enable stereoRectify.", flush=True)

    left_out = out / "left_undistorted.mp4"
    right_out = out / "right_undistorted.mp4"
    print(f"undistorting left -> {left_out}", flush=True)
    left_meta = remap_video(left_video, left_out, left_maps, args.ffmpeg,
                            max_frames=args.max_frames, stride=args.stride)
    print(f"undistorting right -> {right_out}", flush=True)
    right_meta = remap_video(right_video, right_out, right_maps, args.ffmpeg,
                             max_frames=args.max_frames, stride=args.stride)

    new_intrinsics = dict(
        fx=float(new_left_k[0, 0]), fy=float(new_left_k[1, 1]),
        cx=float(new_left_k[0, 2]), cy=float(new_left_k[1, 2]),
        width=int(size[0]), height=int(size[1]), fps=fps, model="pinhole_after_fisheye_undistort")
    raw_intrinsics = dict(
        fx=float(left_model["fx"]), fy=float(left_model["fy"]),
        cx=float(left_model["cx"]), cy=float(left_model["cy"]),
        width=int(left_model["width"]), height=int(left_model["height"]), model="pinhole_ignore_D")

    overlay = out / "hand_projected_left_undistorted.mp4"
    print(f"projecting hands on undistorted left -> {overlay}", flush=True)

    def render_overlay_strided():
        from PIL import Image, ImageDraw, ImageFont
        data = dataset / "data/chunk-000/episode_000000"
        cam_ts = pq.read_table(data / "observation.images.head_left_rectified.parquet").column(
            "timestamp").to_numpy()
        hands = load_hand_tables(data)
        cap = cv2.VideoCapture(str(left_out))
        width, height = int(new_intrinsics["width"]), int(new_intrinsics["height"])
        out_fps = float(left_meta["fps"])
        enc = subprocess.Popen(
            [args.ffmpeg, "-y", "-v", "error",
             "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{width}x{height}", "-r", f"{out_fps:.6f}", "-i", "pipe:0",
             "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
             "-movflags", "+faststart", str(overlay)],
            stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        font = ImageFont.load_default()
        written = 0
        out_index = 0
        assert enc.stdin is not None
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            source_index = out_index * max(1, int(args.stride))
            if source_index >= len(cam_ts):
                break
            t = float(cam_ts[source_index])
            canvas = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), mode="RGB")
            draw = ImageDraw.Draw(canvas)
            labels = []
            for side, payload in hands.items():
                hand_index = nearest_row(payload["timestamps"], t)
                xyz = payload["xyz"][hand_index].copy()
                if hand_rotation is not None:
                    xyz = (hand_rotation @ xyz.T).T
                uv, valid = project_pinhole(xyz, new_intrinsics)
                draw_hand_pil(draw, uv, valid, RGB[side])
                in_frame = int((valid & (uv[:, 0] >= 0) & (uv[:, 0] < width)
                                & (uv[:, 1] >= 0) & (uv[:, 1] < height)).sum())
                labels.append(f"{side}:{in_frame}/21")
            text = f"undistort src_f={source_index} t={t:.2f}s " + " ".join(labels)
            draw.rectangle((8, 8, 8 + 8 * len(text), 28), fill=(0, 0, 0))
            draw.text((12, 10), text, fill=(255, 255, 255), font=font)
            enc.stdin.write(canvas.tobytes())
            written += 1
            out_index += 1
        enc.stdin.close()
        err = enc.stderr.read() if enc.stderr is not None else b""
        code = enc.wait()
        cap.release()
        if code != 0:
            raise RuntimeError(f"overlay encode failed: {err[-1000:]}")
        return dict(frames=written, fps=out_fps, path=str(overlay))

    overlay_meta = render_overlay_strided()

    map1, map2 = left_maps[0], left_maps[1]
    cam_count = pq.read_table(
        dataset / "data/chunk-000/episode_000000/observation.images.head_left_rectified.parquet"
    ).num_rows
    if not 0 <= int(args.frame) < int(cam_count):
        raise ValueError(
            f"--frame must be in [0, {cam_count - 1}] for this segment "
            f"(you passed {args.frame}; frame indices are 0-based)")
    cap = cv2.VideoCapture(str(left_video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, args.frame)
    ok, bgr = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Cannot read compare frame {args.frame} from {left_video}")
    und = cv2.remap(bgr, map1, map2, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    data = dataset / "data/chunk-000/episode_000000"
    cam_ts = pq.read_table(data / "observation.images.head_left_rectified.parquet").column(
        "timestamp").to_numpy()
    hands = load_hand_tables(data)
    t = float(cam_ts[args.frame])
    raw_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    und_rgb = cv2.cvtColor(und, cv2.COLOR_BGR2RGB)
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
    for ax, image, title, intr, use_r in (
        (axes[0], raw_rgb, "original + project", raw_intrinsics, False),
        (axes[1], und_rgb, "undistorted + project", new_intrinsics, True),
    ):
        ax.imshow(image)
        for side, payload in hands.items():
            xyz = payload["xyz"][nearest_row(payload["timestamps"], t)].copy()
            if use_r and hand_rotation is not None:
                xyz = (hand_rotation @ xyz.T).T
            uv, valid = project_pinhole(xyz, intr)
            color = "#00ff88" if side == "left" else "#ff9f1c"
            for chain in CHAINS:
                pts = [(uv[i, 0], uv[i, 1]) for i in chain if valid[i] and np.isfinite(uv[i]).all()]
                if len(pts) >= 2:
                    xs, ys = zip(*pts)
                    ax.plot(xs, ys, "-", color=color, linewidth=2)
                for x, y in pts:
                    ax.plot([x], [y], "o", color=color, markersize=3)
        ax.set_title(title)
        ax.axis("off")
    fig.suptitle(
        f"{dataset.name} frame={args.frame} | mode={mode}\n"
        "Declaration: prior Mayi publish did NOT undistort/stereo-rectify; "
        "source has no extrinsics so stereo is skipped unless provided.")
    fig.tight_layout()
    compare_path = out / f"compare_frame_{args.frame:06d}.png"
    fig.savefig(compare_path, dpi=140)
    plt.close(fig)
    compare = str(compare_path)

    report = dict(
        declaration=declaration,
        mode=mode,
        balance=args.balance,
        left_video=left_meta,
        right_video=right_meta,
        overlay=overlay_meta,
        compare_png=compare,
        new_left_intrinsics=new_intrinsics,
        stereo=None if stereo_result is None else dict(
            baseline_m=stereo_result.get("baseline_m"),
            P1=stereo_result["P1"].tolist(), P2=stereo_result["P2"].tolist()),
        blocker=("Stereo rectification not run: Mayi source has only KB intrinsics, "
                 "no left-right R/T. Provide --rotation and --translation to enable."),
    )
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    # refresh local geometry note on this segment for honesty
    geometry_path = dataset / "calibrations/source_geometry.json"
    if geometry_path.is_file():
        geometry = json.loads(geometry_path.read_text(encoding="utf-8"))
        geometry["rectification_status"] = (
            "not_applied_by_local_pipeline; feature name head_*_rectified is naming-only")
        geometry["undistortion_status"] = "not_applied_by_local_pipeline"
        geometry["visual_appearance_note"] = (
            "Footage may look mild/already corrected to the eye, but source meta does not claim it")
        geometry["stereo_extrinsics_status"] = "missing_in_source"
        geometry_path.write_text(json.dumps(geometry, indent=2, ensure_ascii=False) + "\n",
                                 encoding="utf-8")
    print(json.dumps(dict(output_dir=str(out), mode=mode, compare=compare,
                          overlay=overlay_meta["path"], blocker=report["blocker"]),
                     ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
