"""Temporary look at whether Shutu undistortion can straighten edges.

The pipeline calls getOptimalNewCameraMatrix with alpha=0 and does not keep
the principal point centered. On a wide frame that can shrink the horizontal
focal length much more than the vertical one, so the picture is stretched.
This script does not change conversion. It writes the source frame, that
current result, and one undistortion that keeps the source focal-length ratio.

Example:
  python scripts/shutu/preview_undistort_once.py \
    --source "$HOME/data/shutu/batch_0000002/-3OGHC0-SsKryLgeJ6xvhw" \
    --output-dir "$HOME/data/shutu_undistort_preview/3OGHC0-SsKryLgeJ6xvhw"
"""

import argparse
import json
from pathlib import Path
import subprocess

import cv2
import h5py
import numpy as np


def text(value):
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def load_calibration(clip):
    data_path = clip / f"{clip.name}_data.hdf5"
    video_path = clip / f"{clip.name}_video.mp4"
    if not data_path.is_file() or not video_path.is_file():
        raise ValueError(f"Expected {data_path.name} and {video_path.name} in {clip}")
    with h5py.File(data_path, "r") as handle:
        matrix = np.asarray(handle["camera/intrinsics"][0], dtype=np.float64)
        distortion = np.asarray(handle["camera/distortion_coefficients"][0], dtype=np.float64).reshape(-1)
        model = text(handle["camera/distortion_model"][()])
        order = text(handle["camera/distortion_coefficients"].attrs["coefficient_order"])
        timestamps = np.asarray(handle["frames/timestamps_s"], dtype=np.float64)
    if model != "opencv_brown_conrady" or order != "k1,k2,p1,p2,k3" or distortion.shape != (5,):
        raise ValueError(f"Unsupported distortion: {model} {order} {distortion.shape}")
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"Cannot open {video_path}")
    size = (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    capture.release()
    if size[0] < 2 or size[1] < 2:
        raise ValueError(f"Unexpected video size: {size}")
    fps = (len(timestamps) - 1) / float(timestamps[-1] - timestamps[0])
    return video_path, matrix, distortion, size, fps, len(timestamps)


def geometry(matrix, distortion, size, center):
    new_matrix, _ = cv2.getOptimalNewCameraMatrix(matrix, distortion, size, 0, size, center)
    maps = cv2.initUndistortRectifyMap(matrix, distortion, np.eye(3), new_matrix, size, cv2.CV_32FC1)
    return new_matrix, maps


def label(image, title):
    canvas = image.copy()
    cv2.rectangle(canvas, (0, 0), (520, 48), (0, 0, 0), -1)
    cv2.putText(canvas, title, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    return canvas


def write_video(source, target, maps, size, count, fps):
    width, height = size
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise ValueError(f"Cannot open {source}")
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
               "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
               "-r", f"{fps:.12f}", "-i", "pipe:0", "-an", "-c:v", "libx264",
               "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", str(target)]
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    frames = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            process.stdin.write(cv2.remap(frame, *maps, cv2.INTER_LINEAR).tobytes())
            frames += 1
        process.stdin.close()
        error = process.stderr.read().decode("utf-8", errors="replace")
        if process.wait() != 0:
            raise RuntimeError(error.strip() or "ffmpeg failed")
    except BaseException:
        process.kill()
        process.wait()
        raise
    finally:
        capture.release()
    if frames != count:
        raise ValueError(f"Video has {frames} frames, data has {count}")


def matrix_row(name, matrix):
    return dict(name=name, fx=float(matrix[0, 0]), fy=float(matrix[1, 1]),
                cx=float(matrix[0, 2]), cy=float(matrix[1, 2]),
                focal_ratio=float(matrix[0, 0] / matrix[1, 1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--frames", default="0,70,140",
                        help="Comma-separated frame indexes for stills")
    args = parser.parse_args()
    clip = args.source.expanduser().resolve()
    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    video, matrix, distortion, size, fps, count = load_calibration(clip)
    indexes = [int(item) for item in args.frames.split(",") if item.strip()]
    if not indexes or any(index < 0 or index >= count for index in indexes):
        raise ValueError(f"Frame indexes must be inside 0..{count - 1}")
    current_matrix, current_maps = geometry(matrix, distortion, size, False)
    aspect_matrix, aspect_maps = geometry(matrix, distortion, size, True)
    capture = cv2.VideoCapture(str(video))
    saved = []
    wanted = set(indexes)
    index = 0
    while wanted:
        ok, frame = capture.read()
        if not ok:
            break
        if index in wanted:
            current = cv2.remap(frame, *current_maps, cv2.INTER_LINEAR)
            aspect = cv2.remap(frame, *aspect_maps, cv2.INTER_LINEAR)
            stem = f"frame_{index:06d}"
            cv2.imwrite(str(output / f"{stem}_source.jpg"), frame)
            cv2.imwrite(str(output / f"{stem}_pipeline.jpg"), current)
            cv2.imwrite(str(output / f"{stem}_aspect.jpg"), aspect)
            trio = np.concatenate([
                label(cv2.resize(frame, (960, 540)), "source"),
                label(cv2.resize(current, (960, 540)), "pipeline"),
                label(cv2.resize(aspect, (960, 540)), "aspect"),
            ], axis=1)
            cv2.imwrite(str(output / f"{stem}_compare.jpg"), trio)
            saved.append(stem)
            wanted.remove(index)
        index += 1
    capture.release()
    if wanted:
        raise ValueError(f"Missing frames: {sorted(wanted)}")
    video_path = output / "aspect.mp4"
    write_video(video, video_path, aspect_maps, size, count, fps)
    report = dict(
        source=str(video), frames=count, fps=fps, stills=saved,
        video=str(video_path),
        cameras=[
            matrix_row("source", matrix),
            matrix_row("pipeline", current_matrix),
            matrix_row("aspect", aspect_matrix),
        ])
    (output / "preview.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
