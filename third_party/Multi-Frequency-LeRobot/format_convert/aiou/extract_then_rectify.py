"""Write the raw head videos from an mcap, then undistort and stereo-rectify them."""

import argparse
from pathlib import Path
import subprocess
import sys

import cv2

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from format_convert.aiou.convert_aiou import iter_messages, topic
from format_convert.aiou.stereo import LEFT_ID, RIGHT_ID, calibration

CAMERAS = {LEFT_ID: "head_left", RIGHT_ID: "head_right"}


def extract_videos(source, raw_dir, fps):
    raw_dir.mkdir(parents=True, exist_ok=True)
    annex = {}
    counts = {sensor_id: 0 for sensor_id in CAMERAS}
    handles = {}
    try:
        for sensor_id, name in CAMERAS.items():
            path = raw_dir / f"{name}.h264"
            handles[sensor_id] = path.open("wb")
            annex[sensor_id] = path
        for sensor_id in CAMERAS:
            for _, _, _, message in iter_messages(source / "dataset.mcap", topic(sensor_id, "image/compressed")):
                if str(getattr(message, "format", "")).lower() != "h264":
                    raise ValueError(f"{sensor_id} is not H.264")
                handles[sensor_id].write(bytes(message.data))
                counts[sensor_id] += 1
                if counts[sensor_id] % 3000 == 0:
                    print(f"extract {CAMERAS[sensor_id]} {counts[sensor_id]}", flush=True)
    finally:
        for handle in handles.values():
            handle.close()
    videos = {}
    for sensor_id, name in CAMERAS.items():
        if counts[sensor_id] == 0:
            raise ValueError(f"No frames for {sensor_id}")
        target = raw_dir / f"{name}.mp4"
        subprocess.run(
            ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-r", str(fps),
             "-f", "h264", "-i", str(annex[sensor_id]), "-c", "copy", "-movflags", "+faststart", str(target)],
            check=True)
        annex[sensor_id].unlink()
        videos[sensor_id] = target
        print(f"raw {target} frames={counts[sensor_id]}", flush=True)
    return videos


def rectify_video(source_video, maps, output, size, fps, ffmpeg):
    width, height = size
    capture = cv2.VideoCapture(str(source_video))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open {source_video}")
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
               "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
               "-r", str(fps), "-i", "pipe:0", "-an", "-c:v", "libx264",
               "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", str(output)]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    count = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            rectified = cv2.remap(frame, *maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            process.stdin.write(rectified.tobytes())
            count += 1
            if count % 300 == 0:
                print(f"rectify {output.name} {count}", flush=True)
        process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError(f"ffmpeg failed for {output}")
    except BaseException:
        process.kill()
        process.wait()
        raise
    finally:
        capture.release()
    print(f"rectified {output} frames={count}", flush=True)


def write_preview(videos, maps, preview):
    images = []
    for sensor_id in CAMERAS:
        capture = cv2.VideoCapture(str(videos[sensor_id]))
        capture.set(cv2.CAP_PROP_POS_FRAMES, 60)
        ok, frame = capture.read()
        capture.release()
        if not ok:
            raise RuntimeError(f"Cannot read a preview frame from {videos[sensor_id]}")
        rectified = cv2.remap(frame, *maps[sensor_id], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        images.append(cv2.resize(frame, (640, 480)))
        images.append(cv2.resize(rectified, (640, 480)))
    cv2.imwrite(str(preview), cv2.vconcat([cv2.hconcat(images[:2]), cv2.hconcat(images[2:])]))
    print(f"preview {preview}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    stereo = calibration(args.source)
    raw = extract_videos(args.source, args.output_dir / "raw", stereo["fps"])
    maps = dict(zip(CAMERAS, stereo["maps"]))
    write_preview(raw, maps, args.output_dir / "raw_vs_rectified.jpg")
    for sensor_id, name in CAMERAS.items():
        rectify_video(raw[sensor_id], maps[sensor_id], args.output_dir / "rectified" / f"{name}.mp4",
                      stereo["size"], stereo["fps"], args.ffmpeg)


if __name__ == "__main__":
    main()
