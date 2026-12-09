"""Crop existing converted stereo recordings while preserving their timeline."""

import argparse
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import av
import yaml

from humancoin_datasets.common.zhiyujishi_crop import RESOLUTION, center_crop, crop_calibration
from humancoin_datasets.upload_data.base.cleanup import file_sizes
from humancoin_datasets.upload_data.ks3 import atomic_json
from humancoin_datasets.upload_data.zhiyujishi.run import IMUCAM_PATH, STEREO_KEYS, read_metadata


PARAMS = "calibrations/rectify_params.yaml"
MANIFEST = "calibrations/dataset_manifest.json"


def video_properties(path):
    with av.open(str(path)) as container:
        stream, = container.streams.video
        if (len(container.streams) != 1 or stream.codec_context.name != "h264"
                or stream.codec_context.pix_fmt != "yuv420p"):
            raise ValueError(f"Expected a single H.264 YUV420 stream: {path}")
        timeline = [(packet.pts * stream.time_base, packet.duration * stream.time_base)
                    for packet in container.demux(stream) if packet.pts is not None]
        if not timeline or stream.frames != len(timeline):
            raise ValueError(f"Invalid frame timeline: {path}")
        return (stream.width, stream.height), timeline


def crop_command(ffmpeg, input_args, output, x, y):
    width, height = RESOLUTION
    return [ffmpeg, "-nostdin", "-v", "error", *input_args, "-map", "0:v:0",
            "-vf", f"crop={width}:{height}:{x}:{y},setsar=1", "-vsync", "0",
            "-an", "-c:v", "libx264", "-threads", "2", "-preset", "veryfast",
            "-crf", "18", "-bf", "0", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output)]


def check_ffmpeg(ffmpeg):
    width, height = RESOLUTION
    with TemporaryDirectory() as work:
        output = Path(work) / "probe.mp4"
        command = crop_command(ffmpeg, ["-f", "rawvideo", "-pix_fmt", "yuv420p",
                                        "-s", f"{width}x{height}", "-r", "30", "-i", "pipe:0"], output, 0, 0)
        result = subprocess.run(command, input=bytes(width * height * 3 // 2), capture_output=True)
        if result.returncode:
            raise RuntimeError(f"FFmpeg crop preflight failed for {ffmpeg}: {result.stderr.decode(errors='replace').strip()}")
        size, timeline = video_properties(output)
        if size != RESOLUTION or len(timeline) != 1:
            raise RuntimeError(f"FFmpeg crop preflight generated an unexpected video: {ffmpeg}")


def crop_dataset(dataset, ffmpeg):
    info_path = dataset / "meta/info.json"
    info = read_metadata(info_path)
    params_path = dataset / PARAMS
    params = yaml.safe_load(params_path.read_text(encoding="utf-8"))
    old_size = tuple(params["resolution"])
    x, y = center_crop(*old_size)
    left, top, right, bottom = params["crop_roi"]
    if (right - left, bottom - top) != old_size:
        raise ValueError(f"Invalid calibration crop bounds: {dataset}")
    manifest_path = dataset / MANIFEST
    manifest = read_metadata(manifest_path)
    imucam_path = dataset / IMUCAM_PATH
    chain = yaml.safe_load(imucam_path.read_text(encoding="utf-8")) if imucam_path.is_file() else None
    crop_calibration(params, x, y)
    width, height = RESOLUTION
    stereo_timeline = None
    for index, (key, side) in enumerate(zip(STEREO_KEYS, ("left", "right"))):
        relative = info["video_path"].format(episode_chunk=0, episode_index=0, video_key=key)
        video = dataset / relative
        if not video.resolve().is_relative_to(dataset.resolve()):
            raise ValueError(f"Video path escapes the dataset: {relative}")
        size, timeline = video_properties(video)
        spec = info["features"][key]
        manifest_video = manifest["videos"][side]
        if (size != old_size or spec["shape"] != [size[1], size[0], 3]
                or (manifest_video["width"], manifest_video["height"]) != old_size
                or len(timeline) != info["total_frames"] or len(timeline) != manifest_video["frame_count"]
                or (stereo_timeline is not None and stereo_timeline != timeline)):
            raise ValueError(f"Video dimensions or stereo timeline disagree with metadata: {video}")
        stereo_timeline = timeline
        with TemporaryDirectory(dir=video.parent) as temp:
            cropped = Path(temp) / video.name
            subprocess.run(crop_command(ffmpeg, ["-threads", "2", "-i", str(video)], cropped, x, y), check=True)
            new_size, new_timeline = video_properties(cropped)
            if new_size != RESOLUTION or new_timeline != timeline:
                raise ValueError(f"Crop changed the frame timeline or produced the wrong size: {video}")
            cropped.replace(video)
        projection = params[f"P{index + 1}"]
        intrinsics = [projection[0][0], projection[1][1], projection[0][2], projection[1][2]]
        spec.update(shape=[height, width, 3], intrinsics=intrinsics)
        spec["info"].update({"video.width": width, "video.height": height})
        manifest_video.update(width=width, height=height)
        manifest["intrinsics"][side] = dict(zip(("fx", "fy", "cx", "cy"), intrinsics))
        if chain is not None:
            chain[f"cam{index}"].update(resolution=list(RESOLUTION), intrinsics=intrinsics)
    params_path.write_text(yaml.safe_dump(params, sort_keys=False), encoding="utf-8")
    if chain is not None:
        imucam_path.write_text(yaml.safe_dump(chain, sort_keys=False), encoding="utf-8")
    atomic_json(manifest_path, manifest)
    atomic_json(info_path, info)


def migrate_local(dataset, ffmpeg):
    if dataset.resolve() != dataset or not dataset.is_dir():
        raise ValueError(f"Expected a regular dataset directory: {dataset}")
    info = read_metadata(dataset / "meta/info.json")
    if all(info["features"][key]["shape"] == [RESOLUTION[1], RESOLUTION[0], 3] for key in STEREO_KEYS):
        return False
    file_sizes(dataset)
    backup = dataset.with_name(f".{dataset.name}.before-1600x900")
    if backup.exists() or backup.is_symlink():
        raise FileExistsError(backup)
    with TemporaryDirectory(dir=dataset.parent) as temp:
        stage = Path(temp) / dataset.name
        shutil.copytree(dataset, stage)
        crop_dataset(stage, ffmpeg)
        validate(stage)
        dataset.rename(backup)
        try:
            stage.rename(dataset)
        except BaseException:
            backup.rename(dataset)
            raise
    print(f"1600x900: {dataset} | backup: {backup}", flush=True)
    return True


def validate(dataset):
    from humancoin_datasets.upload_data.readme_upload.check_load import validate_dataset_load

    validate_dataset_load(dataset, f"HumanCOIN/{dataset.name}", read_metadata(dataset / "meta/info.json"),
                          mode="sampled")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, nargs="+")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    for dataset in args.dataset:
        migrate_local(dataset.expanduser().absolute(), args.ffmpeg)


if __name__ == "__main__":
    main()
