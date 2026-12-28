"""Validate and classify an annotated PRT chunk."""

from humancoin_datasets.download_data.prt.inventory import SOURCE
from humancoin_datasets.upload_data.base.publication import STEREO_KEYS, publication_labels, read_metadata
from humancoin_datasets.upload_data.ks3 import prefix


DESTINATION = SOURCE + "prt_humancoin/"
AUDIO_PATH = "audios/chunk-000/observation.headband_microphone/episode_000000.aac"
UPLOAD_EXCLUDE = ("annotation/argus",)


def check_resolution(info):
    for key in STEREO_KEYS:
        camera = info["features"][key]
        video = camera.get("info", {})
        if (camera.get("shape") != [1296, 1728, 3] or video.get("video.width") != 1728
                or video.get("video.height") != 1296):
            raise ValueError(f"PRT requires 1728x1296 for {key}")


def plan_sample(sample, identity, destination):
    destination = prefix(destination)
    audio = sample / AUDIO_PATH
    if audio.is_symlink() or not audio.is_file() or audio.stat().st_size <= 0:
        raise ValueError(f"Missing or invalid archived source audio: {audio}")
    info = read_metadata(sample / "meta/info.json")
    episode = read_metadata(sample / "meta/episodes.jsonl")
    if (info.get("codebase_version") != "v2.1" or info.get("total_episodes") != 1
            or episode.get("episode_index") != 0):
        raise ValueError(f"Expected a single PRT episode in v2.1 format: {sample}")
    group, name = publication_labels(sample, info)
    check_resolution(info)
    left, right = (info["features"][key] for key in STEREO_KEYS)
    if (left.get("shape") != right.get("shape")
            or left.get("fps", info.get("fps")) != right.get("fps", info.get("fps"))):
        raise ValueError(f"Left and right video resolution or FPS differ: {sample}")
    return prefix(f"{destination}{group}/{name}_{identity}")
