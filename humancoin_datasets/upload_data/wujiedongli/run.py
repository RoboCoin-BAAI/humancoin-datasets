"""Validate and classify an annotated Wujiedongli episode."""

import re

from humancoin_datasets.download_data.wujiedongli.inventory import SOURCE, TASK
from humancoin_datasets.upload_data.base.publication import publication_labels, read_metadata
from humancoin_datasets.upload_data.ks3 import prefix


DESTINATION = SOURCE + "wujiedongli_humancoin/"
EPISODE = re.compile(r"episode_[0-9]{6,}")
FLAT_EPISODE = re.compile(rf"({TASK.pattern})-({EPISODE.pattern})")


def plan_episode(sample, destination):
    match = FLAT_EPISODE.fullmatch(sample.name)
    if match is None or sample.is_symlink() or not sample.is_dir():
        raise ValueError(f"Invalid conversion directory: {sample}")
    task, episode = match.groups()
    info = read_metadata(sample / "meta/info.json")
    source = read_metadata(sample / "meta/episodes.jsonl")
    if (info.get("codebase_version") != "v2.1" or info.get("total_episodes") != 1
            or source.get("episode_index") != 0):
        raise ValueError(f"Episode metadata disagrees with the converted path: {sample}")
    group, name = publication_labels(sample, info, default_task="other_task")
    return prefix(f"{prefix(destination)}{group}/{name}_{task}_{episode}"), info
