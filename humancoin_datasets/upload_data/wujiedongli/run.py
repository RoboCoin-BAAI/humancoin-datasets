"""Validate, classify and publish annotated Wujiedongli episodes."""

import csv
import os
from pathlib import Path
import re
import tempfile

from humancoin_datasets.download_data.base.batch import batch_name
from humancoin_datasets.download_data.wujiedongli.inventory import SOURCE, TASK, is_task_source
from humancoin_datasets.upload_data.base.publication import ANNOTATION, publication_labels, read_metadata
from humancoin_datasets.upload_data.ks3 import prefix


DESTINATION = SOURCE + "wujiedongli_humancoin/"
EPISODE = re.compile(r"episode_[0-9]{6,}")
FLAT_EPISODE = re.compile(rf"({TASK.pattern})-({EPISODE.pattern})")
HEADERS = ("原始数据路径", "最终数据路径")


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
    labels = read_metadata(sample / ANNOTATION)
    raw_task = labels.get("task_name")
    if isinstance(raw_task, str) and re.sub(r"[\s-]+", "_", raw_task.strip().lower()) == "other_task":
        raise ValueError(f"Refusing generic other_task name for episode: {sample}")
    group, name = publication_labels(sample, info, default_task=None)
    return prefix(f"{prefix(destination)}{group}/{name}_{task}_{episode}"), info


def publish(rows, batch, destination, directory, client, csv_folder="final_batch_csv"):
    if csv_folder not in ("final_batch_csv", "publish_batch_csv"):
        raise ValueError("Unsupported batch CSV folder")
    batch = batch_name(batch)
    pairs = sorted(set((prefix(source), prefix(target)) for source, target in rows))
    if not pairs:
        raise ValueError("No successfully uploaded datasets available for final CSV")
    single_output_sources = [source for source, _ in pairs if not is_task_source(source)]
    if len(set(single_output_sources)) != len(single_output_sources) or len({target for _, target in pairs}) != len(pairs):
        raise ValueError("Conflicting original/final path mappings")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (batch + ".csv")
    fd, temp = tempfile.mkstemp(dir=directory, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(HEADERS)
            writer.writerows(pairs)
        Path(temp).replace(path)
    finally:
        Path(temp).unlink(missing_ok=True)
    uri = prefix(destination) + csv_folder + "/" + path.name
    client.copy(str(path), uri)
    with tempfile.TemporaryDirectory() as work:
        check = Path(work) / path.name
        client.copy(uri, str(check))
        if check.read_bytes() != path.read_bytes():
            raise RuntimeError("Final batch CSV readback verification failed")
    print(f"Final batch CSV verified: {uri} ({len(pairs)} datasets)", flush=True)
    return uri


def read_mapping(path, root):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        if tuple(next(reader, ())) != HEADERS:
            raise ValueError(f"Expected CSV headers {HEADERS}: {path}")
        rows, seen_sources, seen_names = [], set(), set()
        for line, row in enumerate(reader, 2):
            if not row or not any(cell.strip() for cell in row):
                continue
            if len(row) != 2:
                raise ValueError(f"Expected two columns on row {line}: {path}")
            source, final = prefix(row[0].strip()), prefix(row[1].strip())
            name = final.rstrip("/").rsplit("/", 1)[-1]
            if not final.startswith(prefix(root)):
                raise ValueError(f"Final path outside --source on row {line}")
            if (source in seen_sources and not is_task_source(source)) or name in seen_names:
                raise ValueError(f"Duplicate source or local directory on row {line}")
            seen_sources.add(source)
            seen_names.add(name)
            rows.append(dict(original_path=source, final_path=final, local_name=name))
    if not rows:
        raise ValueError(f"No datasets listed in {path}")
    return rows
