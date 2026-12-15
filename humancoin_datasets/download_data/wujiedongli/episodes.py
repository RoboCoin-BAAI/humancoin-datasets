"""Download only the KS3 objects referenced by the current Wujiedongli episode."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import PurePosixPath
import re

from humancoin_datasets.download_data.downloader import RECEIPT
from humancoin_datasets.upload_data.ks3 import atomic_json


EPISODE_INDEX = re.compile(r"meta/episodes/chunk-[0-9]+/file-[0-9]+\.parquet")


class EpisodeDownloads:
    def __init__(self, source, directory, client):
        if directory.resolve() != directory:
            raise ValueError(f"Unsafe download directory: {directory}")
        self.source = source
        self.directory = directory
        self.client = client
        self.objects = {item["uri"][len(source):]: item for item in client.objects(source)
                        if item["uri"].startswith(source) and not item["uri"].endswith("/")}
        self.downloaded = {}

    def download_metadata(self, pool):
        paths = ["meta/info.json", "meta/episodes_stats.jsonl", "meta/tasks.jsonl"]
        if "meta/tasks.parquet" in self.objects:
            paths.append("meta/tasks.parquet")
        indices = sorted(path for path in self.objects if EPISODE_INDEX.fullmatch(path))
        if not indices:
            raise ValueError(f"No episode index in {self.source}")
        self.download([*paths, *indices], pool)

    def download(self, paths, pool: ThreadPoolExecutor, *, existing_only=False):
        pending = []
        for relative in dict.fromkeys(paths):
            if relative in self.downloaded:
                continue
            path = PurePosixPath(relative)
            target = self.directory / path
            partial = target.with_name(target.name + ".part")
            if (path.is_absolute() or ".." in path.parts or path.as_posix() != relative
                    or "\\" in relative or target.resolve() != target or partial.is_symlink()):
                raise ValueError(f"Unsafe episode object path: {relative}")
            item = self.objects.get(relative)
            if item is None or item["size"] <= 0:
                raise ValueError(f"Missing or empty KS3 object: {self.source}{relative}")
            if existing_only and not target.exists() and not partial.exists():
                continue
            pending.append((relative, item, target))
        futures = [(relative, item, pool.submit(self.client.download, dict(item, source_uri=item["uri"]), target))
                   for relative, item, target in pending]
        for relative, item, future in futures:
            future.result()
            self.downloaded[relative] = item["size"]

    def save_receipt(self):
        atomic_json(self.directory / RECEIPT, {"source": self.source, "files": self.downloaded})
