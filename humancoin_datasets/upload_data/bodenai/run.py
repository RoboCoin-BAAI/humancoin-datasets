"""Upload a processed BodenAI batch grouped by area and common_task_name.

Segment layout matches Mayi/HumanCOIN, so planning reuses the Mayi uploader
with a BodenAI-specific leaf that includes the parent session id. Mayi episodes
are already globally unique (`episode_XXXXXXX`); BodenAI segments are always
`episode_0000000_N` under a session folder, so omitting the session id makes
same-task uploads collide and overwrite each other.
Default publication root is under BodenAI/.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

from humancoin_datasets.download_data.base.batch import batch_name
from humancoin_datasets.upload_data.bodenai.tasks import sync_task
from humancoin_datasets.upload_data.ks3 import KS3, atomic_json, prefix
from humancoin_datasets.upload_data.mayi.run import plan as mayi_plan, sessions_in
from humancoin_datasets.upload_data.readme_upload.check_load import validate_dataset_load


SOURCE_PREFIX_DEFAULT = (
    "ks3://baai-eai-pwm/baai-eai-pwm-humancoin-waibu/BodenAI/"
)
DESTINATION_DEFAULT = (
    "ks3://baai-eai-pwm/baai-eai-pwm-humancoin-waibu/BodenAI/bodenai_humancoin/"
)
SESSION_NAME = re.compile(r"[A-Za-z0-9]+(?:_[A-Za-z0-9]+)*")


def plan(batch, destination):
    """Mayi-style plan with ``{session_id}_{episode_name}`` leaf uniqueness."""
    items = []
    for item in mayi_plan(batch, destination):
        local = Path(item["local"]).expanduser().resolve()
        parent = local.parent.name
        if not SESSION_NAME.fullmatch(parent):
            raise ValueError(f"Unsafe BodenAI session directory name: {parent}")
        dest = prefix(item["destination"]).rstrip("/")
        group, leaf = dest.rsplit("/", 1)
        if not leaf.endswith(local.name):
            raise ValueError(f"Unexpected Mayi leaf for BodenAI segment: {leaf}")
        new_leaf = leaf[: -len(local.name)] + parent + "_" + local.name
        items.append(dict(item, destination=group + "/" + new_leaf + "/"))
    return items


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-dir", required=True, type=Path)
    parser.add_argument("--destination", default=DESTINATION_DEFAULT,
                        help="KS3 publication root")
    parser.add_argument("--ks3-tool", type=Path, default=Path.home() / ".config/ks3/ks3util")
    parser.add_argument("--ks3-config", type=Path, default=Path.home() / ".config/ks3/config")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--batch-id", help="Batch ID when batch-dir is not named batch_XXXXXXX")
    parser.add_argument("--source-prefix", default=SOURCE_PREFIX_DEFAULT,
                        help="Logical source root recorded in the final path CSV")
    args = parser.parse_args(argv)

    def infer_batch_id(path: Path) -> str | None:
        path = path.expanduser().resolve()
        for candidate in (path, *path.parents):
            name = candidate.name
            if name.startswith("batch_"):
                return name
        return None

    inferred = args.batch_id or infer_batch_id(args.batch_dir)
    if inferred is None:
        raise SystemExit(
            "Could not infer batch id from --batch-dir; pass --batch-id 1 "
            "(or rename the batch directory to batch_0000001 / batch_00001).")
    batch = batch_name(inferred)
    items = plan(args.batch_dir, args.destination)  # BodenAI unique-leaf plan
    for item in items:
        print(f'{item["local"]} -> {item["destination"]}', flush=True)
    if args.dry_run:
        return 0

    client = KS3(args.ks3_tool, args.ks3_config)
    report_path = args.batch_dir.expanduser().resolve().with_name(args.batch_dir.name + "_upload.json")
    previous = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
    results = [row for row in previous.get("results", [])
               if row.get("status") == "done" and row.get("destination", "").startswith(prefix(args.destination))]
    failed = 0
    done = {row["local"] for row in results}
    for item in items:
        local = Path(item["local"])
        if str(local) in done:
            print(f"REUSE {local}", flush=True)
            continue
        try:
            sync_task(local)
            info = item["info"]
            validate_dataset_load(local, "HumanCOIN/" + local.name, info, mode="sampled")
            result = client.upload_directory(
                local, item["destination"], recursive_copy=True,
                exclude=("annotation/argus",))
            results.append(dict(status="done", local=str(local), batch=batch,
                                source_prefix=prefix(args.source_prefix), **result))
            atomic_json(report_path, dict(batch=batch, results=results))
            print(f"Uploaded {local} -> {item['destination']}", flush=True)
        except Exception as error:
            failed += 1
            results.append(dict(status="failed", local=str(local), batch=batch,
                                error=str(error)))
            atomic_json(report_path, dict(batch=batch, results=results))
            print(f"FAILED {local}: {error}", flush=True)
    print(f"Finished batch {batch}: {len(items) - failed} uploaded, {failed} failed.", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

# Re-export for pipeline imports.
__all__ = ["plan", "sessions_in", "main"]
