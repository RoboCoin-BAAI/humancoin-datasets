"""Reprocess BodenAI sessions whose uploaded object was shared and overwritten.

A normal pipeline run treats ``upload=done`` as finished. These sessions are
done only because several of them wrote one ``episode_0000000_N`` leaf. This
script resets those records and runs ``pipeline.py --rerun``, which uploads
again with ``--force`` so an existing new leaf cannot keep the wrong bytes.

Safe-rename sessions are refused. The full batch range must stay stopped until
this finishes; otherwise it would reuse the old upload record.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import subprocess
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from humancoin_datasets.upload_data.ks3 import atomic_json, prefix

PIPELINE = Path(__file__).with_name("pipeline.py")


def load_rows(path: Path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def reset_record(path: Path):
    import json
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("stages"), dict):
        raise ValueError(f"Not a pipeline record: {path}")
    for stage in ("load", "annotate", "upload"):
        data["stages"][stage] = {"status": "pending", "rerun": True}
    data["status"] = "pending"
    data.pop("failure", None)
    atomic_json(path, data)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list-dir", type=Path,
                        default=Path.home() / "data/BodenAI_pipeline/migration_lists")
    parser.add_argument("--report-root", type=Path,
                        default=Path.home() / "data/BodenAI_pipeline")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--python", default=sys.executable)
    args, extra = parser.parse_known_args(argv)
    if any(item.split("=", 1)[0] in {"--rerun", "--batch-id", "--only-sources", "--expect-count"}
           for item in extra):
        parser.error("Pass batch selection through this script, not to the pipeline")
    if args.workers < 1:
        parser.error("--workers must be positive")

    list_dir = args.list_dir.expanduser().resolve()
    report_root = args.report_root.expanduser().resolve()
    rerun_rows = load_rows(list_dir / "must_rerun_sessions.csv")
    safe_rows = load_rows(list_dir / "safe_rename_sessions.csv")
    rerun_sources = {prefix(row["source"]) for row in rerun_rows}
    safe_sources = {prefix(row["source"]) for row in safe_rows}
    overlap = rerun_sources & safe_sources
    if overlap:
        raise SystemExit(f"Refusing to rerun: {len(overlap)} sources are also in the safe-rename list")
    if not rerun_rows:
        raise SystemExit(f"No rerun sessions in {list_dir}")

    by_batch = defaultdict(set)
    missing = 0
    for row in rerun_rows:
        batch = row["batch"]
        by_batch[batch].add(prefix(row["source"]))
        record = report_root / batch / (row["session"] + ".json")
        if not record.is_file():
            missing += 1
            print(f"MISSING record {record}", flush=True)
            continue
        reset_record(record)
    print(f"Reset {len(rerun_rows) - missing} rerun records; missing {missing}", flush=True)

    sources = list_dir / "rerun_sources.txt"
    sources.write_text("".join(source + "\n" for source in sorted(rerun_sources)), encoding="utf-8")
    failed = []
    for batch in sorted(by_batch):
        count = len(by_batch[batch])
        print(f"=== rerun {batch}: {count} sessions {datetime.now().isoformat()} ===", flush=True)
        result = subprocess.call([
            args.python, "-u", str(PIPELINE),
            "--batch-id", batch,
            "--only-sources", str(sources),
            "--expect-count", str(count),
            "--rerun",
            "--delete-local",
            "--workers", str(args.workers),
            "--python", args.python,
            *extra,
        ])
        print(f"=== rerun {batch}: exit {result} {datetime.now().isoformat()} ===", flush=True)
        if result:
            failed.append(batch)
    print(f"Rerun batches with errors: {failed}", flush=True)
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
