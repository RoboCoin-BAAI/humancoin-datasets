"""Rename already-uploaded BodenAI KS3 leaves: episode_0000000_N -> {session}_N.

Keeps ``l1_{area}_{common_task_name}_{WxH}_{fps}_{views}/`` groups and the
``l1_{area}_{taskname}_`` leaf prefix. Updates pipeline records and republishes
``final_batch_csv``.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from humancoin_datasets.upload_data.bodenai.final_batches import from_records, publish
from humancoin_datasets.upload_data.ks3 import KS3, atomic_json, prefix

EPISODE_TAIL = re.compile(r"_episode_0000000_(\d+)$")
SKIP = {"summary.json"}


def new_leaf(old_leaf: str, session: str, index: int) -> str:
    match = EPISODE_TAIL.search(old_leaf)
    if match:
        stem = old_leaf[: match.start()]
        if stem.endswith("_" + session):
            stem = stem[: -(len(session) + 1)]
        return f"{stem}_{session}_{index}"
    # Already migrated, or unexpected: if it already ends with _{session}_{index}
    expected = f"_{session}_{index}"
    if old_leaf.endswith(expected):
        return old_leaf
    raise ValueError(f"Cannot map leaf {old_leaf!r} for session={session} index={index}")


def segment_index(segment: str, session: str) -> int:
    if segment.startswith("episode_0000000_"):
        return int(segment.rsplit("_", 1)[-1])
    prefix = session + "_"
    if segment.startswith(prefix) and segment[len(prefix):].isdigit():
        return int(segment[len(prefix):])
    raise ValueError(f"Unrecognized segment name {segment!r}")


def migrate_record(path: Path, client: KS3, dry_run: bool) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "stages" not in data:
        return dict(status="skip", reason="not_pipeline_record")
    upload = data.get("stages", {}).get("upload", {})
    if upload.get("status") != "done":
        return dict(status="skip", reason="upload_not_done")
    session = data.get("episode")
    if not isinstance(session, str) or not session.strip():
        return dict(status="skip", reason="missing_session")
    results = list(upload.get("result") or [])
    changed = False
    migrated = []
    conflicts = []
    for item in results:
        if not isinstance(item, dict):
            continue
        old_uri = item.get("destination_uri")
        segment = item.get("segment")
        if not isinstance(old_uri, str) or not isinstance(segment, str):
            continue
        old_uri = prefix(old_uri).rstrip("/") + "/"
        index = segment_index(segment, session)
        group, old_leaf = old_uri.rstrip("/").rsplit("/", 1)
        group = prefix(group)
        leaf = new_leaf(old_leaf, session, index)
        new_uri = group + leaf + "/"
        new_segment = f"{session}_{index}"
        if old_uri == new_uri and segment == new_segment:
            migrated.append(dict(old=old_uri, new=new_uri, status="already"))
            continue
        if dry_run:
            migrated.append(dict(old=old_uri, new=new_uri, status="dry_run"))
            item["destination_uri"] = new_uri
            item["segment"] = new_segment
            changed = True
            continue
        # Copy old -> new when different (recursive KS3 prefix copy).
        if old_uri != new_uri:
            # If another session previously overwrote this object, we still copy
            # whatever is currently at old_uri (last-writer content).
            client._run([
                "-r", "-f", "-j", "1", "--parallel", "1",
                "cp", old_uri, new_uri,
            ])
            objs = [
                row for row in client.objects(new_uri)
                if row["uri"].startswith(new_uri) and not row["uri"].endswith("/")
            ]
            if not objs:
                raise RuntimeError(f"Migration copy produced empty destination: {new_uri}")
        item["destination_uri"] = new_uri
        item["segment"] = new_segment
        changed = True
        migrated.append(dict(old=old_uri, new=new_uri, status="copied" if old_uri != new_uri else "renamed_meta"))
    if changed and not dry_run:
        done = sorted({item.get("segment") for item in results if isinstance(item, dict) and item.get("segment")},
                      key=lambda name: int(str(name).rsplit("_", 1)[-1]))
        upload["result"] = results
        upload["segments_done"] = done
        data["stages"]["upload"] = upload
        # convert/annotate segment name lists if present
        for stage in ("convert", "annotate", "load"):
            segs = data.get("stages", {}).get(stage, {}).get("segments")
            if isinstance(segs, list) and segs and all(isinstance(s, str) for s in segs):
                rewritten = []
                for s in segs:
                    try:
                        rewritten.append(f"{session}_{segment_index(s, session)}")
                    except ValueError:
                        rewritten.append(s)
                data["stages"][stage]["segments"] = rewritten
        atomic_json(path, data)
    return dict(status="ok", session=session, migrated=migrated, conflicts=conflicts, changed=changed)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-root", type=Path, default=Path.home() / "data/BodenAI_pipeline")
    parser.add_argument("--destination",
                        default="ks3://baai-eai-pwm/baai-eai-pwm-humancoin-waibu/BodenAI/bodenai_humancoin/")
    parser.add_argument("--ks3-tool", type=Path, default=Path("/opt/ks3/ks3util-2.18"))
    parser.add_argument("--ks3-config", type=Path, default=Path("/opt/ks3/ks3util-config-team"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--publish", action="store_true",
                        help="Republish final_batch_csv after migration")
    parser.add_argument("--limit-batches", type=int, default=None)
    args = parser.parse_args(argv)

    client = KS3(args.ks3_tool, args.ks3_config)
    batches = sorted(p for p in args.report_root.glob("batch_*") if p.is_dir())
    if args.limit_batches is not None:
        batches = batches[: args.limit_batches]
    stats = dict(records=0, ok=0, skip=0, fail=0)
    for batch_dir in batches:
        for path in sorted(batch_dir.glob("*.json")):
            if path.name in SKIP or path.name.endswith("_error.json"):
                continue
            stats["records"] += 1
            try:
                result = migrate_record(path, client, args.dry_run)
            except Exception as error:
                stats["fail"] += 1
                print(f"FAIL {path}: {error}", flush=True)
                continue
            if result["status"] == "skip":
                stats["skip"] += 1
                continue
            stats["ok"] += 1
            changed = result.get("changed")
            n = len(result.get("migrated") or [])
            print(f"{'DRY ' if args.dry_run else ''}OK {path.parent.name}/{path.name}: "
                  f"segments={n} changed={changed}", flush=True)
        if args.publish and not args.dry_run:
            rows = from_records(batch_dir)
            if rows:
                uri = publish(rows, batch_dir.name, args.destination,
                              args.report_root / "final_batch_csv", client)
                print(f"PUBLISH {batch_dir.name}: {uri}", flush=True)
    print(json.dumps(dict(status="done", **stats), ensure_ascii=False), flush=True)
    return int(stats["fail"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
