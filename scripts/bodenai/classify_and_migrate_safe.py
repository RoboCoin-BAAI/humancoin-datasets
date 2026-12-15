"""Classify BodenAI uploads into safe-rename vs must-rerun, then optionally
migrate only safe unique old leaves.

A destination is SAFE iff exactly one successful upload record claims that
exact old ``..._episode_0000000_N`` URI. Conflicting old URIs (2+ sessions)
must be reprocessed from ``identity.source`` — copy/rename cannot recover
overwritten bytes.

Also marks sessions already renamed from a conflicting stem as must-rerun
(content may already be wrong under the new leaf).
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from humancoin_datasets.upload_data.bodenai.final_batches import from_records, publish
from humancoin_datasets.upload_data.ks3 import KS3, atomic_json, prefix

EPISODE_TAIL = re.compile(r"_episode_0000000_(\d+)$")
SKIP = {"summary.json"}


def iter_upload_rows(report_root: Path):
    for path in sorted(report_root.glob("batch_*/*.json")):
        if path.name in SKIP or path.name.endswith("_error.json"):
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, dict) or "stages" not in data:
            continue
        upload = data.get("stages", {}).get("upload", {})
        if upload.get("status") != "done":
            continue
        session = data.get("episode")
        source = (data.get("identity") or {}).get("source")
        if not isinstance(session, str) or not session.strip():
            continue
        for item in upload.get("result") or []:
            if not isinstance(item, dict):
                continue
            uri = item.get("destination_uri")
            segment = item.get("segment")
            if not isinstance(uri, str) or not isinstance(segment, str):
                continue
            yield path, data, session, prefix(source) if isinstance(source, str) else "", prefix(uri).rstrip("/") + "/", segment, item


def segment_index(segment: str, session: str) -> int:
    if segment.startswith("episode_0000000_"):
        return int(segment.rsplit("_", 1)[-1])
    prefix_ = session + "_"
    if segment.startswith(prefix_) and segment[len(prefix_):].isdigit():
        return int(segment[len(prefix_):])
    raise ValueError(f"Unrecognized segment name {segment!r}")


def new_leaf(old_leaf: str, session: str, index: int) -> str:
    match = EPISODE_TAIL.search(old_leaf)
    if match:
        stem = old_leaf[: match.start()]
        if stem.endswith("_" + session):
            stem = stem[: -(len(session) + 1)]
        return f"{stem}_{session}_{index}"
    expected = f"_{session}_{index}"
    if old_leaf.endswith(expected):
        return old_leaf
    raise ValueError(f"Cannot map leaf {old_leaf!r} for session={session} index={index}")


def implied_old_uri(new_uri: str, session: str) -> str | None:
    """Infer the pre-migration episode_* URI for an already-new leaf."""
    new_uri = prefix(new_uri).rstrip("/") + "/"
    group, leaf = new_uri.rstrip("/").rsplit("/", 1)
    match = re.search(rf"_{re.escape(session)}_(\d+)$", leaf)
    if not match:
        return None
    index = match.group(1)
    stem = leaf[: match.start()]
    return prefix(group) + f"{stem}_episode_0000000_{index}/"


def classify(report_root: Path):
    claims = defaultdict(set)  # old_episode_uri -> sessions
    rows = []
    for path, data, session, source, uri, segment, item in iter_upload_rows(report_root):
        leaf = uri.rstrip("/").rsplit("/", 1)[-1]
        if "episode_0000000" in leaf:
            claims[uri].add(session)
            rows.append(dict(kind="old", path=path, data=data, session=session,
                             source=source, uri=uri, segment=segment, item=item))
        else:
            implied = implied_old_uri(uri, session)
            rows.append(dict(kind="new", path=path, data=data, session=session,
                             source=source, uri=uri, segment=segment, item=item,
                             implied_old=implied))
            if implied:
                claims[implied].add(session)

    conflict_uris = {uri for uri, sessions in claims.items() if len(sessions) > 1}
    safe_uris = {uri for uri, sessions in claims.items() if len(sessions) == 1}

    # Per-session: if ANY segment touches a conflict URI (current or implied),
    # the whole session must be re-run. Partial rename would leave half-old paths.
    session_conflict = set()
    session_meta = {}
    session_safe_uris = defaultdict(list)

    for row in rows:
        session = row["session"]
        batch = row["path"].parent.name
        key = (batch, session)
        session_meta[key] = dict(
            batch=batch,
            session=session,
            source=row["source"],
            record=str(row["path"]),
        )
        if row["kind"] == "old":
            if row["uri"] in conflict_uris:
                session_conflict.add(key)
                session_meta[key].setdefault("conflict_uris", []).append(row["uri"])
            else:
                session_safe_uris[key].append(row["uri"])
        else:
            implied = row.get("implied_old")
            if implied and implied in conflict_uris:
                session_conflict.add(key)
                session_meta[key]["reason"] = "already_renamed_from_conflict"
                session_meta[key].setdefault("conflict_uris", []).append(implied)

    safe_sessions = {}
    rerun_sessions = {}
    for key, meta in session_meta.items():
        if key in session_conflict:
            rerun_sessions[key] = meta
            continue
        uris = session_safe_uris.get(key) or []
        if uris:
            meta = dict(meta, safe_uris=uris)
            safe_sessions[key] = meta

    return dict(
        conflict_uris=sorted(conflict_uris),
        safe_uris=sorted(safe_uris),
        safe_sessions=safe_sessions,
        rerun_sessions=rerun_sessions,
        claims={uri: sorted(sessions) for uri, sessions in claims.items()},
    )


def write_lists(out_dir: Path, classified: dict):
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_path = out_dir / "safe_rename_sessions.csv"
    rerun_path = out_dir / "must_rerun_sessions.csv"
    conflict_path = out_dir / "conflict_old_uris.txt"

    with safe_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("batch", "session", "source", "record", "safe_uri_count"))
        writer.writeheader()
        for (_batch, _session), meta in sorted(classified["safe_sessions"].items()):
            if (_batch, _session) in classified["rerun_sessions"] and meta.get("safe_uris"):
                # mixed session: still list under safe for the safe uris count, and rerun
                pass
            writer.writerow(dict(
                batch=meta["batch"], session=meta["session"], source=meta["source"],
                record=meta["record"], safe_uri_count=len(meta.get("safe_uris") or []),
            ))

    with rerun_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=("batch", "session", "source", "record", "reason", "conflict_uri_count"),
        )
        writer.writeheader()
        for (_batch, _session), meta in sorted(classified["rerun_sessions"].items()):
            writer.writerow(dict(
                batch=meta["batch"], session=meta["session"], source=meta["source"],
                record=meta["record"],
                reason=meta.get("reason") or "conflict_old_uri",
                conflict_uri_count=len(set(meta.get("conflict_uris") or [])),
            ))

    conflict_path.write_text("\n".join(classified["conflict_uris"]) + "\n", encoding="utf-8")

    # Source URI list for rebuilding a rerun inventory
    sources = sorted({meta["source"] for meta in classified["rerun_sessions"].values() if meta.get("source")})
    (out_dir / "must_rerun_sources.txt").write_text("\n".join(sources) + "\n", encoding="utf-8")

    summary = dict(
        conflict_old_uris=len(classified["conflict_uris"]),
        safe_old_uris=len(classified["safe_uris"]),
        safe_sessions=len(classified["safe_sessions"]),
        must_rerun_sessions=len(classified["rerun_sessions"]),
        must_rerun_sources=len(sources),
        safe_csv=str(safe_path),
        rerun_csv=str(rerun_path),
        conflict_txt=str(conflict_path),
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def migrate_safe_only(report_root: Path, conflict_uris: set[str],
                      safe_session_keys: set[tuple[str, str]], client: KS3, dry_run: bool):
    stats = Counter()
    for path, data, session, source, uri, segment, item in iter_upload_rows(report_root):
        key = (path.parent.name, session)
        if key not in safe_session_keys:
            stats["skip_not_safe_session"] += 1
            continue
        leaf = uri.rstrip("/").rsplit("/", 1)[-1]
        if "episode_0000000" not in leaf:
            stats["skip_already_new"] += 1
            continue
        if uri in conflict_uris:
            # Should not happen for safe sessions; belt and suspenders.
            stats["skip_conflict"] += 1
            continue
        # safe unique old uri
        try:
            index = segment_index(segment, session)
            group, old_leaf = uri.rstrip("/").rsplit("/", 1)
            leaf_new = new_leaf(old_leaf, session, index)
            new_uri = prefix(group) + leaf_new + "/"
            new_segment = f"{session}_{index}"
        except Exception as error:
            stats["fail"] += 1
            print(f"FAIL map {path}: {error}", flush=True)
            continue
        if uri == new_uri and segment == new_segment:
            stats["skip_already"] += 1
            continue
        if dry_run:
            print(f"DRY {session}: {uri} -> {new_uri}", flush=True)
            stats["dry"] += 1
            continue
        if uri != new_uri:
            client._run(["-r", "-f", "-j", "8", "--parallel", "1", "cp", uri, new_uri])
            objs = [row for row in client.objects(new_uri)
                    if row["uri"].startswith(new_uri) and not row["uri"].endswith("/")]
            if not objs:
                stats["fail"] += 1
                print(f"FAIL empty copy {new_uri}", flush=True)
                continue
        item["destination_uri"] = new_uri
        item["segment"] = new_segment
        # rewrite this item in data
        upload = data["stages"]["upload"]
        results = list(upload.get("result") or [])
        for row in results:
            if not isinstance(row, dict):
                continue
            if prefix(row.get("destination_uri", "")).rstrip("/") + "/" == uri or row.get("segment") == segment:
                row["destination_uri"] = new_uri
                row["segment"] = new_segment
        done = sorted(
            {row.get("segment") for row in results if isinstance(row, dict) and row.get("segment")},
            key=lambda name: int(str(name).rsplit("_", 1)[-1]),
        )
        upload["result"] = results
        upload["segments_done"] = done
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
        stats["ok"] += 1
        print(f"OK {path.parent.name}/{path.name}: {segment} -> {new_segment}", flush=True)
    return dict(stats)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-root", type=Path, default=Path.home() / "data/BodenAI_pipeline")
    parser.add_argument("--out-dir", type=Path, default=Path.home() / "data/BodenAI_pipeline/migration_lists")
    parser.add_argument("--destination",
                        default="ks3://baai-eai-pwm/baai-eai-pwm-humancoin-waibu/BodenAI/bodenai_humancoin/")
    parser.add_argument("--ks3-tool", type=Path, default=Path("/opt/ks3/ks3util-2.18"))
    parser.add_argument("--ks3-config", type=Path, default=Path("/opt/ks3/ks3util-config-team"))
    parser.add_argument("--classify-only", action="store_true")
    parser.add_argument("--migrate-safe", action="store_true")
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    classified = classify(args.report_root)
    summary = write_lists(args.out_dir, classified)
    print(json.dumps(dict(status="classified", **summary), ensure_ascii=False), flush=True)
    if args.classify_only or not args.migrate_safe:
        return 0

    client = KS3(args.ks3_tool, args.ks3_config)
    conflict = set(classified["conflict_uris"])
    safe_keys = set(classified["safe_sessions"])
    stats = migrate_safe_only(args.report_root, conflict, safe_keys, client, args.dry_run)
    print(json.dumps(dict(status="migrate_safe_done", **stats), ensure_ascii=False), flush=True)

    if args.publish and not args.dry_run:
        for batch_dir in sorted(p for p in args.report_root.glob("batch_*") if p.is_dir()):
            rows = from_records(batch_dir)
            if not rows:
                continue
            # skip batches with no new-named rows? still publish whatever is there
            try:
                uri = publish(rows, batch_dir.name, args.destination,
                              args.report_root / "final_batch_csv", client)
                print(f"PUBLISH {batch_dir.name}: {uri}", flush=True)
            except Exception as error:
                print(f"PUBLISH_FAIL {batch_dir.name}: {error}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
