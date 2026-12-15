"""Download qiyuxiyin audit evidence frames and label bare-hand units.

Candidate units still come from the nonfactory device allowlist in
``inventory.py``. Each unit's ``audit.tar.gz`` is fetched once; only
``quality/evidence.jpg`` is kept. Labels are written to
``bare_hand_units.json`` for inventory to consume.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import tarfile
import tempfile

from humancoin_datasets.download_data.gigaai.inventory import default_config, default_tool
from humancoin_datasets.download_data.qiyuxiyin.inventory import (
    BARE_HAND_DEVICES,
    BARE_HAND_PREFIX,
    SOURCE,
    candidate_device_unit,
    download_review,
    load_review,
    unit_device,
)
from humancoin_datasets.upload_data.ks3 import KS3, prefix


def candidate_units(review):
    """Units that still need a per-frame bare-hand check."""
    rows = []
    for unit in review["retained_units"]:
        if unit.get("status") != "delivered":
            continue
        parts = unit.get("archive_parts") or []
        if not parts:
            continue
        key = parts[0]["key"]
        if not candidate_device_unit(key, unit["unit_id"]):
            continue
        audit = unit.get("audit_object") or {}
        audit_key = audit.get("key")
        if not audit_key or int(audit.get("bytes") or 0) <= 0:
            raise ValueError(f"Candidate has no audit object: {unit['unit_id']}")
        rows.append({
            "unit_id": unit["unit_id"],
            "device": unit_device(unit["unit_id"]),
            "episodes": int(unit["episodes"]),
            "archive_key": key,
            "audit_key": audit_key,
            "audit_bytes": int(audit["bytes"]),
            "audit_etag": str(audit.get("etag") or audit.get("md5") or "").strip('"'),
        })
    rows.sort(key=lambda row: row["unit_id"])
    return rows


def evidence_path(root, unit_id):
    return Path(root) / "evidence" / (unit_id + ".jpg")


def extract_evidence(archive, destination):
    """Keep only the quality evidence frame from one audit package."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as tar:
        members = [member for member in tar.getmembers()
                   if member.isfile() and member.name.endswith("evidence.jpg")]
        if not members:
            return False
        members.sort(key=lambda member: (0 if member.name.endswith("quality/evidence.jpg") else 1,
                                         member.name))
        with destination.open("wb") as out:
            out.write(tar.extractfile(members[0]).read())
    return destination.is_file() and destination.stat().st_size > 0


def fetch_evidence(row, client, source, root):
    """Download one audit and extract its evidence frame if missing."""
    target = evidence_path(root, row["unit_id"])
    if target.is_file() and target.stat().st_size > 0:
        return dict(row, evidence=str(target), reused=True, ok=True)
    remote = prefix(source) + row["audit_key"]
    item = {
        "uri": remote,
        "source_uri": remote,
        "size": int(row["audit_bytes"]),
        "etag": str(row.get("audit_etag") or "").strip('"'),
    }
    with tempfile.TemporaryDirectory(prefix="qiyu-audit-") as temporary:
        archive = Path(temporary) / "audit.tar.gz"
        try:
            client.download(item, archive)
        except Exception as exc:  # noqa: BLE001 - surface transfer failures per unit
            return dict(row, evidence=None, reused=False, ok=False, error=str(exc))
        if archive.stat().st_size != item["size"]:
            return dict(row, evidence=None, reused=False, ok=False, error="audit size mismatch")
        if not extract_evidence(archive, target):
            return dict(row, evidence=None, reused=False, ok=False, error="no evidence.jpg")
    return dict(row, evidence=str(target), reused=False, ok=True)


def download_all(rows, client, source, root, workers):
    root = Path(root)
    (root / "evidence").mkdir(parents=True, exist_ok=True)
    results = []
    failed = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(fetch_evidence, row, client, source, root) for row in rows]
        for index, future in enumerate(as_completed(futures), 1):
            result = future.result()
            results.append(result)
            status = "reused" if result.get("reused") else ("ok" if result.get("ok") else "fail")
            print(f"[{index}/{len(rows)}] {status} {result['unit_id']}", flush=True)
            if not result.get("ok"):
                failed += 1
                print(f"  {result.get('error')}", flush=True)
    results.sort(key=lambda row: row["unit_id"])
    manifest = root / "evidence_manifest.json"
    manifest.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return results, failed


def classify_with_clip(paths):
    """Zero-shot bare vs glove labels with OpenAI CLIP."""
    import torch
    from PIL import Image
    import clip

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = clip.load("ViT-B/32", device=device)
    prompts = [
        "a first-person photo of bare naked human hands without gloves",
        "a first-person photo of hands wearing work gloves or data gloves",
    ]
    text = clip.tokenize(prompts).to(device)
    with torch.no_grad():
        text_features = model.encode_text(text)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

    labels = {}
    for path in paths:
        image = preprocess(Image.open(path).convert("RGB")).unsqueeze(0).to(device)
        with torch.no_grad():
            image_features = model.encode_image(image)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            scores = (100.0 * image_features @ text_features.T).softmax(dim=-1)[0]
        bare = float(scores[0].item())
        glove = float(scores[1].item())
        if bare >= 0.62 and bare - glove >= 0.18:
            label = "bare"
        elif glove >= 0.58 and glove - bare >= 0.12:
            label = "glove"
        else:
            label = "uncertain"
        labels[str(path)] = {
            "label": label,
            "bare_score": bare,
            "glove_score": glove,
        }
    return labels


def write_labels(root, rows, clip_labels):
    root = Path(root)
    bare, glove, uncertain, missing = [], [], [], []
    detailed = []
    for row in rows:
        path = row.get("evidence")
        entry = dict(row)
        if not row.get("ok") or not path:
            entry.update(label="missing_evidence", bare_score=None, glove_score=None)
            missing.append(row["unit_id"])
        else:
            scores = clip_labels[str(Path(path).resolve())] if str(Path(path).resolve()) in clip_labels else clip_labels.get(path)
            if scores is None:
                # path key may be absolute already
                scores = next((value for key, value in clip_labels.items()
                               if Path(key).name == Path(path).name), None)
            if scores is None:
                entry.update(label="missing_evidence", bare_score=None, glove_score=None)
                missing.append(row["unit_id"])
            else:
                entry.update(scores)
                if scores["label"] == "bare":
                    bare.append(row["unit_id"])
                elif scores["label"] == "glove":
                    glove.append(row["unit_id"])
                else:
                    uncertain.append(row["unit_id"])
        detailed.append(entry)

    payload = {
        "source": SOURCE,
        "bare_hand_prefix": BARE_HAND_PREFIX,
        "bare_hand_devices": sorted(BARE_HAND_DEVICES),
        "method": "audit evidence.jpg + CLIP ViT-B/32 bare-vs-glove",
        "counts": {
            "candidates": len(rows),
            "bare": len(bare),
            "glove": len(glove),
            "uncertain": len(uncertain),
            "missing_evidence": len(missing),
        },
        "bare_hand_unit_ids": sorted(bare),
        "glove_unit_ids": sorted(glove),
        "uncertain_unit_ids": sorted(uncertain),
        "missing_evidence_unit_ids": sorted(missing),
        "units": detailed,
    }
    path = root / "bare_hand_units.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path, payload


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=SOURCE)
    parser.add_argument("--review", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--ks3-tool", type=Path, default=default_tool())
    parser.add_argument("--ks3-config", type=Path, default=default_config())
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--classify-only", action="store_true")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    root = args.output_dir.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    review_path = args.review or download_review(args.source, args.ks3_tool, args.ks3_config)
    rows = candidate_units(load_review(review_path))
    print(f"Candidates: {len(rows)}", flush=True)
    client = KS3(args.ks3_tool, args.ks3_config)
    if args.classify_only:
        manifest = root / "evidence_manifest.json"
        if not manifest.is_file():
            raise SystemExit(f"Missing evidence manifest: {manifest}")
        results = json.loads(manifest.read_text(encoding="utf-8"))
    else:
        results, failed = download_all(rows, client, args.source, root, args.workers)
        print(f"Evidence download finished: {len(results) - failed} ok, {failed} failed", flush=True)
        if args.download_only:
            return 0 if failed == 0 else 1
    paths = [Path(row["evidence"]).resolve() for row in results if row.get("ok") and row.get("evidence")]
    print(f"Classifying {len(paths)} evidence frames", flush=True)
    clip_labels = classify_with_clip(paths)
    # normalize keys to both resolved and original strings
    normalized = {}
    for path, value in clip_labels.items():
        normalized[path] = value
        normalized[str(Path(path))] = value
    path, payload = write_labels(root, results, normalized)
    counts = payload["counts"]
    print(
        f"Saved {path}: bare={counts['bare']} glove={counts['glove']} "
        f"uncertain={counts['uncertain']} missing={counts['missing_evidence']}",
        flush=True,
    )
    return 0 if counts["missing_evidence"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
