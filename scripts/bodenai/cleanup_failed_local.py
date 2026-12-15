"""Delete local raw/converted leftovers for skipped/failed BodenAI sessions.

Does not touch ``status=running`` or ``status=done`` sessions.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-root", type=Path, default=Path.home() / "data/BodenAI_pipeline")
    parser.add_argument("--raw-root", type=Path, default=Path.home() / "data/BodenAI")
    parser.add_argument("--output-root", type=Path, default=Path.home() / "data/BodenAI_humancoin")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    removed = kept = 0
    bytes_removed = 0
    for path in sorted(args.report_root.glob("batch_*/*.json")):
        if path.name in ("summary.json",) or path.name.endswith("_error.json"):
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, dict) or "stages" not in data:
            continue
        status = data.get("status")
        if status not in ("skipped", "failed"):
            continue
        session = data.get("episode") or path.stem
        batch = path.parent.name
        targets = [
            (args.raw_root / batch / session, args.raw_root / batch),
            (args.output_root / batch / session, args.output_root / batch),
        ]
        for target, batch_dir in targets:
            if not target.exists():
                continue
            # Safety: must live directly under the expected batch directory.
            if target.is_symlink() or target.resolve().parent != batch_dir.resolve():
                print(f"SKIP_UNSAFE {target}", flush=True)
                kept += 1
                continue
            if target.name != session:
                print(f"SKIP_MISMATCH {target}", flush=True)
                kept += 1
                continue
            size = sum(p.stat().st_size for p in target.rglob("*") if p.is_file())
            if args.dry_run:
                print(f"DRY_DELETE {target} ({size} bytes)", flush=True)
            else:
                shutil.rmtree(target)
                print(f"DELETED {target} ({size} bytes)", flush=True)
            removed += 1
            bytes_removed += size
    print(json.dumps(dict(
        status="done", removed=removed, kept=kept,
        bytes_removed=bytes_removed, dry_run=args.dry_run,
    ), ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
