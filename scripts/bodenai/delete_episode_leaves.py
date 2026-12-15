"""List or delete leftover Mayi-style ``*_episode_0000000_*`` leaves under
bodenai_humancoin after safe rename + conflict reruns are finished.

Default is dry-run (list only). Pass ``--execute`` to remove objects.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from humancoin_datasets.upload_data.ks3 import KS3, prefix


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        default="ks3://baai-eai-pwm/baai-eai-pwm-humancoin-waibu/BodenAI/bodenai_humancoin/",
    )
    parser.add_argument("--ks3-tool", type=Path, default=Path("/opt/ks3/ks3util-2.18"))
    parser.add_argument("--ks3-config", type=Path, default=Path("/opt/ks3/ks3util-config-team"))
    parser.add_argument("--execute", action="store_true",
                        help="Actually delete; default only lists matching prefixes")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)

    client = KS3(args.ks3_tool, args.ks3_config)
    root = prefix(args.root)
    # List top-level groups then leaves — ks3util ls is flat; filter by name.
    rows = client.objects(root)
    leaves = sorted({
        row["uri"].rstrip("/") + "/"
        for row in rows
        if "/l1_" in row["uri"] and "_episode_0000000_" in row["uri"]
    })
    # Normalize to leaf directory prefixes (group/leaf/)
    prefixes = []
    seen = set()
    for uri in leaves:
        parts = uri[len(root):].strip("/").split("/")
        if len(parts) < 2:
            continue
        leaf = root + parts[0] + "/" + parts[1] + "/"
        if "_episode_0000000_" not in leaf or leaf in seen:
            continue
        seen.add(leaf)
        prefixes.append(leaf)
    if args.limit is not None:
        prefixes = prefixes[: args.limit]
    print(f"episode_leaves={len(prefixes)}", flush=True)
    for leaf in prefixes:
        if args.execute:
            client._run(["-r", "-f", "rm", leaf])
            print(f"DELETED {leaf}", flush=True)
        else:
            print(f"KEEP_DRY {leaf}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
