"""Set ``robot_type`` in ``meta/info.json`` of converted qiyuxiyin episodes to ``ego``.

Local episodes under ``--output-root/batch_XXXXXXX`` are rewritten in place.
With ``--upload`` the ``meta/info.json`` of every uploaded episode in the
batch's unit records is read from KS3 and replaced when it differs; the
upload records are not modified. Already correct files are left alone, so the
script can be rerun. ``--skip-local`` leaves local files untouched, for use
while the pipeline is still writing them.

Example:
  python scripts/qiyuxiyin/backfill_robot_type.py --batch-id 1 --upload \
    --ks3-tool ~/Documents/ks3_internal/ks3util-2.18 \
    --ks3-config ~/Documents/ks3_internal/ks3util-config-pwm
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "third_party/Multi-Frequency-LeRobot"))

from format_convert.qiyuxiyin.convert_qiyuxiyin import ROBOT_TYPE, write_json  # noqa: E402
from humancoin_datasets.upload_data.ks3 import KS3  # noqa: E402

INFO = "meta/info.json"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def backfill_local(episode):
    """Return True when the local info.json was rewritten."""
    info = read_json(episode / INFO)
    if info.get("robot_type") == ROBOT_TYPE:
        return False
    info["robot_type"] = ROBOT_TYPE
    write_json(episode / INFO, info)
    return True


def uploaded_destinations(report_dir):
    destinations = []
    for record_path in sorted(report_dir.glob("*.json")):
        if record_path.name == "summary.json" or record_path.name.endswith("_error.json"):
            continue
        upload = read_json(record_path).get("stages", {}).get("upload", {})
        if upload.get("status") == "done":
            destinations.extend(item["destination_uri"] for item in upload["result"]["episodes"])
    return destinations


def backfill_remote(client, destination):
    """Return True when the remote info.json was replaced."""
    remote = destination + INFO
    with tempfile.TemporaryDirectory() as work:
        local = Path(work) / "info.json"
        client.copy(remote, str(local))
        info = read_json(local)
        if info.get("robot_type") == ROBOT_TYPE:
            return False
        info["robot_type"] = ROBOT_TYPE
        write_json(local, info)
        size = local.stat().st_size
        client.copy(str(local), remote)
    listed = [entry["size"] for entry in client.objects(remote) if entry["uri"] == remote]
    if listed != [size]:
        raise RuntimeError(f"Remote size mismatch after copy: {remote} {listed} != {size}")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--batch-id", type=int, required=True)
    parser.add_argument("--output-root", type=Path, default=Path.home() / "data/qiyuxiyin_humancoin")
    parser.add_argument("--report-root", type=Path, default=Path.home() / "data/qiyuxiyin_pipeline")
    parser.add_argument("--skip-local", action="store_true", help="do not rewrite local episodes")
    parser.add_argument("--upload", action="store_true", help="also fix info.json of uploaded episodes on KS3")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--ks3-tool", type=Path)
    parser.add_argument("--ks3-config", type=Path)
    args = parser.parse_args()
    if args.upload and not (args.ks3_tool and args.ks3_config):
        parser.error("--upload needs --ks3-tool and --ks3-config")
    batch = f"batch_{args.batch_id:07d}"

    if not args.skip_local:
        episodes = sorted(path.parent.parent for path in (args.output_root / batch).glob("*/" + INFO))
        changed = sum(backfill_local(episode) for episode in episodes)
        print(f"local: {len(episodes)} episodes, {changed} rewritten", flush=True)
    if not args.upload:
        return
    client = KS3(args.ks3_tool.expanduser(), args.ks3_config.expanduser())
    destinations = uploaded_destinations(args.report_root / batch)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        replaced = sum(pool.map(lambda destination: backfill_remote(client, destination), destinations))
    print(f"ks3: {len(destinations)} uploaded episodes checked, {replaced} info.json replaced", flush=True)


if __name__ == "__main__":
    main()
