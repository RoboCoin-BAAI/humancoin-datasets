"""Download one BodenAI session directory from KS3."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess

from humancoin_datasets.upload_data.ks3 import KS3, prefix


SOURCE = "ks3://baai-eai-pwm/baai-eai-pwm-humancoin-waibu/BodenAI/"


def session_name_from_uri(uri: str) -> str:
    name = uri.rstrip("/").rsplit("/", 1)[-1]
    if not name:
        raise ValueError(f"Invalid BodenAI session URI: {uri}")
    return name


def download_session(args, uri: str, raw: Path) -> dict:
    """Recursively copy one session directory and write a download receipt."""
    uri = prefix(uri)
    raw = Path(raw)
    raw.mkdir(parents=True, exist_ok=True)
    command = [
        str(args.ks3_tool), "-c", str(args.ks3_config),
        "-r", "-u", "--read-timeout", "6", f"--jobs={args.jobs}",
        "cp", uri, str(raw),
    ]
    print(f"  get {uri} -> {raw}", flush=True)
    completed = subprocess.run(command, capture_output=True, encoding="utf-8", errors="replace")
    if completed.returncode:
        raise RuntimeError(
            f"ks3util download failed ({completed.returncode}): {uri}\n"
            f"{completed.stderr[-2000:]}")
    if not (raw / "meta" / "info.json").is_file():
        raise RuntimeError(f"Download incomplete, missing meta/info.json: {raw}")
    if not (raw / "videos").is_dir():
        raise RuntimeError(f"Download incomplete, missing videos/: {raw}")

    client = KS3(args.ks3_tool, args.ks3_config)
    remote = list(client.objects(uri))
    local_files = {
        str(path.relative_to(raw)).replace("\\", "/"): path.stat().st_size
        for path in raw.rglob("*") if path.is_file() and path.name != ".ks3_download.json"
    }
    remote_files = {}
    for item in remote:
        relative = item["uri"][len(uri):]
        if relative and not relative.endswith("/"):
            remote_files[relative] = int(item["size"])
    missing = sorted(set(remote_files) - set(local_files))
    if missing:
        raise RuntimeError(f"Download missing {len(missing)} objects, e.g. {missing[0]}")
    mismatched = sorted(
        key for key, size in remote_files.items()
        if local_files.get(key) != size)
    if mismatched:
        raise RuntimeError(f"Download size mismatch for {mismatched[0]}")

    receipt = dict(
        source=uri,
        session=session_name_from_uri(uri),
        files=local_files,
        remote_objects=len(remote_files),
    )
    (raw / ".ks3_download.json").write_text(
        json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uri", required=True, help="KS3 session directory URI")
    parser.add_argument("--output-dir", required=True, type=Path,
                        help="Local session directory")
    parser.add_argument(
        "--ks3-tool", type=Path,
        default=Path("/opt/ks3/ks3util-2.18")
        if Path("/opt/ks3/ks3util-2.18").is_file()
        else Path.home() / ".config/ks3/ks3util")
    parser.add_argument(
        "--ks3-config", type=Path,
        default=Path("/opt/ks3/ks3util-config-team")
        if Path("/opt/ks3/ks3util-config-team").is_file()
        else Path.home() / ".config/ks3/config")
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args(argv)
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    receipt = download_session(args, args.uri, args.output_dir)
    print(json.dumps(dict(status="done", **receipt), ensure_ascii=False))


if __name__ == "__main__":
    raise SystemExit(main())
