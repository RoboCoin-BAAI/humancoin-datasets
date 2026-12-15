"""Backfill ``imu_to_cam_left`` onto published GigaAI clips on KS3.

Only touches converted datasets under ``gigaai/gigaai_humancoin/``. Raw mcaps
stay unchanged. For each published clip the stem ``{recording}_{window}`` maps
back to ``gigaai/{recording}/{stem}.mcap``. ``t_cam0_imu`` is constant per
recording, so each recording downloads one mcap and reuses that extrinsic.

Patches:
  calibrations/source_geometry.json
  calibrations/rectify_params.yaml

Example dry-run (default):
  python scripts/gigaai/backfill_imu_extrinsic.py --limit 1

Apply all published clips:
  python scripts/gigaai/backfill_imu_extrinsic.py --apply
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
import tempfile

from mcap.reader import make_reader

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "third_party/Multi-Frequency-LeRobot"))

from format_convert.gigaai.convert_gigaai import (  # noqa: E402
    IMU_CALIBRATION_TOPIC, imu_to_cam_left)
from format_convert.jianzhi.convert_jianzhi_mcap import DynamicProtobufDecoder  # noqa: E402
from humancoin_datasets.download_data.gigaai.inventory import (  # noqa: E402
    DESTINATION, SOURCE)
from humancoin_datasets.upload_data.ks3 import KS3, prefix  # noqa: E402

STEM = re.compile(
    r"(?P<recording>[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})"
    r"_(?P<window>\d{4}-\d{4})\Z")
SKIP_GROUPS = {"final_batch_csv"}
CALIBRATION_FILES = ("calibrations/source_geometry.json", "calibrations/rectify_params.yaml")


def default_tool():
    server = Path("/opt/ks3/ks3util-2.18")
    return server if server.is_file() else Path.home() / "Documents/ks3_internal/ks3util-2.18"


def default_config():
    server = Path("/opt/ks3/ks3util-config-team")
    return server if server.is_file() else Path.home() / "Documents/ks3_internal/ks3util-config-pwm"


def list_directories(client, uri):
    """Directory names under ``uri`` from ``ks3util ls -d``."""
    uri = prefix(uri)
    result = client._run(["ls", uri, "-d", "-s"])
    names = []
    for line in result.splitlines():
        if "ks3://" not in line:
            continue
        item = line.split("ks3://", 1)[1].strip()
        full = "ks3://" + item
        if not full.startswith(uri) or not full.endswith("/") or full == uri:
            continue
        name = full[len(uri):-1]
        if "/" in name or not name:
            continue
        names.append(name)
    return sorted(names)


def clip_stem(instance_name):
    match = STEM.search(instance_name)
    if not match:
        raise ValueError(f"Published clip name has no GigaAI stem: {instance_name}")
    return f"{match.group('recording')}_{match.group('window')}", match.group("recording")


def discover_clips(client, destination):
    destination = prefix(destination)
    clips = []
    for group in list_directories(client, destination):
        if group in SKIP_GROUPS:
            continue
        group_uri = destination + group + "/"
        for instance in list_directories(client, group_uri):
            stem, recording = clip_stem(instance)
            clips.append(dict(
                group=group,
                instance=instance,
                stem=stem,
                recording=recording,
                destination=group_uri + instance + "/",
                mcap=prefix(SOURCE) + recording + "/" + stem + ".mcap",
            ))
    return clips


def read_json_object(client, uri, work):
    local = work / Path(uri).name
    matches = [item for item in client.objects(uri) if item["uri"] == uri]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one object: {uri}")
    client.download(dict(source_uri=uri, size=matches[0]["size"], etag=matches[0]["etag"]), local)
    return json.loads(local.read_text(encoding="utf-8")), local


def extrinsic_from_mcap(path):
    decoder = DynamicProtobufDecoder()
    found = []
    with Path(path).open("rb") as stream:
        for schema, channel, message in make_reader(stream).iter_messages(
                topics=[IMU_CALIBRATION_TOPIC]):
            found.append(imu_to_cam_left(decoder.decode(schema, message.data)))
    if not found:
        raise ValueError(f"No {IMU_CALIBRATION_TOPIC} in {path}")
    first = found[0]
    for item in found[1:]:
        if item["matrix"] != first["matrix"]:
            raise ValueError(f"IMU extrinsic changes inside {path}")
    return first


def load_recording_extrinsic(client, recording, mcap_uri, cache, work):
    if recording in cache:
        return cache[recording]
    matches = [item for item in client.objects(mcap_uri) if item["uri"] == mcap_uri]
    if len(matches) != 1:
        raise RuntimeError(f"Raw mcap missing: {mcap_uri}")
    local = work / "mcaps" / f"{recording}.mcap"
    print(f"download mcap {mcap_uri}", flush=True)
    client.download(dict(source_uri=mcap_uri, size=matches[0]["size"], etag=matches[0]["etag"]), local)
    extrinsic = extrinsic_from_mcap(local)
    cache[recording] = extrinsic
    local.unlink(missing_ok=True)
    return extrinsic


def patch_geometry(geometry, extrinsic):
    geometry = dict(geometry)
    geometry["imu_to_cam_left"] = {
        key: value for key, value in extrinsic.items() if key != "matrix"}
    return geometry


def patch_rectify(rectify, extrinsic):
    rectify = dict(rectify)
    rectify["imu_to_cam_left"] = dict(extrinsic)
    return rectify


def already_patched(geometry, rectify):
    return "imu_to_cam_left" in geometry and "imu_to_cam_left" in rectify


def process_clip(client, clip, extrinsic, work, apply):
    work.mkdir(parents=True, exist_ok=True)
    geometry_uri = clip["destination"] + "calibrations/source_geometry.json"
    rectify_uri = clip["destination"] + "calibrations/rectify_params.yaml"
    geometry, geometry_local = read_json_object(client, geometry_uri, work)
    rectify, rectify_local = read_json_object(client, rectify_uri, work)
    if already_patched(geometry, rectify):
        return "skipped"
    geometry = patch_geometry(geometry, extrinsic)
    rectify = patch_rectify(rectify, extrinsic)
    geometry_local.write_text(
        json.dumps(geometry, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    rectify_local.write_text(
        json.dumps(rectify, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if apply:
        client.copy(str(geometry_local), geometry_uri)
        client.copy(str(rectify_local), rectify_uri)
        return "updated"
    return "would_update"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", default=DESTINATION,
                        help="Published GigaAI root (gigaai_humancoin/)")
    parser.add_argument("--source", default=SOURCE, help="Raw GigaAI root with mcaps")
    parser.add_argument("--ks3-tool", type=Path, default=default_tool())
    parser.add_argument("--ks3-config", type=Path, default=default_config())
    parser.add_argument("--limit", type=int, default=0, help="Process at most N clips (0 = all)")
    parser.add_argument("--recording", action="append", default=[],
                        help="Only these recording UUIDs; repeatable")
    parser.add_argument("--apply", action="store_true",
                        help="Upload patched calibration files to KS3 (default is dry-run)")
    args = parser.parse_args(argv)
    if args.limit < 0:
        parser.error("limit must be >= 0")

    destination = prefix(args.destination)
    expected = prefix(DESTINATION)
    if destination != expected:
        parser.error(f"Refusing destination outside published root: expected {expected}")
    source = prefix(args.source)
    if source != prefix(SOURCE):
        # keep override possible but warn via print
        print(f"using raw source {source}", flush=True)

    client = KS3(args.ks3_tool.expanduser().resolve(), args.ks3_config.expanduser().resolve())
    clips = discover_clips(client, destination)
    if args.recording:
        wanted = set(args.recording)
        clips = [clip for clip in clips if clip["recording"] in wanted]
    if args.limit:
        clips = clips[: args.limit]
    if not clips:
        raise SystemExit("No published GigaAI clips matched")

    counts = dict(updated=0, would_update=0, skipped=0, failed=0)
    cache = {}
    with tempfile.TemporaryDirectory(prefix="gigaai-imu-backfill-") as temporary:
        work = Path(temporary)
        for index, clip in enumerate(clips, start=1):
            print(f"[{index}/{len(clips)}] {clip['destination']}", flush=True)
            try:
                # Bind SOURCE override into mcap URI
                clip = dict(clip)
                clip["mcap"] = source + clip["recording"] + "/" + clip["stem"] + ".mcap"
                extrinsic = load_recording_extrinsic(
                    client, clip["recording"], clip["mcap"], cache, work)
                status = process_clip(client, clip, extrinsic, work / f"clip-{index}", args.apply)
                counts[status] = counts.get(status, 0) + 1
                print(f"  {status}", flush=True)
            except Exception as error:
                counts["failed"] += 1
                print(f"  FAILED: {error}", flush=True)

    print(json.dumps(dict(destination=destination, clips=len(clips),
                          recordings=len(cache), apply=args.apply, **counts),
                     ensure_ascii=False), flush=True)
    if counts["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
