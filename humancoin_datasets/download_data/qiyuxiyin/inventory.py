"""Plan bare-hand qiyuxiyin datasets into 100-dataset download CSVs.

One row is one delivered dataset. A retained unit is the directory that holds
its ``dataset.tar.part-*`` files. Rows come from ``delivery-after-review.json``.
Excluded and pending sessions stay out. ``batch_csv`` and
``qiyuxiyin_humancoin`` are not datasets.

HumanCoin only keeps bare-hand recordings. Device allowlists are not enough:
the same nonfactory device can switch between bare hands and gloves across
days or units. Inventory therefore requires a unit allowlist from
``hand_screen.py`` (``bare_hand_units.json``), built from audit
``quality/evidence.jpg`` review. Units without evidence stay out.
"""

import argparse
import json
from pathlib import Path
import re
import subprocess
import tempfile

from humancoin_datasets.download_data.gigaai.inventory import default_config, default_tool
from humancoin_datasets.download_data.jianzhi.inventory import write_batches


SOURCE = "ks3://baai-eai-pwm/baai-eai-pwm-humancoin-waibu/qiyuxiyin/"
DESTINATION = SOURCE + "qiyuxiyin_humancoin/"
REVIEW_NAME = "delivery-after-review.json"
UNIT_NAME = re.compile(r"recording_primary_box-[A-Za-z0-9_-]+__master-\d+\Z")
PILOT_NAME = re.compile(r"recording_primary_box-[A-Za-z0-9_-]+\.tar\Z")
BARE_HAND_PREFIX = "deliveries/raw21_nonfactory_20261103/"
BARE_HAND_DEVICES = frozenset({"213d", "217e", "c049", "d6e1", "f37b"})
GLOVED_NONFACTORY_DEVICES = frozenset({"7b2a"})


def local_directory_name(uri):
    """Local folder is the unit id, or the pilot tar stem. Both are unique."""
    if uri.endswith("/"):
        name = uri.rstrip("/").rsplit("/", 1)[-1]
        if UNIT_NAME.fullmatch(name):
            return name
        return None
    name = uri.rsplit("/", 1)[-1]
    if PILOT_NAME.fullmatch(name):
        return name[:-len(".tar")]
    return None


def _prefix(uri):
    return uri.rstrip("/") + "/"


def _directory(source, key, unit_id):
    parent, name = key.rsplit("/", 1)
    if not parent.endswith("/" + unit_id) or not name.startswith("dataset.tar.part-"):
        raise ValueError(f"Archive part is not inside {unit_id}: {key}")
    return _prefix(source) + parent + "/"


def unit_device(unit_id):
    """Device id sits after the capture date: ``...-YYYYMMDD-<device>_...``."""
    parts = str(unit_id).split("-")
    if len(parts) < 3 or "_" not in parts[2]:
        raise ValueError(f"Unit id has no device token: {unit_id}")
    device = parts[2].split("_", 1)[0]
    if not device:
        raise ValueError(f"Unit id has an empty device token: {unit_id}")
    return device


def load_bare_hand_allowlist(path):
    """Load unit ids marked bare by evidence screening."""
    payload = json.loads(Path(path).expanduser().resolve().read_text(encoding="utf-8"))
    ids = payload.get("bare_hand_unit_ids")
    if not isinstance(ids, list) or not ids:
        raise ValueError(f"Hand screen has no bare_hand_unit_ids: {path}")
    if len(ids) != len(set(ids)):
        raise ValueError(f"Hand screen has duplicate bare_hand_unit_ids: {path}")
    return frozenset(ids), payload


def candidate_device_unit(archive_key, unit_id):
    """Nonfactory devices that still need unit-level bare-hand evidence."""
    if not str(archive_key).startswith(BARE_HAND_PREFIX):
        return False
    return unit_device(unit_id) in BARE_HAND_DEVICES


def bare_hand_unit(archive_key, unit_id, allowlist=None):
    """Keep units on the evidence allowlist; otherwise fall back to device filter."""
    if allowlist is not None:
        return unit_id in allowlist
    return candidate_device_unit(archive_key, unit_id)


def dataset_rows(source, review, allowlist=None):
    """Return sorted bare-hand dataset URIs and how many episodes they contain."""
    source = _prefix(source)
    rows = []
    episodes = 0
    skipped = {
        "emg_topup_or_other_delivery": 0,
        "gloved_nonfactory_devices": 0,
        "unchecked_nonfactory_devices": 0,
        "not_on_hand_screen_allowlist": 0,
        "reused_pilots": len(review["reused_pilot"]),
    }
    for unit in review["retained_units"]:
        if unit.get("status") != "delivered":
            raise ValueError(f"Unit is not delivered: {unit.get('unit_id')}")
        parts = unit["archive_parts"]
        if not parts:
            raise ValueError(f"Unit has no archive parts: {unit['unit_id']}")
        directories = {_directory(source, part["key"], unit["unit_id"]) for part in parts}
        if len(directories) != 1:
            raise ValueError(f"Unit archive is split across directories: {unit['unit_id']}")
        key = parts[0]["key"]
        device = unit_device(unit["unit_id"])
        if bare_hand_unit(key, unit["unit_id"], allowlist):
            rows.append(directories.pop())
            episodes += int(unit["episodes"])
            continue
        if not str(key).startswith(BARE_HAND_PREFIX):
            skipped["emg_topup_or_other_delivery"] += 1
        elif device in GLOVED_NONFACTORY_DEVICES:
            skipped["gloved_nonfactory_devices"] += 1
        elif allowlist is not None and candidate_device_unit(key, unit["unit_id"]):
            skipped["not_on_hand_screen_allowlist"] += 1
        else:
            skipped["unchecked_nonfactory_devices"] += 1
    for pilot in review["reused_pilot"]:
        key = pilot["receipt"]["object"]
        if "/" not in key or key.endswith("/") or not key.endswith(".tar"):
            raise ValueError(f"Pilot is not one tar object: {key}")
    if len(rows) != len(set(rows)):
        raise ValueError("Delivery review contains duplicate dataset paths")
    if not rows:
        raise ValueError("Delivery review has no bare-hand datasets")
    return sorted(rows), episodes, skipped


def load_review(path):
    review = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(review.get("retained_units"), list) or not isinstance(review.get("reused_pilot"), list):
        raise ValueError("Delivery review is missing retained_units or reused_pilot")
    return review


def download_review(source, tool, config):
    destination = Path(tempfile.mkdtemp(prefix="qiyuxiyin-review-")) / REVIEW_NAME
    remote = _prefix(source) + REVIEW_NAME
    subprocess.run(
        [str(tool), "-c", str(config), "cp", remote, str(destination), "--loglevel=off"],
        check=True)
    if not destination.is_file() or destination.stat().st_size <= 0:
        raise RuntimeError(f"Review file was not downloaded: {remote}")
    return destination


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=SOURCE)
    parser.add_argument("--review", type=Path, help="Local delivery-after-review.json. Downloads it when omitted.")
    parser.add_argument("--hand-screen", type=Path, required=True,
                        help="bare_hand_units.json from qiyuxiyin.hand_screen")
    parser.add_argument("--ks3-tool", type=Path, default=default_tool())
    parser.add_argument("--ks3-config", type=Path, default=default_config())
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=100)
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("batch-size must be positive")
    allowlist, screen = load_bare_hand_allowlist(args.hand_screen)
    review_path = args.review or download_review(args.source, args.ks3_tool, args.ks3_config)
    review = load_review(review_path)
    rows, episodes, skipped = dataset_rows(args.source, review, allowlist)
    batches = write_batches(args.output_dir, rows, args.batch_size, {
        "source": _prefix(args.source),
        "unit": "qiyuxiyin bare-hand dataset",
        "hand_capture": "bare_hand",
        "hand_screen": str(Path(args.hand_screen).expanduser().resolve()),
        "hand_screen_method": screen.get("method"),
        "hand_screen_counts": screen.get("counts"),
        "bare_hand_prefix": BARE_HAND_PREFIX,
        "bare_hand_devices": sorted(BARE_HAND_DEVICES),
        "gloved_nonfactory_devices": sorted(GLOVED_NONFACTORY_DEVICES),
        "episodes": episodes,
        "retained_units_in_review": len(review["retained_units"]),
        "reused_pilots_in_review": len(review["reused_pilot"]),
        "kept_units": len(rows),
        "skipped": skipped,
        "excluded_sources": review.get("excluded_sources", []),
    })
    print(
        f"Saved {len(rows)} bare-hand datasets, {episodes} episodes, "
        f"in {len(batches)} batches -> {args.output_dir}"
    )
    print(
        "Skipped "
        f"{skipped['emg_topup_or_other_delivery']} other-delivery, "
        f"{skipped['gloved_nonfactory_devices']} gloved-nonfactory, "
        f"{skipped['not_on_hand_screen_allowlist']} not-on-hand-screen, "
        f"{skipped['unchecked_nonfactory_devices']} unchecked-nonfactory, "
        f"{skipped['reused_pilots']} pilots",
        flush=True,
    )
    return batches


if __name__ == "__main__":
    main()
