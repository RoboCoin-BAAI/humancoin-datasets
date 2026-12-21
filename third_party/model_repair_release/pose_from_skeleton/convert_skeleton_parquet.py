"""Create EGOL3 pose_from_skeleton.parquet beside each input skeleton.

The deployable converter uses the fixed projections validated in pfslib.py.
Its NumPy quaternion implementation avoids building a SciPy Rotation for
every node in the full dataset.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

SOURCE = "observation.hand_skeleton.parquet"
REFERENCE = "observation.hand_pose.parquet"
OUTPUT = "pose_from_skeleton.parquet"
METHOD = b"egol3-fixed-geometry-v1"
KEYS = ("timestamp", "episode_index")
HANDS = ("left", "right")
FINGERS = ("Thumb", "Index", "Middle", "Ring", "Pinky")
PALM_NODES = (0, 1, 5, 20)
FINGER_NODES = tuple((node, node + 1, node + 2) for node in (1, 6, 11, 16, 21))
ROTATION_NODES = (0, *(node for finger in FINGER_NODES for node in finger))
ROTATION_INDEX = {node: index for index, node in enumerate(ROTATION_NODES)}
ANGLE_COLUMNS = tuple(
    f"{hand}_{finger}{channel}"
    for hand in HANDS
    for finger in FINGERS
    for channel in (
        "MCPSpread" if finger == "Thumb" else "Spread",
        "MCPStretch", "PIPStretch", "DIPStretch",
    )
)


def node_columns(block, nodes, axes):
    return [f"node{block + node:02d}_{axis}" for node in nodes for axis in axes]


def columns_as_array(table, columns, nodes):
    return np.column_stack([table[name].to_numpy() for name in columns]).reshape(-1, nodes, 3)


def palm_side(positions):
    """Use the median signed volume of the wrist-to-palm template."""
    thumb, index, pinky = (positions[:, 1:] - positions[:, :1]).transpose(1, 0, 2)
    volume = np.einsum("ni,ni->n", np.cross(index, pinky), thumb)
    scale = np.linalg.norm(positions[:, 1:] - positions[:, :1], axis=2).prod(axis=1)
    usable = np.isfinite(volume) & np.isfinite(scale) & (scale > 0)
    witness = volume[usable] / scale[usable]
    if not len(witness):
        return None
    median = np.median(witness)
    if abs(median) < 0.05 or np.mean(np.sign(witness) == np.sign(median)) < 0.95:
        return None
    return "left" if median < 0 else "right"


def xyz_quaternions(euler):
    """Convert extrinsic xyz Euler angles in degrees to xyzw quaternions."""
    half = np.deg2rad(euler.astype(np.float64)) * 0.5
    with np.errstate(invalid="ignore"):
        sx, sy, sz = np.moveaxis(np.sin(half), -1, 0)
        cx, cy, cz = np.moveaxis(np.cos(half), -1, 0)
    return np.stack((
        sx * cy * cz - cx * sy * sz,
        cx * sy * cz + sx * cy * sz,
        cx * cy * sz - sx * sy * cz,
        cx * cy * cz + sx * sy * sz,
    ), axis=-1)


def relative(parent, child):
    px, py, pz, pw = parent.T
    cx, cy, cz, cw = child.T
    return (
        pw * cx - px * cw - py * cz + pz * cy,
        pw * cy - py * cw - pz * cx + px * cz,
        pw * cz - pz * cw - px * cy + py * cx,
        pw * cw + px * cx + py * cy + pz * cz,
    )


def hinge_y(rotation):
    x, y, z, w = rotation
    negative = (w < 0) | (
        (w == 0) & ((x < 0) | ((x == 0) & ((y < 0) | ((y == 0) & (z < 0)))))
    )
    norm = np.sqrt(x * x + y * y + z * z)
    radians = 2 * np.arctan2(norm, np.abs(w))
    factor = np.divide(radians, norm, out=np.full_like(norm, 2.0), where=norm > 0)
    return np.rad2deg(np.where(negative, -y, y) * factor)


def project_hand(quaternions, side):
    """Return the 20 float32 angle columns in the native pose order."""
    out = np.empty((len(quaternions), 20), dtype=np.float32)
    wrist = quaternions[:, ROTATION_INDEX[0]]
    side_sign = -1 if side == "left" else 1
    for finger, nodes in enumerate(FINGER_NODES):
        proximal, middle, distal = (quaternions[:, ROTATION_INDEX[node]] for node in nodes)
        x, y, z, w = relative(wrist, proximal)
        forward_x = 1 - 2 * (y * y + z * z)
        forward_y = 2 * (x * y + w * z)
        forward_z = 2 * (x * z - w * y)
        flexion = np.arctan2(-forward_z, forward_x)
        col = 4 * finger
        if finger == 0:
            out[:, col] = np.rad2deg(flexion)
            out[:, col + 1] = 5 + side_sign * np.rad2deg(np.arctan2(forward_y, forward_x))
        else:
            local_z_x = 2 * (x * z + w * y)
            local_z_y = 2 * (y * z - w * x)
            cosine, sine = np.cos(flexion), np.sin(flexion)
            unbent_x = forward_x * cosine + local_z_x * sine
            unbent_y = forward_y * cosine + local_z_y * sine
            out[:, col] = side_sign * np.rad2deg(np.arctan2(unbent_y, unbent_x))
            out[:, col + 1] = np.rad2deg(flexion)
        out[:, col + 2] = hinge_y(relative(proximal, middle))
        out[:, col + 3] = hinge_y(relative(middle, distal))
    return out


def resolve_hands(skeleton, source, quaternions):
    sides = {}
    for block in (0, 25):
        columns = node_columns(block, PALM_NODES, ("x", "y", "z"))
        sides[block] = palm_side(columns_as_array(skeleton, columns, len(PALM_NODES)))
    if sides[0] != sides[25]:
        left_first = sides[0] == "left" or sides[25] == "right"
        return ((0, 25) if left_first else (25, 0)), "palm"

    # Use aligned hinge labels only to resolve ambiguous block order.
    reference = source.with_name(REFERENCE)
    if reference.is_file():
        n = len(skeleton)
        indices = np.linspace(0, n - 1, min(n, 4096), dtype=int)
        hinges = [index for index in range(20) if index % 4 in (2, 3)]
        names = [ANGLE_COLUMNS[i + offset] for offset in (0, 20) for i in hinges]
        labels = pq.read_table(reference, columns=[*KEYS, *names], use_threads=False)
        if all(labels[key].equals(skeleton[key]) for key in KEYS):
            target = np.column_stack([labels[name].to_numpy()[indices] for name in names])
            projections = {
                block: project_hand(quaternions[block][indices], "right")[:, hinges]
                for block in (0, 25)
            }
            scores = []
            for order in ((0, 25), (25, 0)):
                candidate = np.column_stack([projections[block] for block in order])
                informative = np.isfinite(target) & np.isfinite(candidate)
                errors = np.abs(target[informative] - candidate[informative])
                scores.append(float(np.mean(np.minimum(errors, 30))) if errors.size else np.inf)
            best = int(np.argmin(scores))
            if scores[best] < 5 and scores[1 - best] - scores[best] > 1:
                return ((0, 25), (25, 0))[best], "reference handedness"
    raise ValueError(f"ambiguous left/right blocks: {sides}")


def verify_output(path, source_keys):
    output = pq.ParquetFile(path)
    schema = output.schema_arrow
    if schema.names != [*KEYS, *ANGLE_COLUMNS] or output.metadata.num_rows != len(source_keys):
        raise ValueError("output column order or row count differs")
    for key in KEYS:
        if schema.field(key).type != source_keys.schema.field(key).type:
            raise ValueError(f"output type differs for {key}")
    if any(schema.field(name).type != pa.float32() for name in ANGLE_COLUMNS):
        raise ValueError("output angle columns are not float32")
    if (schema.metadata or {}).get(b"pose_from_skeleton") != METHOD:
        raise ValueError("output does not identify this conversion method")
    keys = output.read(columns=list(KEYS), use_threads=False)
    if any(not keys[key].equals(source_keys[key]) for key in KEYS):
        raise ValueError("output timestamps or episode indexes differ")


def convert(source):
    dest = source.with_name(OUTPUT)
    if dest.exists():
        keys = pq.read_table(source, columns=list(KEYS), use_threads=False)
        verify_output(dest, keys)
        return {"status": "verified_existing", "rows": len(keys)}

    palm = {block: node_columns(block, PALM_NODES, ("x", "y", "z")) for block in (0, 25)}
    rotations = {
        block: node_columns(block, ROTATION_NODES, ("roll", "pitch", "yaw")) for block in (0, 25)
    }
    columns = [*KEYS, *palm[0], *palm[25], *rotations[0], *rotations[25]]
    skeleton = pq.read_table(source, columns=columns, use_threads=False)
    if not len(skeleton):
        raise ValueError("empty skeleton file")
    quaternions = {
        block: xyz_quaternions(columns_as_array(skeleton, rotations[block], len(ROTATION_NODES)))
        for block in (0, 25)
    }
    order, evidence = resolve_hands(skeleton, source, quaternions)
    values = np.column_stack([
        project_hand(quaternions[block], side) for side, block in zip(HANDS, order)
    ])
    angles = [pa.array(column, type=pa.float32(), mask=~np.isfinite(column)) for column in values.T]
    keys = skeleton.select(list(KEYS))
    table = pa.Table.from_arrays([keys[key] for key in KEYS] + angles, names=[*KEYS, *ANGLE_COLUMNS])
    table = table.replace_schema_metadata({b"pose_from_skeleton": METHOD})

    handle, tmp = tempfile.mkstemp(prefix=".pose_from_skeleton-", suffix=".tmp", dir=dest.parent)
    os.close(handle)
    path = Path(tmp)
    try:
        pq.write_table(table, path, compression="zstd", compression_level=1, use_dictionary=False)
        verify_output(path, keys)
        if dest.exists():
            verify_output(dest, keys)
            return {"status": "verified_existing", "rows": len(keys)}
        os.chmod(path, source.stat().st_mode & 0o666)
        os.replace(path, dest)
    finally:
        path.unlink(missing_ok=True)
    return {
        "status": "written", "rows": len(table), "left_block": order[0], "hand_order_evidence": evidence,
        "null_angles": sum(angle.null_count for angle in angles),
    }


def process(root, source):
    try:
        if not source.resolve().is_relative_to(root):
            raise ValueError("source resolves outside --root")
        result = convert(source)
    except Exception as error:
        result = {"status": "error", "error": f"{type(error).__name__}: {error}"}
    return {"source": source.relative_to(root).as_posix(), **result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    root = args.root.resolve()
    paths = {
        Path(line.strip()) for line in args.manifest.read_text(encoding="utf-8").splitlines()
        if Path(line.strip()).name == SOURCE
    }
    if any(path.is_absolute() or ".." in path.parts for path in paths):
        parser.error("manifest paths must be relative to --root")
    sources = sorted(root / path for path in paths)
    if args.limit is not None:
        sources = sources[:args.limit]
    if not sources or args.workers < 1:
        parser.error("manifest contains no skeletons or --workers is invalid")
    args.log.parent.mkdir(parents=True, exist_ok=True)
    began = time.monotonic()
    totals = Counter()
    print(f"Converting {len(sources)} skeletons with {args.workers} workers", flush=True)
    with args.log.open("w", encoding="utf-8") as log, ProcessPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(process, root, source) for source in sources]
        for index, job in enumerate(as_completed(jobs), start=1):
            result = job.result()
            log.write(json.dumps(result) + "\n")
            log.flush()
            totals[result["status"]] += 1
            totals["rows"] += result.get("rows", 0)
            totals["null_angles"] += result.get("null_angles", 0)
            if result["status"] == "error":
                print(f"ERROR {result['source']}: {result['error']}", flush=True)
            if index % 50 == 0 or index == len(jobs):
                print(f"{index}/{len(jobs)}  {dict(totals)}  {time.monotonic() - began:.0f}s", flush=True)
    return int(bool(totals["error"]))


if __name__ == "__main__":
    raise SystemExit(main())
