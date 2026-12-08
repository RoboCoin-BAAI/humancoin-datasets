"""Face mask for GigaAI head cameras that look down at the work surface.

The operator's chin and mouth sit on the frame edge and are often only partly
visible, so a per-frame YOLO box leaves those frames clear. Each camera can
carry a fixed polygon that is blurred on every frame. YOLOv8n-face still runs,
at a lower threshold and a larger input, and short gaps are filled in both
directions. A second pass runs when a face moves or disappears. The blurred
pixels are the union of the fixed polygon, the detection boxes, and the
tracked boxes.

The fixed polygon is the chin that stays on the bottom edge. It does not cover the bench.
Hand points carve the work area out of every frame's blur mask so YOLO false
positives do not cover the manipulation. The video keeps its resolution, frame
count, order, and constant frame timing. Hand tables and the head trajectory
are not written.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np

from humancoin_datasets.video_privacy_blur.batch import directory_lock, sha256, write_json
from humancoin_datasets.video_privacy_blur.temporal import temporal_frames
from humancoin_datasets.video_privacy_blur.utils import choose_device, expand_box, nms_merge
from humancoin_datasets.video_privacy_blur.worker import inspect_video


def write_state_json(path, value):
    """Create the parent directory, then reuse the shared atomic JSON writer."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, value)


CAMERAS = {
    "left": "observation.images.head_left_rectified",
    "right": "observation.images.head_right_rectified",
}
HAND_JOINTS = (
    "wrist", "thumbCMC", "thumbMCP", "thumbIP", "thumbTip",
    "indexMCP", "indexPIP", "indexDIP", "indexTip",
    "middleMCP", "middlePIP", "middleDIP", "middleTip",
    "ringMCP", "ringPIP", "ringDIP", "ringTip",
    "pinkyMCP", "pinkyPIP", "pinkyDIP", "pinkyTip",
)
# YCrCb. The published range misses this rig's shadowed chin, so Cr/Cb are wider.
SKIN_LOW = (30, 115, 70)
SKIN_HIGH = (230, 185, 155)
MASK_PARAMETERS = dict(
    conf=0.15,
    review_conf=0.08,
    imgsz=1280,
    scale=1.5,
    track_gap=15,
    track_scale=1.35,
    move_fraction=0.12,
    kernel=99,
    stable_fraction=0.6,
    # Bottom band for the operator chin only. 0.24 climbed onto the chest.
    border_margin=0.12,
    minimum_area=0.004,
    sample_frames=40,
)


def video_path(clip, side):
    return clip / "videos" / "chunk-000" / CAMERAS[side] / "episode_000000.mp4"


def skin_mask(frame):
    ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
    mask = cv2.inRange(ycrcb, SKIN_LOW, SKIN_HIGH)
    return cv2.medianBlur(mask, 5)


def border_skin(mask, margin):
    """Skin that touches the bottom edge, clipped so it cannot climb onto the bench."""
    height, width = mask.shape
    count, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
    band = max(1, int(round(margin * height)))
    kept = np.zeros((height, width), dtype=bool)
    minimum = 0.002 * height * width
    for index in range(1, count):
        area = int(stats[index, cv2.CC_STAT_AREA])
        if area < minimum:
            continue
        component = labels == index
        if not component[-1].any():
            continue
        component = component.copy()
        component[:-band] = False
        if int(component.sum()) < minimum:
            continue
        kept |= component
    return kept


def hand_work_mask(shape, points, radius=36):
    mask = np.zeros(shape, dtype=np.uint8)
    if points is None:
        return mask.astype(bool)
    height, width = shape
    for u, v in np.asarray(points, dtype=float).reshape(-1, 2):
        if not np.isfinite(u) or not np.isfinite(v):
            continue
        x, y = int(round(u)), int(round(v))
        if 0 <= x < width and 0 <= y < height:
            cv2.circle(mask, (x, y), radius, 255, -1)
    return mask.astype(bool)


def polygons_from_mask(mask, minimum_area):
    height, width = mask.shape
    image = (mask.astype(np.uint8) * 255)
    image = cv2.dilate(image, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
    image = cv2.morphologyEx(image, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    contours, _ = cv2.findContours(image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons = []
    for contour in contours:
        if cv2.contourArea(contour) < minimum_area * height * width:
            continue
        approx = cv2.approxPolyDP(contour, 0.015 * cv2.arcLength(contour, True), True)
        if len(approx) < 3:
            x, y, w, h = cv2.boundingRect(contour)
            approx = np.array([[[x, y]], [[x + w, y]], [[x + w, y + h]], [[x, y + h]]])
        polygons.append([[round(float(px) / width, 4), round(float(py) / height, 4)]
                         for px, py in approx.reshape(-1, 2)])
    return polygons


def propose_polygons(frames, margin, stable_fraction, minimum_area, work=None):
    """Border skin present in most frames, with the hand work area removed."""
    if not frames:
        return []
    accumulator = np.zeros(frames[0].shape[:2], dtype=np.uint16)
    for frame in frames:
        candidate = border_skin(skin_mask(frame), margin)
        if work is not None:
            candidate &= ~work
        accumulator += candidate
    keep = accumulator >= max(1, int(np.ceil(stable_fraction * len(frames))))
    return polygons_from_mask(keep, minimum_area)


def normalized_polygons(value):
    """Accept one polygon or a list of polygons, in normalized coordinates."""
    if not value:
        return []
    if isinstance(value[0][0], (int, float)):
        value = [value]
    polygons = []
    for polygon in value:
        points = [[float(point[0]), float(point[1])] for point in polygon]
        if len(points) < 3 or any(not 0 <= item <= 1 for point in points for item in point):
            raise ValueError("A blur polygon needs at least three points inside the frame")
        polygons.append(points)
    return polygons


def polygon_mask(shape, polygons):
    height, width = shape
    mask = np.zeros((height, width), dtype=np.uint8)
    if not polygons:
        return mask.astype(bool)
    drawn = []
    for polygon in polygons:
        pixels = [[int(round(x * (width - 1))), int(round(y * (height - 1)))] for x, y in polygon]
        drawn.append(np.array(pixels, dtype=np.int32))
    cv2.fillPoly(mask, drawn, 255)
    return mask.astype(bool)


def region_mask(shape, polygons, regions, scale, track_scale):
    height, width = shape[:2]
    mask = polygon_mask((height, width), polygons)
    for box, recovered in regions:
        factor = scale * (track_scale if recovered else 1.0)
        x1, y1, x2, y2 = expand_box(*box, factor, width, height)
        mask[y1:y2 + 1, x1:x2 + 1] = True
    if mask.any():
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        mask = cv2.dilate(mask.astype(np.uint8), kernel).astype(bool)
    return mask


def blur_masked(frame, mask, kernel):
    if not mask.any():
        return frame
    limit = min(frame.shape[0], frame.shape[1])
    limit = limit if limit % 2 else limit - 1
    kernel = max(3, min(int(kernel) | 1, max(3, limit)))
    blurred = cv2.GaussianBlur(frame, (kernel, kernel), 0)
    frame = frame.copy()
    frame[mask] = blurred[mask]
    return frame


def project_points(points, projection):
    points = np.asarray(points, dtype=float)
    flat = points.reshape(-1, 3)
    homogeneous = np.concatenate([flat, np.ones((len(flat), 1))], axis=1)
    pixels = homogeneous @ np.asarray(projection, dtype=float).T
    depth = pixels[:, 2]
    output = np.full((len(flat), 2), np.nan)
    valid = depth > 1e-3
    output[valid, 0] = pixels[valid, 0] / depth[valid]
    output[valid, 1] = pixels[valid, 1] / depth[valid]
    return output.reshape(points.shape[:-1] + (2,))


def occlusion_fraction(mask, points):
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    finite = np.isfinite(points).all(axis=1)
    if not finite.any():
        return 0.0
    height, width = mask.shape
    u = np.rint(points[finite, 0]).astype(int)
    v = np.rint(points[finite, 1]).astype(int)
    inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    if not inside.any():
        return 0.0
    return float(mask[v[inside], u[inside]].mean())


def load_projection(clip, side):
    path = clip / "calibrations" / "rectify_params.yaml"
    if not path.is_file():
        return None
    params = json.loads(path.read_text(encoding="utf-8"))
    return np.asarray(params["P1"] if side == "left" else params["P2"], dtype=float)


def load_hand_points(clip):
    try:
        import pyarrow.parquet as pq
    except ImportError:
        return None
    arrays = []
    for side in ("left", "right"):
        path = clip / "data" / "chunk-000" / "episode_000000" / f"observation.raw_hand_{side}_points.parquet"
        if not path.is_file():
            continue
        table = pq.read_table(path)
        joints = [np.stack([table[f"{name}_{axis}"].to_numpy() for axis in "xyz"], axis=1) for name in HAND_JOINTS]
        arrays.append(np.stack(joints, axis=1))
    if not arrays:
        return None
    return np.concatenate(arrays, axis=1)


def sample_frames(path, count):
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open {path}")
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        capture.release()
        raise RuntimeError(f"Video has no frames: {path}")
    if total <= count:
        indexes = list(range(total))
    else:
        indexes = sorted({int(round(item)) for item in np.linspace(0, total - 1, count)})
    frames = []
    for index in indexes:
        capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = capture.read()
        if ok:
            frames.append(frame)
    capture.release()
    if not frames:
        raise RuntimeError(f"Could not sample {path}")
    return frames


def center_of(box):
    return np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2], dtype=float)


def needs_second_pass(previous, boxes, limit):
    if not previous:
        return False
    if not boxes:
        return True
    distance = min(np.linalg.norm(center_of(old) - center_of(new)) for old in previous for new in boxes)
    return float(distance) > limit


def offset_boxes(boxes, origin):
    x0, y0 = origin
    return [(box[0] + x0, box[1] + y0, box[2] + x0, box[3] + y0) for box in boxes]


def face_box_allowed(box, shape, border_margin):
    """Keep chin-band and upper-frame faces; drop mid-frame work-surface false positives."""
    height, width = shape[:2]
    cx = (box[0] + box[2]) * 0.5 / max(width - 1, 1)
    cy = (box[1] + box[3]) * 0.5 / max(height - 1, 1)
    if cy >= 1.0 - border_margin:
        return True
    if cy <= 0.35:
        return True
    if cx <= 0.12 or cx >= 0.88:
        return True
    return False


class FaceFinder:
    """Primary detection, plus a second pass when a face moves or drops out."""

    def __init__(self, detect, shape, move_fraction, scale, border_margin=0.12):
        self.detect = detect
        self.move_limit = move_fraction * min(shape[:2])
        self.scale = scale
        self.border_margin = border_margin
        self.shape = shape
        self.previous = []
        self.primary_boxes = 0
        self.secondary_boxes = 0

    def __call__(self, frame):
        found = [box for box in nms_merge(self.detect(frame, "primary"))
                 if face_box_allowed(box, self.shape, self.border_margin)]
        self.primary_boxes += len(found)
        if needs_second_pass(self.previous, found, self.move_limit):
            height, width = frame.shape[:2]
            extra = []
            seeds = self.previous or found
            for box in seeds:
                x1, y1, x2, y2 = expand_box(*box, self.scale * 2, width, height)
                crop = frame[y1:y2 + 1, x1:x2 + 1]
                if crop.size:
                    extra.extend(offset_boxes(self.detect(crop, "review"), (x1, y1)))
            extra = [box for box in extra if face_box_allowed(box, self.shape, self.border_margin)]
            if extra:
                found = nms_merge(found + extra)
                self.secondary_boxes += len(extra)
        self.previous = found
        return found


def point_hits(mask, points):
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    finite = np.isfinite(points).all(axis=1)
    if not finite.any():
        return 0, 0
    height, width = mask.shape
    u = np.rint(points[finite, 0]).astype(int)
    v = np.rint(points[finite, 1]).astype(int)
    inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    hits = int(mask[v[inside], u[inside]].sum()) if inside.any() else 0
    return hits, int(finite.sum())


def encode_blur(source, output, polygons, finder, config, ffmpeg):
    source_info = inspect_video(source)
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open {source}")
    height, width = source_info["height"], source_info["width"]
    fixed = polygon_mask((height, width), polygons)
    hand_points = config.get("hand_pixels")
    covered = total = empty = 0
    review_indexes = []

    def frames():
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame.shape != (height, width, 3):
                raise RuntimeError("Decoded frame size changed")
            yield frame

    encoder = subprocess.Popen(
        [ffmpeg, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
         "-r", source_info["rate"], "-i", "pipe:0", "-an", "-map_metadata", "-1", "-c:v", "libx264",
         "-preset", "fast", "-threads", str(config["threads"]), "-crf", "18", "-pix_fmt", "yuv420p",
         "-movflags", "+faststart", str(output)],
        stdin=subprocess.PIPE)
    tracked = 0
    frame_index = 0
    work = config.get("work_mask")
    try:
        for frame, regions in temporal_frames(frames(), finder, config["track_gap"]):
            tracked += sum(recovered for _, recovered in regions)
            mask = region_mask(frame.shape, polygons, regions, config["scale"], config["track_scale"])
            # Keep the chin polygon; only punch YOLO/track boxes off the hands.
            if hand_points is not None and frame_index < len(hand_points):
                frame_work = hand_work_mask(frame.shape[:2], hand_points[frame_index].reshape(-1, 2))
            elif work is not None:
                frame_work = work
            else:
                frame_work = None
            if frame_work is not None and frame_work.any():
                mask = fixed | (mask & ~fixed & ~frame_work)
            if not mask.any():
                empty += 1
                if len(review_indexes) < 8:
                    review_indexes.append(frame_index)
            if hand_points is not None and frame_index < len(hand_points):
                hits, seen = point_hits(mask, hand_points[frame_index])
                covered += hits
                total += seen
            blurred = blur_masked(frame, mask, config["kernel"])
            encoder.stdin.write(np.ascontiguousarray(blurred).tobytes())
            frame_index += 1
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError("FFmpeg encoding failed")
    finally:
        capture.release()
        if encoder.poll() is None:
            encoder.kill()
            encoder.wait()
        if encoder.stdin and not encoder.stdin.closed:
            encoder.stdin.close()
    if frame_index != source_info["frames"]:
        raise RuntimeError(f"Frame count mismatch: {frame_index} != {source_info['frames']}")
    validated = inspect_video(output)
    if validated != source_info:
        raise RuntimeError(f"Blurred video timing or size changed: {validated} != {source_info}")
    hand_fraction = None if not total else covered / total
    fixed_mask = region_mask((height, width, 3), polygons, [], config["scale"], config["track_scale"])
    work_overlap = None if work is None or not fixed_mask.any() else float((fixed_mask & work).sum() / fixed_mask.sum())
    return dict(
        frames=frame_index, width=width, height=height, fps=source_info["fps"],
        fixed_polygons=polygons, fixed_area_fraction=float(fixed.mean()),
        detected_boxes=finder.primary_boxes, secondary_boxes=finder.secondary_boxes,
        tracked_boxes=tracked, empty_mask_frames=empty, review_frames=review_indexes,
        hand_points_covered=hand_fraction, fixed_work_overlap=work_overlap,
        hands_checked=hand_points is not None)


def save_preview(frame, polygons, path):
    preview = frame.copy()
    height, width = frame.shape[:2]
    drawn = []
    for polygon in polygons:
        drawn.append(np.array([[int(round(x * (width - 1))), int(round(y * (height - 1)))]
                               for x, y in polygon], dtype=np.int32))
    if drawn:
        overlay = preview.copy()
        cv2.fillPoly(overlay, drawn, (0, 0, 255))
        preview = cv2.addWeighted(overlay, 0.45, preview, 0.55, 0)
        cv2.polylines(preview, drawn, True, (0, 0, 255), 2)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), preview)


def analyze_camera(clip, side, config):
    path = video_path(clip, side)
    frames = sample_frames(path, config["sample_frames"])
    points = config.get("hand_pixels")
    work = hand_work_mask(frames[0].shape[:2], None if points is None else points.reshape(-1, 2))
    polygons = propose_polygons(frames, config["border_margin"], config["stable_fraction"],
                                config["minimum_area"], work)
    return polygons, frames[len(frames) // 2], work


def signature(config):
    import hashlib
    kept = {key: config[key] for key in list(MASK_PARAMETERS) + ["weights_sha256", "device"] if key in config}
    kept["regions"] = config.get("regions")
    return hashlib.sha256(json.dumps(kept, sort_keys=True).encode()).hexdigest()


def output_video(config, clip, side, source):
    """In-place replacement, or a copy under --output-dir that leaves the source untouched."""
    output_dir = config.get("output_dir")
    if not output_dir:
        return None
    return Path(output_dir) / clip.name / f"{CAMERAS[side]}.mp4"


def finished_record(record, signed, source_hash, destination):
    if record.get("status") != "complete" or record.get("signature") != signed:
        return False
    if destination is None:
        return source_hash == record.get("output_sha256")
    if record.get("mode") != "copy" or record.get("input_sha256") != source_hash or not destination.is_file():
        return False
    return sha256(destination) == record.get("output_sha256")


def mask_video(clip, side, state, config, detect):
    source = video_path(clip, side)
    import hashlib
    key = hashlib.sha256(str(source).encode()).hexdigest()
    record_path = state / "jobs" / f"{key}.json"
    record = json.loads(record_path.read_text()) if record_path.is_file() else {}
    current = sha256(source)
    signed = signature(config)
    destination = output_video(config, clip, side, source)
    if finished_record(record, signed, current, destination):
        return dict(status="skipped", camera=side, source=str(source),
                    output=str(destination or source))
    projection = load_projection(clip, side)
    hands = config.get("hands")
    camera_config = dict(config)
    if projection is not None and hands is not None:
        camera_config["hand_pixels"] = project_points(hands, projection)
    else:
        camera_config["hand_pixels"] = None
    polygons = camera_config.get("regions", {}).get(side)
    preview_frame = None
    work = None
    if not polygons:
        polygons, preview_frame, work = analyze_camera(clip, side, camera_config)
    if not polygons:
        report = dict(status="review", camera=side, source=str(source),
                      reason="No stable border face region and no configured polygon")
        write_state_json(state / "reports" / f"{clip.name}_{side}.json", report)
        raise RuntimeError(f"{clip.name} {side} has no face polygon. Refusing to leave missed faces unmasked. "
                           f"See {state / 'reports' / (clip.name + '_' + side + '.json')}")
    if preview_frame is None:
        preview_frame = sample_frames(source, 1)[0]
        points = camera_config.get("hand_pixels")
        work = hand_work_mask(preview_frame.shape[:2], None if points is None else points.reshape(-1, 2))
    save_preview(preview_frame, polygons, state / "review" / clip.name / f"{side}_region.jpg")
    camera_config["work_mask"] = work
    if destination is None:
        temporary = source.with_name(f".{source.stem}.gigaai-mask.mp4")
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(f".{destination.stem}.gigaai-mask.mp4")
        save_preview(preview_frame, polygons, destination.with_name(f"{side}_region.jpg"))
    finder = FaceFinder(detect, preview_frame.shape, config["move_fraction"], config["scale"],
                        config["border_margin"])
    try:
        details = encode_blur(source, temporary, polygons, finder, camera_config, config.get("ffmpeg", "ffmpeg"))
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    if details["empty_mask_frames"]:
        temporary.unlink(missing_ok=True)
        details.update(status="review", camera=side, source=str(source))
        write_state_json(state / "reports" / f"{clip.name}_{side}.json", details)
        raise RuntimeError(f"{clip.name} {side} has {details['empty_mask_frames']} frames with no mask")
    output_hash = sha256(temporary)
    published = source if destination is None else destination
    os.replace(temporary, published)
    details.update(status="complete", camera=side, source=str(source), output=str(published),
                   output_sha256=output_hash, replaced=destination is None)
    # Job record first: a missing report must not force a second in-place blur.
    write_state_json(record_path, dict(source=str(source), status="complete", signature=signed,
                                       mode="replace" if destination is None else "copy",
                                       input_sha256=current, output_sha256=output_hash, output=str(published)))
    write_state_json(state / "reports" / f"{clip.name}_{side}.json", details)
    return details


def load_detector(config):
    from ultralytics import YOLO
    import torch
    threads = int(config["threads"])
    cv2.setNumThreads(threads)
    torch.set_num_threads(threads)
    device = choose_device(config["device"])
    model = YOLO(config["face_weights"])

    def detect(frame, which):
        conf = config["conf"] if which == "primary" else config["review_conf"]
        result = model(frame, device=device, conf=conf, imgsz=config["imgsz"], verbose=False)[0]
        if result.boxes is None or len(result.boxes) == 0:
            return []
        return [tuple(map(int, item)) for item in result.boxes.xyxy.cpu().numpy()]

    return detect


def mask_clip(clip, state, config, detect=None):
    clip = Path(clip)
    state = Path(state)
    for name in ("jobs", "reports", "review"):
        (state / name).mkdir(parents=True, exist_ok=True)
    prepared = dict(MASK_PARAMETERS)
    prepared.update(config)
    prepared.setdefault("regions", {})
    if isinstance(prepared["regions"], (str, Path)):
        prepared["regions"] = json.loads(Path(prepared["regions"]).read_text(encoding="utf-8"))
    prepared["regions"] = {side: normalized_polygons(prepared["regions"].get(side, [])) for side in CAMERAS}
    prepared["hands"] = load_hand_points(clip)
    prepared["hand_pixels"] = None
    if detect is None:
        detect = load_detector(prepared)
    results = []
    for side in CAMERAS:
        if not video_path(clip, side).is_file():
            raise RuntimeError(f"Missing rectified video: {video_path(clip, side)}")
        results.append(mask_video(clip, side, state, prepared, detect))
    write_state_json(state / "reports" / f"{clip.name}.json", dict(clip=str(clip), cameras=results))
    return [item["status"] if item["status"] == "skipped" else "completed" for item in results]


def discover_clip(clip, state, config):
    prepared = dict(MASK_PARAMETERS)
    prepared.update(config)
    prepared["hands"] = load_hand_points(clip)
    (state / "reports").mkdir(parents=True, exist_ok=True)
    found = {}
    for side in CAMERAS:
        projection = load_projection(clip, side)
        hands = prepared["hands"]
        if projection is not None and hands is not None:
            prepared["hand_pixels"] = project_points(hands, projection)
        else:
            prepared["hand_pixels"] = None
        polygons, frame, _ = analyze_camera(clip, side, prepared)
        found[side] = polygons
        save_preview(frame, polygons, state / "review" / clip.name / f"{side}_region.jpg")
        if not polygons:
            print(f"review {clip.name} {side}: no stable border region", flush=True)
        else:
            print(f"region {clip.name} {side}: {json.dumps(polygons)}", flush=True)
    write_state_json(state / "reports" / f"{clip.name}_regions.json", found)
    return found


def configured_clips(args):
    clips = [path.expanduser().resolve() for path in args.clip]
    if args.root is not None:
        from humancoin_datasets.video_privacy_blur.gigaai_inplace import discover
        root = args.root.expanduser().resolve()
        videos, errors = discover(root, args.start, args.end)
        if errors:
            raise SystemExit("Discovery failed: " + "; ".join(errors))
        for video in videos:
            if video.parents[2].name != "videos":
                raise RuntimeError(f"Unexpected video layout: {video}")
            clip = video.parents[3]
            if clip not in clips:
                clips.append(clip)
    if not clips:
        raise SystemExit("Pass --clip or --root")
    return clips


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", type=Path, action="append", default=[])
    parser.add_argument("--root", type=Path)
    parser.add_argument("--start", type=int, default=1)
    parser.add_argument("--end", type=int, default=1)
    parser.add_argument("--regions", type=Path, help="JSON: left and right lists of normalized polygons")
    parser.add_argument("--state-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--weights", type=Path, default=Path(__file__).resolve().parents[2] / "conf/models/yolov8n-face.pt")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffprobe", default="ffprobe")
    parser.add_argument("--output-dir", type=Path,
                        help="Write blurred videos here and leave the originals in place")
    parser.add_argument("--discover-only", action="store_true",
                        help="Write proposed polygons and a still preview, without encoding video")
    args = parser.parse_args(argv)
    state = args.state_dir.expanduser().resolve()
    clips = configured_clips(args)
    if any(state == clip or clip in state.parents or state in clip.parents for clip in clips):
        parser.error("State directory must stay outside the clips")
    if args.discover_only and args.output_dir is not None:
        parser.error("Use --output-dir without --discover-only to save blurred videos")
    config = dict(device=args.device, threads=args.threads, ffmpeg=args.ffmpeg, ffprobe=args.ffprobe, regions={})
    if args.output_dir is not None:
        output_dir = args.output_dir.expanduser().resolve()
        if any(output_dir == clip or clip in output_dir.parents or output_dir in clip.parents for clip in clips):
            parser.error("Output directory must stay outside the clips")
        config["output_dir"] = str(output_dir)
    if args.regions is not None:
        config["regions"] = json.loads(args.regions.expanduser().read_text(encoding="utf-8"))
    state.mkdir(parents=True, exist_ok=True)
    for name in ("jobs", "reports", "review"):
        (state / name).mkdir(parents=True, exist_ok=True)
    if args.discover_only:
        for clip in clips:
            discover_clip(clip, state, config)
        return 0
    weights = args.weights.expanduser().resolve()
    if not weights.is_file():
        parser.error(f"Face weights not found: {weights}")
    config.update(face_weights=str(weights), weights_sha256=sha256(weights))
    with directory_lock(state / "lock") as lock_fd:
        del lock_fd
        for clip in clips:
            print(json.dumps({"clip": str(clip), "videos": mask_clip(clip, state, config)}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
