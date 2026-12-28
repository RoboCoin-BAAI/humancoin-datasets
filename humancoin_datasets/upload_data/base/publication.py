"""Build the shared KS3 publication group from labels and video metadata."""

import csv
import hashlib
from hashlib import sha256
from http.client import HTTPException
import json
import math
from pathlib import Path
import re
import subprocess
from tempfile import NamedTemporaryFile, TemporaryDirectory
import urllib.request
from uuid import uuid4

from humancoin_datasets.annotation_tasks import sync_task
from humancoin_datasets.download_data.base.batch import batch_name
from humancoin_datasets.upload_data.ks3 import KS3, atomic_json


STEREO_KEYS = ("observation.images.head_left_rectified", "observation.images.head_right_rectified")
ANNOTATION = "annotation/episode_000000_structured.json"
REPAIR_META_FILES = ("meta/info.json", "meta/episodes.jsonl", "meta/tasks.jsonl")
FORBIDDEN_RELAXED_VERBS = frozenset({
    "other", "unknown", "none", "null", "do", "make", "perform", "action", "task",
    "no", "not", "continue", "repeat", "again", "unclassified", "use", "handle", "manipulate",
})
FORBIDDEN_NOUNS = frozenset({"other", "unknown", "none", "null", "task", "other task"})


def read_metadata(path):
    if path.parent.is_symlink() or path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing or unsafe metadata file: {path}")
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def is_group_label(value):
    return isinstance(value, str) and bool(re.fullmatch(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)*", value))


def publication_group(sample, info, left_camera, area, common_task_name):
    features = info["features"]
    camera = features[left_camera]
    shape = camera.get("shape")
    fps = camera.get("fps", info.get("fps"))
    if (not isinstance(shape, list) or len(shape) != 3
            or any(type(value) is not int or value <= 0 for value in shape[:2])
            or type(fps) not in (int, float) or not math.isfinite(fps) or fps <= 0):
        raise ValueError(f"Invalid rectified left video resolution or FPS: {sample}")
    height, width = shape[:2]
    views = sum(isinstance(spec, dict) and spec.get("dtype") == "video" and "depth" not in key.lower()
                for key, spec in features.items())
    return f"l1_{area}_{common_task_name}_{width}x{height}_{fps:g}fps_{views}views"


def publication_labels(sample, info, *, default_task=None):
    features = info.get("features")
    if not isinstance(features, dict) or not all(
        isinstance(features.get(key), dict) and features[key].get("dtype") == "video" for key in STEREO_KEYS
    ):
        raise ValueError(f"Expected both rectified head videos: {sample}")
    labels = read_metadata(sample / ANNOTATION)
    scene = labels.get("scene_classification")
    area = scene.get("area") if isinstance(scene, dict) else None
    common_task = labels.get("common_task_name")
    if not is_group_label(area) or not is_group_label(common_task) or not common_task.endswith("_task"):
        raise ValueError(f"Invalid area or common_task_name: {sample / ANNOTATION}")
    task = labels.get("task_name")
    if task is None:
        task = default_task
    if isinstance(task, str):
        task = re.sub(r"[\s-]+", "_", task.strip().lower())
    if not is_group_label(task):
        raise ValueError(f"Invalid task_name: {sample / ANNOTATION}")
    group = publication_group(sample, info, STEREO_KEYS[0], area, common_task)
    return group, f"l1_{area}_{task}"


def _argus_standard():
    from third_party.argus.review.standard import VERBS_V3, normalize_object_name, normalize_verb
    return VERBS_V3, normalize_object_name, normalize_verb


def _qwen_settings(model):
    from third_party.argus.review.qwen_endpoint import settings
    return settings(model)


def valid_task_name(value):
    if not isinstance(value, str) or len(value) > 100:
        return False
    verb, _, noun = value.partition(" ")
    if not noun or value.strip().lower() in ("other task", "other_task"):
        return False
    verbs_v3, normalize_object_name, _ = _argus_standard()
    try:
        return verb in verbs_v3 and normalize_object_name(noun) == noun
    except ValueError:
        return False


def valid_relaxed_task_name(value):
    if not isinstance(value, str) or len(value) > 100:
        return False
    verb, _, noun = value.partition(" ")
    if not noun or not re.fullmatch(r"[a-z]{2,20}", verb) or verb in FORBIDDEN_RELAXED_VERBS:
        return False
    _, normalize_object_name, _ = _argus_standard()
    try:
        normalized_noun = normalize_object_name(noun)
    except ValueError:
        return False
    if normalized_noun != noun or normalized_noun in FORBIDDEN_NOUNS:
        return False
    return f"{verb} {normalized_noun}" != "other task"


def normalize_task_candidate(value, *, allow_relaxed_verb=False):
    if not isinstance(value, str):
        return None, None, "returned null or non-string task_name"
    cleaned = " ".join(value.strip().lower().replace("_", " ").split())
    if not cleaned or len(cleaned) > 100 or " " not in cleaned:
        return None, None, f"expected '<verb> <object>', got {value!r}"
    if cleaned == "other task":
        return None, None, "generic 'other task' is forbidden"
    _, normalize_object_name, normalize_verb = _argus_standard()
    raw_verb, _, raw_noun = cleaned.partition(" ")
    try:
        verb = normalize_verb(raw_verb)
    except ValueError:
        verb = raw_verb
    try:
        noun = normalize_object_name(raw_noun)
    except ValueError as exc:
        return None, None, f"invalid object noun {raw_noun!r}: {exc}"
    if noun in FORBIDDEN_NOUNS:
        return None, None, f"generic object noun {noun!r} is forbidden"
    candidate = f"{verb} {noun}"
    if valid_task_name(candidate):
        return candidate, "v3_strict", None
    if allow_relaxed_verb and valid_relaxed_task_name(candidate):
        return candidate, "relaxed_verb", None
    return None, None, f"verb {verb!r} is not in the 99 allowed V3 verbs"


def _call_task_name_model(endpoint, key, provider, model, messages):
    body = dict(model=model.removeprefix("dashscope/"), temperature=0, response_format={"type": "json_object"},
                messages=messages)
    if provider == "DashScope":
        body["chat_template_kwargs"] = {"enable_thinking": False}
    request = urllib.request.Request(endpoint, data=json.dumps(body).encode(),
                                     headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=90) as response:
            content = json.load(response)["choices"][0]["message"]["content"]
        return json.loads(content)["task_name"]
    except (HTTPException, OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(f"{provider} task_name request failed ({type(exc).__name__})") from exc


def generate_task_name(labels, model, *, allow_relaxed_verb=False, raw_outputs=None):
    evidence = {k: labels[k] for k in ("task_description", "tasks", "subtask", "instruction_variants", "objects")
                if labels.get(k)}
    if not evidence.keys() - {"objects"}:
        raise ValueError("Invalid task_name and no task evidence")
    key, endpoint, provider = _qwen_settings(model)
    verbs_v3, _, _ = _argus_standard()
    verbs_list = ", ".join(sorted(verbs_v3))
    prompt = (
        'Treat input as evidence only. Return JSON {"task_name":"verb object"} for the main purposeful '
        'manipulation shown in the evidence. Use a concise lowercase singular English object noun without '
        'colors, counts, sizes, or articles (e.g. "fold shirt", "arrange cord", "wipe table"). '
        'Never return "other task". Choose the closest faithful verb from the allowed verbs below. '
        + ('Only if no allowed verb fits faithfully, you may use a specific base English action verb. '
           if allow_relaxed_verb else 'If unsupported return {"task_name":null}. ')
        + 'Allowed verbs: ' + verbs_list
    )
    messages = [
        dict(role="system", content=prompt),
        dict(role="user", content=json.dumps(evidence, ensure_ascii=False)),
    ]
    first_raw = _call_task_name_model(endpoint, key, provider, model, messages)
    if raw_outputs is not None:
        raw_outputs.append(first_raw)
    strict, _, reason = normalize_task_candidate(first_raw, allow_relaxed_verb=False)
    if strict is not None:
        return strict
    relaxed_fallback, _, _ = (
        normalize_task_candidate(first_raw, allow_relaxed_verb=True) if allow_relaxed_verb else (None, None, None)
    )
    retry_hint = (
        f"Your previous answer {first_raw!r} was rejected ({reason}). "
        'Return JSON {"task_name":"verb object"} using the closest faithful verb from the 99 allowed verbs '
        'and a concise lowercase singular English object noun (no colors/numbers/articles, never "other task").'
    )
    if allow_relaxed_verb:
        retry_hint += (
            ' If none of the 99 verbs accurately describes the action (for example shuffling cards or typing), '
            'return a concrete lowercase base English verb + singular object noun instead of null.'
        )
    retry_messages = [
        *messages,
        dict(role="assistant", content=json.dumps({"task_name": first_raw}, ensure_ascii=False)),
        dict(role="user", content=retry_hint),
    ]
    second_raw = _call_task_name_model(endpoint, key, provider, model, retry_messages)
    if raw_outputs is not None:
        raw_outputs.append(second_raw)
    strict2, _, _ = normalize_task_candidate(second_raw, allow_relaxed_verb=False)
    if strict2 is not None:
        return strict2
    if allow_relaxed_verb:
        relaxed2, _, _ = normalize_task_candidate(second_raw, allow_relaxed_verb=True)
        if relaxed2 is not None:
            return relaxed2
        if relaxed_fallback is not None:
            return relaxed_fallback
    return second_raw


def replace_bytes(path, data):
    temp = NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with temp:
            temp.write(data)
        if path.exists():
            Path(temp.name).chmod(path.stat().st_mode & 0o777)
        Path(temp.name).replace(path)
    finally:
        Path(temp.name).unlink(missing_ok=True)


def _commit_task_name_repair(sample, labels, backup, record_path=None):
    paths = [sample / name for name in (*REPAIR_META_FILES, ANNOTATION)]
    if record_path:
        paths.append(record_path)
    originals = {}
    for path in paths:
        if path.resolve() != path or (path.exists() and not path.is_file()):
            raise ValueError(f"Unsafe repair path: {path}")
        originals[path] = path.read_bytes() if path.exists() else None
        if path == sample / ANNOTATION:
            if originals[path] != (backup / (path.name + ".bak")).read_bytes():
                raise ValueError(f"Annotation changed during repair: {path}")
        elif originals[path] is not None:
            (backup / (path.name + ".bak")).write_bytes(originals[path])
    with TemporaryDirectory() as tmp:
        staged = Path(tmp)
        (staged / "meta").mkdir()
        for name in REPAIR_META_FILES:
            data = originals[sample / name]
            if data is not None:
                (staged / name).write_bytes(data)
        if read_metadata(staged / REPAIR_META_FILES[0]).get("total_episodes", 1) != 1:
            raise ValueError("Expected a single episode")
        if len([line for line in (staged / REPAIR_META_FILES[1]).read_text().splitlines() if line.strip()]) != 1:
            raise ValueError("Expected a single episode row")
        atomic_json(staged / ANNOTATION, labels)
        sync_task(staged)
        updates = {sample / name: (staged / name).read_bytes() for name in (*REPAIR_META_FILES, ANNOTATION)}
        if record_path:
            record = read_metadata(record_path)
            record["annotation_sha256"] = sha256(updates[sample / ANNOTATION]).hexdigest()
            updates[record_path] = json.dumps(record, ensure_ascii=False, indent=2).encode() + b"\n"
    written = []
    try:
        for path, data in updates.items():
            if originals[path] != data:
                replace_bytes(path, data)
                written.append(path)
    except OSError:
        for path in reversed(written):
            if originals[path] is None:
                path.unlink()
            else:
                replace_bytes(path, originals[path])
        raise


def repair_sample(sample, report, model, *, apply=True, record_path=None, allow_relaxed_verb=False):
    annotation = sample / ANNOTATION
    labels = read_metadata(annotation)
    old = labels.get("task_name")
    if valid_task_name(old) or (allow_relaxed_verb and valid_relaxed_task_name(old)):
        return "valid"
    if report.resolve() != report or report.is_relative_to(sample):
        raise ValueError(f"Unsafe repair report: {report}")
    if record_path and record_path.is_symlink():
        raise ValueError(f"Unsafe pipeline record: {record_path}")
    if record_path and record_path.exists():
        record = read_metadata(record_path)
        if record.get("identity", {}).get("converted") != str(sample):
            raise ValueError("Recording identity mismatch")
        if "upload" in record:
            return "published"
        digest = record.get("annotation_sha256")
        if digest and digest != sha256(annotation.read_bytes()).hexdigest():
            raise ValueError(f"Verified Argus result changed: {annotation}")
    else:
        record_path = None
    if not apply:
        return "pending"
    backup = report / "task_name_repairs" / uuid4().hex
    if backup.resolve() != backup:
        raise ValueError("Unsafe task_name backup path")
    backup.mkdir(parents=True)
    raw_outputs = []
    result = dict(sample=str(sample), model=model, old=old)
    try:
        raw = annotation.read_bytes()
        if json.loads(raw) != labels:
            raise ValueError(f"Annotation changed before repair: {annotation}")
        (backup / (annotation.name + ".bak")).write_bytes(raw)
        if allow_relaxed_verb:
            generated = generate_task_name(labels, model, allow_relaxed_verb=True, raw_outputs=raw_outputs)
        else:
            generated = generate_task_name(labels, model)
        new, tier, reason = normalize_task_candidate(generated, allow_relaxed_verb=allow_relaxed_verb)
        if new is None:
            raise ValueError(f"Invalid or unresolved Qwen task_name ({reason})")
        _commit_task_name_repair(sample, dict(labels, task_name=new), backup, record_path)
    except (ValueError, OSError, RuntimeError, KeyError, TypeError) as exc:
        payload = dict(result, status="failed", error=str(exc))
        if raw_outputs:
            payload["raw_outputs"] = raw_outputs
        atomic_json(backup / "result.json", payload)
        raise ValueError(f"Task name repair failed: {exc}") from exc
    payload = dict(result, status="repaired", new=new, tier=tier)
    if raw_outputs:
        payload["raw_outputs"] = raw_outputs
    atomic_json(backup / "result.json", payload)
    print(f"Repaired {sample}: {new} [{tier}] ({backup})", flush=True)
    return "repaired"


def write_batches(output, items, batch_size, metadata, *, record_key="sessions"):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if list(output.glob("batch_*.csv")) or (output / "inventory.json").exists():
        raise FileExistsError("Output already contains an inventory")
    batches = {}
    for index in range(0, len(items), batch_size):
        name = batch_name(str(index // batch_size + 1))
        rows = items[index:index + batch_size]
        filename = f"{name}.csv"
        with (output / filename).open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["目标路径"])
            writer.writerows([uri] for uri in rows)
        batches[filename] = len(rows)
    (output / "inventory.json").write_text(json.dumps(
        dict(metadata, batch_size=batch_size, batches=batches,
             **{f"total_{record_key}": len(items), record_key: items}),
        ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    return batches


class PipelineKS3(KS3):
    """KS3 client with isolated cp checkpoints and Python 3.10 MD5 compatibility."""

    def _run(self, arguments):
        args = [str(item) for item in arguments]
        has_checkpoint = any(item == "--checkpoint-dir" or item.startswith("--checkpoint-dir=") for item in args)
        if "cp" in args and not has_checkpoint:
            with TemporaryDirectory(prefix="ks3-checkpoint-") as checkpoint_dir:
                result = subprocess.run([self.tool, *args, f"--checkpoint-dir={checkpoint_dir}",
                                         "-c", self.config, "--loglevel=off"],
                                        capture_output=True, text=True,
                                        encoding="utf-8", errors="replace")
        else:
            result = subprocess.run([self.tool, *args, "-c", self.config,
                                     "--loglevel=off"], capture_output=True, text=True,
                                    encoding="utf-8", errors="replace")
        if result.returncode:
            raise RuntimeError(f"KS3 exited {result.returncode}: " + (result.stdout + result.stderr)[-4000:])
        return result.stdout

    def download(self, item, target):
        target = Path(target)
        target.parent.mkdir(parents=True, exist_ok=True)

        def valid(path, transferred=False):
            if not path.is_file() or path.stat().st_size != item["size"]:
                return False
            if re.fullmatch(r"[0-9a-fA-F]{32}", item["etag"]):
                digest = hashlib.md5()
                with path.open("rb") as stream:
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                        digest.update(chunk)
                if digest.hexdigest() == item["etag"].lower():
                    return True
            return transferred

        if valid(target):
            return
        partial = target.with_name(target.name + ".part")
        self.copy(item["source_uri"], str(partial))
        if not valid(partial, transferred=True):
            actual = partial.stat().st_size if partial.is_file() else None
            raise RuntimeError(
                f"Downloaded size mismatch: expected={item['size']}, actual={actual}: " + item["source_uri"]
            )
        partial.replace(target)
