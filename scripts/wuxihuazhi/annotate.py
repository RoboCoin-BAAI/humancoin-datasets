"""Annotate one wuxihuazhi video without changing the shared Argus scripts.

Long recordings are labelled in pieces and stitched. The stitched run_final
keeps internal keys such as source_piece and part for board tracing. Standard 3
structured extraction rejects those extra fields, so this wrapper labels with
Argus, projects the prepared draft onto the schema, then runs the shared
structured model call. Existing run_final labels are reused when structured
extraction previously failed.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

REPO = Path(__file__).resolve().parents[2]
ARGUS = REPO / "third_party" / "argus"
SCHEMA_PATH = ARGUS / "review" / "schemas" / "episode_structured.standard.schema.json"
SUBTASK_FIELDS = {
    "start_s", "end_s", "arm", "action", "object", "destination",
    "spatial_relation", "contribution", "progress", "hands_visible",
    "hands_wearing", "text",
}

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(ARGUS))


def _standard_schema():
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def _resolve_schema(schema, root):
    seen = set()
    while isinstance(schema, dict) and "$ref" in schema:
        ref = schema["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/$defs/") or ref in seen:
            return {}
        seen.add(ref)
        schema = (root.get("$defs") or {}).get(ref.rsplit("/", 1)[-1])
    return schema if isinstance(schema, dict) else {}


def project_standard(value, schema=None, root=None):
    """Keep only fields allowed by the standard 3 schema."""
    root = root or _standard_schema()
    schema = _resolve_schema(schema if schema is not None else root, root)
    if isinstance(value, dict):
        properties = schema.get("properties")
        if schema.get("additionalProperties") is False and isinstance(properties, dict):
            return {key: project_standard(item, properties[key], root)
                    for key, item in value.items() if key in properties}
        if isinstance(properties, dict):
            return {key: (project_standard(item, properties[key], root)
                          if key in properties else copy.deepcopy(item))
                    for key, item in value.items()}
        return copy.deepcopy(value)
    if isinstance(value, list) and "items" in schema:
        return [project_standard(item, schema["items"], root) for item in value]
    return copy.deepcopy(value) if isinstance(value, (dict, list)) else value


def prepare_structured_input(source):
    """Read a run_final label file and drop stitch metadata before draft validation."""
    from review.annotation_input import prepare
    from review.structured_draft import normalize_record

    prepared = prepare(Path(source))
    prepared["subtask"] = [normalize_record(row, SUBTASK_FIELDS) for row in prepared["subtask"]]
    return project_standard(prepared)


def reusable_labels(job):
    """True when stitched video labels exist, even if structured extraction failed."""
    output = Path(job) / "run_final" / "out"
    sources = sorted(output.glob("episode_*.json"))
    if not sources:
        return False
    for source in sources:
        try:
            data = json.loads(source.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        labels = data.get("labels")
        if data.get("parse_ok") is not True or not isinstance(labels, dict):
            return False
        if not isinstance(labels.get("timeline"), list):
            return False
    return True


def label_command(item):
    command = list(item["command"])
    if "--no-structured" not in command:
        command.append("--no-structured")
    return command


def run_labeling(item, stream=None):
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ARGUS), env.get("PYTHONPATH"))))
    result = subprocess.run(label_command(item), cwd=ARGUS, check=False, env=env,
                            stdout=stream, stderr=subprocess.STDOUT if stream else None)
    if result.returncode:
        raise RuntimeError(f"Video annotation failed with exit {result.returncode}; work retained at {item['job']}")
    if not reusable_labels(item["job"]):
        raise RuntimeError(f"Video annotation produced no reusable run_final labels: {item['job']}")


def extract_structured(job, video, model, timeout=120):
    """Run structured extraction after projecting stitch metadata out of the draft."""
    from functools import partial
    from review import annotation_input as extraction
    from review import capture_context
    from review import standard as extractor
    from review.qwen_endpoint import settings
    from review.structured import finish_claim
    from review.structured_draft import build

    job = Path(job)
    video = Path(video)
    capture_snapshot = capture_context.snapshot_for_video(video) if video.is_file() else None

    def verify_capture():
        if capture_snapshot is not None and capture_context.snapshot_for_video(video) != capture_snapshot:
            raise RuntimeError("Capture configuration changed during structured extraction; no result was written")

    verify_capture()
    key, endpoint, _provider = settings(model)
    processor = extractor.signature(3)
    sources = sorted((job / "run_final" / "out").glob("episode_*.json"))
    if not sources:
        raise ValueError("No completed episode output is available for structured extraction")
    pending, outputs = [], []
    for source in sources:
        prepared = build(prepare_structured_input(source))
        output = job / f"{source.stem}_structured.json"
        claim = job / f".{source.stem}_structured.claim.json"
        identity = {"source_sha256": prepared["source"]["sha256"], "model": model,
                    "processor_sha256": processor, "annotation_standard": 3}
        if capture_snapshot is not None:
            identity["capture_config"] = capture_snapshot["identity"]
        if output.exists():
            raw = output.read_bytes()
            data = json.loads(raw.decode("utf-8"))
            meta = json.loads(claim.read_text(encoding="utf-8"))
            if (not isinstance(data, dict) or "extraction" in data or not isinstance(meta, dict)
                    or meta.get("status") != "complete"
                    or meta.get("output_sha256") != hashlib.sha256(raw).hexdigest()
                    or any(meta.get(name) != value for name, value in identity.items())):
                raise FileExistsError(f"Existing structured result has a different or unverifiable identity: {output}")
            print(f"== structured result reused: {output}", flush=True)
        else:
            if claim.exists():
                raise RuntimeError(f"An earlier structured call may have been billed: {claim}; "
                                   "inspect its outcome before explicitly retrying")
            pending.append((prepared, output, claim, identity))
        outputs.append(output)
    for prepared, output, claim, identity in pending:
        verify_capture()
        local, missing = extractor.completion_plan(prepared)
        finish_claim(job / f"{output.stem}_draft.json", prepared)
        print("== structured preparation: model={model}, "
              "pending_actions={actions}, pending_objects={objects}, "
              "pending_scene={scene}, timeout_s={timeout}".format(
                  model=model, actions=len(missing["timeline"]), objects=len(missing["objects"]),
                  scene=local["scene"] is None, timeout=timeout), flush=True)
        with claim.open("x", encoding="utf-8") as stream:
            json.dump({**identity, "status": "dispatching"}, stream, ensure_ascii=False)
            stream.flush()
            os.fsync(stream.fileno())
        print(f"== structured extraction: {output.name}", flush=True)
        receipt = {}
        try:
            verify_capture()
        except Exception:
            claim.unlink()
            raise
        try:
            result = extractor.call_qwen(
                prepared, model, endpoint, key, timeout, receipt=receipt,
                result_validator=partial(extractor.validate_final, standard=3),
                on_attempt=lambda history: finish_claim(claim, {**identity, "status": "dispatching",
                                                                "structured_attempts": history}),
                video=video)
        except Exception as error:
            from review.cny_budget import BudgetExceeded
            if isinstance(error, BudgetExceeded):
                claim.unlink()
            raise
        verify_capture()
        if capture_snapshot is not None:
            result["capture_context"] = capture_snapshot["context"]
        extraction.write_new(output, result)
        finish_claim(claim, {**identity, "status": "complete",
                             "output_sha256": hashlib.sha256(output.read_bytes()).hexdigest(), **receipt})
    return outputs


def publish(item, structured):
    from review.base.run import sync_dataset_task, validate
    from review.structured import finish_claim

    output = Path(item["output"])
    data = json.loads(Path(structured).read_text(encoding="utf-8"))
    validate(data, standard=3)
    output.parent.mkdir(parents=True, exist_ok=True)
    finish_claim(output, data)
    if json.loads(output.read_text(encoding="utf-8")) != data:
        raise ValueError("Published output verification failed; work retained")
    sync_dataset_task(item)


def execute(item, *, retry_once=False, model="qwen3.7-plus"):
    from review.base.run import validate
    from review.overwrite import job_lock

    output, job = Path(item["output"]), Path(item["job"])
    expected = (Path(tempfile.gettempdir()) / "argus-base").resolve()
    if job.is_symlink() or job.resolve().parent != expected:
        raise ValueError("Unsafe managed work directory")
    if output.is_symlink():
        raise ValueError("Output must not be a symlink")

    def attempt():
        if output.exists():
            validate(json.loads(output.read_text(encoding="utf-8")), standard=3)
            from review.base.run import sync_dataset_task
            sync_dataset_task(item)
            return dict(status="done", output=str(output), reused=True)
        if reusable_labels(job):
            print(f"== reusing video labels in {job / 'run_final' / 'out'}", flush=True)
        else:
            run_labeling(item)
        outputs = extract_structured(job, item["video"], model)
        if len(outputs) != 1:
            raise ValueError(f"Expected one structured result; work retained at {job}")
        publish(item, outputs[0])
        if not item["keep_work"]:
            if job.is_symlink() or job.resolve().parent != expected:
                raise ValueError("Unsafe cleanup target")
            shutil.rmtree(job)
        return dict(status="done", output=str(output), work_deleted=not item["keep_work"])

    with job_lock(job.with_name(job.name + ".adapter")):
        try:
            return attempt()
        except Exception as error:
            if not retry_once:
                raise
            print(f"Wuxihuazhi annotation failed: {error}; retrying once with existing video labels when available.",
                  file=sys.stderr, flush=True)
            return attempt()


def main(argv=None):
    from review.base.run import plan

    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--data", type=Path, required=True, help="One local video")
    parser.add_argument("--output", type=Path, required=True, help="Final structured JSON path")
    parser.add_argument("--keep-work", action="store_true")
    parser.add_argument("--retry-once", action="store_true",
                        help="Retry a failed annotation once, reusing run_final labels when they exist")
    parser.add_argument("--model", default="qwen3.7-plus")
    parser.add_argument("--sample-fps", type=float, default=1)
    args, extra = parser.parse_known_args(argv)
    extra = [value for value in extra if value.split("=", 1)[0] not in {"--model", "--sample-fps"}]
    extra += ["--model", args.model, "--sample-fps", format(args.sample_fps, "g")]
    try:
        item = plan(args.data, args.output, extra, args.keep_work)
        result = execute(item, retry_once=args.retry_once, model=args.model)
    except Exception as exc:
        print(json.dumps(dict(status="failed", error=str(exc))), flush=True)
        return 1
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return int(result.get("status") == "failed")


if __name__ == "__main__":
    raise SystemExit(main())
