"""Build a local draft and accept independently validated model refinements."""

import copy
import re


def normalize_record(record, fields):
    """Repair punctuation around known keys without dropping unknown fields."""
    result = copy.deepcopy(record)
    for key in list(result):
        clean = key.strip(" \t\r\n\"'“”‘’,，:：")
        if clean != key and clean in fields:
            value = result.pop(key)
            if clean in result and result[clean] != value:
                raise ValueError(f"Conflicting values for normalized field {clean}")
            result[clean] = value
    return result


def build(prepared):
    from review.standard import normalize_verb, validate_final, typed_attributes
    from review.annotation_input import action_text

    result = copy.deepcopy(prepared)
    result.setdefault("task_name", None)
    result.setdefault("common_task_name", "other_task")
    result.setdefault("scene_classification", dict(
        category="other", area="other", original_description=prepared.get("scene")))
    objects = []
    for original in prepared.get("objects", []):
        original = copy.deepcopy(original)
        if isinstance(original.get("attributes"), str):
            original["attributes"] = [original["attributes"]]
        if original.get("attributes") is None:
            original["attributes"] = []
        if isinstance(original.get("attributes"), dict):
            obj = original
        else:
            raw = original.get("attributes", [])
            obj = typed_attributes(original, [
                dict(index=i, kind="unknown", value=None) for i in range(len(raw))])
        obj.setdefault("raw_name", original.get("name", ""))
        obj.setdefault("location", None)
        objects.append(obj)
    result["objects"] = objects
    rows = []
    for original in prepared["subtask"]:
        row = normalize_record(original, {
            "start_s", "end_s", "arm", "action", "object", "destination",
            "spatial_relation", "contribution", "progress", "hands_visible",
            "hands_wearing", "text",
        })
        for name in ("object", "destination", "spatial_relation"):
            value = row.get(name)
            if isinstance(value, list) and all(isinstance(item, str) for item in value):
                row[name] = "; ".join(value) if value else None
        text = row.get("text") or action_text(row.get("action"), row.get("object"))
        row["text"] = text
        labels = row.get("action")
        if not isinstance(labels, list):
            labels = []
        normalized = []
        for label in labels:
            try:
                normalized.append(normalize_verb(label))
            except (ValueError, TypeError):
                continue
        row["action"] = list(dict.fromkeys(normalized))
        for name in ("arm", "object", "destination", "spatial_relation", "contribution",
                     "progress", "hands_visible", "hands_wearing"):
            row.setdefault(name, None)
        if row["arm"] not in ("left", "right", "both", None):
            row["arm"] = None
        if row["contribution"] not in ("advancing", "wasteful", "idle", None):
            row["contribution"] = None
        progress = row["progress"]
        if progress is not None and (type(progress) not in (int, float) or not 0 <= progress <= 1):
            row["progress"] = None
        if isinstance(row["hands_visible"], str):
            row["hands_visible"] = {"yes": True, "true": True,
                                    "no": False, "false": False}.get(row["hands_visible"].lower())
        if row["hands_visible"] is not None and type(row["hands_visible"]) is not bool:
            row["hands_visible"] = None
        for name in ("start_s", "end_s"):
            try:
                row[name] = float(row[name])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"Segment {len(rows)} has no valid {name}") from error
        if not 0 <= row["start_s"] < row["end_s"]:
            raise ValueError(f"Segment {len(rows)} has an invalid time interval")
        rows.append(row)
    result["subtask"] = rows
    for event in result.get("key_events", []):
        value = event.get("outcome")
        if isinstance(value, str):
            clean = value.strip(" \t\r\n\"'“”‘’,，:：").lower()
            if clean in ("success", "failure", "unclear"):
                event["outcome"] = clean
    result["actions"] = dict(vocabulary=list(dict.fromkeys(
        verb for row in rows for verb in row["action"])))
    validate_final(result)
    return result


def refine(draft, response):
    """Apply each valid field independently, retaining the draft for invalid fields."""
    from review.standard import assemble

    baseline = dict(
        scene={key: draft["scene_classification"][key] for key in ("category", "area")},
        objects=[dict(index=i, name=obj["name"]) for i, obj in enumerate(draft["objects"])],
        actions=[dict(index=i, labels=row["action"]) for i, row in enumerate(draft["subtask"])],
        task=(dict(zip(("verb", "object_name"), draft["task_name"].split(" ", 1)))
              if draft.get("task_name") else None),
        common_task_name=draft.get("common_task_name", "other_task"))
    issues = []
    if not isinstance(response, dict):
        return copy.deepcopy(draft), ["Model response is not an object"]
    accepted = copy.deepcopy(baseline)
    for key in ("scene", "objects", "actions", "task", "common_task_name"):
        if key not in response:
            issues.append(f"Missing model field: {key}")
            continue
        if key in ("objects", "actions") and isinstance(response[key], list):
            # Validate one supplied index at a time so a malformed row cannot drop other rows.
            used = set()
            for item in response[key]:
                index = item.get("index") if isinstance(item, dict) else None
                if type(index) is not int or not 0 <= index < len(accepted[key]) or index in used:
                    issues.append(f"Invalid or duplicate {key} index")
                    continue
                used.add(index)
                candidate = copy.deepcopy(accepted)
                candidate[key][index] = item
                try:
                    assemble(draft, candidate)
                    accepted = candidate
                except (ValueError, TypeError, KeyError) as error:
                    issues.append(f"{key}[{index}]: {error}")
                except Exception as error:
                    from jsonschema import ValidationError
                    if not isinstance(error, ValidationError):
                        raise
                    issues.append(f"{key}[{index}]: schema validation failed")
            if len(used) != len(accepted[key]):
                issues.append(f"Incomplete model {key}; retained draft entries")
            continue
        candidate = copy.deepcopy(accepted)
        candidate[key] = response[key]
        try:
            assemble(draft, candidate)
            accepted = candidate
        except (ValueError, TypeError, KeyError):
            issues.append(f"Invalid model field: {key}")
        except Exception as error:
            from jsonschema import ValidationError
            if not isinstance(error, ValidationError):
                raise
            issues.append(f"Invalid model field: {key}")
    return assemble(draft, accepted), issues
