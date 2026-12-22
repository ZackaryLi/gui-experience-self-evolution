from __future__ import annotations

import copy
import hashlib
import json
import re
import unicodedata
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Sequence, Tuple

from .models import CandidatePair, Experience, ExperienceDataError


_WHITESPACE_RE = re.compile(r"\s+")
_PUNCTUATION_RE = re.compile(r"[\W_]+", re.UNICODE)


def normalize_embedding_text(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    normalized = unicodedata.normalize("NFKC", value)
    return _WHITESPACE_RE.sub(" ", normalized).strip().casefold()


def normalize_instruction(value: Any) -> str:
    normalized = normalize_embedding_text(value)
    return _PUNCTUATION_RE.sub("", normalized)


def normalize_app_name(value: Any) -> str:
    return normalize_embedding_text(value)


def normalize_bundle_name(value: Any) -> str:
    return normalize_embedding_text(value)


def _string_list(value: Any) -> Tuple[List[str], bool]:
    if value is None:
        return [], False
    if isinstance(value, str):
        return [value], True
    if not isinstance(value, (list, tuple)):
        return [], True
    return [item for item in value if isinstance(item, str)], False


def deduplicate_instructions(values: Iterable[str]) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    by_normalized: Dict[str, str] = {}
    for value in values:
        if not isinstance(value, str) or not value.strip():
            continue
        normalized = normalize_instruction(value)
        if not normalized:
            continue
        current = by_normalized.get(normalized)
        original = value.strip()
        if current is None or original < current:
            by_normalized[normalized] = original
    ordered = sorted(by_normalized.items(), key=lambda item: (item[0], item[1]))
    return (
        tuple(original for _, original in ordered),
        tuple(normalized for normalized, _ in ordered),
    )


def _content_text(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (list, tuple)):
        return "->".join(str(item).strip() for item in value if str(item).strip())
    return ""


def _confidence(value: Any) -> Tuple[float | None, bool]:
    if value is None or value == "":
        return None, False
    if isinstance(value, bool):
        return None, True
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None, True
    if not 0 <= result <= 1:
        return None, True
    return result, False


def stable_fallback_key(record: Dict[str, Any]) -> str:
    core = {
        "app_name": record.get("app_name"),
        "bundle_name": record.get("bundle_name"),
        "task": record.get("task"),
        "instructions": record.get("instructions"),
        "content": record.get("content"),
        "date": record.get("date"),
    }
    serialized = json.dumps(core, ensure_ascii=False, sort_keys=True, default=str)
    return "generated-" + hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:24]


def make_experience(record: Dict[str, Any], source_ref: str) -> Experience:
    if not isinstance(record, dict):
        raise ExperienceDataError(f"{source_ref}: 经验必须是 JSON 对象")

    raw = copy.deepcopy(record)
    app_values, app_coerced = _string_list(record.get("app_name"))
    bundle_values, bundle_coerced = _string_list(record.get("bundle_name"))
    instruction_values, instructions_coerced = _string_list(record.get("instructions"))
    instructions, normalized_instructions = deduplicate_instructions(instruction_values)
    task = record.get("task") if isinstance(record.get("task"), str) else ""
    content = _content_text(record.get("content"))
    confidence, invalid_confidence = _confidence(record.get("confidence"))

    bundles = tuple(sorted({normalize_bundle_name(item) for item in bundle_values if item.strip()}))
    app_names = tuple(sorted({normalize_app_name(item) for item in app_values if item.strip()}))
    is_generic = "general_exp" in bundles
    record_id = next(
        (
            str(record.get(name)).strip()
            for name in ("_id", "task_id")
            if record.get(name) is not None and str(record.get(name)).strip()
        ),
        "",
    )
    key = record_id or stable_fallback_key(record)

    issues: List[str] = []
    if not record_id:
        issues.append("id_missing_generated_key")
    if not bundles:
        issues.append("bundle_name_missing")
    if not app_names:
        issues.append("app_name_missing")
    if not bundles and not app_names:
        issues.append("app_scope_missing")
    if not task.strip():
        issues.append("task_missing")
    if not instructions:
        issues.append("instructions_missing")
    if not content:
        issues.append("content_missing")
    if app_coerced:
        issues.append("app_name_type_coerced")
    if bundle_coerced:
        issues.append("bundle_name_type_coerced")
    if instructions_coerced:
        issues.append("instructions_type_coerced")
    if invalid_confidence:
        issues.append("confidence_invalid")

    return Experience(
        key=key,
        source_ref=source_ref,
        raw=raw,
        bundles=bundles,
        app_names=app_names,
        task=task.strip(),
        normalized_task=normalize_embedding_text(task),
        instructions=instructions,
        normalized_instructions=normalized_instructions,
        content=content,
        confidence=confidence,
        date=str(record.get("date") or "").strip(),
        is_generic=is_generic,
        generated_key=not bool(record_id),
        issues=tuple(issues),
    )


def prepare_experiences(records: Sequence[Dict[str, Any]], source_name: str) -> List[Experience]:
    experiences = [
        make_experience(record, f"{source_name}:{index}")
        for index, record in enumerate(records, start=1)
    ]
    real_ids = [item.key for item in experiences if not item.generated_key]
    if len(real_ids) != len(set(real_ids)):
        raise ExperienceDataError(f"{source_name}: _id / task_id 必须唯一")

    generated_groups: Dict[str, List[Experience]] = defaultdict(list)
    for item in experiences:
        if item.generated_key:
            generated_groups[item.key].append(item)
    for group in generated_groups.values():
        if len(group) == 1:
            continue
        for index, item in enumerate(sorted(group, key=lambda entry: entry.source_ref), start=1):
            item.key = f"{item.key}#{index}"
    return experiences


def matching_scopes(left: Experience, right: Experience) -> Tuple[str, ...]:
    if left.is_generic or right.is_generic:
        if left.is_generic and right.is_generic:
            return ("general_exp",)
        other = right if left.is_generic else left
        return tuple(["general_exp"] + [f"bundle:{item}" for item in other.bundles if item != "general_exp"] + [f"name:{item}" for item in other.app_names])

    shared_bundles = set(left.bundles) & set(right.bundles)
    if shared_bundles:
        return tuple(f"bundle:{item}" for item in sorted(shared_bundles))
    if left.bundles and right.bundles:
        return ()
    shared_names = set(left.app_names) & set(right.app_names)
    return tuple(f"name:{item}" for item in sorted(shared_names))


def build_within_candidates(records: Sequence[Experience]) -> List[CandidatePair]:
    candidates: List[CandidatePair] = []
    for first_index in range(len(records)):
        for second_index in range(first_index + 1, len(records)):
            left_index, right_index = sorted(
                (first_index, second_index),
                key=lambda index: records[index].record_id,
            )
            scopes = matching_scopes(records[left_index], records[right_index])
            if scopes:
                candidates.append(CandidatePair(left_index, right_index, scopes))
    candidates.sort(key=lambda item: (
        records[item.left_index].record_id,
        records[item.right_index].record_id,
    ))
    return candidates


def build_cross_candidates(
    new_records: Sequence[Experience],
    library_records: Sequence[Experience],
) -> List[CandidatePair]:
    candidates: List[CandidatePair] = []
    for left_index, left in enumerate(new_records):
        for right_index, right in enumerate(library_records):
            scopes = matching_scopes(left, right)
            if scopes:
                candidates.append(CandidatePair(left_index, right_index, scopes))
    return candidates


def bucket_sizes(records: Sequence[Experience]) -> Dict[str, int]:
    sizes: Dict[str, int] = defaultdict(int)
    for item in records:
        if item.is_generic:
            sizes["general_exp"] += 1
        for bundle in item.bundles:
            if bundle != "general_exp":
                sizes[f"bundle:{bundle}"] += 1
        for app_name in item.app_names:
            sizes[f"name:{app_name}"] += 1
    return dict(sorted(sizes.items()))
