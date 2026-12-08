# -*- coding: utf-8 -*-
"""日增量入典编排（UPGRADE_DESIGN.md D2，P2-S4）。

流程（仅处理增量——cache_key 不在映射中的指令）：
  1. 三分流（assignment.batch_assign）
  2. free_assign → 挂入既有意图：计数/复合计数/质心增量更新/last_seen
  3. gray_band → 局部重算（local_recluster）：挂入或回落 unmatched
  4. unmatched（含回落）→ 按 (category, app) 桶聚类建新簇：
     ≥ 门槛 → ACTIVE 新意图；< 门槛 → CANDIDATE（P3 池复审原料）
  5. 落盘：注册表整写 + 映射追加

V1 约定：
- 新意图命名一律字段拼接临时名（naming.build_provisional_name），
  LLM 定名接线预留在 naming_fn 参数（P3 晋升复审时启用）；
- 纯同步、无 LLM 依赖——ingest 的全部判定均为确定性计算；
- CANDIDATE 条目 V1 直接入注册表（状态标记区分），独立池文件
  P3 复审落地时再拆。
"""

import json
import math
import typing as t
from collections import defaultdict
from pathlib import Path

import numpy as np

from .assignment import AssignmentConfig, batch_assign
from .clustering_core import process_cluster_worker
from .local_recluster import run_local_recluster
from .naming import build_provisional_name
from .registry import (
    ACTIVE_MEMBER_THRESHOLD, RegistryEntry, load_registry, next_intent_id,
    save_registry,
)


def _load_jsonl(path: str | Path) -> t.List[dict]:
    items = []
    p = Path(path)
    if not p.exists():
        return items
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                items.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return items


def _incremental_centroid(centroid: t.List[float], n: int,
                          new_vec: t.List[float]) -> t.List[float]:
    """质心增量更新：c' = normalize((c·n + v)/(n+1))。"""
    if not new_vec:
        return centroid
    if not centroid:
        return list(new_vec)
    c = np.asarray(centroid, dtype=np.float32)
    v = np.asarray(new_vec, dtype=np.float32)
    updated = (c * n + v) / (n + 1)
    norm = float(np.linalg.norm(updated))
    if norm <= 0:
        return centroid
    return (updated / norm).astype(np.float32).tolist()


def run_ingest(
        instruction_cache_path: str | Path,
        data_dir: str | Path,
        config: t.Optional[AssignmentConfig] = None,
        active_threshold: int = ACTIVE_MEMBER_THRESHOLD,
        fingerprint: str = "fp-v1:bootstrap",
) -> dict:
    """执行一次日增量入典，返回统计摘要。

    data_dir 需含 intent_registry.jsonl 与 instruction_intent_map.jsonl
    （bootstrap 的产物目录）。
    """
    config = config or AssignmentConfig()
    data_dir = Path(data_dir)
    registry_path = data_dir / "intent_registry.jsonl"
    map_path = data_dir / "instruction_intent_map.jsonl"

    entries = load_registry(registry_path)
    by_id = {e.intent_id: e for e in entries}

    # 1. 载入指令缓存与既有映射，求增量
    instr_items = _load_jsonl(instruction_cache_path)
    instr_index = {it["cache_key"]: it for it in instr_items if it.get("cache_key")}
    map_rows = _load_jsonl(map_path)
    map_index = {r["cache_key"]: r["intent_id"] for r in map_rows if r.get("cache_key")}

    delta = [it for it in instr_items if it.get("cache_key") and it["cache_key"] not in map_index]
    if not delta:
        return {"delta_instructions": 0, "note": "no_new_instructions"}

    # 2. 三分流
    verdicts = batch_assign(config, delta, entries)

    free_rows, gray_items, unmatched_items = [], [], []
    for item, v in zip(delta, verdicts):
        if v.decision == "free_assign":
            free_rows.append((item, v.intent_id))
        elif v.decision == "gray_band":
            gray_items.append((item, v))
        else:
            unmatched_items.append(item)

    stats = {
        "delta_instructions": len(delta),
        "free_assigned": len(free_rows),
        "gray_band": len(gray_items),
        "unmatched": len(unmatched_items),
        "gray_reassigned": 0,
        "new_intents": 0,
        "new_candidates": 0,
    }

    today = str(delta[0].get("extracted_at", "") or "ingest")

    # 3. free_assign：更新意图与映射
    for item, iid in free_rows:
        entry = by_id.get(iid)
        if entry is None:
            continue
        entry.centroid = _incremental_centroid(
            entry.centroid, entry.member_count, item.get("intent_embedding") or [])
        entry.centroid_version += 1
        entry.member_count += 1
        if item.get("is_compound"):
            entry.compound_count += 1
        entry.last_seen = today or entry.last_seen
        map_index[item["cache_key"]] = iid
        map_rows.append({"cache_key": item["cache_key"], "intent_id": iid,
                         "assigned_via": "free_assign", "assigned_at": today})

    # 4. gray_band：局部重算（成员明细从磁盘指令缓存反查）
    if gray_items:
        gray_top = {item["cache_key"]: v.top_intent_id for item, v in gray_items}
        reassignments = run_local_recluster(
            [item for item, _ in gray_items], gray_top, instr_index, map_index)
        for item, v in gray_items:
            iid = reassignments.get(item["cache_key"])
            if iid and iid in by_id:
                entry = by_id[iid]
                entry.centroid = _incremental_centroid(
                    entry.centroid, entry.member_count, item.get("intent_embedding") or [])
                entry.centroid_version += 1
                entry.member_count += 1
                if item.get("is_compound"):
                    entry.compound_count += 1
                entry.last_seen = today or entry.last_seen
                map_index[item["cache_key"]] = iid
                map_rows.append({"cache_key": item["cache_key"], "intent_id": iid,
                                 "assigned_via": "local_recluster", "assigned_at": today})
                stats["gray_reassigned"] += 1
            else:
                unmatched_items.append(item)

    # 5. unmatched：按桶聚类建新簇（确定性排序保证同输入同注册表）
    buckets: t.Dict[tuple, t.List[dict]] = defaultdict(list)
    for item in unmatched_items:
        cat_obj = item.get("category", {})
        category = cat_obj.get("category", "unknown") if isinstance(cat_obj, dict) else "unknown"
        app = str(item.get("app", "") or "unknown")
        buckets[(category, app)].append(item)

    for bucket_key in sorted(buckets.keys()):
        items = buckets[bucket_key]
        vecs = [it.get("intent_embedding") for it in items if it.get("intent_embedding")]
        no_vec_items = [it for it in items if not it.get("intent_embedding")]
        if len(vecs) >= 2:
            labels, _ = process_cluster_worker(np.asarray(vecs, dtype=np.float32))
            labels = np.asarray(labels)
        else:
            labels = np.zeros(len(vecs), dtype=int)

        groups: t.Dict[int, t.List[dict]] = defaultdict(list)
        for it, lb in zip([it for it in items if it.get("intent_embedding")], labels):
            groups[int(lb)].append(it)

        # 无向量条目单独成 CANDIDATE（P3 复审兜底）
        for it in no_vec_items:
            groups[len(groups) + 1000] = [it]

        for gid in sorted(groups.keys()):
            members = groups[gid]
            intent_id = next_intent_id(e.intent_id for e in entries)
            best = max(members, key=lambda it: len(build_provisional_name(it)), default={})
            entry = RegistryEntry(
                intent_id=intent_id,
                canonical_name=build_provisional_name(best),
                centroid=_centroid_of(members),
                target_centroid=_field_centroid(members, "target_embedding"),
                action_centroid=_field_centroid(members, "action_embedding"),
                member_count=len(members),
                compound_count=sum(1 for m in members if m.get("is_compound")),
                status="ACTIVE" if len(members) >= active_threshold else "CANDIDATE",
                provisional_name=build_provisional_name(best),
                category=bucket_key[0],
                app=bucket_key[1],
                first_seen=today,
                last_seen=today,
                sample_instructions=[
                    str(m.get("instruction", "")).strip()
                    for m in members if m.get("instruction")
                ][:10],
                events=[{"event": "CREATED", "at": today,
                         "detail": f"ingest new cluster, {len(members)} members"}],
                fingerprint=fingerprint,
            )
            entries.append(entry)
            by_id[intent_id] = entry
            if entry.status == "ACTIVE":
                stats["new_intents"] += 1
            else:
                stats["new_candidates"] += 1
            for m in members:
                map_index[m["cache_key"]] = intent_id
                map_rows.append({"cache_key": m["cache_key"], "intent_id": intent_id,
                                 "assigned_via": "new_intent", "assigned_at": today})

    # 6. 落盘（先注册表后映射——注册表为权威）
    save_registry(registry_path, entries, fingerprint=fingerprint)
    with open(map_path, "w", encoding="utf-8") as f:
        for row in map_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    return stats


def _centroid_of(members: t.List[dict]) -> t.List[float]:
    vecs = [m.get("intent_embedding") for m in members if m.get("intent_embedding")]
    if not vecs:
        return []
    c = np.asarray(vecs, dtype=np.float32).mean(axis=0)
    norm = float(np.linalg.norm(c))
    return (c / norm).astype(np.float32).tolist() if norm > 0 else []


def _field_centroid(members: t.List[dict], field: str) -> t.List[float]:
    vecs = [m.get(field) for m in members if m.get(field)]
    if not vecs:
        return []
    c = np.asarray(vecs, dtype=np.float32).mean(axis=0)
    norm = float(np.linalg.norm(c))
    return (c / norm).astype(np.float32).tolist() if norm > 0 else []
