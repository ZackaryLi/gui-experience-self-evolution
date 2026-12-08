# -*- coding: utf-8 -*-
"""P1 建册（Bootstrap）：历史缓存聚类结果 → 意图注册表 v0 + 指令映射。

输入两个既有产物（按 cache_key join）：
- global_instruction_cache.jsonl：指令级提取产物，含三路 embedding
  （composite = intent_embedding 字段）；
- global_intent_cache.jsonl：轻量聚类结果，含 cluster_label /
  intent_cluster_name / cluster_scope / cluster_exclusions。

处理规则（UPGRADE_DESIGN.md 第二节冷启动路径 + 第六章 P1）：
- 按 (category, app, cluster_label) 聚合成意图；
- member_count ≥ 5 → ACTIVE，canonical_name 冻结为历史簇名（有效时）；
- member_count < 5 → CANDIDATE，字段拼接临时名（待 P3 晋升复审定名）；
- cluster_label == -1（噪声/失败）不建册，映射留空（P3 池的原料）；
- 质心 = 成员 composite 向量归一化均值；
- 输出 intent_registry.jsonl + instruction_intent_map.jsonl。

不依赖任何 LLM/网络服务——建册是纯数据加工，命名沿用历史结论。
"""

import json
import typing as t
from collections import defaultdict
from pathlib import Path

from .naming import resolve_canonical_name
from .registry import (
    ACTIVE_MEMBER_THRESHOLD, RegistryEntry, next_intent_id, normalized_centroid,
)


def _load_jsonl(path: str | Path) -> t.List[dict]:
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                items.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return items


def bootstrap_from_caches(
        instruction_cache_path: str | Path,
        intent_cache_path: str | Path,
        output_dir: str | Path,
        fingerprint: str = "fp-v1:bootstrap",
        active_threshold: int = ACTIVE_MEMBER_THRESHOLD,
        max_samples: int = 10,
) -> dict:
    """执行建册，返回统计摘要。"""
    instr_items = _load_jsonl(instruction_cache_path)
    intent_items = _load_jsonl(intent_cache_path)

    # 1. 聚类结果按 cache_key 索引
    cluster_info: t.Dict[str, dict] = {}
    for it in intent_items:
        key = it.get("cache_key")
        if key:
            cluster_info[key] = it

    # 2. 按 (category, app, cluster_label) 聚合指令
    #    键: (category, app, label)；值: {items, scope, exclusions, name}
    groups: t.Dict[tuple, dict] = {}
    unmapped_keys: t.List[str] = []       # 无聚类结果或 -1 噪声
    for item in instr_items:
        key = item.get("cache_key")
        if not key:
            continue
        info = cluster_info.get(key)
        label = info.get("cluster_label") if info else None
        if not isinstance(label, int) or label == -1:
            unmapped_keys.append(key)
            continue
        cat_obj = item.get("category", {})
        category = cat_obj.get("category", "unknown") if isinstance(cat_obj, dict) else "unknown"
        app = str(item.get("app", "") or "unknown")
        gk = (category, app, label)
        g = groups.setdefault(gk, {
            "items": [], "name": info.get("intent_cluster_name", ""),
            "scope": info.get("cluster_scope", ""), "exclusions": info.get("cluster_exclusions", ""),
        })
        g["items"].append(item)

    # 3. 逐组建册条目（ID 单调分配；按成员数降序使高频意图先入册）
    entries: t.List[RegistryEntry] = []
    map_rows: t.List[dict] = []
    # 排序保证建册确定性：同输入同注册表（可重跑验证 D1 命名冻结）
    ordered = sorted(groups.items(), key=lambda kv: (-len(kv[1]["items"]), kv[0]))

    for (category, app, label), g in ordered:
        items = g["items"]
        intent_id = next_intent_id(e.intent_id for e in entries)
        canonical, is_provisional = resolve_canonical_name(g["name"], items)

        seen_dates = sorted({str(it.get("extracted_at", "") or "") for it in items if it.get("extracted_at")})
        entry = RegistryEntry(
            intent_id=intent_id,
            canonical_name=canonical,
            card={"scope": g["scope"], "exclusions": g["exclusions"]},
            centroid=normalized_centroid([it.get("intent_embedding") for it in items]),
            # 分字段质心（P2-S2）：指派门控的判据——旧缓存条目缺分字段
            # 向量时质心为空，该意图在指派灰度带内按"证据不足"处理
            target_centroid=normalized_centroid([it.get("target_embedding") for it in items]),
            action_centroid=normalized_centroid([it.get("action_embedding") for it in items]),
            member_count=len(items),
            compound_count=sum(1 for it in items if it.get("is_compound")),
            status="ACTIVE" if len(items) >= active_threshold else "CANDIDATE",
            provisional_name=canonical if is_provisional else None,
            category=category,
            app=app,
            first_seen=seen_dates[0] if seen_dates else "",
            last_seen=seen_dates[-1] if seen_dates else "",
            sample_instructions=[
                str(it.get("instruction", "")).strip()
                for it in items if it.get("instruction")
            ][:max_samples],
            events=[{"event": "CREATED", "at": "bootstrap",
                     "detail": f"from cluster ({category}/{app}/{label}), {len(items)} members"}],
            fingerprint=fingerprint,
        )
        # CANDIDATE 的 canonical_name 位也放临时名，保证下游可读；
        # provisional_name 非空标记其"待晋升定名"状态
        entries.append(entry)

        for it in items:
            map_rows.append({
                "cache_key": it["cache_key"],
                "intent_id": intent_id,
                "assigned_via": "new_intent",
                "assigned_at": "bootstrap",
            })

    # 4. 落盘（先写注册表再写映射——注册表是权威，映射可再生）
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    from .registry import save_registry
    registry_path = out_dir / "intent_registry.jsonl"
    save_registry(registry_path, entries, fingerprint=fingerprint)

    map_path = out_dir / "instruction_intent_map.jsonl"
    with open(map_path, "w", encoding="utf-8") as f:
        for row in map_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    active_cnt = sum(1 for e in entries if e.status == "ACTIVE")
    summary = {
        "registry_file": str(registry_path),
        "map_file": str(map_path),
        "total_intents": len(entries),
        "active_intents": active_cnt,
        "candidate_intents": len(entries) - active_cnt,
        "mapped_instructions": len(map_rows),
        "unmapped_instructions": len(unmapped_keys),  # 噪声/-1：P3 池原料
        "fingerprint": fingerprint,
    }
    return summary
