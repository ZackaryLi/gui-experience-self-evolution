# -*- coding: utf-8 -*-
"""灰度带局部重算（UPGRADE_DESIGN.md D2-②，P2-S4）。

对落在灰度带的新指令：连同其"相遇意图"的成员明细（冷层——从磁盘
instruction cache 按 map 反查，不驻留内存）合并跑过分割聚类，
按聚类归属决定挂入/不挂入。

V1 判据说明：过分割聚类阈值 0.13（complete linkage = 最远对也要过
0.87 相似度）本身即门控等价物；新指令与意图成员聚入同一簇才挂入。
LLM 批量裁决的接入点预留在 run_local_recluster 的 verdict_fn 参数
（P3 晋升复审一并接线）。
"""

import typing as t

import numpy as np

from .clustering_core import process_cluster_worker


def run_local_recluster(
        gray_items: t.List[dict],
        gray_top_intents: t.Dict[str, str],   # item cache_key -> top intent_id（诊断/分组参考）
        instruction_index: t.Dict[str, dict],  # 磁盘指令缓存索引 cache_key -> 条目
        map_index: t.Dict[str, str],           # cache_key -> intent_id（成员反查）
) -> t.Dict[str, t.Optional[str]]:
    """灰度带局部重算：返回 gray item 的 cache_key → 挂入的 intent_id
    （None = 不挂入，回落 unmatched 流程）。

    分组：灰度项按 (category, app) 分桶，与其相遇意图的成员合并聚类；
    只允许挂入"相遇意图"本身（top intent），防止局部重算越权改判
    其他意图的归属。
    """
    result: t.Dict[str, t.Optional[str]] = {}
    if not gray_items:
        return result

    # 收集涉及的意图成员（按桶）
    # bucket_key -> {"gray": [items], "members": {intent_id: [vec]}}
    buckets: t.Dict[tuple, dict] = {}
    for item in gray_items:
        cat_obj = item.get("category", {})
        category = cat_obj.get("category", "unknown") if isinstance(cat_obj, dict) else "unknown"
        app = str(item.get("app", "") or "unknown")
        b = buckets.setdefault((category, app), {"gray": [], "members": {}})
        b["gray"].append(item)

    # 反查相遇意图的成员向量（磁盘冷数据按需取）
    intent_member_vecs: t.Dict[str, t.List[t.List[float]]] = {}
    for ck, iid in map_index.items():
        if iid not in set(gray_top_intents.values()):
            continue
        rec = instruction_index.get(ck)
        if rec and rec.get("intent_embedding"):
            intent_member_vecs.setdefault(iid, []).append(rec["intent_embedding"])

    for (category, app), b in buckets.items():
        gray_vecs = [it["intent_embedding"] for it in b["gray"] if it.get("intent_embedding")]
        involved = {gray_top_intents.get(it.get("cache_key", "")) for it in b["gray"]} - {None}

        member_keys: t.List[t.Tuple[str, int]] = []   # (intent_id, 局部序号)
        member_list: t.List[t.List[float]] = []
        for iid in involved:
            for vec in intent_member_vecs.get(iid, []):
                member_keys.append((iid, len(member_list)))
                member_list.append(vec)

        if not member_list or not gray_vecs:
            for it in b["gray"]:
                result[it["cache_key"]] = None
            continue

        # 合并聚类：意图成员在前，灰度项在后
        combined = np.asarray(member_list + gray_vecs, dtype=np.float32)
        labels, _ = process_cluster_worker(combined)
        labels = np.asarray(labels)

        for gi, gitem in enumerate(b["gray"]):
            g_idx = len(member_list) + gi
            g_label = labels[g_idx]
            # 同簇中出现的意图成员
            same_cluster_intents = {member_keys[i][0]
                                    for i in range(len(member_list))
                                    if labels[i] == g_label}
            top = gray_top_intents.get(gitem.get("cache_key", ""))
            if top in same_cluster_intents:
                result[gitem["cache_key"]] = top
            else:
                result[gitem["cache_key"]] = None

    return result
