# -*- coding: utf-8 -*-
"""三分流指派判定（UPGRADE_DESIGN.md D2/D5，P2-S3）。

对单条新指令相对注册表的处置判定——纯函数，无 LLM/网络依赖：

  ① free_assign（高置信指派）：composite 相似度 ≥ s_high(0.96) 且
     分字段门控双达标 且 复合性一致 → 直接挂到既有意图
  ② gray_band（灰度带）：s_low(0.80) < sim < s_high → 转局部重算，
     本层不做决定
  ③ unmatched（无匹配）：sim ≤ s_low，与最近的质心是谁无关 →
     当日聚类建新簇 / 进池

铁律（D5）：
- 绝对阈值判定，禁止 argmax 最近邻归类——总有一个质心最近，
  但"最近"不构成归入理由，噪点一律落 ③；
- 指派 s_high（0.96）比簇合并的 s_high（0.95）高一档：指派污染会
  静默沉淀进资产；
- 复合性冲突（复合指令 vs 简单意图，或反之）一律降级 gray_band，
  绝不直接指派；
- 分字段质心缺失（旧缓存建册的意图）在 ① 判定时视为证据不足，
  降级 gray_band 由局部重算兜底。
"""

import typing as t
from dataclasses import dataclass

import numpy as np

from .registry import RegistryEntry


@dataclass
class AssignmentConfig:
    """指派阈值（从严起步，待校准回调；与合并场景独立配置）"""
    s_high: float = 0.96          # 免检指派上界（比合并 0.95 高一档）
    s_low: float = 0.80           # 无匹配下界
    t_target: float = 0.82        # target 路门控（比合并场景 0.80 严一档）
    t_action: float = 0.70        # action 路门控（与合并同档，兜底信号）


@dataclass
class AssignmentVerdict:
    """单条指令的指派判定结果"""
    decision: str                 # "free_assign" | "gray_band" | "unmatched"
    intent_id: t.Optional[str]    # 仅 free_assign 非空
    top_intent_id: t.Optional[str] = None   # 相似度最高的意图（仅诊断用，禁止据此归类）
    top_sim: float = 0.0
    reason: str = ""


def _cosine(a: t.List[float], b: t.List[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    va, vb = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
    na, nb = float(np.linalg.norm(va)), float(np.linalg.norm(vb))
    if na <= 0 or nb <= 0:
        return 0.0
    return float(np.dot(va, vb) / (na * nb))


def assign_instruction(
        config: AssignmentConfig,
        instruction_vec: t.List[float],
        target_vec: t.List[float],
        action_vec: t.List[float],
        is_compound: bool,
        intents: t.List[RegistryEntry],
        eligible: t.Callable[[RegistryEntry], bool] = lambda e: e.status == "ACTIVE",
) -> AssignmentVerdict:
    """对一条新指令做三分流判定。

    eligible 过滤器默认只允许 ACTIVE 意图参与（CANDIDATE 池参与每日
    匹配属机制 A，已决策后置 D6）。
    """
    candidates = [e for e in intents if eligible(e) and e.centroid]
    if not candidates:
        return AssignmentVerdict("unmatched", None, reason="registry_empty_or_no_active_centroids")

    # 相似度全表计算（注册表量级小，遍历即可）
    sims = [(e, _cosine(instruction_vec, e.centroid)) for e in candidates]
    sims.sort(key=lambda x: -x[1])
    top_entry, top_sim = sims[0]

    if top_sim <= config.s_low:
        return AssignmentVerdict(
            "unmatched", None,
            top_intent_id=top_entry.intent_id, top_sim=round(top_sim, 6),
            reason="below_s_low")   # 铁律：与最近质心是谁无关

    # 复合性冲突：即使 sim ≥ s_high 也降级灰度带
    intent_compound = top_entry.compound_count * 2 > top_entry.member_count
    if is_compound != intent_compound:
        return AssignmentVerdict(
            "gray_band", None,
            top_intent_id=top_entry.intent_id, top_sim=round(top_sim, 6),
            reason="compound_mismatch")

    if top_sim >= config.s_high:
        # 免检档仍需分字段门控双达标（指派污染不可逆，从严）
        if not (top_entry.target_centroid and top_entry.action_centroid):
            return AssignmentVerdict(
                "gray_band", None,
                top_intent_id=top_entry.intent_id, top_sim=round(top_sim, 6),
                reason="field_centroid_missing")
        if (target_vec and action_vec
                and _cosine(target_vec, top_entry.target_centroid) >= config.t_target
                and _cosine(action_vec, top_entry.action_centroid) >= config.t_action):
            return AssignmentVerdict(
                "free_assign", top_entry.intent_id,
                top_intent_id=top_entry.intent_id, top_sim=round(top_sim, 6),
                reason="high_confidence_gated")
        return AssignmentVerdict(
            "gray_band", None,
            top_intent_id=top_entry.intent_id, top_sim=round(top_sim, 6),
            reason="field_gate_veto")

    return AssignmentVerdict(
        "gray_band", None,
        top_intent_id=top_entry.intent_id, top_sim=round(top_sim, 6),
        reason="in_gray_band")


def batch_assign(
        config: AssignmentConfig,
        instructions: t.List[dict],
        intents: t.List[RegistryEntry],
) -> t.List[AssignmentVerdict]:
    """批量三分流。instructions 条目需含：
    intent_embedding / target_embedding / action_embedding / is_compound。"""
    return [
        assign_instruction(
            config,
            it.get("intent_embedding") or [],
            it.get("target_embedding") or [],
            it.get("action_embedding") or [],
            bool(it.get("is_compound")),
            intents,
        )
        for it in instructions
    ]
