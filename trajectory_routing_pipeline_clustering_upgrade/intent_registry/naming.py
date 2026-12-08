# -*- coding: utf-8 -*-
"""命名协议（UPGRADE_DESIGN.md D3）。

- 临时名（provisional）：core_action + specific_target 确定性拼接，
  零 LLM 成本、零随机性——CANDIDATE 池条目与小簇的默认命名；
- 规范名（canonical）：一旦确立即冻结；P1 建册直接沿用历史缓存中
  LLM 已总结的簇名（不重新生成，杜绝命名漂移）；LLM 定名只发生在
  晋升复审（P3），且对齐裁决只看指令集、不看名字相似度（D3）。
"""

import typing as t

# 这些名字是历史实现的占位产物，不具备规范名资格，一律降级为临时名
_PLACEHOLDER_NAMES = {"未成簇意图/噪声"}


def build_provisional_name(item: dict) -> str:
    """core_action + specific_target 拼接临时名；字段缺失时逐级回退。"""
    action = str(item.get("core_action", "") or "").strip()
    target = str(item.get("specific_target", "") or item.get("target", "") or "").strip()
    if action and target:
        return f"{action} {target}".strip()
    if target:
        return target
    if action:
        return action
    return str(item.get("core_intent", "") or item.get("intent", "") or "").strip() or "未命名意图"


def resolve_canonical_name(cluster_name: str, items: t.List[dict]) -> t.Tuple[str, bool]:
    """决定注册表条目的规范名。

    返回 (canonical_name, is_provisional)：
    - 历史簇名有效（非占位、非空）→ 直接冻结沿用（P1 建册主路径）；
    - 历史簇名是占位/缺失 → 用成员字段拼接临时名，待晋升复审定名。
    """
    name = str(cluster_name or "").strip()
    if name and name not in _PLACEHOLDER_NAMES and not name.startswith("类别 "):
        return name, False
    # 从成员中取信息最全的一条拼临时名
    best = max(items, key=lambda it: len(build_provisional_name(it)), default={})
    return build_provisional_name(best), True
