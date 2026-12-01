# -*- coding: utf-8 -*-
"""意图注册表系统（clustering_upgrade/UPGRADE_DESIGN.md P1 建册）。

独立于 trajectory_routing_pipeline 的意图管理包：
  - registry.py   注册表加载/持久化/稳定 ID 分配/事件留痕
  - naming.py     命名协议：字段拼接临时名 / 既有名直接冻结
  - bootstrap.py  P1 建册：历史缓存聚类结果 → 注册表 v0 + 指令映射
  - cli.py        python -m intent_registry bootstrap ...
"""

from .registry import RegistryEntry, load_registry, save_registry, next_intent_id
from .naming import build_provisional_name, resolve_canonical_name
from .bootstrap import bootstrap_from_caches

__all__ = [
    "RegistryEntry", "load_registry", "save_registry", "next_intent_id",
    "build_provisional_name", "resolve_canonical_name", "bootstrap_from_caches",
]
