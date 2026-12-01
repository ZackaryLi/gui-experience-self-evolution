# -*- coding: utf-8 -*-
"""意图注册表核心：条目结构、稳定 ID、加载与原子持久化。

设计依据 clustering_upgrade/UPGRADE_DESIGN.md：
- D1 注册表为唯一权威资产；intent_id 稳定不复用；canonical_name 冻结；
- 注册表量级最多数万条意图（远小于指令缓存），JSONL + 内存索引即可，
  不引入数据库；
- append-only 语义：保存为整文件重写（注册表量级小），事件用 append
  追加到同文件条目的 events 字段（受控重建/修订时更新整行）。
"""

import json
import typing as t
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np

# 新簇即时定名门槛（方案第五章：≥5 当日成员即 ACTIVE，否则 CANDIDATE 进池）
ACTIVE_MEMBER_THRESHOLD = 5


@dataclass
class RegistryEntry:
    """注册表条目（对应 UPGRADE_DESIGN.md 3.2 schema）"""
    intent_id: str                          # I-000167，稳定不复用
    canonical_name: str                     # 冻结的规范名
    card: t.Dict[str, str] = field(default_factory=dict)   # {scope, exclusions}
    centroid: t.List[float] = field(default_factory=list)  # composite 归一化质心（指派主度量）
    target_centroid: t.List[float] = field(default_factory=list)   # target 路质心（指派门控）
    action_centroid: t.List[float] = field(default_factory=list)   # action 路质心（指派门控）
    centroid_version: int = 0
    member_count: int = 0
    compound_count: int = 0                 # 复合成员计数（D5 复合防线的意图级判据）
    status: str = "ACTIVE"                  # ACTIVE | CANDIDATE | MERGED | RETIRED
    provisional_name: t.Optional[str] = None
    category: str = ""                      # 冗余存储便于检索（桶维度）
    app: str = ""
    first_seen: str = ""
    last_seen: str = ""
    sample_instructions: t.List[str] = field(default_factory=list)
    events: t.List[dict] = field(default_factory=list)
    fingerprint: str = ""
    merged_into: t.Optional[str] = None     # 仅 MERGED 状态使用

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_dict(cls, obj: dict) -> "RegistryEntry":
        known = {f for f in cls.__dataclass_fields__}  # 向前兼容：忽略未知字段
        return cls(**{k: v for k, v in obj.items() if k in known})


def next_intent_id(existing_ids: t.Iterable[str]) -> str:
    """分配下一个稳定意图 ID（单调递增，已退役编号不复用）。"""
    max_num = 0
    for iid in existing_ids:
        if isinstance(iid, str) and iid.startswith("I-"):
            try:
                max_num = max(max_num, int(iid[2:]))
            except ValueError:
                continue
    return f"I-{max_num + 1:06d}"


def load_registry(path: str | Path) -> t.List[RegistryEntry]:
    """加载注册表 JSONL；首行可为全局指纹头（{"registry_fingerprint": ...}）。"""
    entries: t.List[RegistryEntry] = []
    p = Path(path)
    if not p.exists():
        return entries
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "intent_id" in obj:
                entries.append(RegistryEntry.from_dict(obj))
    return entries


def save_registry(path: str | Path, entries: t.List[RegistryEntry],
                  fingerprint: str = "", schema_version: int = 1) -> None:
    """整文件重写注册表（量级小）；首行写全局指纹头。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    header = {"registry_fingerprint": fingerprint, "schema_version": schema_version}
    with open(p, "w", encoding="utf-8") as f:
        f.write(json.dumps(header, ensure_ascii=False) + "\n")
        for e in entries:
            f.write(e.to_json() + "\n")


def normalized_centroid(vectors: t.List[t.List[float]]) -> t.List[float]:
    """成员向量均值后 L2 归一化；空输入/零向量返回空列表。"""
    if not vectors:
        return []
    mat = np.asarray([v for v in vectors if v and len(v) > 0], dtype=np.float32)
    if mat.size == 0:
        return []
    center = mat.mean(axis=0)
    norm = float(np.linalg.norm(center))
    if norm <= 0:
        return []
    return (center / norm).astype(np.float32).tolist()
