"""兼容旧导入路径（debug 脚本使用 esi.plan_generation_ood.storage）。"""
from .common.storage import (  # noqa: F401
    append_jsonl,
    atomic_write_json,
    atomic_write_jsonl,
)
