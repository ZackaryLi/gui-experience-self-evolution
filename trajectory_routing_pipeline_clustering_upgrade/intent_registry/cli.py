# -*- coding: utf-8 -*-
"""intent_registry CLI 入口。

用法：
  python -m intent_registry bootstrap \
      --instruction-cache global_instruction_cache.jsonl \
      --intent-cache global_intent_cache.jsonl \
      --output-dir intent_registry_data

后续阶段追加：ingest（P2 日增量）/ review（P3 池复审）/
export（P4 审查报告）/ rebuild（P4 受控重建）。
"""

import argparse
import json
import sys

from .bootstrap import bootstrap_from_caches
from .ingest import run_ingest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="意图注册表管理（clustering_upgrade P1+）")
    sub = parser.add_subparsers(dest="command", required=True)

    p_bs = sub.add_parser("bootstrap", help="历史缓存聚类结果 → 注册表 v0 + 指令映射")
    p_bs.add_argument("--instruction-cache", required=True,
                      help="global_instruction_cache.jsonl（含 embedding）")
    p_bs.add_argument("--intent-cache", required=True,
                      help="global_intent_cache.jsonl（含 cluster_label/簇名）")
    p_bs.add_argument("--output-dir", default="intent_registry_data")
    p_bs.add_argument("--fingerprint", default="fp-v1:bootstrap")
    p_bs.add_argument("--active-threshold", type=int, default=5,
                      help="成员数 ≥ 此值注册为 ACTIVE，否则 CANDIDATE（默认 5）")

    p_ig = sub.add_parser("ingest", help="日增量入典：三分流指派 + 局部重算 + 新簇建册")
    p_ig.add_argument("--instruction-cache", required=True,
                      help="global_instruction_cache.jsonl（含全部提取产物与 embedding）")
    p_ig.add_argument("--data-dir", default="intent_registry_data",
                      help="注册表数据目录（bootstrap 产物目录）")

    args = parser.parse_args(argv)
    if args.command == "bootstrap":
        summary = bootstrap_from_caches(
            instruction_cache_path=args.instruction_cache,
            intent_cache_path=args.intent_cache,
            output_dir=args.output_dir,
            fingerprint=args.fingerprint,
            active_threshold=args.active_threshold,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    if args.command == "ingest":
        summary = run_ingest(
            instruction_cache_path=args.instruction_cache,
            data_dir=args.data_dir,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
