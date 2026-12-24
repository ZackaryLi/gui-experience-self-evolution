from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Optional, Sequence

from .models import DedupConfig
from .pipeline import deduplicate_experiences
from .storage import read_jsonl


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="批内 task 相似组合并与入库双路向量去重")
    parser.add_argument("--new", required=True, help="每日新增经验 JSONL；扩展名也可以是 .json")
    parser.add_argument("--library", help="既有经验库 JSONL")
    parser.add_argument("--output-dir", required=True, help="去重产物目录")
    parser.add_argument("--model", default="bge-m3")
    parser.add_argument("--apply", action="store_true", help="生成去重后新增经验和库内指令更新产物")
    parser.add_argument("--no-resume", action="store_true", help="清空当前目录检查点并重新计算")
    parser.add_argument("--no-progress", action="store_true", help="关闭命令行 tqdm 进度与 ETA")
    parser.add_argument("--content-guard", action="store_true", help="兼容保留；入库动态判重不使用 content 降级")
    parser.add_argument("--content-guard-missing-review", action="store_true", help="兼容保留；不影响入库动态判重")
    parser.add_argument("--instruction-hit-threshold", type=float, default=0.85)
    parser.add_argument("--task-threshold", type=float, default=0.85, help="instructions 缺失时的 task 高置信阈值")
    parser.add_argument("--duplicate-threshold", type=float, default=0.72, help="动态分布不稳定时的综合分高置信预设")
    parser.add_argument("--review-threshold", type=float, default=0.70, help="动态分布不稳定时的综合分疑似预设")
    parser.add_argument("--task-review-threshold", type=float, default=0.80, help="instructions 缺失时的 task 疑似下限")
    return parser


def _config_from_args(args: argparse.Namespace) -> DedupConfig:
    return DedupConfig(
        model=args.model,
        instruction_hit_threshold=args.instruction_hit_threshold,
        task_threshold=args.task_threshold,
        duplicate_threshold=args.duplicate_threshold,
        review_threshold=args.review_threshold,
        task_review_threshold=args.task_review_threshold,
        content_guard_enabled=args.content_guard,
        content_guard_missing_review=args.content_guard_missing_review,
    )


async def _run(args: argparse.Namespace) -> dict:
    config = _config_from_args(args)
    new_records = read_jsonl(args.new)
    library_records = read_jsonl(args.library) if args.library else []
    result = await deduplicate_experiences(
        new_records=new_records,
        library_records=library_records,
        config=config,
        new_source_name=str(Path(args.new)),
        library_source_name=str(Path(args.library)) if args.library else "library",
        output_dir=args.output_dir,
        apply=args.apply,
        resume=not args.no_resume,
        show_progress=not args.no_progress,
    )
    return result.report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        report = asyncio.run(_run(args))
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"经验去重失败: {type(error).__name__}: {error}\n")
    print(json.dumps({
        "mode": "apply" if args.apply else "report_only",
        "input": report["input"],
        "output": report["output"],
        "decisions": report["decisions"],
        "output_dir": str(Path(args.output_dir)),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
