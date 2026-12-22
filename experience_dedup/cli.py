from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
from typing import Optional, Sequence

from .embedding import CachedEmbedder, MlOpsEmbeddingClient, VectorCache
from .models import DedupConfig
from .pipeline import ExperienceDedupPipeline
from .storage import read_jsonl, write_outputs


DEFAULT_BASE_URL = "http://mlops.huawei.com/mlops-service/api/v2/agentService/v1"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="基于 task / instructions 双路向量的轻量经验去重")
    parser.add_argument("--new", required=True, help="每日新增经验 JSONL；扩展名也可以是 .json")
    parser.add_argument("--library", help="既有经验库 JSONL")
    parser.add_argument("--output-dir", required=True, help="去重产物目录")
    parser.add_argument("--cache-dir", default="experience_dedup_cache", help="向量缓存目录")
    parser.add_argument("--config", default="config.json", help="运行时读取 embedding_api_key 的配置文件")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--model", default="bge-m3")
    parser.add_argument("--apply", action="store_true", help="生成去重后新增经验和库内指令更新产物")
    parser.add_argument("--content-guard", action="store_true", help="高置信对 content 明显不一致时降级为疑似")
    parser.add_argument("--content-guard-missing-review", action="store_true", help="启用保护时，content 缺失也降级为疑似")
    parser.add_argument("--no-cache", action="store_true", help="禁用持久化向量缓存")
    parser.add_argument("--instruction-hit-threshold", type=float, default=0.85)
    parser.add_argument("--task-threshold", type=float, default=0.78)
    parser.add_argument("--duplicate-threshold", type=float, default=0.80)
    parser.add_argument("--review-threshold", type=float, default=0.70)
    parser.add_argument("--task-review-threshold", type=float, default=0.90)
    return parser


def _resolve_api_key(config_path: str) -> str:
    environment_key = os.environ.get("EMBEDDING_API_KEY", "").strip()
    if environment_key:
        return environment_key
    path = Path(config_path)
    if not path.exists():
        raise ValueError("请设置 EMBEDDING_API_KEY，或提供包含 embedding_api_key 的 --config 文件")
    with path.open("r", encoding="utf-8") as config_file:
        payload = json.load(config_file)
    api_key = str(payload.get("embedding_api_key") or "").strip()
    if not api_key:
        raise ValueError(f"{path} 中缺少 embedding_api_key")
    return api_key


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
    base_embedder = MlOpsEmbeddingClient(
        api_key=_resolve_api_key(args.config),
        base_url=args.base_url,
        batch_size=config.embedding_batch_size,
        max_concurrency=config.embedding_max_concurrency,
        max_retries=config.embedding_max_retries,
    )
    cache = (
        None
        if args.no_cache
        else VectorCache(args.cache_dir, config.model, config.normalization_version)
    )
    embedder = CachedEmbedder(
        base_embedder,
        cache,
        config.model,
        config.normalization_version,
    )
    try:
        pipeline = ExperienceDedupPipeline(embedder, config)
        result = await pipeline.adeduplicate(
            new_records,
            library_records,
            new_source_name=str(Path(args.new)),
            library_source_name=str(Path(args.library)) if args.library else "library",
        )
        write_outputs(result, args.output_dir, apply=args.apply)
        return result.report
    finally:
        await embedder.close()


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
