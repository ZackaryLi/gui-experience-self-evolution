from __future__ import annotations

import copy
import time
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .models import (
    Decision,
    DedupConfig,
    DedupResult,
    Experience,
    ExperienceDataError,
    LibraryInstructionMerge,
    PairScore,
)
from .normalize import (
    bucket_sizes,
    build_cross_candidates,
    build_within_candidates,
    deduplicate_instructions,
    prepare_experiences,
)
from .scoring import PairwiseScorer, content_nodes
from .runtime import DedupRuntime
from .storage import write_outputs


def _merge_instructions_into_experience(keeper: Experience, donor: Experience) -> Experience:
    instructions, normalized_instructions = deduplicate_instructions(
        list(keeper.instructions) + list(donor.instructions)
    )
    raw = copy.deepcopy(keeper.raw)
    raw["instructions"] = list(instructions)
    return replace(
        keeper,
        raw=raw,
        instructions=instructions,
        normalized_instructions=normalized_instructions,
    )


def _prefer_keeper(left: Experience, right: Experience) -> Experience:
    if left.confidence is not None or right.confidence is not None:
        if left.confidence is None:
            return right
        if right.confidence is None:
            return left
        if left.confidence != right.confidence:
            return left if left.confidence > right.confidence else right

    left_content_size = len(content_nodes(left.content))
    right_content_size = len(content_nodes(right.content))
    if left_content_size != right_content_size:
        return left if left_content_size > right_content_size else right
    if len(left.instructions) != len(right.instructions):
        return left if len(left.instructions) > right.instructions else right
    if left.date != right.date:
        return left if left.date > right.date else right
    return left if left.record_id < right.record_id else right


def _pair_sort_key(pair: PairScore) -> Tuple[float, float, str, str]:
    return (
        -(pair.s_final if pair.s_final is not None else float("-inf")),
        -(pair.s_task if pair.s_task is not None else float("-inf")),
        pair.left_id,
        pair.right_id,
    )


def _empty_decision_counts() -> Dict[str, int]:
    return {decision.value: 0 for decision in Decision}


def _count_decisions(pairs: Sequence[PairScore]) -> Dict[str, int]:
    counts = _empty_decision_counts()
    for pair in pairs:
        counts[pair.decision.value] += 1
    return counts


def _data_issues(*record_groups: Sequence[Experience]) -> Dict[str, int]:
    counter: Counter[str] = Counter()
    for records in record_groups:
        for record in records:
            counter.update(record.issues)
    return dict(sorted(counter.items()))


def _resolve_alias(aliases: Dict[str, str], record_id: str) -> str:
    visited = set()
    while record_id in aliases and record_id not in visited:
        visited.add(record_id)
        record_id = aliases[record_id]
    return record_id


class ExperienceDedupPipeline:
    def __init__(
        self,
        embedding_client: Any,
        config: Optional[DedupConfig] = None,
        runtime: Optional[DedupRuntime] = None,
    ) -> None:
        self.config = config or DedupConfig()
        self.runtime = runtime
        self.scorer = PairwiseScorer(embedding_client, self.config, runtime)

    def _load_pairs(
        self,
        relation: str,
        left_records: Sequence[Experience],
        right_records: Sequence[Experience],
    ) -> Optional[List[PairScore]]:
        if self.runtime is None:
            return None
        checkpoint = self.runtime.load_pairs(relation)
        if checkpoint is None:
            return None
        pairs, scoring_stats = checkpoint
        left_by_id = {item.record_id: item for item in left_records}
        right_by_id = {item.record_id: item for item in right_records}
        for pair in pairs:
            left = left_by_id.get(pair.left_id)
            right = right_by_id.get(pair.right_id)
            if left is None or right is None:
                raise ExperienceDataError(
                    f"检查点经验对无法映射到当前输入: {pair.left_id}, {pair.right_id}"
                )
            pair.left_record = left.raw
            pair.right_record = right.raw
        self.scorer.stats = scoring_stats
        return pairs

    async def adeduplicate(
        self,
        new_records: Sequence[Dict[str, Any]],
        library_records: Sequence[Dict[str, Any]] = (),
        new_source_name: str = "new",
        library_source_name: str = "library",
    ) -> DedupResult:
        started_at = datetime.now().astimezone()
        started = time.perf_counter()
        original_new = prepare_experiences(new_records, new_source_name)
        original_library = prepare_experiences(library_records, library_source_name)

        within_candidates = build_within_candidates(original_new)
        within_pairs = self._load_pairs("within_new", original_new, original_new)
        if within_pairs is None:
            within_pairs = await self.scorer.score_candidates(
                original_new,
                original_new,
                within_candidates,
                "within_new",
            )
            if self.runtime is not None:
                self.runtime.save_pairs("within_new", within_pairs, self.scorer.stats)
        elif self.runtime is not None:
            self.runtime.phase(
                "within_new",
                f"已恢复批次内评分检查点，共 {len(within_pairs)} 个经验对",
                1,
                restored=True,
            )
        within_high = sorted(
            [pair for pair in within_pairs if pair.decision == Decision.DUPLICATE],
            key=_pair_sort_key,
        )
        review_pairs = [
            pair for pair in within_pairs
            if pair.decision in (Decision.REVIEW, Decision.INSUFFICIENT)
        ]
        if self.runtime is not None:
            self.runtime.phase(
                "within_merge",
                f"执行批次内确定性合并，高置信经验对 {len(within_high)} 个",
                2,
                high_confidence_pairs=len(within_high),
            )

        working_new = {item.record_id: item for item in original_new}
        aliases: Dict[str, str] = {}
        lineage: Dict[str, set[str]] = {
            item.record_id: {item.record_id} for item in original_new
        }
        for pair in within_high:
            left = working_new.get(pair.left_id)
            right = working_new.get(pair.right_id)
            if left is None or right is None:
                pair.action = "skipped_already_merged"
                continue
            keeper = _prefer_keeper(left, right)
            donor = right if keeper.record_id == left.record_id else left
            merged = _merge_instructions_into_experience(keeper, donor)
            working_new[keeper.record_id] = merged
            del working_new[donor.record_id]
            aliases[donor.record_id] = keeper.record_id
            lineage[keeper.record_id].update(lineage.pop(donor.record_id))
            pair.action = "merged_within_new"
            pair.kept_id = keeper.record_id
            pair.merged_id = donor.record_id
        for pair in within_high:
            if pair.kept_id:
                pair.final_survivor_id = _resolve_alias(aliases, pair.kept_id)

        survivors = [working_new[key] for key in sorted(working_new)]
        cross_candidates = build_cross_candidates(survivors, original_library)
        cross_pairs = self._load_pairs("new_to_library", survivors, original_library)
        if cross_pairs is None:
            cross_pairs = await self.scorer.score_candidates(
                survivors,
                original_library,
                cross_candidates,
                "new_to_library",
            )
            if self.runtime is not None:
                self.runtime.save_pairs("new_to_library", cross_pairs, self.scorer.stats)
        elif self.runtime is not None:
            self.runtime.phase(
                "new_to_library",
                f"已恢复跨文件评分检查点，共 {len(cross_pairs)} 个经验对",
                3,
                restored=True,
            )
        cross_high = [pair for pair in cross_pairs if pair.decision == Decision.DUPLICATE]
        cross_reviews = [
            pair for pair in cross_pairs
            if pair.decision in (Decision.REVIEW, Decision.INSUFFICIENT)
        ]
        review_pairs.extend(cross_reviews)
        held_for_review_ids = set()
        for pair in review_pairs:
            pair.action = "held_for_review"
            record_ids = (
                (pair.left_id, pair.right_id)
                if pair.relation == "within_new"
                else (pair.left_id,)
            )
            for record_id in record_ids:
                survivor_id = _resolve_alias(aliases, record_id)
                if survivor_id in working_new:
                    held_for_review_ids.add(survivor_id)

        high_by_new: Dict[str, List[PairScore]] = defaultdict(list)
        for pair in cross_high:
            high_by_new[pair.left_id].append(pair)

        working_library = {item.record_id: item for item in original_library}
        library_sources: Dict[str, set[str]] = defaultdict(set)
        library_matches: Dict[str, List[PairScore]] = defaultdict(list)
        retained_new: List[Dict[str, Any]] = []
        primary_match_by_new: Dict[str, PairScore] = {}
        for new_id in sorted(working_new):
            new_experience = working_new[new_id]
            matches = sorted(high_by_new.get(new_id, []), key=_pair_sort_key)
            if not matches:
                if new_id not in held_for_review_ids:
                    retained_new.append(copy.deepcopy(new_experience.raw))
                continue

            primary = matches[0]
            primary_match_by_new[new_id] = primary
            for match in matches:
                match.merged_id = new_id
                match.kept_id = match.right_id
                match.final_survivor_id = match.right_id
                match.action = (
                    "merged_into_library"
                    if match is primary
                    else "alternate_library_match"
                )
            library_experience = working_library[primary.right_id]
            working_library[primary.right_id] = _merge_instructions_into_experience(
                library_experience,
                new_experience,
            )
            library_sources[primary.right_id].update(lineage[new_id])
            library_matches[primary.right_id].append(primary)

        for pair in cross_reviews:
            primary = primary_match_by_new.get(pair.left_id)
            if primary is not None:
                pair.action = "resolved_by_library_match"
                pair.kept_id = primary.right_id
                pair.merged_id = pair.left_id
                pair.final_survivor_id = primary.right_id
            else:
                pair.action = "held_for_review"
        withheld_new_ids = held_for_review_ids - set(primary_match_by_new)

        library_updates: List[LibraryInstructionMerge] = []
        added_instruction_count = 0
        for library_id in sorted(library_sources):
            original = working_library[library_id]
            original_by_id = next(item for item in original_library if item.record_id == library_id)
            original_normalized = set(original_by_id.normalized_instructions)
            added = tuple(
                instruction
                for instruction, normalized in zip(
                    original.instructions,
                    original.normalized_instructions,
                )
                if normalized not in original_normalized
            )
            added_instruction_count += len(added)
            library_updates.append(LibraryInstructionMerge(
                library_experience_id=library_id,
                library_source_ref=original.source_ref,
                source_new_experience_ids=tuple(sorted(library_sources[library_id])),
                added_instructions=added,
                merged_instructions=original.instructions,
                matches=library_matches[library_id],
                parameter_version=self.config.parameter_version,
            ))

        high_pairs = within_high + cross_high
        high_pairs.sort(key=lambda pair: (pair.relation, *_pair_sort_key(pair)))
        review_pairs.sort(key=lambda pair: (pair.relation, pair.left_id, pair.right_id))
        library_updates.sort(key=lambda item: item.library_experience_id)
        report = {
            "started_at": started_at.isoformat(),
            "duration_seconds": round(time.perf_counter() - started, 6),
            "parameter_version": self.config.parameter_version,
            "config": asdict(self.config),
            "input": {
                "new_experiences": len(original_new),
                "library_experiences": len(original_library),
            },
            "output": {
                "new_experiences": len(retained_new),
                "held_for_review": len(withheld_new_ids),
                "within_new_merged": len(original_new) - len(working_new),
                "cross_file_duplicates": len(primary_match_by_new),
                "library_updates": len(library_updates),
                "library_instructions_added": added_instruction_count,
            },
            "candidate_pairs": {
                "within_new": len(within_candidates),
                "new_to_library": len(cross_candidates),
            },
            "decisions": {
                "within_new": _count_decisions(within_pairs),
                "new_to_library": _count_decisions(cross_pairs),
            },
            "bucket_sizes": {
                "new": bucket_sizes(original_new),
                "library": bucket_sizes(original_library),
            },
            "data_issues": _data_issues(original_new, original_library),
            "scoring": dict(self.scorer.stats),
            "embedding": {
                "model": self.config.model,
                "cached_texts": len(self.runtime.cached_embeddings) if self.runtime else 0,
            },
        }
        return DedupResult(
            new_records=retained_new,
            high_confidence_pairs=high_pairs,
            review_pairs=review_pairs,
            library_updates=library_updates,
            report=report,
        )


async def deduplicate_experiences(
    new_records: Sequence[Dict[str, Any]],
    library_records: Sequence[Dict[str, Any]],
    embedding_client: Any = None,
    config: Optional[DedupConfig] = None,
    new_source_name: str = "new",
    library_source_name: str = "library",
    output_dir: str | Path | None = None,
    apply: bool = False,
    resume: bool = True,
    show_progress: bool = False,
) -> DedupResult:
    resolved_config = config or DedupConfig()
    console = None
    if output_dir is not None and show_progress:
        from .console import TqdmProgress

        console = TqdmProgress()
    runtime = (
        DedupRuntime(
            output_dir,
            new_records,
            library_records,
            resolved_config,
            new_source_name,
            library_source_name,
            resume,
            console,
        )
        if output_dir is not None
        else None
    )
    owns_embedding_client = embedding_client is None
    try:
        if runtime is not None:
            runtime.start()
        if embedding_client is None:
            from openai import AsyncOpenAI

            from .config import EMBEDDING_BASE_URL, EMBEDDING_TOKEN

            embedding_client = AsyncOpenAI(
                api_key=EMBEDDING_TOKEN,
                base_url=EMBEDDING_BASE_URL,
            )
        pipeline = ExperienceDedupPipeline(embedding_client, resolved_config, runtime)
        result = await pipeline.adeduplicate(
            new_records,
            library_records,
            new_source_name,
            library_source_name,
        )
        if runtime is not None:
            runtime.phase("finalize", "写入最终去重结果与 HTML 报告", 4)
            result.report["monitoring"] = {
                "state_file": "运行状态.json",
                "events_file": "events.jsonl",
                "progress_html": "progress.html",
                "resume_enabled": resume,
                "run_count": runtime.state["run_count"],
                "console_progress": console is not None,
            }
            write_outputs(result, output_dir, apply=apply)
            runtime.complete(result.report)
        return result
    except BaseException as error:
        if runtime is not None and runtime.state["run_count"] > 0:
            runtime.fail(error)
        raise
    finally:
        try:
            if owns_embedding_client and embedding_client is not None:
                await embedding_client.close()
        finally:
            if console is not None:
                console.close()
