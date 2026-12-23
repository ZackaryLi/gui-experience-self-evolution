from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .models import CandidatePair, Decision, DedupConfig, Experience, PairScore
from .normalize import normalize_embedding_text
from .runtime import DedupRuntime


class EmbeddingError(RuntimeError):
    pass


def _normalized_vector_map(vectors: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    result: Dict[str, np.ndarray] = {}
    dimensions = {vector.size for vector in vectors.values()}
    if len(dimensions) > 1:
        raise EmbeddingError("同一批 Embedding 的向量维度不一致")
    for text, vector in vectors.items():
        norm = float(np.linalg.norm(vector))
        if norm == 0:
            raise EmbeddingError("零向量不能计算余弦相似度")
        result[text] = vector / norm
    return result


async def _embed_texts(
    embedding_client: Any,
    texts: Sequence[str],
    model: str,
    batch_size: int,
    runtime: Optional[DedupRuntime] = None,
    phase: str = "",
) -> Dict[str, np.ndarray]:
    unique_texts = sorted({text for text in texts if text})
    if not unique_texts:
        return {}
    cached = runtime.cached_embeddings if runtime is not None else {}
    vectors: Dict[str, np.ndarray] = {
        text: np.asarray(cached[text], dtype=np.float32)
        for text in unique_texts
        if text in cached
    }
    missing_texts = [text for text in unique_texts if text not in vectors]
    if runtime is not None:
        runtime.embedding_started(phase, len(unique_texts), len(vectors), batch_size)
    for batch_index, start in enumerate(range(0, len(missing_texts), batch_size), start=1):
        batch_texts = missing_texts[start:start + batch_size]
        response = await embedding_client.embeddings.create(
            input=batch_texts,
            model=model,
        )
        data = sorted(response.data, key=lambda item: item.index)
        if len(data) != len(batch_texts):
            raise EmbeddingError("Embedding 返回数量与输入数量不一致")
        if [item.index for item in data] != list(range(len(batch_texts))):
            raise EmbeddingError("Embedding 返回索引与输入顺序不一致")
        batch_vectors = [
            np.asarray(item.embedding, dtype=np.float32)
            for item in data
        ]
        for text, vector in zip(batch_texts, batch_vectors):
            vectors[text] = vector
        if runtime is not None:
            runtime.save_embeddings(
                phase,
                batch_texts,
                [vector.tolist() for vector in batch_vectors],
                batch_index,
            )
    return _normalized_vector_map(vectors)


def _task_similarities(
    left_records: Sequence[Experience],
    right_records: Sequence[Experience],
    candidates: Sequence[CandidatePair],
    vectors: Dict[str, np.ndarray],
    block_size: int,
) -> List[Optional[float]]:
    similarities: List[Optional[float]] = [None] * len(candidates)
    for start in range(0, len(candidates), block_size):
        block = candidates[start:start + block_size]
        valid_positions: List[int] = []
        left_vectors: List[np.ndarray] = []
        right_vectors: List[np.ndarray] = []
        for offset, candidate in enumerate(block):
            left = left_records[candidate.left_index]
            right = right_records[candidate.right_index]
            if not left.normalized_task or not right.normalized_task:
                continue
            valid_positions.append(start + offset)
            left_vectors.append(vectors[left.normalized_task])
            right_vectors.append(vectors[right.normalized_task])
        if not valid_positions:
            continue
        left_matrix = np.stack(left_vectors)
        right_matrix = np.stack(right_vectors)
        scores = np.einsum("ij,ij->i", left_matrix, right_matrix)
        for position, score in zip(valid_positions, scores):
            similarities[position] = float(score)
    return similarities


def _instruction_texts(experience: Experience) -> Tuple[str, ...]:
    return tuple(
        normalized
        for normalized in (normalize_embedding_text(item) for item in experience.instructions)
        if normalized
    )


def _instruction_metrics(
    left: Experience,
    right: Experience,
    vectors: Dict[str, np.ndarray],
    hit_threshold: float,
) -> Tuple[float, float, float]:
    left_texts = _instruction_texts(left)
    right_texts = _instruction_texts(right)
    left_matrix = np.stack([vectors[text] for text in left_texts])
    right_matrix = np.stack([vectors[text] for text in right_texts])
    similarities = left_matrix @ right_matrix.T
    left_best = similarities.max(axis=1)
    right_best = similarities.max(axis=0)
    c_left = float(left_best.mean())
    c_right = float(right_best.mean())
    r_left = float((left_best >= hit_threshold).mean())
    r_right = float((right_best >= hit_threshold).mean())
    c_sym = (c_left + c_right) / 2
    r_sym = (r_left + r_right) / 2
    return c_sym, r_sym, 0.5 * c_sym + 0.5 * r_sym


def content_nodes(content: str) -> List[str]:
    return [
        normalized
        for normalized in (
            normalize_embedding_text(node)
            for node in content.split("->")
        )
        if normalized
    ]


def content_similarity(left: str, right: str) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    left_nodes = content_nodes(left)
    right_nodes = content_nodes(right)
    if not left_nodes or not right_nodes:
        return None, None, None
    left_set = set(left_nodes)
    right_set = set(right_nodes)
    union = left_set | right_set
    jaccard = len(left_set & right_set) / len(union) if union else 0.0

    previous = [0] * (len(right_nodes) + 1)
    for left_node in left_nodes:
        current = [0]
        for index, right_node in enumerate(right_nodes, start=1):
            if left_node == right_node:
                current.append(previous[index - 1] + 1)
            else:
                current.append(max(previous[index], current[-1]))
        previous = current
    lcs = previous[-1] / max(len(left_nodes), len(right_nodes))
    return float(jaccard), float(lcs), float(max(jaccard, lcs))


def _base_pair(
    left: Experience,
    right: Experience,
    candidate: CandidatePair,
    relation: str,
) -> PairScore:
    return PairScore(
        left_id=left.record_id,
        right_id=right.record_id,
        left_source_ref=left.source_ref,
        right_source_ref=right.source_ref,
        relation=relation,
        app_scopes=candidate.app_scopes,
        decision=Decision.INSUFFICIENT,
        left_record=left.raw,
        right_record=right.raw,
    )


def _classify(
    pair: PairScore,
    left: Experience,
    right: Experience,
    config: DedupConfig,
) -> None:
    reasons: List[str] = []
    if pair.s_task is not None and pair.s_inst is not None:
        pair.s_final = (
            config.task_weight * pair.s_task
            + config.instruction_weight * pair.s_inst
        )
        high_confidence = (
            pair.s_task >= config.task_threshold
            and pair.s_final >= config.duplicate_threshold
        )
        if high_confidence:
            pair.decision = Decision.DUPLICATE
            reasons.extend(["TASK_THRESHOLD", "FINAL_THRESHOLD"])
            jaccard, lcs, similarity = content_similarity(left.content, right.content)
            pair.content_jaccard = jaccard
            pair.content_lcs = lcs
            pair.content_similarity = similarity
            if config.generic_cross_app_review and (left.is_generic != right.is_generic):
                pair.decision = Decision.REVIEW
                reasons.append("GENERIC_CROSS_APP_REVIEW_ONLY")
            elif config.content_guard_enabled:
                if similarity is None and config.content_guard_missing_review:
                    pair.decision = Decision.REVIEW
                    reasons.append("CONTENT_GUARD_UNAVAILABLE")
                elif similarity is not None and similarity < config.content_guard_threshold:
                    pair.decision = Decision.REVIEW
                    reasons.append("CONTENT_GUARD_DOWNGRADED")
            pair.reasons = tuple(reasons)
            return

        if (
            pair.s_final >= config.review_threshold
            or pair.s_task >= config.task_review_threshold
        ):
            pair.decision = Decision.REVIEW
            if pair.s_final >= config.review_threshold:
                reasons.append("FINAL_REVIEW_THRESHOLD")
            if pair.s_task >= config.task_review_threshold:
                reasons.append("TASK_REVIEW_THRESHOLD")
        else:
            pair.decision = Decision.DISTINCT
            reasons.append("BELOW_REVIEW_THRESHOLD")
        pair.reasons = tuple(reasons)
        return

    if pair.s_task is None:
        reasons.append("TASK_MISSING")
    if pair.s_inst is None:
        reasons.append("INSTRUCTIONS_MISSING_OR_NOT_COMPUTED")
    if pair.s_task is not None and pair.s_task >= config.task_review_threshold:
        pair.decision = Decision.REVIEW
        reasons.append("TASK_REVIEW_THRESHOLD")
    elif pair.s_inst is not None and pair.s_inst >= config.instruction_hit_threshold:
        pair.decision = Decision.REVIEW
        reasons.append("INSTRUCTION_REVIEW_THRESHOLD")
    else:
        pair.decision = Decision.INSUFFICIENT
    pair.reasons = tuple(reasons)


def _classify_within_task(pair: PairScore, config: DedupConfig) -> None:
    if pair.s_task is None:
        pair.decision = Decision.INSUFFICIENT
        pair.reasons = ("TASK_MISSING",)
    elif pair.s_task >= config.within_task_merge_threshold:
        pair.decision = Decision.DUPLICATE
        pair.reasons = ("WITHIN_TASK_MERGE_THRESHOLD",)
    else:
        pair.decision = Decision.DISTINCT
        pair.reasons = ("WITHIN_TASK_BELOW_MERGE_THRESHOLD",)


class PairwiseScorer:
    def __init__(
        self,
        embedding_client: Any,
        config: DedupConfig,
        runtime: Optional[DedupRuntime] = None,
    ) -> None:
        self.embedding_client = embedding_client
        self.config = config
        self.runtime = runtime
        self.stats = {
            "candidate_pairs": 0,
            "instruction_pairs_computed": 0,
            "pruned_pairs": 0,
        }

    async def score_candidates(
        self,
        left_records: Sequence[Experience],
        right_records: Sequence[Experience],
        candidates: Sequence[CandidatePair],
        relation: str,
    ) -> List[PairScore]:
        if self.runtime is not None:
            self.runtime.phase(
                relation,
                f"开始 {relation} 评分，共 {len(candidates)} 个候选经验对",
                1 if relation == "within_new" else 3,
                candidates=len(candidates),
            )
        if not candidates:
            return []
        self.stats["candidate_pairs"] += len(candidates)
        task_texts = [item.normalized_task for item in left_records]
        task_texts.extend(item.normalized_task for item in right_records)
        task_vectors = await _embed_texts(
            self.embedding_client,
            task_texts,
            self.config.model,
            self.config.embedding_batch_size,
            self.runtime,
            f"{relation}.task",
        )
        task_scores = _task_similarities(
            left_records,
            right_records,
            candidates,
            task_vectors,
            self.config.pair_block_size,
        )

        pairs = [
            _base_pair(
                left_records[candidate.left_index],
                right_records[candidate.right_index],
                candidate,
                relation,
            )
            for candidate in candidates
        ]
        for pair, s_task in zip(pairs, task_scores):
            pair.s_task = s_task

        if relation == "within_new":
            for pair in pairs:
                _classify_within_task(pair, self.config)
            return pairs

        instruction_candidate_positions: List[int] = []
        for position, candidate in enumerate(candidates):
            pair = pairs[position]
            left = left_records[candidate.left_index]
            right = right_records[candidate.right_index]
            if not left.instructions or not right.instructions:
                continue
            if pair.s_task is not None:
                upper_bound = (
                    self.config.task_weight * pair.s_task
                    + self.config.instruction_weight
                )
                if (
                    upper_bound < self.config.review_threshold
                    and pair.s_task < self.config.task_review_threshold
                ):
                    pair.decision = Decision.DISTINCT
                    pair.reasons = ("BELOW_REVIEW_UPPER_BOUND",)
                    self.stats["pruned_pairs"] += 1
                    continue
            instruction_candidate_positions.append(position)

        instruction_texts: List[str] = []
        for position in instruction_candidate_positions:
            candidate = candidates[position]
            instruction_texts.extend(_instruction_texts(left_records[candidate.left_index]))
            instruction_texts.extend(_instruction_texts(right_records[candidate.right_index]))
        instruction_vectors = await _embed_texts(
            self.embedding_client,
            instruction_texts,
            self.config.model,
            self.config.embedding_batch_size,
            self.runtime,
            f"{relation}.instructions",
        )

        for position in instruction_candidate_positions:
            candidate = candidates[position]
            pair = pairs[position]
            left = left_records[candidate.left_index]
            right = right_records[candidate.right_index]
            c_sym, r_sym, s_inst = _instruction_metrics(
                left,
                right,
                instruction_vectors,
                self.config.instruction_hit_threshold,
            )
            pair.c_sym = c_sym
            pair.r_sym = r_sym
            pair.s_inst = s_inst
            self.stats["instruction_pairs_computed"] += 1

        for pair, candidate in zip(pairs, candidates):
            if pair.decision == Decision.DISTINCT and pair.reasons == ("BELOW_REVIEW_UPPER_BOUND",):
                continue
            _classify(
                pair,
                left_records[candidate.left_index],
                right_records[candidate.right_index],
                self.config,
            )
        return pairs
