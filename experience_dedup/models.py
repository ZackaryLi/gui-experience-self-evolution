from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


class ExperienceDataError(ValueError):
    pass


class Decision(str, Enum):
    DUPLICATE = "duplicate"
    REVIEW = "review"
    DISTINCT = "distinct"
    INSUFFICIENT = "insufficient"


@dataclass(frozen=True)
class DedupConfig:
    model: str = "bge-m3"
    instruction_hit_threshold: float = 0.85
    task_weight: float = 0.65
    instruction_weight: float = 0.35
    task_threshold: float = 0.78
    duplicate_threshold: float = 0.80
    review_threshold: float = 0.70
    task_review_threshold: float = 0.90
    content_guard_enabled: bool = False
    content_guard_threshold: float = 0.20
    content_guard_missing_review: bool = False
    generic_cross_app_review: bool = True
    pair_block_size: int = 512
    embedding_batch_size: int = 64
    embedding_max_concurrency: int = 4
    embedding_max_retries: int = 3
    normalization_version: str = "1"
    parameter_version: str = "v2.0"

    def __post_init__(self) -> None:
        if self.task_weight < 0 or self.instruction_weight < 0:
            raise ValueError("相似度权重不能为负数")
        if not math.isclose(
            self.task_weight + self.instruction_weight,
            1.0,
            abs_tol=1e-9,
        ):
            raise ValueError("task 与 instructions 权重之和必须为 1")
        for name in (
            "instruction_hit_threshold",
            "task_threshold",
            "duplicate_threshold",
            "review_threshold",
            "task_review_threshold",
            "content_guard_threshold",
        ):
            value = getattr(self, name)
            if not 0 <= value <= 1:
                raise ValueError(f"{name} 必须位于 [0, 1]")
        if self.review_threshold > self.duplicate_threshold:
            raise ValueError("疑似阈值不能高于高置信阈值")
        if self.pair_block_size <= 0 or self.embedding_batch_size <= 0:
            raise ValueError("批大小必须为正整数")
        if self.embedding_max_concurrency <= 0 or self.embedding_max_retries <= 0:
            raise ValueError("并发数和重试次数必须为正整数")
        if not self.model.strip():
            raise ValueError("Embedding 模型名不能为空")


@dataclass
class Experience:
    key: str
    source_ref: str
    raw: Dict[str, Any]
    bundles: Tuple[str, ...]
    app_names: Tuple[str, ...]
    task: str
    normalized_task: str
    instructions: Tuple[str, ...]
    normalized_instructions: Tuple[str, ...]
    content: str
    confidence: Optional[float]
    date: str
    is_generic: bool = False
    generated_key: bool = False
    issues: Tuple[str, ...] = ()

    @property
    def record_id(self) -> str:
        for field_name in ("_id", "task_id"):
            value = self.raw.get(field_name)
            if value is not None and str(value).strip():
                return str(value).strip()
        return self.key


@dataclass
class CandidatePair:
    left_index: int
    right_index: int
    app_scopes: Tuple[str, ...]


@dataclass
class PairScore:
    left_id: str
    right_id: str
    left_source_ref: str
    right_source_ref: str
    relation: str
    app_scopes: Tuple[str, ...]
    decision: Decision
    s_task: Optional[float] = None
    c_sym: Optional[float] = None
    r_sym: Optional[float] = None
    s_inst: Optional[float] = None
    s_final: Optional[float] = None
    content_jaccard: Optional[float] = None
    content_lcs: Optional[float] = None
    content_similarity: Optional[float] = None
    reasons: Tuple[str, ...] = ()
    action: str = ""
    kept_id: str = ""
    merged_id: str = ""
    final_survivor_id: str = ""
    left_record: Optional[Dict[str, Any]] = field(default=None, repr=False)
    right_record: Optional[Dict[str, Any]] = field(default=None, repr=False)

    def to_dict(self, include_records: bool = False) -> Dict[str, Any]:
        def rounded(value: Optional[float]) -> Optional[float]:
            return None if value is None else round(value, 6)

        result: Dict[str, Any] = {
            "left_id": self.left_id,
            "right_id": self.right_id,
            "left_source_ref": self.left_source_ref,
            "right_source_ref": self.right_source_ref,
            "relation": self.relation,
            "app_scopes": list(self.app_scopes),
            "decision": self.decision.value,
            "S_task": rounded(self.s_task),
            "C_sym": rounded(self.c_sym),
            "R_sym": rounded(self.r_sym),
            "S_inst": rounded(self.s_inst),
            "S_final": rounded(self.s_final),
            "content_jaccard": rounded(self.content_jaccard),
            "content_lcs": rounded(self.content_lcs),
            "content_similarity": rounded(self.content_similarity),
            "reasons": list(self.reasons),
            "action": self.action,
            "kept_id": self.kept_id,
            "merged_id": self.merged_id,
            "final_survivor_id": self.final_survivor_id,
        }
        if include_records:
            result["left_record"] = self.left_record
            result["right_record"] = self.right_record
        return result


@dataclass
class LibraryInstructionMerge:
    library_experience_id: str
    library_source_ref: str
    source_new_experience_ids: Tuple[str, ...]
    added_instructions: Tuple[str, ...]
    merged_instructions: Tuple[str, ...]
    matches: List[PairScore]
    parameter_version: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "library_experience_id": self.library_experience_id,
            "library_source_ref": self.library_source_ref,
            "source_new_experience_ids": list(self.source_new_experience_ids),
            "added_instructions": list(self.added_instructions),
            "merged_instructions": list(self.merged_instructions),
            "matches": [match.to_dict() for match in self.matches],
            "parameter_version": self.parameter_version,
        }


@dataclass
class DedupResult:
    new_records: List[Dict[str, Any]]
    high_confidence_pairs: List[PairScore]
    review_pairs: List[PairScore]
    library_updates: List[LibraryInstructionMerge]
    report: Dict[str, Any]
