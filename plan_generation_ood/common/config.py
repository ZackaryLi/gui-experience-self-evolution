from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple


@dataclass(frozen=True)
class OODTriageConfig:
    b_dominant_ratio: float = 0.6
    d_dominant_ratio: float = 0.5
    instruction_issue_ratio: float = 0.5
    majority_ratio: float = 0.5
    # 场景筛选表：category 落在此列表内的意图直接标记 SCENE_EXCLUDED，
    # 后续所有阶段（价值判断/编排）跳过。默认排除路由阶段的两个无效桶。
    excluded_categories: Tuple[str, ...] = ("无效指令", "待分类")

    def __post_init__(self):
        for name in (
            "b_dominant_ratio",
            "d_dominant_ratio",
            "instruction_issue_ratio",
            "majority_ratio",
        ):
            value = getattr(self, name)
            if not 0.0 < value < 1.0:
                raise ValueError(f"{name} 必须在 0 和 1 之间，实际为 {value}")
        if not isinstance(self.excluded_categories, tuple):
            raise ValueError("excluded_categories 必须是字符串元组")
        if any(
            not isinstance(item, str) or not item.strip()
            for item in self.excluded_categories
        ):
            raise ValueError("excluded_categories 不能包含空字符串")

    def is_category_excluded(self, category: str) -> bool:
        """判断 category 是否被场景筛选表排除（首尾空白忽略）。"""
        normalized = (category or "").strip()
        return normalized in self.excluded_categories

    def to_dict(self) -> Dict[str, Any]:
        return {
            "b_dominant_ratio": self.b_dominant_ratio,
            "d_dominant_ratio": self.d_dominant_ratio,
            "d_comparison": ">",
            "instruction_issue_ratio": self.instruction_issue_ratio,
            "majority_ratio": self.majority_ratio,
            "excluded_categories": list(self.excluded_categories),
        }


@dataclass(frozen=True)
class OODBaselineConfig:
    instruction_sample_size: int = 3
    attempts_per_instruction: int = 2
    random_seed: int = 0

    def __post_init__(self):
        for name in ("instruction_sample_size", "attempts_per_instruction"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} 必须是正整数")
        if isinstance(self.random_seed, bool) or not isinstance(self.random_seed, int):
            raise ValueError("random_seed 必须是整数")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "instruction_sample_size": self.instruction_sample_size,
            "attempts_per_instruction": self.attempts_per_instruction,
            "random_seed": self.random_seed,
        }


@dataclass(frozen=True)
class OODBatchValueConfig:
    min_llm_confidence: float = 0.6
    max_llm_attempts: int = 2
    max_total_attempts: Optional[int] = None

    def __post_init__(self):
        if (
            isinstance(self.min_llm_confidence, bool)
            or not isinstance(self.min_llm_confidence, (int, float))
            or not 0.0 <= self.min_llm_confidence <= 1.0
        ):
            raise ValueError("min_llm_confidence 必须位于 0 和 1 之间")
        for name in ("max_llm_attempts", "max_total_attempts"):
            value = getattr(self, name)
            if value is None and name == "max_total_attempts":
                continue
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} 必须是正整数" + ("或 None" if name == "max_total_attempts" else ""))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "min_llm_confidence": self.min_llm_confidence,
            "max_llm_attempts": self.max_llm_attempts,
            "max_total_attempts": self.max_total_attempts,
        }


@dataclass(frozen=True)
class OODPatchGeneratorConfig:
    max_invalid_responses: int = 2
    temperature: float = 0.1

    def __post_init__(self):
        if (
            isinstance(self.max_invalid_responses, bool)
            or not isinstance(self.max_invalid_responses, int)
            or self.max_invalid_responses <= 0
        ):
            raise ValueError("max_invalid_responses 必须是正整数")
        if (
            isinstance(self.temperature, bool)
            or not isinstance(self.temperature, (int, float))
            or not 0.0 <= self.temperature <= 2.0
        ):
            raise ValueError("temperature 必须位于 0 和 2 之间")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "max_invalid_responses": self.max_invalid_responses,
            "temperature": self.temperature,
        }


@dataclass(frozen=True)
class OODBaselineAnalysisConfig:
    max_invalid_responses: int = 2
    min_verdict_confidence: float = 0.6
    temperature: float = 0.1

    def __post_init__(self):
        if (
            isinstance(self.max_invalid_responses, bool)
            or not isinstance(self.max_invalid_responses, int)
            or self.max_invalid_responses <= 0
        ):
            raise ValueError("max_invalid_responses 必须是正整数")
        for name in ("min_verdict_confidence", "temperature"):
            value = getattr(self, name)
            upper = 1.0 if name == "min_verdict_confidence" else 2.0
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not 0.0 <= value <= upper
            ):
                raise ValueError(f"{name} 必须位于 0 和 {upper} 之间")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "max_invalid_responses": self.max_invalid_responses,
            "min_verdict_confidence": self.min_verdict_confidence,
            "temperature": self.temperature,
        }


@dataclass(frozen=True)
class OODRecoveryValueConfig:
    max_invalid_responses: int = 2
    min_llm_confidence: float = 0.6
    temperature: float = 0.1

    def __post_init__(self):
        if (
            isinstance(self.max_invalid_responses, bool)
            or not isinstance(self.max_invalid_responses, int)
            or self.max_invalid_responses <= 0
        ):
            raise ValueError("max_invalid_responses 必须是正整数")
        for name in ("min_llm_confidence", "temperature"):
            value = getattr(self, name)
            upper = 1.0 if name == "min_llm_confidence" else 2.0
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not 0.0 <= value <= upper
            ):
                raise ValueError(f"{name} 必须位于 0 和 {upper} 之间")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "max_invalid_responses": self.max_invalid_responses,
            "min_llm_confidence": self.min_llm_confidence,
            "temperature": self.temperature,
        }


@dataclass(frozen=True)
class OODInitialExperienceConfig:
    max_invalid_responses: int = 2
    temperature: float = 0.1

    def __post_init__(self):
        if (
            isinstance(self.max_invalid_responses, bool)
            or not isinstance(self.max_invalid_responses, int)
            or self.max_invalid_responses <= 0
        ):
            raise ValueError("max_invalid_responses 必须是正整数")
        if (
            isinstance(self.temperature, bool)
            or not isinstance(self.temperature, (int, float))
            or not 0.0 <= self.temperature <= 2.0
        ):
            raise ValueError("temperature 必须位于 0 和 2 之间")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "max_invalid_responses": self.max_invalid_responses,
            "temperature": self.temperature,
        }


@dataclass(frozen=True)
class OODRecoveryAgentConfig:
    max_tool_rounds: int = 4
    max_invalid_responses: int = 2
    hook_timeout_seconds: float = 10.0

    def __post_init__(self):
        for name in ("max_tool_rounds", "max_invalid_responses"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} 必须是整数")
        if self.max_tool_rounds < 0:
            raise ValueError("max_tool_rounds 不能小于 0")
        if self.max_invalid_responses <= 0:
            raise ValueError("max_invalid_responses 必须大于 0")
        if (
            isinstance(self.hook_timeout_seconds, bool)
            or not isinstance(self.hook_timeout_seconds, (int, float))
            or self.hook_timeout_seconds <= 0
        ):
            raise ValueError("hook_timeout_seconds 必须是正数")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "max_tool_rounds": self.max_tool_rounds,
            "max_invalid_responses": self.max_invalid_responses,
            "hook_timeout_seconds": self.hook_timeout_seconds,
        }


@dataclass(frozen=True)
class OODExperimentConfig:
    max_experiments: int = 6
    max_attempts_per_experiment: int = 6
    max_total_attempts: int = 24
    runner_timeout_sec: int = 600
    tool_timeout_seconds: float = 3900.0

    def __post_init__(self):
        for name in (
            "max_experiments",
            "max_attempts_per_experiment",
            "max_total_attempts",
            "runner_timeout_sec",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} 必须是正整数")
        if (
            isinstance(self.tool_timeout_seconds, bool)
            or not isinstance(self.tool_timeout_seconds, (int, float))
            or self.tool_timeout_seconds <= 0
        ):
            raise ValueError("tool_timeout_seconds 必须是正数")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "max_experiments": self.max_experiments,
            "max_attempts_per_experiment": self.max_attempts_per_experiment,
            "max_total_attempts": self.max_total_attempts,
            "runner_timeout_sec": self.runner_timeout_sec,
            "tool_timeout_seconds": self.tool_timeout_seconds,
        }
