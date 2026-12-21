"""
置信度计算模块
计算生成的 Plan 对某类意图任务成功概率的估计（0-1）。

三层结构：
  1. 统计信号层：簇规模、步数一致性、冗余比例、基线信号、轨迹一致性、
     路径 margin 信号（选中路径相对最优备选的成功率/步数优势）
  2. LLM 评估层：生成时自评 (initial) + 独立评审 (review)，分歧惩罚
  3. 融合层：final = λ·stat_score + (1-λ)·llm_score

margin 信号（path_success_margin / path_step_margin）的设计红线：
  - 回答"选中者赢过备选多少"，不回答"对不对"——正确性判定仍归 LLM Rubric；
  - 合计权重不超过 0.20，绝对量信号仍然主导 stat_score（防"垃圾备选抬高 margin"虚高）；
  - 退化处理：无量化表 → 信号剔除（回归旧行为）；无备选 → 中性 0.7；
    全成功意图 → path_success_margin 剔除（成功率恒 1.0 无区分力）。

所有权重均可配置 (ConfidenceConfig)，预留 Calibrator 接口用于未来接入真实执行标签校准。
"""
import random
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .schemas import EfficientPlan, TrajectoryRecord


def _clip01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


@dataclass
class ConfidenceConfig:
    """置信度计算配置。调整权重即可改变评估侧重点。"""
    # 信号层权重（统计信号 → stat_score，内部自动归一化，不要求和为 1）
    # margin 设计：path_step_margin 接管原 reduction_potential 的职责（更贴近决策的细粒度版本），
    # margin 合计 0.20 封顶；path_support_share 暂不引入（待 margin 信号表现验证后再定）
    signal_weights: Dict[str, float] = field(default_factory=lambda: {
        "cluster_size": 0.15,
        "step_consistency": 0.20,
        "redundancy_ratio": 0.20,
        "baseline_signal": 0.10,
        "trajectory_consistency": 0.20,
        "path_step_margin": 0.10,
        "path_success_margin": 0.10,
    })
    # LLM 层：llm_score = alpha * initial + (1 - alpha) * review
    alpha: float = 0.3
    # 融合层：final = lambda_ * stat_score + (1 - lambda_) * llm_score
    lambda_: float = 0.3
    # 分歧惩罚：|initial - review| > disagreement_threshold 时开始扣减
    disagreement_threshold: float = 0.2
    disagreement_penalty: float = 0.15
    # 过滤阈值：confidence < threshold → filtered = True
    threshold: float = 0.7

OPTIMAL_CLUSTER_SIZE = 20
MINIMUM_SCORE = 0.3
def cluster_size_score(total: int, optimal_cluster_size: int=OPTIMAL_CLUSTER_SIZE, minimal_score: float=MINIMUM_SCORE) -> float:
    """
    簇规模信号：轨迹数越多越可信（平滑递增，20+ 视为满分）。
    分数被非线性映射到 [0.4, 1.0] 区间，避免少量轨迹得分过低。
    """
    if total <= 0:
        return 0.4
    # 1. 限制最大计算值为 20
    capped_total = min(total, optimal_cluster_size)
    # 2. 计算基础比例 (0.0 ~ 1.0)
    base_ratio = capped_total / float(optimal_cluster_size)
    # 3. 引入平方根进行非线性平滑，提权小数值
    smooth_ratio = base_ratio ** 0.5
    # 4. 映射到 0.4 ~ 1.0 的范围
    score = minimal_score + 0.6 * smooth_ratio

    return _clip01(score)


def step_consistency_score(step_counts: List[int], minimum_score:float=MINIMUM_SCORE) -> float:
    """
    步数一致性信号：变异系数越小越稳定。
    通过平滑的非线性映射，避免正常波动导致分数断崖式下跌，下限控制在 0.4。
    """
    if len(step_counts) < 2:
        return 0.7
    avg = float(np.mean(step_counts))
    if avg <= 0:
        return 0.4  # 异常情况（如步数全为0），触发最低分保底
    # 1. 计算变异系数 CV
    cv = float(np.std(step_counts)) / avg
    # 2. 封顶 CV（假设 CV >= 1.0 也就是标准差大于等于均值时，视为极度不稳定，给最低分）
    capped_cv = min(cv, 1.0)
    # 3. 计算基础一致性度 (1.0 代表完美一致，0.0 代表极度离散)
    base_consistency = 1.0 - capped_cv
    # 4. 引入平方根平滑（对轻微和中度的波动更加宽容）
    smooth_consistency = base_consistency ** 0.5
    # 5. 映射到 0.4 ~ 1.0 区间
    score = minimum_score + 0.6 * smooth_consistency

    return _clip01(score)


def path_success_margin_score(margin_inputs: Optional[Dict[str, Any]]) -> Optional[float]:
    """成功率 margin 信号：选中路径相对最优备选的成功率优势（裸比例口径）。

    退化契约（返回 None = 信号剔除，调用方不加入 signals 字典）：
      - 量化表缺失 / 无备选 → None（不给中性分，回归纯绝对量行为）；
      - 全成功意图（所有类型成功率恒 1.0）→ None（无区分力的假验证信号必须剔除）。
    负 margin（选中者成功率劣于备选）深度跌破 0.4，与决策一致性告警联动。
    """
    if not margin_inputs:
        return None
    if margin_inputs.get("all_success"):
        return None
    margin = float(margin_inputs.get("success_margin", 0.0))
    # margin ∈ [-1, 1]，映射到 0.4 + 0.6·margin 后再截断
    return _clip01(0.4 + 0.6 * margin)


def path_step_margin_score(margin_inputs: Optional[Dict[str, Any]]) -> Optional[float]:
    """步数 margin 信号：选中路径相对最短备选的有效主干步数优势。

    退化契约同 path_success_margin_score（返回 None = 信号剔除）。
    """
    if not margin_inputs:
        return None
    margin = float(margin_inputs.get("step_margin", 0.0))
    return _clip01(0.4 + 0.6 * margin)


def redundancy_ratio_score(
        total_trajectories: int, redundant_count: int,
        total_steps: int = 0, redundant_step_count: Optional[int] = None,
) -> float:
    """冗余比例信号：冗余步骤占比越低越好。

    口径（真实产物复盘修订）：优先用**步骤级占比**——冗余诊断标记覆盖的步骤数
    占簇内总步骤数的比例。旧口径（被标冗余轨迹数/总轨迹数）在"所有轨迹都带
    或多或少冗余"的真实数据下饱和为 0，把含轻微噪声的最优轨迹与重度探索轨迹
    一律打满惩罚。步骤级占比能区分"少量噪声"与"重度冗余"。

    无法按步骤计量（redundant_steps 为空或解析不出步数，redundant_step_count=None）
    时回退旧轨迹级口径。
    """
    if total_trajectories <= 0:
        return 0.5
    # 步骤级口径：冗余诊断标记覆盖的步数 / 簇内总步数
    if total_steps > 0 and redundant_step_count is not None and redundant_step_count >= 0:
        return _clip01(1.0 - redundant_step_count / total_steps)
    # 回退：轨迹级口径（被标冗余轨迹数 / 总轨迹数）
    return _clip01(1.0 - redundant_count / total_trajectories)


def baseline_signal_score(has_baseline: bool, diff_improved: Optional[bool]) -> float:
    """基线信号：有基线且补丁评审通过 → 高分；从零生成 → 中性"""
    if not has_baseline:
        return 0.7
    if diff_improved is None:
        return 0.7
    return 0.9 if diff_improved else 0.4


def _action_seq_similarity(actions_a: List[str], actions_b: List[str]) -> float:
    """两条动作序列的相似度：最长公共前缀 + 动作集合 Jaccard"""
    if not actions_a or not actions_b:
        return 0.0
    max_len = max(len(actions_a), len(actions_b))
    prefix = 0
    for a, b in zip(actions_a, actions_b):
        if a == b:
            prefix += 1
        else:
            break
    prefix_score = prefix / max_len
    set_a, set_b = set(actions_a), set(actions_b)
    union = len(set_a | set_b)
    jaccard = (len(set_a & set_b) / union) if union else 0.0
    return 0.5 * prefix_score + 0.5 * jaccard


def trajectory_consistency_score(
        trajectories: List[TrajectoryRecord], max_pairs: int = 50,
        seed: int = 42,
) -> float:
    """簇内轨迹一致性：平均 pairwise 动作序列相似度（抽样控制成本）。

    带显式种子（独立 Random 实例，不污染全局 random 状态），
    保证量化表与置信度信号层的快照测试可复现。
    """
    action_lists = [t.get_actions() for t in trajectories if t.get_actions()]
    if len(action_lists) < 2:
        return 0.5
    pairs = [(i, j) for i in range(len(action_lists)) for j in range(i + 1, len(action_lists))]
    if len(pairs) > max_pairs:
        rng = random.Random(seed)
        pairs = rng.sample(pairs, max_pairs)
    scores = [_action_seq_similarity(action_lists[i], action_lists[j]) for i, j in pairs]
    return _clip01(float(np.mean(scores)))


def _pattern_field(pattern: Any, name: str, default: Any = None) -> Any:
    """兼容 dataclass 与 dict 两种冗余诊断形态读取字段（后者用于产物 JSON 回放）。"""
    if isinstance(pattern, dict):
        return pattern.get(name, default)
    return getattr(pattern, name, default)


def _redundant_step_count(redundant_patterns: List[Any]) -> Optional[int]:
    """从冗余诊断的 redundant_steps 字段解析被标记覆盖的步骤数（口径：去重步序数）。

    redundant_steps 形如 ["动作1到动作5", "动作9到动作10"] 或 ["动作3"]。
    只计可解析出步序的部分；无法解析任何步序时返回 None（调用方回退轨迹级口径）。
    区间与散点先收集步序再去重，避免 "动作1到动作5" 与 "动作3" 重复计数。
    """
    covered: set = set()
    range_re = re.compile(r"动作\s*(\d+)\s*(?:到|至|-|~)\s*动作?\s*(\d+)")
    single_re = re.compile(r"动作\s*(\d+)")
    for p in redundant_patterns:
        steps = _pattern_field(p, "redundant_steps") or []
        for s in steps:
            if not isinstance(s, str):
                continue
            m = range_re.search(s)
            if m:
                lo, hi = int(m.group(1)), int(m.group(2))
                if lo <= hi:
                    covered.update(range(lo, hi + 1))
                    continue
            m = single_re.search(s)
            if m:
                covered.add(int(m.group(1)))
    return len(covered) if covered else None


def compute_stat_score(
        config: ConfidenceConfig,
        total_trajectories: int,
        step_counts: List[int],
        redundant_patterns: List[Any],
        has_baseline: bool,
        diff_improved: Optional[bool],
        trajectories: List[TrajectoryRecord],
        margin_inputs: Optional[Dict[str, Any]] = None,
        chosen_intra_consistency: Optional[float] = None,
) -> Tuple[float, Dict[str, float]]:
    """统计信号层：计算加权统计分，返回 (stat_score, 各信号值 dict)

    margin_inputs 来自 path_quantification.compute_path_margins：
      None / 空 → 两个 margin 信号剔除（量化缺失时回归纯绝对量行为，不注入中性分）；
      全成功意图 → path_success_margin 剔除（无区分力）。

    chosen_intra_consistency（C-1 口径修订）：被选中路径类型的类型内一致性。
      提供时 trajectory_consistency 信号改用该值——簇级 pairwise 一致性把"路径
      多样性"当"不可信"，对天然多类型簇系统性压分；选中类型的内部一致性才是
      "经验依据的轨迹彼此有多稳"的正确口径。簇级值仍写入 breakdown 供参考。
    剔除的信号不进 signals 字典，权重和自动按剩余信号归一。
    """
    redundant_count = sum(
        1 for p in redundant_patterns
        if _pattern_field(p, "redundancy_types") or _pattern_field(p, "redundant_steps")
    )
    # C-2：步骤级冗余口径——冗余诊断标记覆盖的步数 / 簇内总步数；解析不出步数时
    # redundant_step_count=None，redundancy_ratio_score 内部回退轨迹级口径
    total_steps = sum(step_counts) if step_counts else 0
    redundant_step_count = _redundant_step_count(redundant_patterns)
    if total_steps <= 0:
        redundant_step_count = None

    signals = {
        # 尺寸越大越可靠
        "cluster_size": cluster_size_score(total_trajectories),
        # 步骤变异系数越小越可靠
        "step_consistency": step_consistency_score(step_counts),
        # 冗余信号（步骤级口径优先）
        "redundancy_ratio": redundancy_ratio_score(
            total_trajectories, redundant_count,
            total_steps=total_steps, redundant_step_count=redundant_step_count,
        ),
        # 有基线且补丁评审通过 → 高分；从零生成 → 中性
        "baseline_signal": baseline_signal_score(has_baseline, diff_improved),
    }
    cluster_consistency = trajectory_consistency_score(trajectories)
    # C-1：选中类型的类型内一致性优先；缺失时回退簇级口径（兼容旧调用方）
    signals["trajectory_consistency"] = (
        _clip01(chosen_intra_consistency) if chosen_intra_consistency is not None
        else cluster_consistency
    )
    # margin 信号（可选）：返回 None 表示剔除——不进 signals 字典
    success_margin_score = path_success_margin_score(margin_inputs)
    if success_margin_score is not None:
        signals["path_success_margin"] = success_margin_score
    step_margin_score = path_step_margin_score(margin_inputs)
    if step_margin_score is not None:
        signals["path_step_margin"] = step_margin_score
    wsum = sum(config.signal_weights.get(k, 0.0) for k in signals)
    if wsum <= 0:
        stat_score = float(np.mean(list(signals.values())))
    else:
        stat_score = sum(
            config.signal_weights.get(k, 0.0) * v for k, v in signals.items()
        ) / wsum
    signals["cluster_consistency_reference"] = round(cluster_consistency, 4)
    return _clip01(stat_score), signals


def fuse_confidence(
        config: ConfidenceConfig,
        stat_score: float,
        llm_initial: Optional[float],
        llm_review: Optional[float],
) -> Tuple[float, Dict[str, Any]]:
    """融合层：统计分 + 双阶段 LLM 分（含分歧惩罚）"""
    breakdown: Dict[str, Any] = {"stat_score": round(stat_score, 4)}

    llm_score = None
    if llm_initial is not None or llm_review is not None:
        initial = llm_initial if llm_initial is not None else llm_review
        review = llm_review if llm_review is not None else llm_initial
        disagreement = abs(initial - review)
        penalty = 0.0
        if disagreement > config.disagreement_threshold:
            penalty = min(config.disagreement_penalty, disagreement * 0.5)
        llm_score = config.alpha * initial + (1.0 - config.alpha) * review - penalty
        breakdown["llm_initial"] = round(initial, 4)
        breakdown["llm_review"] = round(review, 4)
        breakdown["disagreement"] = round(disagreement, 4)
        breakdown["disagreement_penalty"] = round(penalty, 4)
        breakdown["llm_score"] = round(_clip01(llm_score), 4)

    if llm_score is None:
        final = stat_score
        breakdown["fusion_mode"] = "stat_only"
    else:
        final = config.lambda_ * stat_score + (1.0 - config.lambda_) * _clip01(llm_score)
        breakdown["fusion_mode"] = "hybrid"
    final = _clip01(final)
    return final, breakdown


class Calibrator(ABC):
    """校准器接口（预留）：未来接入真实执行标签后，将推断置信度映射为校准概率"""

    @abstractmethod
    def transform(self, raw_confidence: float) -> float:
        """将原始推断置信度映射为校准后的概率"""
        raise NotImplementedError

    @abstractmethod
    def calibrate(self, samples: List[Tuple[EfficientPlan, int]]) -> None:
        """用 (plan, 真实执行结果 0/1) 样本拟合校准映射"""
        raise NotImplementedError


class NoopCalibrator(Calibrator):
    """恒等校准器：未接入真实数据时原样返回"""

    def transform(self, raw_confidence: float) -> float:
        return raw_confidence

    def calibrate(self, samples: List[Tuple[EfficientPlan, int]]) -> None:
        pass
