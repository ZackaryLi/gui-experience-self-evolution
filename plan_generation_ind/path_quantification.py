"""
路径类型量化模块
从"轨迹 → 路径类型"分配表出发，对每种执行路径类型做确定性量化统计：
支持数、成功率、步骤统计、类型内一致性，以及被选中路径相对备选的 margin 信号。

设计约束（见 docs/plan_generation_ind-黄金路径量化提取-改造计划.md 〇-2）：
  - 本模块必须可独立 import 单测：不得 import pipeline.py、不得在模块级读取配置；
  - 只依赖 schemas.py 与标准库 / numpy；
  - 一致性抽样的随机性必须带种子（默认 42），保证量化表可快照测试。

统计口径约定（〇-6，2026-12-21 修订）：
  - 原始步数取 TrajectoryRecord.step_count 的分布统计；
  - 有效主干交互数取该类型代表动作序列的长度（stage-1 已输出清洗后的主干序列），程序推导；
  - 成功率为**裸比例** success_count / support：是多少就是多少（1成功/0失败 = 100%）。
    证据强度的区分由 low_support 标记（support ≤ 2）承担，不再使用 Laplace 平滑——
    平滑会把全成功类型压到 0.667~0.955，与"全部成功"的直觉语义不符；
  - 失败且被判为"中断"的轨迹归中断类型，与完整路径类型分开统计。
"""
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .schemas import TrajectoryRecord

# 默认抽样种子：与 pipeline.random_sampling 的固定种子保持一致（可复现）
DEFAULT_SAMPLING_SEED = 42
# 低支持类型阈值：类型内有效轨迹数小于等于该值时标记 low_support
LOW_SUPPORT_THRESHOLD = 2
# pairwise 一致性计算的最大抽样对数（控制计算成本）
MAX_CONSISTENCY_PAIRS = 50
# 同主干判定阈值：两个类型的代表序列相似度达到该值即视为同一执行路径（margin 竞争集过滤用）
SAME_BACKBONE_SIMILARITY_THRESHOLD = 0.9


def _clip01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def extract_task_status(raw_data: Dict[str, Any], default: str = "success") -> str:
    """从路由产物的原始记录中提取 Verdict 完成状态。

    数据契约（trajectory_routing_pipeline 意图级再分流产物）：
      verdict.completion_status，取值枚举以真实样本为准（completed/failed/...）。
    任何缺失、类型异常、空值都回退 default（保持对旧输入文件的向后兼容）。
    """
    verdict = raw_data.get("verdict")
    if not isinstance(verdict, dict):
        return default
    status = verdict.get("completion_status")
    if not isinstance(status, str) or not status.strip():
        return default
    normalized = status.strip().lower()
    # 归一化为下游已消费的 success/failed 词汇
    if normalized in ("completed", "complete", "success", "finished"):
        return "success"
    if normalized in ("failed", "fail", "failure", "incomplete", "unfinished"):
        return "failed"
    return normalized


def _action_seq_similarity(actions_a: Sequence[str], actions_b: Sequence[str]) -> float:
    """两条动作序列的相似度：最长公共前缀 + 动作集合 Jaccard（与 confidence.py 同口径）"""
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


def intra_consistency_score(
        action_lists: List[List[str]], max_pairs: int = MAX_CONSISTENCY_PAIRS,
        seed: int = DEFAULT_SAMPLING_SEED,
) -> float:
    """类型内动作序列一致性：平均 pairwise 相似度（带种子抽样，可复现）。

    与 confidence.trajectory_consistency_score 同口径，区别仅在于：
    1) 抽样使用独立 Random 实例（不污染全局 random 状态）；
    2) 显式种子参数，保证量化表可快照测试。
    """
    if len(action_lists) < 2:
        return 0.5
    pairs = [(i, j) for i in range(len(action_lists)) for j in range(i + 1, len(action_lists))]
    if len(pairs) > max_pairs:
        rng = random.Random(seed)
        pairs = rng.sample(pairs, max_pairs)
    scores = [_action_seq_similarity(action_lists[i], action_lists[j]) for i, j in pairs]
    return _clip01(float(np.mean(scores)))


@dataclass
class PathTypeStats:
    """单一路径类型的量化统计"""
    type_id: str                       # 类型编号（来自 stage-1 分配表，如 "A" / "type_1"）
    label: str = ""                    # 类型标签：最优 / 冗余-A / 等价路径 / 参数变体 / 中断 / ...
    description: str = ""              # 类型的一句话描述（LLM 产出，仅供展示与 Prompt 注入）
    trajectory_ids: List[str] = field(default_factory=list)
    representative_sequence: List[str] = field(default_factory=list)  # 清洗后的主干动作序列
    support: int = 0                   # 支持轨迹数（剔除中断轨迹后的完整路径计数）
    interrupted_count: int = 0         # 归入该类型但执行中断（失败且序列不完整）的轨迹数
    success_count: int = 0
    failed_count: int = 0
    success_rate: float = 0.0          # 裸比例成功率 = success_count / support（全成功=1.0；证据强度由 low_support 区分）
    raw_step_stats: Dict[str, Any] = field(default_factory=dict)  # 原始步数：avg/min/max/distribution
    effective_step_count: int = 0      # 有效主干交互数 = len(representative_sequence)
    intra_consistency: float = 0.5
    low_support: bool = False
    is_interrupted_type: bool = False  # 中断类型：全部成员均为中断轨迹，不参与路径竞争
    merged_from: List[str] = field(default_factory=list)  # 同主干合并时被并入本类型的原类型 id

    def to_json(self) -> Dict[str, Any]:
        return {
            "type_id": self.type_id,
            "label": self.label,
            "description": self.description,
            "trajectory_ids": list(self.trajectory_ids),
            "representative_sequence": list(self.representative_sequence),
            "support": self.support,
            "interrupted_count": self.interrupted_count,
            "success_count": self.success_count,
            "failed_count": self.failed_count,
            "success_rate": round(self.success_rate, 4),
            "raw_step_stats": dict(self.raw_step_stats),
            "effective_step_count": self.effective_step_count,
            "intra_consistency": round(self.intra_consistency, 4),
            "low_support": self.low_support,
            "is_interrupted_type": self.is_interrupted_type,
            "merged_from": list(self.merged_from),
        }


def _merge_duplicate_backbones(
        assignment: Dict[str, str], type_meta: Dict[str, Dict[str, Any]]
) -> Tuple[Dict[str, str], Dict[str, Dict[str, Any]], Dict[str, List[str]]]:
    """清洗后主干完全一致的类型合并为同一类型（确定性防线）。

    真实产物复盘（result.json）发现 LLM 可能把同一清洗后主干按"干净版/带噪版"
    拆成两个类型（如 最优-搜索入口 support=1 与 冗余-搜索探索 support=4 的代表
    序列逐字相同），导致选中类型被误标低支持、margin 出现假负值。本函数兜底：

      - 代表序列完全一致（精确元组相等）的类型合并；canonical id 取字典序最小者
        （确定性，且保证候选溯源映射稳定）；
      - label/description 取成员轨迹数更多的一方（更能代表该主干），票数相同取
        canonical 自身（先到先得，因按 id 排序遍历）；
      - 返回 (重映射后的 assignment, 合并后的 type_meta, canonical -> 被并入 id 列表)。
    """
    if not type_meta:
        return assignment, type_meta, {}
    seq_to_canon: Dict[Tuple[str, ...], str] = {}
    remap: Dict[str, str] = {}
    for tid in sorted(type_meta.keys()):
        seq = tuple(type_meta[tid].get("representative_sequence") or [])
        if not seq:
            continue
        canon = seq_to_canon.get(seq)
        if canon is None:
            seq_to_canon[seq] = tid
        else:
            remap[tid] = canon
    if not remap:
        return assignment, type_meta, {}

    # 各原类型的成员计数（label 选择依据）
    counts_orig: Dict[str, int] = {}
    for t in assignment.values():
        counts_orig[t] = counts_orig.get(t, 0) + 1

    merged_from: Dict[str, List[str]] = {}
    new_meta: Dict[str, Dict[str, Any]] = {}
    best_count: Dict[str, int] = {}
    for tid in sorted(type_meta.keys()):
        canonical = remap.get(tid, tid)
        merged_from.setdefault(canonical, [])
        if tid != canonical:
            merged_from[canonical].append(tid)
        meta = type_meta[tid]
        if canonical not in new_meta:
            new_meta[canonical] = dict(meta)
            best_count[canonical] = counts_orig.get(tid, 0)
        else:
            # 成员更多的一方的 label/description 更能代表该主干
            cnt = counts_orig.get(tid, 0)
            if cnt > best_count[canonical]:
                new_meta[canonical]["label"] = meta.get("label", "")
                new_meta[canonical]["description"] = meta.get("description", "")
                best_count[canonical] = cnt

    new_assignment = {traj: remap.get(t, t) for traj, t in assignment.items()}
    merged_map = {c: sorted(ids) for c, ids in merged_from.items() if ids}
    return new_assignment, new_meta, merged_map


def canonical_type_id(type_id: Optional[str], stats_list: List[PathTypeStats]) -> Optional[str]:
    """把（可能已被同主干合并吞并的）原类型 id 映射为量化表中的 canonical id。"""
    if type_id is None:
        return None
    for stats in stats_list:
        if stats.type_id == type_id:
            return type_id
        if type_id in stats.merged_from:
            return stats.type_id
    return type_id


def compute_path_type_quantification(
        assignment: Dict[str, str],
        type_meta: Dict[str, Dict[str, Any]],
        trajectories: List[TrajectoryRecord],
        seed: int = DEFAULT_SAMPLING_SEED,
) -> List[PathTypeStats]:
    """从分配表计算全部路径类型的量化统计。

    参数：
      assignment: trajectory_id -> type_id 的显式分配（stage-1 LLM 产出）。
      type_meta:  type_id -> {label, description, representative_sequence} 的类型元数据（stage-1 LLM 产出）。
      trajectories: 簇内全部轨迹（含失败轨迹，task_status 区分成功/失败）。

    契约：assignment 只覆盖分配到的轨迹；未被分配的轨迹忽略（不虚构归属）。
    返回按 type_id 排序的统计列表；分配表为空时返回空列表（调用方走降级路径）。
    """
    if not assignment or not trajectories:
        return []

    # 同主干合并防线：清洗后代表序列完全一致的类型合并为同一类型
    assignment, type_meta, merged_map = _merge_duplicate_backbones(assignment, type_meta)

    by_type: Dict[str, List[TrajectoryRecord]] = {}
    for traj in trajectories:
        type_id = assignment.get(traj.trajectory_id)
        if type_id is None:
            continue
        by_type.setdefault(str(type_id), []).append(traj)

    stats_list: List[PathTypeStats] = []
    for type_id in sorted(by_type.keys()):
        members = by_type[type_id]
        meta = type_meta.get(type_id, {}) if isinstance(type_meta, dict) else {}
        rep_seq = list(meta.get("representative_sequence") or [])

        # 中断判定：失败轨迹且序列明显短于代表主干（动作数不足代表主干的一半视为半路夭折）
        complete_members: List[TrajectoryRecord] = []
        interrupted: List[TrajectoryRecord] = []
        for traj in members:
            actions = traj.get_actions()
            is_failed = (traj.task_status != "success")
            looks_truncated = bool(rep_seq) and 2 * len(actions) < len(rep_seq)
            if is_failed and looks_truncated:
                interrupted.append(traj)
            else:
                complete_members.append(traj)

        # 步骤统计口径（〇-6）：原始步数 = step_count 分布；有效主干数 = 代表序列长度
        step_counts = [t.step_count for t in complete_members]
        raw_step_stats = {
            "avg": round(float(np.mean(step_counts)), 2) if step_counts else 0,
            "min": min(step_counts) if step_counts else 0,
            "max": max(step_counts) if step_counts else 0,
            "distribution": sorted(step_counts),
        }

        success_count = sum(1 for t in complete_members if t.task_status == "success")
        failed_count = len(complete_members) - success_count
        n = len(complete_members)
        # 裸比例成功率（2026-12-21 口径修订）：是多少就是多少，全成功即 1.0；
        # 小样本的证据强度区分由 low_support 标记承担。无完整成员的中断类型给中性 0.5（不参与竞争）。
        success_rate = (success_count / n) if n > 0 else 0.5

        action_lists = [t.get_actions() for t in complete_members if t.get_actions()]

        stats = PathTypeStats(
            type_id=type_id,
            label=str(meta.get("label", "")),
            description=str(meta.get("description", "")),
            trajectory_ids=[t.trajectory_id for t in members],
            representative_sequence=rep_seq,
            support=n,
            interrupted_count=len(interrupted),
            success_count=success_count,
            failed_count=failed_count,
            success_rate=float(success_rate),
            raw_step_stats=raw_step_stats,
            effective_step_count=len(rep_seq) if rep_seq else (raw_step_stats["min"] or 0),
            intra_consistency=intra_consistency_score(action_lists, seed=seed),
            low_support=(0 < n <= LOW_SUPPORT_THRESHOLD),
            # 中断类型两形态（真实产物复盘修订）：①成员全部被判"失败且截断"（短截断）；
            # ②成员全部失败（长探索——失败轨迹更多是绕路后仍未完成，序列未必短于代表主干）。
            # 全失败类型零成功，不构成路径竞争资格，也不参与 margin 竞争集。
            is_interrupted_type=(
                (n == 0 and len(interrupted) > 0)
                or (n > 0 and success_count == 0)
            ),
            merged_from=merged_map.get(type_id, []),
        )
        stats_list.append(stats)

    return stats_list


def all_success_intent(stats_list: List[PathTypeStats]) -> bool:
    """全成功意图判定：所有类型的失败计数为 0（此时成功率信号退化为常数，必须剔除）"""
    complete_types = [s for s in stats_list if not s.is_interrupted_type]
    if not complete_types:
        return False
    return all(s.failed_count == 0 for s in complete_types)


def format_quantification_table(
        stats_list: List[PathTypeStats],
        include_success_rate: Optional[bool] = None,
) -> str:
    """把量化表渲染为注入 Prompt 的文本。

    include_success_rate：
      None（默认）= 自动判断——全成功意图时剔除成功率列（不给 LLM 假验证信号）；
      True/False   = 显式覆盖。
    """
    if not stats_list:
        return "（无路径类型量化数据）"
    if include_success_rate is None:
        include_success_rate = not all_success_intent(stats_list)

    header = ["类型", "标签", "支持数", "有效主干步数", "原始步数(avg/min/max)", "类型内一致性"]
    if include_success_rate:
        header.append("成功率")

    lines = [" | ".join(header)]
    for s in stats_list:
        row = [
            s.type_id,
            s.label or ("中断类型" if s.is_interrupted_type else "未标注"),
            f"{s.support}" + ("(低支持)" if s.low_support else ""),
            f"{s.effective_step_count}",
            f"{s.raw_step_stats['avg']}/{s.raw_step_stats['min']}/{s.raw_step_stats['max']}",
            f"{s.intra_consistency:.3f}",
        ]
        if include_success_rate:
            row.append(f"{s.success_rate:.3f}")
        lines.append(" | ".join(row))
        if s.description:
            lines.append(f"    说明: {s.description}")
        if s.interrupted_count:
            lines.append(f"    另有 {s.interrupted_count} 条中断轨迹归入此类型，不计入完整路径统计")
    return "\n".join(lines)


def resolve_chosen_type_id(
        golden_path: List[str],
        stats_list: List[PathTypeStats],
        candidate_type_ids: Optional[List[Optional[str]]] = None,
        candidate_paths: Optional[List[List[str]]] = None,
        llm_chosen_type_id: Optional[str] = None,
) -> Optional[str]:
    """A-1：最终提炼路径 → 量化类型的确定性解析。

    真实产物复盘发现文本相似度跨抽象层不可靠（stage-1 代表序列为抽象措辞、
    最终路径为具体措辞，全类型相似度为 0，旧实现退化为排序取首个）。
    解析优先级（每级失败逐级下沉）：
      1. stage-2 LLM 显式声明的 chosen_type_id（引用量化表论证时顺手声明归属）；
      2. 唯一有效候选的来源轨迹 → 分配表类型（stage-1 自身产物，确定性映射）；
      3. 最终路径与各候选路径（同一 stage-1 层的具体动作序列）相似度最高者，
         全零相似度时取首个有效候选（确定性兜底）。
    无法落到任何一级时返回 None（调用方剔除 margin 信号，不给中性分）。
    """
    valid_types = {s.type_id for s in stats_list if not s.is_interrupted_type}

    # 1. LLM 声明（含被合并 id 的 canonical 映射）
    if llm_chosen_type_id:
        declared = canonical_type_id(llm_chosen_type_id, stats_list)
        if declared in valid_types:
            return declared

    # 2/3. 候选溯源与相似度
    cand_pairs = []
    for path, tid in zip(candidate_paths or [], candidate_type_ids or []):
        canonical = canonical_type_id(tid, stats_list) if tid else None
        if canonical in valid_types:
            cand_pairs.append((path, canonical))
    if not cand_pairs:
        return None
    if len(cand_pairs) == 1 or not golden_path:
        return cand_pairs[0][1]

    best_idx, best_score = 0, -1.0
    for idx, (path, _) in enumerate(cand_pairs):
        score = _action_seq_similarity(golden_path, path)
        if score > best_score:
            best_score, best_idx = score, idx
    if best_score <= 0.0:
        # 全零相似度（措辞漂移过大）：取首个有效候选的溯源类型，仍优于排序盲选
        return cand_pairs[0][1]
    return cand_pairs[best_idx][1]


def compute_path_margins(
        stats_list: List[PathTypeStats],
        chosen_type_id: Optional[str],
) -> Optional[Dict[str, Any]]:
    """计算被选中路径类型相对最优备选的 margin 输入（供置信度信号层消费）。

    竞争集过滤（真实产物复盘引入——备选集被污染会产生假负 margin）：
      - 零成功类型不构成备选：从未成功的类型（如长探索失败轨迹）不应成为
        步数标杆，也不应拉低选中者的成功率优势；
      - 同主干类型不构成备选：与选中类型代表序列相似度达到
        SAME_BACKBONE_SIMILARITY_THRESHOLD 的是同一执行路径的噪声版本，
        不是需要赢过的另一条路。

    返回 None 的情形（调用方直接剔除 margin 信号，不给中性分）：
      - 量化表为空 / 选中类型不在表中 / 过滤后无有效备选。

    返回 dict 的字段：
      success_margin: 选中成功率 - 最优备选成功率（仅非全成功意图时有意义；低支持备选的虚高风险由 low_support 标记提示，消费方据此降权）
      step_margin:    (最短备选有效主干步数 - 选中步数) / 最短备选步数
      all_success:     全成功意图标志（success_margin 无区分力，信号层应剔除）
      excluded_*:      竞争集过滤计数（审计用）
    """
    if not stats_list or chosen_type_id is None:
        return None
    chosen = next((s for s in stats_list if s.type_id == chosen_type_id), None)
    if chosen is None or chosen.is_interrupted_type:
        return None

    competitors: List[PathTypeStats] = []
    excluded_no_success = 0
    excluded_same_backbone = 0
    for s in stats_list:
        if s.type_id == chosen_type_id or s.is_interrupted_type or s.support <= 0:
            continue
        if s.success_count <= 0:
            excluded_no_success += 1
            continue
        if (chosen.representative_sequence and s.representative_sequence
                and _action_seq_similarity(
                    chosen.representative_sequence, s.representative_sequence
                ) >= SAME_BACKBONE_SIMILARITY_THRESHOLD):
            excluded_same_backbone += 1
            continue
        competitors.append(s)
    if not competitors:
        return None

    all_success = all_success_intent(stats_list)
    best_alt_rate = max(s.success_rate for s in competitors)
    alt_step_counts = [s.effective_step_count for s in competitors if s.effective_step_count > 0]
    min_alt_steps = min(alt_step_counts) if alt_step_counts else 0

    step_margin = 0.0
    if min_alt_steps > 0 and chosen.effective_step_count > 0:
        step_margin = (min_alt_steps - chosen.effective_step_count) / float(min_alt_steps)

    return {
        "chosen_type_id": chosen_type_id,
        "chosen_success_rate": chosen.success_rate,
        "chosen_effective_steps": chosen.effective_step_count,
        "success_margin": chosen.success_rate - best_alt_rate,
        "step_margin": step_margin,
        "best_alt_success_rate": best_alt_rate,
        "min_alt_effective_steps": min_alt_steps,
        "all_success": all_success,
        "num_alternatives": len(competitors),
        "excluded_no_success": excluded_no_success,
        "excluded_same_backbone": excluded_same_backbone,
    }


def match_chosen_type_id(
        golden_path: List[str],
        stats_list: List[PathTypeStats],
) -> Optional[str]:
    """把最终提炼的 golden_path 匹配到量化表中最相似的路径类型（确定性）。

    匹配口径：golden_path 与各类型的代表动作序列做相似度比较，取最高分；
    代表序列缺失的类型退化为用其成员轨迹动作序列的平均相似度。
    golden_path 为空或无完整路径类型时返回 None（调用方剔除 margin 信号）。
    """
    if not golden_path or not stats_list:
        return None
    candidates = [s for s in stats_list if not s.is_interrupted_type]
    if not candidates:
        return None

    best_type_id: Optional[str] = None
    best_score = -1.0
    for stats in candidates:
        if not stats.representative_sequence:
            # 代表序列缺失的类型无法可靠匹配（PathTypeStats 只存轨迹 id，不保留动作序列）
            continue
        score = _action_seq_similarity(golden_path, stats.representative_sequence)
        if score > best_score:
            best_score = score
            best_type_id = stats.type_id
    return best_type_id


def compute_path_margins_for_path(
        golden_path: List[str],
        stats_list: List[PathTypeStats],
) -> Optional[Dict[str, Any]]:
    """便捷入口：先做最终路径 → 类型匹配，再计算 margin 输入。"""
    chosen_type_id = match_chosen_type_id(golden_path, stats_list)
    return compute_path_margins(stats_list, chosen_type_id)
