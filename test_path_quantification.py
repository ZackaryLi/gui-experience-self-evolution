"""路径类型量化模块与置信度 margin 信号的单元测试（P0/P2-2 验收）。

可测试性说明（对应改造计划 〇-2 红线）：
  plan_generation_ind/__init__.py 会连带导入 pipeline.py，而 pipeline.py 模块级
  依赖外部 esi 包与 CWD 的 config.json，单测环境不可用。本测试通过预注册一个
  仅含 __path__ 的 stub 包绕过真实 __init__.py，直接加载被测子模块——
  这同时验证了"量化模块不依赖 pipeline"的架构约束。
  仅使用标准库 unittest + 假数据，不访问任何真实服务或配置。
"""
import sys
import types
import unittest
from pathlib import Path

# ---- stub 包注册：跳过真实 __init__.py（其导入 pipeline 依赖外部 esi/config.json） ----
_PKG_DIR = Path(__file__).resolve().parent / "plan_generation_ind"
if "plan_generation_ind" not in sys.modules:
    _stub_pkg = types.ModuleType("plan_generation_ind")
    _stub_pkg.__path__ = [str(_PKG_DIR)]
    sys.modules["plan_generation_ind"] = _stub_pkg

from plan_generation_ind.path_quantification import (  # noqa: E402
    PathTypeStats,
    all_success_intent,
    canonical_type_id,
    compute_path_margins,
    compute_path_margins_for_path,
    compute_path_type_quantification,
    extract_task_status,
    format_quantification_table,
    match_chosen_type_id,
    resolve_chosen_type_id,
)
from plan_generation_ind.confidence import (  # noqa: E402
    ConfidenceConfig,
    compute_stat_score,
    path_step_margin_score,
    path_success_margin_score,
    trajectory_consistency_score,
)
from plan_generation_ind.schemas import GoldenPathPattern, TrajectoryRecord, TrajectoryStep  # noqa: E402


def make_traj(tid, actions, status="success"):
    """构造假轨迹：动作序列 + 完成状态"""
    steps = [
        TrajectoryStep(step_num=i + 1, manager_action="", thought="", action=a, role="")
        for i, a in enumerate(actions)
    ]
    return TrajectoryRecord(
        trajectory_id=tid, task_cls="task", app="app", instruction="instr",
        intent_name="intent", raw_plan="", steps=steps, task_status=status,
    )


OPTIMAL_ACTIONS = ["首页（点击搜索）", "搜索页（输入关键词）", "结果页（点击目标）"]
REDUNDANT_A_ACTIONS = ["首页（点击推荐位）", "广告页（点击关闭）", "广告页（返回）",
                       "首页（点击搜索）", "搜索页（输入关键词）", "结果页（点击目标）"]
REDUNDANT_B_ACTIONS = ["首页（点击我的）", "我的页（点击设置）", "设置页（返回）",
                       "首页（点击搜索）", "搜索页（输入关键词）", "结果页（点击目标）"]


def build_ten_trajectory_scenario():
    """用户示例场景：10 条轨迹，4 条最优路径 A、3 条冗余类型 B、3 条冗余类型 C"""
    trajs = (
        [make_traj(f"t{i}", OPTIMAL_ACTIONS) for i in range(4)]
        + [make_traj(f"r{i}", REDUNDANT_A_ACTIONS) for i in range(3)]
        + [make_traj(f"s{i}", REDUNDANT_B_ACTIONS) for i in range(3)]
    )
    assignment = {f"t{i}": "A" for i in range(4)}
    assignment.update({f"r{i}": "B" for i in range(3)})
    assignment.update({f"s{i}": "C" for i in range(3)})
    type_meta = {
        "A": {"label": "最优路径", "description": "直搜索入口",
              "representative_sequence": OPTIMAL_ACTIONS},
        "B": {"label": "冗余-误入推荐广告", "description": "误触推荐位后绕回",
              "representative_sequence": REDUNDANT_A_ACTIONS},
        "C": {"label": "冗余-误入我的页", "description": "误入设置后绕回",
              "representative_sequence": REDUNDANT_B_ACTIONS},
    }
    return trajs, assignment, type_meta


class TestExtractTaskStatus(unittest.TestCase):
    """P0-1：Verdict 完成状态提取与向后兼容回退"""

    def test_completed_mapped_to_success(self):
        self.assertEqual(extract_task_status({"verdict": {"completion_status": "completed"}}), "success")
        self.assertEqual(extract_task_status({"verdict": {"completion_status": "Finished"}}), "success")

    def test_failed_kept(self):
        self.assertEqual(extract_task_status({"verdict": {"completion_status": "failed"}}), "failed")
        self.assertEqual(extract_task_status({"verdict": {"completion_status": "Incomplete"}}), "failed")

    def test_missing_verdict_falls_back(self):
        self.assertEqual(extract_task_status({}), "success")
        self.assertEqual(extract_task_status({"verdict": None}), "success")
        self.assertEqual(extract_task_status({"verdict": "bad-shape"}), "success")
        self.assertEqual(extract_task_status({"verdict": {"completion_status": ""}}), "success")

    def test_unknown_status_passthrough(self):
        self.assertEqual(extract_task_status({"verdict": {"completion_status": "partial"}}), "partial")


class TestPathTypeQuantification(unittest.TestCase):
    """P0-3：全量路径类型量化统计"""

    def test_ten_trajectory_scenario_support_counts(self):
        trajs, assignment, type_meta = build_ten_trajectory_scenario()
        stats = compute_path_type_quantification(assignment, type_meta, trajs)
        self.assertEqual(len(stats), 3)
        by_id = {s.type_id: s for s in stats}
        self.assertEqual(by_id["A"].support, 4)
        self.assertEqual(by_id["B"].support, 3)
        self.assertEqual(by_id["C"].support, 3)
        # 有效主干步数 = 代表序列长度（〇-6 口径）
        self.assertEqual(by_id["A"].effective_step_count, 3)
        self.assertEqual(by_id["B"].effective_step_count, 6)
        # 原始步数分布 = step_count 统计
        self.assertEqual(by_id["B"].raw_step_stats["min"], 6)
        self.assertEqual(by_id["B"].raw_step_stats["max"], 6)

    def test_laplace_smoothed_success_rate(self):
        trajs, assignment, type_meta = build_ten_trajectory_scenario()
        # 类型 B 内 3 条中 1 条失败：Laplace = (2+1)/(3+2) = 0.6；全成功类型 = (3+1)/(3+2) = 0.8
        trajs = [make_traj(t.trajectory_id, REDUNDANT_A_ACTIONS, "failed") if t.trajectory_id == "r0" else t
                 for t in trajs]
        stats = {s.type_id: s for s in compute_path_type_quantification(assignment, type_meta, trajs)}
        self.assertAlmostEqual(stats["B"].success_rate, 0.6)
        self.assertAlmostEqual(stats["A"].success_rate, (4 + 1) / (4 + 2))
        self.assertEqual(stats["A"].failed_count, 0)
        self.assertEqual(stats["B"].failed_count, 1)

    def test_low_support_flag(self):
        trajs = [make_traj("t0", OPTIMAL_ACTIONS), make_traj("t1", OPTIMAL_ACTIONS)]
        stats = compute_path_type_quantification({"t0": "A", "t1": "A"},
                                                  {"A": {"representative_sequence": OPTIMAL_ACTIONS}}, trajs)
        self.assertEqual(stats[0].support, 2)
        self.assertTrue(stats[0].low_support)

    def test_failed_truncated_trajectory_goes_to_interrupted_bucket(self):
        # 失败且序列远短于代表主干 → 计入中断，不参与完整路径统计
        trajs = [make_traj("t0", OPTIMAL_ACTIONS), make_traj("x0", ["首页（点击搜索）"], "failed")]
        stats = compute_path_type_quantification(
            {"t0": "A", "x0": "A"}, {"A": {"representative_sequence": OPTIMAL_ACTIONS}}, trajs)
        self.assertEqual(stats[0].support, 1)
        self.assertEqual(stats[0].interrupted_count, 1)
        self.assertFalse(stats[0].is_interrupted_type)

    def test_interrupted_only_type_marked(self):
        trajs = [make_traj("x0", ["首页（点击搜索）"], "failed")]
        stats = compute_path_type_quantification(
            {"x0": "Z"}, {"Z": {"representative_sequence": OPTIMAL_ACTIONS}}, trajs)
        self.assertTrue(stats[0].is_interrupted_type)
        self.assertEqual(stats[0].support, 0)

    def test_empty_assignment_returns_empty(self):
        trajs, _, _ = build_ten_trajectory_scenario()
        self.assertEqual(compute_path_type_quantification({}, {}, trajs), [])

    def test_unassigned_trajectories_ignored(self):
        trajs, assignment, type_meta = build_ten_trajectory_scenario()
        del assignment["t3"]  # 一条轨迹未分配 → 忽略，不虚构归属
        stats = {s.type_id: s for s in compute_path_type_quantification(assignment, type_meta, trajs)}
        self.assertEqual(stats["A"].support, 3)

    def test_reproducibility(self):
        """P1 验收前置：同一输入重复计算结果完全一致（抽样带固定种子）"""
        trajs, assignment, type_meta = build_ten_trajectory_scenario()
        first = compute_path_type_quantification(assignment, type_meta, trajs)
        second = compute_path_type_quantification(assignment, type_meta, trajs)
        self.assertEqual([s.to_json() for s in first], [s.to_json() for s in second])


class TestQuantificationTable(unittest.TestCase):
    """量化表渲染与全成功意图的成功率列剔除"""

    def test_all_success_intent_excludes_success_rate_column(self):
        trajs, assignment, type_meta = build_ten_trajectory_scenario()
        stats = compute_path_type_quantification(assignment, type_meta, trajs)
        self.assertTrue(all_success_intent(stats))
        table = format_quantification_table(stats)
        self.assertNotIn("平滑成功率", table)
        self.assertIn("支持数", table)

    def test_mixed_intent_includes_success_rate_column(self):
        trajs, assignment, type_meta = build_ten_trajectory_scenario()
        trajs = [make_traj(t.trajectory_id, REDUNDANT_A_ACTIONS, "failed") if t.trajectory_id == "r0" else t
                 for t in trajs]
        stats = compute_path_type_quantification(assignment, type_meta, trajs)
        self.assertFalse(all_success_intent(stats))
        table = format_quantification_table(stats)
        self.assertIn("平滑成功率", table)

    def test_empty_stats_placeholder(self):
        self.assertEqual(format_quantification_table([]), "（无路径类型量化数据）")


class TestPathMargins(unittest.TestCase):
    """C-1/C-2：被选中路径相对最优备选的 margin 计算"""

    @staticmethod
    def _mixed_stats():
        """场景：A=4 轨迹全成功、主干 3 步；B=3 轨迹 1 失败、主干 6 步；C=3 轨迹全成功、主干 6 步"""
        trajs, assignment, type_meta = build_ten_trajectory_scenario()
        trajs = [make_traj(t.trajectory_id, REDUNDANT_A_ACTIONS, "failed") if t.trajectory_id == "r0" else t
                 for t in trajs]
        return compute_path_type_quantification(assignment, type_meta, trajs)

    def test_positive_margins_for_chosen_optimal(self):
        stats = self._mixed_stats()
        margins = compute_path_margins(stats, "A")
        self.assertIsNotNone(margins)
        # A: (4+1)/(4+2)≈0.833，最优备选 C: (3+1)/(3+2)=0.8 → 成功率优势微小但为正
        self.assertAlmostEqual(margins["success_margin"], (4 + 1) / 6 - (3 + 1) / 5)
        # 步数优势：最短备选 6 步 vs 选中 3 步 → (6-3)/6 = 0.5
        self.assertAlmostEqual(margins["step_margin"], 0.5)
        self.assertFalse(margins["all_success"])
        self.assertEqual(margins["num_alternatives"], 2)

    def test_negative_success_margin_detected(self):
        stats = self._mixed_stats()
        margins = compute_path_margins(stats, "B")
        # B 成功率 0.6 低于备选 A 0.833 → 负 margin
        self.assertLess(margins["success_margin"], 0.0)

    def test_no_alternatives_returns_none(self):
        trajs = [make_traj("t0", OPTIMAL_ACTIONS), make_traj("t1", OPTIMAL_ACTIONS)]
        stats = compute_path_type_quantification(
            {"t0": "A", "t1": "A"}, {"A": {"representative_sequence": OPTIMAL_ACTIONS}}, trajs)
        self.assertIsNone(compute_path_margins(stats, "A"))

    def test_all_success_flag(self):
        trajs, assignment, type_meta = build_ten_trajectory_scenario()
        stats = compute_path_type_quantification(assignment, type_meta, trajs)
        margins = compute_path_margins(stats, "A")
        self.assertTrue(margins["all_success"])

    def test_missing_chosen_type_returns_none(self):
        trajs, assignment, type_meta = build_ten_trajectory_scenario()
        stats = compute_path_type_quantification(assignment, type_meta, trajs)
        self.assertIsNone(compute_path_margins(stats, "不存在的类型"))
        self.assertIsNone(compute_path_margins([], "A"))
        self.assertIsNone(compute_path_margins(stats, None))

    def test_match_chosen_type_id(self):
        trajs, assignment, type_meta = build_ten_trajectory_scenario()
        stats = compute_path_type_quantification(assignment, type_meta, trajs)
        self.assertEqual(match_chosen_type_id(OPTIMAL_ACTIONS, stats), "A")
        self.assertEqual(match_chosen_type_id(REDUNDANT_B_ACTIONS, stats), "C")
        self.assertIsNone(match_chosen_type_id([], stats))
        # 合并后路径若与各类型代表序列均不同，仍取最相似者
        merged = OPTIMAL_ACTIONS + ["详情页（确认）"]
        self.assertEqual(match_chosen_type_id(merged, stats), "A")

    def test_margins_for_path_end_to_end(self):
        stats = self._mixed_stats()
        margins = compute_path_margins_for_path(OPTIMAL_ACTIONS, stats)
        self.assertEqual(margins["chosen_type_id"], "A")


class TestConfidenceMarginSignals(unittest.TestCase):
    """C-1~C-4：margin 信号接入 compute_stat_score 与退化剔除语义"""

    @staticmethod
    def _group_trajectories():
        return [make_traj(f"t{i}", OPTIMAL_ACTIONS + [f"补充动作{i}"]) for i in range(6)]

    def test_missing_margin_inputs_excludes_both_signals(self):
        """量化表缺失 → 两个 margin 信号剔除，不注入中性分（回归旧行为锚点）"""
        signals_baseline = compute_stat_score(
            ConfidenceConfig(), 6, [4, 5, 5, 6, 5, 4], [], False, None,
            self._group_trajectories(), margin_inputs=None,
        )[1]
        self.assertNotIn("path_success_margin", signals_baseline)
        self.assertNotIn("path_step_margin", signals_baseline)
        self.assertIn("redundancy_ratio", signals_baseline)

    def test_mixed_margin_inputs_include_both_signals(self):
        margins = {"success_margin": 0.4, "step_margin": 0.2, "all_success": False}
        signals = compute_stat_score(
            ConfidenceConfig(), 6, [4, 5, 5, 6, 5, 4], [], False, None,
            self._group_trajectories(), margin_inputs=margins,
        )[1]
        self.assertIn("path_success_margin", signals)
        self.assertIn("path_step_margin", signals)
        # margin 0.4/0.2 → 0.4+0.6*margin
        self.assertAlmostEqual(signals["path_success_margin"], 0.64)
        self.assertAlmostEqual(signals["path_step_margin"], 0.52)

    def test_all_success_excludes_success_margin_only(self):
        """全成功意图 → path_success_margin 剔除（无区分力的假验证信号），步数 margin 保留"""
        margins = {"success_margin": 0.03, "step_margin": 0.4, "all_success": True}
        signals = compute_stat_score(
            ConfidenceConfig(), 6, [4, 5, 5, 6, 5, 4], [], False, None,
            self._group_trajectories(), margin_inputs=margins,
        )[1]
        self.assertNotIn("path_success_margin", signals)
        self.assertIn("path_step_margin", signals)

    def test_negative_success_margin_scores_below_neutral(self):
        """负 margin（选中者成功率劣于备选）→ 深度跌破 0.4"""
        margins = {"success_margin": -0.2, "step_margin": 0.0, "all_success": False}
        self.assertLess(path_success_margin_score(margins), 0.4)
        self.assertEqual(path_success_margin_score(None), None)
        self.assertEqual(path_success_margin_score({}), None)
        self.assertEqual(path_step_margin_score(None), None)

    def test_margin_signals_do_not_dominate_stat_score(self):
        """红线 5：margin 权重合计不超过 0.20（防'垃圾备选抬高 margin'虚高）"""
        weights = ConfidenceConfig().signal_weights
        margin_total = weights.get("path_success_margin", 0) + weights.get("path_step_margin", 0)
        self.assertLessEqual(margin_total, 0.2)
        # reduction_potential 已由 path_step_margin 接管，不应再出现在权重表中
        self.assertNotIn("reduction_potential", weights)

    def test_stat_score_reproducible_with_seed(self):
        """一致性信号种子化后可复现（P2 快照测试前置）"""
        trajs = self._group_trajectories()
        s1 = trajectory_consistency_score(trajs)
        s2 = trajectory_consistency_score(trajs)
        self.assertEqual(s1, s2)


class TestBackboneMerge(unittest.TestCase):
    """B-1 防线：清洗后主干完全一致的类型自动合并（result.json 复盘：A/C 同主干分裂）"""

    SEARCH_BACKBONE = ["进入搜索界面", "输入搜索词并执行搜索", "点击目标媒体内容", "触发播放"]
    NOISY_ACTIONS = ["弹窗（点击关闭）"] + SEARCH_BACKBONE[:1] + ["搜索页（误输入后重试）"] + SEARCH_BACKBONE[1:]
    NAV_BACKBONE = ["点击底部我的", "点击播客标签", "点击具体节目", "点击单集播放"]
    NAV_ACTIONS = ["首页（点击底部我的）", "我的页（点击播客标签）", "播客页（点击节目）", "详情页（点击单集）"]

    def test_same_backbone_types_merged(self):
        # A（1 条干净）与 C（3 条带噪）代表序列逐字相同 → 必须合并为一个类型
        trajs = (
            [make_traj("a0", self.SEARCH_BACKBONE)]
            + [make_traj(f"c{i}", self.NOISY_ACTIONS) for i in range(3)]
            + [make_traj("b0", self.NAV_ACTIONS)]
        )
        assignment = {"a0": "A", "c0": "C", "c1": "C", "c2": "C", "b0": "B"}
        type_meta = {
            "A": {"label": "最优-搜索入口", "description": "干净搜索",
                  "representative_sequence": self.SEARCH_BACKBONE},
            "C": {"label": "冗余-搜索探索", "description": "带噪搜索",
                  "representative_sequence": self.SEARCH_BACKBONE},
            "B": {"label": "导航入口", "description": "我的-播客",
                  "representative_sequence": self.NAV_BACKBONE},
        }
        stats = compute_path_type_quantification(assignment, type_meta, trajs)
        self.assertEqual(len(stats), 2)  # A+C 合并后仅剩 2 个类型
        merged = next(s for s in stats if s.type_id == "A")
        self.assertEqual(merged.support, 4)          # 1+3 合并
        self.assertFalse(merged.low_support)         # 合并后不再低支持
        self.assertEqual(merged.merged_from, ["C"])
        # label 取成员更多的一方（C 有 3 条 > A 1 条）
        self.assertIn("冗余", merged.label)
        # B 不受影响
        nav = next(s for s in stats if s.type_id == "B")
        self.assertEqual(nav.support, 1)
        self.assertEqual(nav.merged_from, [])

    def test_canonical_type_id_maps_merged_ids(self):
        trajs = [make_traj("a0", self.SEARCH_BACKBONE), make_traj("c0", self.NOISY_ACTIONS)]
        stats = compute_path_type_quantification(
            {"a0": "A", "c0": "C"},
            {"A": {"representative_sequence": self.SEARCH_BACKBONE},
             "C": {"representative_sequence": self.SEARCH_BACKBONE}}, trajs)
        self.assertEqual(canonical_type_id("C", stats), "A")
        self.assertEqual(canonical_type_id("A", stats), "A")
        self.assertEqual(canonical_type_id("未知", stats), "未知")
        self.assertIsNone(canonical_type_id(None, stats))

    def test_distinct_backbones_not_merged(self):
        trajs, assignment, type_meta = build_ten_trajectory_scenario()
        stats = compute_path_type_quantification(assignment, type_meta, trajs)
        self.assertEqual(len(stats), 3)  # A/B/C 主干互不相同，不合并
        self.assertTrue(all(not s.merged_from for s in stats))


class TestMarginCompetitorFiltering(unittest.TestCase):
    """A-2：margin 竞争集过滤——零成功类型与同主干类型不构成备选"""

    CHOSEN_ACTIONS = ["首页（点击搜索）", "搜索页（输入）", "结果页（点击目标）"]
    ALT_ACTIONS = ["首页（点击我的）", "我的页（点击设置）", "设置页（返回）",
                   "首页（点击搜索）", "搜索页（输入）", "结果页（点击目标）"]
    FAILED_LONG_ACTIONS = ["首页（点击搜索）", "搜索页（输入）", "结果页（滚动）",
                           "结果页（滚动）", "详情页（滚动）", "详情页（返回）"]

    @staticmethod
    def _build(chosen_trajs=None, alt_trajs=None, failed_trajs=None, noisy_same_backbone_trajs=None):
        trajs = list(chosen_trajs or [])
        assignment = {}
        for i, t in enumerate(trajs):
            assignment[t.trajectory_id] = "A"
        if alt_trajs:
            trajs += alt_trajs
            for t in alt_trajs:
                assignment[t.trajectory_id] = "B"
        if failed_trajs:
            trajs += failed_trajs
            for t in failed_trajs:
                assignment[t.trajectory_id] = "F"
        if noisy_same_backbone_trajs:
            trajs += noisy_same_backbone_trajs
            for t in noisy_same_backbone_trajs:
                assignment[t.trajectory_id] = "N"
        type_meta = {
            "A": {"label": "最优", "representative_sequence": TestMarginCompetitorFiltering.CHOSEN_ACTIONS},
            "B": {"label": "等价路径", "representative_sequence": TestMarginCompetitorFiltering.ALT_ACTIONS},
            "F": {"label": "长探索失败", "representative_sequence": ["首页（点击搜索）", "搜索页（输入）", "结果页（滚动）"]},
            "N": {"label": "同主干噪声版", "representative_sequence": TestMarginCompetitorFiltering.CHOSEN_ACTIONS},
        }
        stats = compute_path_type_quantification(assignment, type_meta, trajs)
        return stats

    def test_zero_success_type_not_step_benchmark(self):
        # F 类型 3 步且零成功：B-2 修订后直接标中断类型，在竞争集入口即被跳过，
        # 不再成为步数标杆（旧实现会把 step_margin 打成负值）
        stats = self._build(
            chosen_trajs=[make_traj("a0", self.CHOSEN_ACTIONS), make_traj("a1", self.CHOSEN_ACTIONS)],
            alt_trajs=[make_traj("b0", self.ALT_ACTIONS)],
            failed_trajs=[make_traj("f0", self.FAILED_LONG_ACTIONS, "failed")],
        )
        failed_type = next(s for s in stats if s.type_id == "F")
        self.assertTrue(failed_type.is_interrupted_type)  # 全失败 → B-2 中断标记
        margins = compute_path_margins(stats, "A")
        self.assertIsNotNone(margins)
        self.assertEqual(margins["min_alt_effective_steps"], 6)  # 用 B 的 6 步而非 F 的 3 步
        self.assertAlmostEqual(margins["step_margin"], (6 - 3) / 6.0)
        self.assertEqual(margins["excluded_no_success"], 0)      # 中断类型入口跳过，不走该计数

    def test_same_backbone_type_not_competitor(self):
        # 高相似（≥0.9）但不完全相同的同主干类型：不被合并防线吃掉，但必须从竞争集过滤。
        # 相似度 = 0.5·前缀 + 0.5·Jaccard，10 项主干 + 1 项附加 → 0.909 ≥ 0.9
        backbone10 = [f"页面{i}（动作{i}）" for i in range(10)]
        near_dup_rep = backbone10 + ["播放页（点击播放）"]
        trajs = (
            [make_traj("a0", backbone10), make_traj("a1", backbone10)]
            + [make_traj("n0", near_dup_rep)]
            + [make_traj("b0", self.ALT_ACTIONS)]
        )
        assignment = {"a0": "A", "a1": "A", "n0": "N", "b0": "B"}
        type_meta = {
            "A": {"label": "最优", "representative_sequence": backbone10},
            "N": {"label": "同主干近似版", "representative_sequence": near_dup_rep},
            "B": {"label": "等价路径", "representative_sequence": self.ALT_ACTIONS},
        }
        stats = compute_path_type_quantification(assignment, type_meta, trajs)
        self.assertEqual(len(stats), 3)  # 非精确重复 → 未触发合并防线
        margins = compute_path_margins(stats, "A")
        self.assertIsNotNone(margins)
        self.assertEqual(margins["num_alternatives"], 1)          # 仅 B 构成备选
        self.assertEqual(margins["excluded_same_backbone"], 1)    # N 被同主干过滤
        self.assertEqual(margins["excluded_no_success"], 0)

    def test_all_competitors_filtered_returns_none(self):
        # 备选全部被过滤（零成功 + 同主干）→ 无有效备选 → margin 信号剔除
        stats = self._build(
            chosen_trajs=[make_traj("a0", self.CHOSEN_ACTIONS)],
            failed_trajs=[make_traj("f0", self.FAILED_LONG_ACTIONS, "failed")],
            noisy_same_backbone_trajs=[make_traj("n0", self.ALT_ACTIONS[:2] + self.CHOSEN_ACTIONS)],
        )
        margins = compute_path_margins(stats, "A")
        self.assertIsNone(margins)

    def test_result_json_scenario_margins_turn_positive(self):
        """复现 result.json 的四类型场景：合并防线 + 竞争过滤后 margin 由假负转真值"""
        search_clean = TestBackboneMerge.SEARCH_BACKBONE
        search_noisy = TestBackboneMerge.NOISY_ACTIONS
        nav = TestBackboneMerge.NAV_ACTIONS
        long_fail = ["首页（点击搜索）", "搜索页（输入）", "结果页（滚动）", "结果页（滚动）",
                     "详情页（滚动）", "详情页（返回）", "详情页（滚动）", "详情页（返回）"]
        trajs = (
            [make_traj("a0", search_clean)]
            + [make_traj(f"c{i}", search_noisy) for i in range(4)]
            + [make_traj("b0", nav)]
            + [make_traj("d0", long_fail, "failed")]
        )
        assignment = {"a0": "A", "b0": "B", "d0": "D"}
        assignment.update({f"c{i}": "C" for i in range(4)})
        type_meta = {
            "A": {"label": "最优-搜索入口", "representative_sequence": search_clean},
            "C": {"label": "冗余-搜索探索", "representative_sequence": search_clean},
            "B": {"label": "导航入口", "representative_sequence": nav},
            "D": {"label": "执行中断", "representative_sequence": long_fail[:3]},
        }
        stats = compute_path_type_quantification(assignment, type_meta, trajs)
        # A/C 同主干合并 → support 5
        merged = next(s for s in stats if s.type_id == "A")
        self.assertEqual(merged.support, 5)
        self.assertAlmostEqual(merged.success_rate, (5 + 1) / (5 + 2))
        # D 全失败 → B-2 标中断，在竞争集入口跳过；选中 A 的备选只剩 B → margin 均为非负
        failed_type = next(s for s in stats if s.type_id == "D")
        self.assertTrue(failed_type.is_interrupted_type)
        margins = compute_path_margins(stats, "A")
        self.assertIsNotNone(margins)
        self.assertGreaterEqual(margins["success_margin"], 0.0)
        self.assertAlmostEqual(margins["step_margin"], 0.0)  # A 4 步 vs B 4 步
        self.assertEqual(margins["num_alternatives"], 1)


class TestChosenTypeResolution(unittest.TestCase):
    """A-1：选中类型的确定性解析三级下沉"""

    @staticmethod
    def _stats():
        trajs, assignment, type_meta = build_ten_trajectory_scenario()
        return compute_path_type_quantification(assignment, type_meta, trajs)

    def test_llm_declaration_takes_priority(self):
        stats = self._stats()
        resolved = resolve_chosen_type_id(
            ["完全无关的路径"], stats,
            candidate_type_ids=["A", "A"],
            candidate_paths=[OPTIMAL_ACTIONS, OPTIMAL_ACTIONS],
            llm_chosen_type_id="B",
        )
        self.assertEqual(resolved, "B")

    def test_llm_declaration_canonicalized_when_merged(self):
        # LLM 声明的 id 已被合并吞并 → canonical 映射后仍指向合并类型
        trajs = [make_traj("a0", OPTIMAL_ACTIONS), make_traj("c0", REDUNDANT_A_ACTIONS)]
        type_meta = {
            "A": {"representative_sequence": OPTIMAL_ACTIONS},
            "C": {"representative_sequence": OPTIMAL_ACTIONS},  # 同主干 → C 并入 A
            "B": {"representative_sequence": REDUNDANT_B_ACTIONS},
        }
        stats = compute_path_type_quantification(
            {"a0": "A", "c0": "C", "b0": "B"}, type_meta,
            trajs + [make_traj("b0", REDUNDANT_B_ACTIONS)])
        resolved = resolve_chosen_type_id(
            OPTIMAL_ACTIONS, stats, llm_chosen_type_id="C")
        self.assertEqual(resolved, "A")

    def test_invalid_llm_declaration_falls_back_to_candidate_trace(self):
        stats = self._stats()
        resolved = resolve_chosen_type_id(
            ["无关"], stats,
            candidate_type_ids=[None, "C"],
            candidate_paths=[OPTIMAL_ACTIONS, REDUNDANT_B_ACTIONS],
            llm_chosen_type_id="幻觉类型",
        )
        self.assertEqual(resolved, "C")

    def test_single_candidate_direct_mapping(self):
        stats = self._stats()
        resolved = resolve_chosen_type_id(
            ["措辞漂移后的最终路径"], stats,
            candidate_type_ids=["A"], candidate_paths=[OPTIMAL_ACTIONS])
        self.assertEqual(resolved, "A")

    def test_multi_candidate_similarity_picks_best(self):
        stats = self._stats()
        # 最终路径与候选 1 高度相似（仅末步差异）→ 相似度选中候选 1 的类型 A
        final = OPTIMAL_ACTIONS + ["详情页（点击播放）"]
        resolved = resolve_chosen_type_id(
            final, stats,
            candidate_type_ids=["A", "C"],
            candidate_paths=[OPTIMAL_ACTIONS, REDUNDANT_B_ACTIONS])
        self.assertEqual(resolved, "A")

    def test_multi_candidate_all_zero_similarity_takes_first(self):
        stats = self._stats()
        resolved = resolve_chosen_type_id(
            ["完全不同"], stats,
            candidate_type_ids=["B", "C"],
            candidate_paths=[REDUNDANT_A_ACTIONS, REDUNDANT_B_ACTIONS])
        self.assertEqual(resolved, "B")

    def test_no_grounding_returns_none(self):
        stats = self._stats()
        self.assertIsNone(resolve_chosen_type_id(["x"], stats))
        self.assertIsNone(resolve_chosen_type_id(
            ["x"], stats, candidate_type_ids=[None], candidate_paths=[["y"]]))


class TestConfidenceSignalCalibrations(unittest.TestCase):
    """C-1/C-2/B-2：真实产物复盘的三处统计信号口径修订"""

    # ---------- B-2：全失败类型（长探索形态）标中断 ----------

    def test_all_failed_long_exploration_type_marked_interrupted(self):
        # 长探索失败：17 步远长于 3 步代表序列（旧判定"短截断"假设拦不住）
        long_fail = [f"页面{i}（滚动）" for i in range(17)]
        fail_rep = ["首页（点击搜索）", "搜索页（输入关键词）", "结果页（逐项滚动）"]
        trajs = (
            [make_traj("a0", OPTIMAL_ACTIONS), make_traj("a1", OPTIMAL_ACTIONS)]
            + [make_traj("f0", long_fail, "failed")]
        )
        stats = compute_path_type_quantification(
            {"a0": "A", "a1": "A", "f0": "F"},
            {"A": {"representative_sequence": OPTIMAL_ACTIONS},
             "F": {"representative_sequence": fail_rep}},
            trajs)
        failed_type = next(s for s in stats if s.type_id == "F")
        self.assertTrue(failed_type.is_interrupted_type)   # 全失败 → 中断
        optimal = next(s for s in stats if s.type_id == "A")
        self.assertFalse(optimal.is_interrupted_type)      # 全成功 → 正常类型

    def test_mixed_success_type_not_interrupted(self):
        # 部分成功（3 条中 1 失败）→ 正常类型，失败计入 failed_count
        trajs, assignment, type_meta = build_ten_trajectory_scenario()
        trajs = [make_traj(t.trajectory_id, REDUNDANT_A_ACTIONS, "failed") if t.trajectory_id == "r0" else t
                 for t in trajs]
        stats = {s.type_id: s for s in compute_path_type_quantification(assignment, type_meta, trajs)}
        self.assertFalse(stats["B"].is_interrupted_type)
        self.assertEqual(stats["B"].failed_count, 1)

    # ---------- C-1：一致性信号改用选中类型口径 ----------

    def test_chosen_intra_consistency_overrides_cluster_value(self):
        # 多类型簇：选中类型内部高度一致（0.9），簇级一致性因跨类型差异极低
        disjoint_actions = ["首页（点击我的）", "我的页（点击设置）", "设置页（返回）"]
        trajs = [make_traj("t0", OPTIMAL_ACTIONS), make_traj("t1", OPTIMAL_ACTIONS),
                 make_traj("b0", disjoint_actions)]
        stats = compute_stat_score(
            ConfidenceConfig(), 3, [3, 3, 3], [], False, None, trajs,
            chosen_intra_consistency=0.9,
        )[1]
        self.assertAlmostEqual(stats["trajectory_consistency"], 0.9)
        # 簇级值降为参考字段（与选中类型口径明显区分）
        self.assertLess(stats["cluster_consistency_reference"], 0.5)

    def test_missing_chosen_consistency_falls_back_to_cluster(self):
        trajs = [make_traj("t0", OPTIMAL_ACTIONS), make_traj("t1", OPTIMAL_ACTIONS)]
        signals = compute_stat_score(
            ConfidenceConfig(), 2, [3, 3], [], False, None, trajs,
            chosen_intra_consistency=None,
        )[1]
        # 未提供 → 回退簇级口径（兼容旧调用方）
        self.assertAlmostEqual(
            signals["trajectory_consistency"],
            trajectory_consistency_score(trajs),
        )
        self.assertAlmostEqual(
            signals["cluster_consistency_reference"],
            round(trajectory_consistency_score(trajs), 4),
        )

    # ---------- C-2：冗余比例改步骤级口径 ----------

    @staticmethod
    def _patterns(redundant_steps):
        return [{"redundancy_types": ["重复输入"], "redundant_steps": steps}
                for steps in redundant_steps]

    def test_redundancy_ratio_uses_step_level_when_parseable(self):
        # 簇 3 条各 6 步（共 18 步），冗余标记覆盖动作1-5 与 动作9-10 → 7/18 步冗余
        trajs = [make_traj(f"t{i}", [f"页面{j}（动作）" for j in range(6)]) for i in range(3)]
        signals = compute_stat_score(
            ConfidenceConfig(), 3, [6, 6, 6], self._patterns([["动作1到动作5", "动作9到动作10"]]),
            False, None, trajs,
        )[1]
        self.assertAlmostEqual(signals["redundancy_ratio"], 1.0 - 7.0 / 18.0)

    def test_redundancy_ratio_overlapping_ranges_deduplicated(self):
        # "动作1到动作5" 与 "动作3" 重叠 → 去重后覆盖 5 步而非 6 步
        trajs = [make_traj(f"t{i}", [f"页面{j}（动作）" for j in range(6)]) for i in range(3)]
        signals = compute_stat_score(
            ConfidenceConfig(), 3, [6, 6, 6], self._patterns([["动作1到动作5"], ["动作3"]]),
            False, None, trajs,
        )[1]
        self.assertAlmostEqual(signals["redundancy_ratio"], 1.0 - 5.0 / 18.0)

    def test_redundancy_ratio_falls_back_when_steps_unparseable(self):
        # redundant_steps 为空（无步骤信息）→ 回退轨迹级口径（旧行为）
        trajs = [make_traj(f"t{i}", [f"页面{j}（动作）" for j in range(6)]) for i in range(3)]
        patterns = [  # 1 条被标冗余但无步骤明细；其余 2 条完全干净
            {"redundancy_types": ["重复输入"], "redundant_steps": []},
            {"redundancy_types": [], "redundant_steps": []},
            {"redundancy_types": [], "redundant_steps": []},
        ]
        signals = compute_stat_score(
            ConfidenceConfig(), 3, [6, 6, 6], patterns, False, None, trajs,
        )[1]
        self.assertAlmostEqual(signals["redundancy_ratio"], 1.0 - 1.0 / 3.0)

    def test_redundancy_ratio_mild_noise_not_saturated(self):
        """result.json 场景：旧口径全轨迹被标冗余 → 0.0 饱和；
        步骤级口径下轻微噪声只按实际覆盖步数扣分"""
        trajs = [make_traj(f"t{i}", [f"页面{j}（动作）" for j in range(8)]) for i in range(7)]
        patterns = self._patterns([
            ["动作1到动作2"], ["动作1"], ["动作2"], ["动作1到动作3"],
            ["动作1到动作4"], ["动作2到动作3"], ["动作3"],
        ])
        signals = compute_stat_score(
            ConfidenceConfig(), 7, [8] * 7, patterns, False, None, trajs,
        )[1]
        # 去重覆盖 1-4 共 4 步 / 56 总步数 → 冗余占比极低，信号接近满分
        self.assertGreater(signals["redundancy_ratio"], 0.9)


class TestSchemasFix(unittest.TestCase):
    """P0-6：GoldenPathPattern.to_json 嵌套缺陷修复"""

    def test_to_json_serializable_ids(self):
        pattern = GoldenPathPattern(
            golden_path=["a", "b"],
            relevant_trajectories=[make_traj("t0", ["a", "b"])],
        )
        data = pattern.to_json()
        self.assertEqual(data["relevant_trajectory_ids"], ["t0"])
        self.assertEqual(data["golden_path"], ["a", "b"])
        # 旧缺陷：外层多包一层列表且元素不可序列化
        self.assertNotIn("relevant_trajectories", data)


if __name__ == "__main__":
    unittest.main()
