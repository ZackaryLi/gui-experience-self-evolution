# -*- coding: utf-8 -*-
"""三分流指派判定（P2-S3）的单元测试。

纯函数测试：Fake 注册表 + 确定性向量，覆盖 D5 全部铁律——
绝对阈值非 argmax、复合冲突降级、分字段门控一票否决、
质心缺失证据不足降级、空注册表冷启动退化。
"""

import math
import unittest

from intent_registry.assignment import (
    AssignmentConfig, assign_instruction, batch_assign,
)
from intent_registry.registry import RegistryEntry


def _vec(seed: float, dim: int = 8):
    v = [math.sin(seed + i) for i in range(dim)]
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v]


def _intent(iid, centroid_seed, compound_count=0, member_count=10,
            with_fields=True):
    return RegistryEntry(
        intent_id=iid, canonical_name=f"意图{iid}",
        centroid=_vec(centroid_seed),
        target_centroid=_vec(centroid_seed + 0.01) if with_fields else [],
        action_centroid=_vec(centroid_seed + 0.02) if with_fields else [],
        member_count=member_count, compound_count=compound_count,
        status="ACTIVE",
    )


class TestAssignment(unittest.TestCase):

    def setUp(self):
        self.config = AssignmentConfig(s_high=0.96, s_low=0.80,
                                       t_target=0.82, t_action=0.70)
        # 意图质心在 seed 0.0 方向；测试指令用极近/中距/远三种
        self.intents = [_intent("I-000001", 0.0)]

    def test_free_assign_high_confidence(self):
        """极近向量 + 分字段达标 + 复合性一致 → 免检指派"""
        v = assign_instruction(self.config, _vec(0.001), _vec(0.011), _vec(0.021),
                               is_compound=False, intents=self.intents)
        self.assertEqual(v.decision, "free_assign")
        self.assertEqual(v.intent_id, "I-000001")
        self.assertTrue(v.top_sim >= 0.96)

    def test_unmatched_below_s_low_regardless_of_nearest(self):
        """铁律：低于 s_low 一律 unmatched，与"最近的质心是谁"无关"""
        v = assign_instruction(self.config, _vec(1.5), _vec(1.5), _vec(1.5),
                               is_compound=False, intents=self.intents)
        self.assertEqual(v.decision, "unmatched")
        self.assertIsNone(v.intent_id)
        self.assertIsNotNone(v.top_intent_id)  # 诊断信息存在但禁止据此归类

    def test_gray_band_middle_distance(self):
        """中距离（s_low, s_high）→ 灰度带转局部重算，本层不决定"""
        # seed 差制造 ~0.85 相似度
        v = assign_instruction(self.config, _vec(0.5), _vec(0.51), _vec(0.52),
                               is_compound=False, intents=self.intents)
        self.assertIn(v.decision, ("gray_band", "unmatched"))
        if v.top_sim > self.config.s_low:
            self.assertEqual(v.decision, "gray_band")

    def test_compound_mismatch_downgrades_to_gray(self):
        """复合指令 vs 简单意图：即使 sim ≥ s_high 也降级灰度带"""
        v = assign_instruction(self.config, _vec(0.001), _vec(0.011), _vec(0.021),
                               is_compound=True, intents=self.intents)
        self.assertEqual(v.decision, "gray_band")
        self.assertEqual(v.reason, "compound_mismatch")

    def test_compound_instruction_matches_compound_intent(self):
        """复合 vs 复合：复合性一致，正常走门控"""
        intents = [_intent("I-000002", 0.0, compound_count=8, member_count=10)]
        v = assign_instruction(self.config, _vec(0.001), _vec(0.011), _vec(0.021),
                               is_compound=True, intents=intents)
        self.assertEqual(v.decision, "free_assign")

    def test_field_gate_veto(self):
        """分字段门控一票否决：target 路不达标 → 降级灰度带"""
        v = assign_instruction(self.config, _vec(0.001), _vec(2.0), _vec(0.021),
                               is_compound=False, intents=self.intents)
        self.assertEqual(v.decision, "gray_band")
        self.assertEqual(v.reason, "field_gate_veto")

    def test_field_centroid_missing_degrades(self):
        """意图缺分字段质心（旧缓存建册）→ 证据不足降级灰度带"""
        intents = [_intent("I-000003", 0.0, with_fields=False)]
        v = assign_instruction(self.config, _vec(0.001), _vec(0.011), _vec(0.021),
                               is_compound=False, intents=intents)
        self.assertEqual(v.decision, "gray_band")
        self.assertEqual(v.reason, "field_centroid_missing")

    def test_empty_registry_cold_start(self):
        """空注册表（冷启动 D4）：全部 unmatched，无任何特殊分支"""
        v = assign_instruction(self.config, _vec(0.0), _vec(0.01), _vec(0.02),
                               is_compound=False, intents=[])
        self.assertEqual(v.decision, "unmatched")
        self.assertEqual(v.reason, "registry_empty_or_no_active_centroids")

    def test_candidate_pool_not_eligible_by_default(self):
        """CANDIDATE 意图默认不参与指派（机制 A 后置 D6）"""
        cand = _intent("I-000009", 0.0)
        cand.status = "CANDIDATE"
        v = assign_instruction(self.config, _vec(0.001), _vec(0.011), _vec(0.021),
                               is_compound=False, intents=[cand])
        self.assertEqual(v.decision, "unmatched")

    def test_batch_assign(self):
        """批量接口与单条判定结果一致"""
        instrs = [
            {"intent_embedding": _vec(0.001), "target_embedding": _vec(0.011),
             "action_embedding": _vec(0.021), "is_compound": False},
            {"intent_embedding": _vec(1.5), "target_embedding": _vec(1.5),
             "action_embedding": _vec(1.5), "is_compound": False},
        ]
        verdicts = batch_assign(self.config, instrs, self.intents)
        self.assertEqual(verdicts[0].decision, "free_assign")
        self.assertEqual(verdicts[1].decision, "unmatched")


if __name__ == "__main__":
    unittest.main()
