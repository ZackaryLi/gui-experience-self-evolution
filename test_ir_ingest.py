# -*- coding: utf-8 -*-
"""日增量入典（P2-S4）的端到端单元测试。

Fake 数据全链路：bootstrap 建册 → 构造次日新增指令 → run_ingest 三分流
→ 验证注册表更新 / 局部重算 / 新簇建册 / 幂等性。无 LLM/网络依赖
（ingest V1 全部判定为确定性计算）。
"""

import json
import math
import tempfile
import unittest
from pathlib import Path

from intent_registry.bootstrap import bootstrap_from_caches
from intent_registry.ingest import run_ingest
from intent_registry.registry import load_registry


def _vec(seed: float, dim: int = 8):
    v = [math.sin(seed + i) for i in range(dim)]
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v]


def _instr(key, app, instruction, action, target, seed, cat="签到",
           compound=False, date="2026-11-28"):
    return {
        "cache_key": key, "app": app, "instruction": instruction,
        "category": {"category": cat},
        "core_action": action, "specific_target": target,
        "attributes": [], "task_fingerprint": "", "is_compound": compound,
        "sub_intents": [], "core_intent": f"{action}{target}",
        "intent_embedding": _vec(seed),
        "target_embedding": _vec(seed + 0.01),
        "action_embedding": _vec(seed + 0.02),
        "extracted_at": date,
    }


def _intent_row(key, label, name):
    return {"cache_key": key, "cluster_label": label, "intent_cluster_name": name}


class TestIngest(unittest.TestCase):

    def setUp(self):
        """每个用例独立建册（ingest 会修改注册表，必须隔离状态）"""
        self.tmp = Path(tempfile.mkdtemp(prefix="ir_ingest_test_"))

        # ---- 第一天：建册（一个 6 成员 ACTIVE 意图）----
        day1 = [_instr(f"a{i}", "淘宝", f"淘宝签到{i}", "执行", "签到任务", 0.1 * i)
                for i in range(6)]
        self.day1_file = self.tmp / "day1.jsonl"
        self.day1_file.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in day1),
            encoding="utf-8")
        intent_rows = [_intent_row(f"a{i}", 0, "执行签到任务") for i in range(6)]
        intent_file = self.tmp / "intent_cache.jsonl"
        intent_file.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in intent_rows),
            encoding="utf-8")

        self.data_dir = self.tmp / "registry_data"
        bootstrap_from_caches(self.day1_file, intent_file, self.data_dir)

    def _run_day2(self):
        """次日数据：近距指派 1 条 + 远距新簇 6 条 + 远距小簇 2 条"""
        day2 = [
            # ① 近距：与既有"执行签到任务"质心极近 → free_assign
            _instr("x1", "淘宝", "淘宝今天的签到做一下", "执行", "签到任务", 0.35,
                   date="2026-12-01"),
        ]
        day2 += [
            # ③ 远距：新任务族 6 条 → 聚成新 ACTIVE 意图
            _instr(f"y{i}", "微信", f"把名字改成张三{i}", "修改", "昵称", 2.0 + 0.02 * i,
                   cat="应用设置配置", date="2026-12-01")
            for i in range(6)
        ]
        day2 += [
            # ③ 远距：小众任务 2 条 → CANDIDATE
            _instr(f"z{i}", "抖音", f"查看月付额度{i}", "查看", "月付额度", 4.0 + 0.02 * i,
                   cat="支付查询", date="2026-12-01")
            for i in range(2)
        ]
        day2_file = self.tmp / "day2.jsonl"
        # 指令缓存 = 全量（历史 + 新增），ingest 内部按映射求增量
        all_rows = [json.loads(line) for line in self.day1_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        all_rows += day2
        day2_file.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in all_rows),
            encoding="utf-8")
        return run_ingest(day2_file, self.data_dir)

    def test_ingest_three_way_flow(self):
        stats = self._run_day2()
        self.assertEqual(stats["delta_instructions"], 9)
        self.assertGreaterEqual(stats["free_assigned"] + stats["gray_band"], 1)
        self.assertEqual(stats["new_intents"], 1)       # y 族 6 条 → 新 ACTIVE
        self.assertEqual(stats["new_candidates"], 1)    # z 族 2 条 → CANDIDATE

        # 注册表状态
        entries = load_registry(self.data_dir / "intent_registry.jsonl")
        by_name = {e.canonical_name: e for e in entries}
        sign_in = by_name["执行签到任务"]
        # 指派后成员数增加（free 或局部重算二选一，至少 +1）
        self.assertEqual(sign_in.member_count, 7)
        self.assertEqual(sign_in.centroid_version, 1)   # 质心增量更新过
        # 新意图名是字段拼接临时名（LLM 定名 P3 接线）
        new_active = [e for e in entries if e.status == "ACTIVE" and e.canonical_name == "修改 昵称"]
        self.assertEqual(len(new_active), 1)
        self.assertEqual(new_active[0].member_count, 6)
        # CANDIDATE 小簇
        cand = by_name["查看 月付额度"]
        self.assertEqual(cand.status, "CANDIDATE")
        self.assertEqual(cand.member_count, 2)

        # 映射覆盖：9 条新增全部有 intent_id
        map_rows = [json.loads(line) for line in
                    (self.data_dir / "instruction_intent_map.jsonl").read_text(
                        encoding="utf-8").splitlines() if line.strip()]
        mapped_keys = {r["cache_key"] for r in map_rows}
        self.assertTrue({"x1", "y0", "y5", "z0", "z1"} <= mapped_keys)
        via = {r["cache_key"]: r["assigned_via"] for r in map_rows}
        self.assertEqual(via["x1"], "free_assign")

    def test_ingest_idempotent(self):
        """同数据重复 ingest：增量为零，注册表不变（幂等）"""
        self._run_day2()
        before = (self.data_dir / "intent_registry.jsonl").read_text(encoding="utf-8")
        stats = run_ingest(self.tmp / "day2.jsonl", self.data_dir)
        self.assertEqual(stats["delta_instructions"], 0)
        after = (self.data_dir / "intent_registry.jsonl").read_text(encoding="utf-8")
        # 空增量早退不重写文件（save 未被调用），内容不变
        self.assertEqual(before, after)

    def test_centroid_shift_after_assignment(self):
        """指派后质心被拉动但仍归一化（增量更新语义）"""
        self._run_day2()
        entries = load_registry(self.data_dir / "intent_registry.jsonl")
        sign_in = [e for e in entries if e.canonical_name == "执行签到任务"][0]
        norm = math.sqrt(sum(v * v for v in sign_in.centroid))
        self.assertAlmostEqual(norm, 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
