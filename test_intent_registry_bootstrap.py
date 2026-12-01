# -*- coding: utf-8 -*-
"""意图注册表 P1 建册（bootstrap）的单元测试。

纯数据加工，fixture 缓存构造在临时目录，无 LLM/网络依赖。
覆盖 UPGRADE_DESIGN.md P1 验收标准相关的全部行为：
- 建册确定性（同输入同注册表——D1 命名冻结的前提）；
- ACTIVE/CANDIDATE 门槛划分；canonical_name 沿用历史簇名不重生成；
- 占位簇名降级为字段拼接临时名；噪声(-1)不建册留待 P3；
- 稳定 ID 单调分配；质心归一化；映射文件覆盖；指纹头。
"""

import json
import math
import tempfile
import unittest
from pathlib import Path

from intent_registry.bootstrap import bootstrap_from_caches
from intent_registry.naming import build_provisional_name, resolve_canonical_name
from intent_registry.registry import load_registry, next_intent_id, normalized_centroid


def _vec(seed: float, dim: int = 8):
    return [round(math.sin(seed + i), 6) for i in range(dim)]


def _instr_item(key, app, instruction, action, target, emb_seed, cluster_cat=None):
    item = {
        "cache_key": key, "app": app, "instruction": instruction,
        "category": {"category": cluster_cat or "签到"},
        "core_action": action, "specific_target": target,
        "attributes": [], "task_fingerprint": "", "is_compound": False,
        "sub_intents": [], "core_intent": f"{action}{target}",
        "intent_embedding": _vec(emb_seed),          # composite 向量
        "target_embedding": _vec(emb_seed + 0.1), "action_embedding": _vec(emb_seed + 0.2),
        "extracted_at": "2026-11-28",
    }
    return item


def _intent_item(key, label, name, scope="", exclusions=""):
    return {"cache_key": key, "cluster_label": label, "intent_cluster_name": name,
            "cluster_scope": scope, "cluster_exclusions": exclusions}


class BootstrapFixture(unittest.TestCase):
    """构造 3 个簇 + 噪声的标准 fixture 并执行建册"""

    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="ir_bootstrap_test_"))

        # 簇 A：签到大簇（6 成员 ≥5 → ACTIVE，历史簇名有效 → 直接冻结）
        cls.instr_rows = [
            _instr_item(f"a{i}", "淘宝", f"淘宝签到指令{i}", "执行", "签到任务", 0.1 * i)
            for i in range(6)
        ]
        # 簇 B：小簇（3 成员 <5 → CANDIDATE，历史簇名是占位 → 临时名）
        cls.instr_rows += [
            _instr_item(f"b{i}", "抖音", f"查看月付{i}", "查看", "月付额度", 1.0 + 0.1 * i,
                        cluster_cat="支付查询")
            for i in range(3)
        ]
        # 簇 C：中簇（5 成员 → ACTIVE 边界值，历史簇名以"类别 "开头 → 临时名）
        cls.instr_rows += [
            _instr_item(f"c{i}", "微信", f"改昵称{i}", "修改", "昵称", 2.0 + 0.1 * i,
                        cluster_cat="应用设置配置")
            for i in range(5)
        ]
        # 噪声：-1 不建册
        cls.instr_rows += [_instr_item("n0", "淘宝", "embedding失败的指令", "执行", "任务", 9.9)]

        cls.intent_rows = (
            [_intent_item(f"a{i}", 0, "执行签到任务", scope="在会员页签到", exclusions="不含考勤打卡")
             for i in range(6)]
            + [_intent_item(f"b{i}", 1, "未成簇意图/噪声") for i in range(3)]
            + [_intent_item(f"c{i}", 2, "类别 2") for i in range(5)]
            + [_intent_item("n0", -1, "未成簇意图/噪声")]
        )

        instr_path = cls.tmp / "instruction_cache.jsonl"
        intent_path = cls.tmp / "intent_cache.jsonl"
        with open(instr_path, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in cls.instr_rows)
        with open(intent_path, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in cls.intent_rows)

        cls.summary = bootstrap_from_caches(
            instr_path, intent_path, cls.tmp / "registry_out", fingerprint="fp-v1:test")
        cls.entries = load_registry(cls.tmp / "registry_out" / "intent_registry.jsonl")
        by_id = {e.intent_id: e for e in cls.entries}
        cls.by_name = {e.canonical_name: e for e in cls.entries}
        cls.by_id_map = by_id

        cls.map_rows = [json.loads(line) for line in
                        (cls.tmp / "registry_out" / "instruction_intent_map.jsonl").read_text(
                            encoding="utf-8").splitlines() if line.strip()]

    # ---------- 建册统计 ----------

    def test_summary_counts(self):
        self.assertEqual(self.summary["total_intents"], 3)
        self.assertEqual(self.summary["active_intents"], 2)      # A(6) C(5)
        self.assertEqual(self.summary["candidate_intents"], 1)   # B(3)
        self.assertEqual(self.summary["mapped_instructions"], 14)
        self.assertEqual(self.summary["unmapped_instructions"], 1)  # 噪声 n0

    def test_registry_fingerprint_header(self):
        """注册表首行为全局指纹头（D7）"""
        first_line = (self.tmp / "registry_out" / "intent_registry.jsonl").read_text(
            encoding="utf-8").splitlines()[0]
        header = json.loads(first_line)
        self.assertEqual(header["registry_fingerprint"], "fp-v1:test")
        self.assertEqual(header["schema_version"], 1)

    # ---------- 状态与命名 ----------

    def test_active_freezes_existing_name(self):
        """大簇 ACTIVE 且 canonical_name 沿用历史簇名（不重生成——D1/D3）"""
        entry = self.by_name["执行签到任务"]
        self.assertEqual(entry.status, "ACTIVE")
        self.assertEqual(entry.member_count, 6)
        self.assertIsNone(entry.provisional_name)
        self.assertEqual(entry.card["scope"], "在会员页签到")
        self.assertEqual(entry.card["exclusions"], "不含考勤打卡")
        self.assertEqual(entry.category, "签到")
        self.assertEqual(entry.app, "淘宝")

    def test_placeholder_name_degrades_to_provisional(self):
        """占位簇名（未成簇意图/噪声 或 类别 N）降级为字段拼接临时名"""
        cand = self.by_name["查看 月付额度"]
        self.assertEqual(cand.status, "CANDIDATE")
        self.assertEqual(cand.provisional_name, "查看 月付额度")  # 拼接临时名
        # "类别 2" 开头的簇 C：5 成员达 ACTIVE 门槛，但名字仍是临时名
        c_entry = [e for e in self.entries if e.canonical_name == "修改 昵称"][0]
        self.assertEqual(c_entry.status, "ACTIVE")
        self.assertEqual(c_entry.provisional_name, "修改 昵称")

    def test_noise_not_registered(self):
        """-1 噪声不建册；映射文件中无其 cache_key（P3 池原料）"""
        self.assertNotIn("n0", {r["cache_key"] for r in self.map_rows})
        for e in self.entries:
            self.assertNotEqual(e.member_count, 1)

    # ---------- 稳定性与映射 ----------

    def test_ids_monotonic_and_unique(self):
        ids = [e.intent_id for e in self.entries]
        self.assertEqual(len(ids), len(set(ids)))
        nums = [int(i[2:]) for i in ids]
        self.assertEqual(nums, sorted(nums))

    def test_map_covers_all_clustered(self):
        by_key = {r["cache_key"]: r for r in self.map_rows}
        self.assertEqual(len(by_key), 14)
        # 同簇成员映射到同一 intent_id
        a_ids = {by_key[f"a{i}"]["intent_id"] for i in range(6)}
        self.assertEqual(len(a_ids), 1)

    def test_centroid_normalized(self):
        entry = self.by_name["执行签到任务"]
        norm = math.sqrt(sum(v * v for v in entry.centroid))
        self.assertAlmostEqual(norm, 1.0, places=5)

    def test_field_centroids_and_compound_count(self):
        """P2-S2：分字段质心落盘（指派门控判据）+ 复合成员计数"""
        entry = self.by_name["执行签到任务"]
        t_norm = math.sqrt(sum(v * v for v in entry.target_centroid))
        a_norm = math.sqrt(sum(v * v for v in entry.action_centroid))
        self.assertAlmostEqual(t_norm, 1.0, places=5)
        self.assertAlmostEqual(a_norm, 1.0, places=5)
        # fixture 全部非复合
        self.assertEqual(entry.compound_count, 0)

    def test_bootstrap_deterministic(self):
        """同输入重跑建册，结果逐字节一致（D1 命名冻结的可验证前提）"""
        with tempfile.TemporaryDirectory() as td:
            out2 = Path(td) / "registry_out"
            bootstrap_from_caches(
                self.tmp / "instruction_cache.jsonl",
                self.tmp / "intent_cache.jsonl",
                out2, fingerprint="fp-v1:test")
            file1 = (self.tmp / "registry_out" / "intent_registry.jsonl").read_text(encoding="utf-8")
            file2 = (out2 / "intent_registry.jsonl").read_text(encoding="utf-8")
            self.assertEqual(file1, file2)


class TestNamingHelpers(unittest.TestCase):

    def test_provisional_name_concat(self):
        self.assertEqual(
            build_provisional_name({"core_action": "修改", "specific_target": "昵称"}),
            "修改 昵称")

    def test_provisional_name_fallbacks(self):
        self.assertEqual(build_provisional_name({"specific_target": "昵称"}), "昵称")
        self.assertEqual(build_provisional_name({"core_intent": "执行签到"}), "执行签到")
        self.assertEqual(build_provisional_name({}), "未命名意图")

    def test_resolve_canonical_valid_name_kept(self):
        name, is_prov = resolve_canonical_name("查看抖音月付", [{}])
        self.assertEqual(name, "查看抖音月付")
        self.assertFalse(is_prov)

    def test_resolve_canonical_placeholder_degrades(self):
        for placeholder in ("未成簇意图/噪声", "类别 3", ""):
            name, is_prov = resolve_canonical_name(
                placeholder, [{"core_action": "查看", "specific_target": "月付额度"}])
            self.assertTrue(is_prov)
            self.assertEqual(name, "查看 月付额度")


class TestRegistryHelpers(unittest.TestCase):

    def test_next_intent_id(self):
        self.assertEqual(next_intent_id([]), "I-000001")
        self.assertEqual(next_intent_id(["I-000001", "I-000003"]), "I-000004")
        self.assertEqual(next_intent_id(["bad", "I-000009"]), "I-000010")

    def test_normalized_centroid_empty(self):
        self.assertEqual(normalized_centroid([]), [])
        self.assertEqual(normalized_centroid([[], []]), [])


if __name__ == "__main__":
    unittest.main()
