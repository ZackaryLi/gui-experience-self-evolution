# -*- coding: utf-8 -*-
"""升级版 pipeline 减法收缩（P2-S5）的单元测试。

验证（UPGRADE_DESIGN.md 4.3 减法清单）：
1. 聚类编排已退役：模块中不存在 _run_global_clustering_on_cache，
   run() 不再调用聚类（结构性断言）；
2. _load_intent_registry_labels：map+registry join 正确、文件缺失
   返回空（未建册不阻塞 Verdict）；
3. 阶段二注入语义：intent_id/canonical_name 来自注册表映射，
   未注册指令挂"未注册意图"。

测试基建：与 test_verdict_text_and_steps.py 相同（stub aiohttp +
dummy config.json），但加载升级版包。
"""

import asyncio
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent


class TestReducedPipeline(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls._tmp_dir = tempfile.mkdtemp(prefix="trp_upg_test_")
        with open(os.path.join(cls._tmp_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump({"embedding_api_key": "dummy_key", "chat_api_key": "dummy_key"}, f)

        cls._orig_cwd = os.getcwd()
        cls._orig_sys_path = list(sys.path)
        cls._orig_modules = {
            k: sys.modules.get(k)
            for k in ("aiohttp",
                      "trajectory_routing_pipeline_clustering_upgrade",
                      "trajectory_routing_pipeline")  # 防同名包互扰
        }

        fake_aiohttp = types.ModuleType("aiohttp")
        for attr in ("ClientSession", "TCPConnector", "ClientTimeout", "ClientError", "TimeoutError"):
            setattr(fake_aiohttp, attr, type(attr, (), {}))
        sys.modules["aiohttp"] = fake_aiohttp

        os.chdir(cls._tmp_dir)
        if str(_REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(_REPO_ROOT))

        # 预先占位稳定版包（防止其被意外加载），再导入升级版
        if "trajectory_routing_pipeline" not in sys.modules:
            sys.modules["trajectory_routing_pipeline"] = types.ModuleType("trajectory_routing_pipeline")
        import trajectory_routing_pipeline_clustering_upgrade.pipeline as upg
        cls.upg = upg

    @classmethod
    def tearDownClass(cls):
        os.chdir(cls._orig_cwd)
        sys.path[:] = cls._orig_sys_path
        for name, mod in cls._orig_modules.items():
            if mod is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = mod
        for name in [k for k in sys.modules
                     if k.startswith(("trajectory_routing_pipeline",
                                      "trajectory_routing_pipeline_clustering_upgrade"))]:
            del sys.modules[name]

    def _make_pipeline(self, save_name="reduced_out"):
        return self.upg.TrajectoryRoutingPipeline(os.path.join(self._tmp_dir, save_name))

    # ---------- 结构性断言：聚类职责已移交 ----------

    def test_clustering_orchestration_removed(self):
        """聚类编排方法已从升级版 pipeline 退役（职责移交 intent_registry）"""
        self.assertFalse(hasattr(self.upg.TrajectoryRoutingPipeline, "_run_global_clustering_on_cache"))
        src = Path(self.upg.__file__).read_text(encoding="utf-8")
        self.assertNotIn("_run_global_clustering_on_cache(", src)

    def test_intent_label_paths_configured(self):
        """意图标签路径对齐 8.2 契约（intent_registry_data/ 只读）"""
        p = self._make_pipeline()
        self.assertTrue(str(p.intent_map_path).endswith(
            "intent_registry_data" + os.sep + "instruction_intent_map.jsonl")
            or str(p.intent_map_path).endswith(
                "intent_registry_data/instruction_intent_map.jsonl"))
        self.assertTrue(str(p.intent_registry_path).endswith("intent_registry.jsonl"))

    # ---------- 映射加载 ----------

    def test_load_intent_registry_labels_join(self):
        """map（cache_key→intent_id）与 registry（intent_id→名）正确 join"""
        p = self._make_pipeline()
        data_dir = p.save_path / "intent_registry_data"
        data_dir.mkdir(parents=True, exist_ok=True)
        with open(data_dir / "intent_registry.jsonl", "w", encoding="utf-8") as f:
            f.write('{"registry_fingerprint": "fp", "schema_version": 1}\n')
            f.write(json.dumps({"intent_id": "I-000001", "canonical_name": "查看抖音月付"},
                               ensure_ascii=False) + "\n")
        with open(data_dir / "instruction_intent_map.jsonl", "w", encoding="utf-8") as f:
            f.write(json.dumps({"cache_key": "ck1", "intent_id": "I-000001"},
                               ensure_ascii=False) + "\n")

        labels = p._load_intent_registry_labels()
        self.assertEqual(labels["ck1"], {"intent_id": "I-000001", "canonical_name": "查看抖音月付"})

    def test_load_labels_missing_files_returns_empty(self):
        """未建册/未 ingest：返回空映射，不抛异常（不阻塞 Verdict 流程）"""
        p = self._make_pipeline("reduced_out2")
        self.assertEqual(p._load_intent_registry_labels(), {})

    def test_load_labels_tolerates_bad_lines(self):
        """坏行跳过（append-only JSONL 语义）"""
        p = self._make_pipeline("reduced_out3")
        data_dir = p.save_path / "intent_registry_data"
        data_dir.mkdir(parents=True, exist_ok=True)
        with open(data_dir / "instruction_intent_map.jsonl", "w", encoding="utf-8") as f:
            f.write("坏行\n")
            f.write(json.dumps({"cache_key": "ck9", "intent_id": "I-000009"}) + "\n")
        labels = p._load_intent_registry_labels()
        self.assertIn("ck9", labels)

    # ---------- 阶段二注入语义 ----------

    def test_stage2_injection_via_registry_map(self):
        """阶段二注入：注册表映射命中与未命中两种路径的挂标签语义"""
        p = self._make_pipeline("reduced_out4")
        data_dir = p.save_path / "intent_registry_data"
        data_dir.mkdir(parents=True, exist_ok=True)
        with open(data_dir / "intent_registry.jsonl", "w", encoding="utf-8") as f:
            f.write(json.dumps({"intent_id": "I-000001", "canonical_name": "执行签到任务"},
                               ensure_ascii=False) + "\n")
        with open(data_dir / "instruction_intent_map.jsonl", "w", encoding="utf-8") as f:
            f.write(json.dumps({"cache_key": self.upg.get_normalized_key("淘宝", "淘宝签到1")},
                               ensure_ascii=False) + "\n")  # 无 intent_id 的坏行应被跳过
            f.write(json.dumps({"cache_key": self.upg.get_normalized_key("淘宝", "淘宝签到1"),
                                "intent_id": "I-000001"}, ensure_ascii=False) + "\n")

        # 模拟阶段二注入段的核心逻辑（与 _run_trajectory_verdict 3.2 一致）
        labels = p._load_intent_registry_labels()
        key_hit = self.upg.get_normalized_key("淘宝", "淘宝签到1")
        key_miss = self.upg.get_normalized_key("淘宝", "从未见过的指令")

        reg_info = labels.get(key_hit)
        traj_hit = {
            "intent_id": (reg_info or {}).get("intent_id"),
            "intent_cluster_name": (reg_info or {}).get("canonical_name", "未注册意图"),
        }
        self.assertEqual(traj_hit["intent_id"], "I-000001")
        self.assertEqual(traj_hit["intent_cluster_name"], "执行签到任务")

        reg_info = labels.get(key_miss)
        traj_miss = {
            "intent_id": (reg_info or {}).get("intent_id"),
            "intent_cluster_name": (reg_info or {}).get("canonical_name", "未注册意图"),
        }
        self.assertIsNone(traj_miss["intent_id"])
        self.assertEqual(traj_miss["intent_cluster_name"], "未注册意图")


if __name__ == "__main__":
    unittest.main()
