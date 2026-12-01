# -*- coding: utf-8 -*-
"""intent_registry 平移构件的独立测试（P2-S1）。

验证 clustering_core（过分割聚类 worker / DPP 采样）与 intent_gating
平移后在 registry 包内可独立工作（不 import pipeline，无 config 依赖）。
"""

import unittest

import numpy as np

from intent_registry.clustering_core import dpp_sample, process_cluster_worker
from intent_registry.intent_gating import BandedGatingConfig, gate_cluster_pair


def _unit_vec(angle: float, dim: int = 8) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    v[0] = np.cos(angle)
    v[1] = np.sin(angle)
    return v


class TestClusteringCore(unittest.TestCase):

    def test_cluster_worker_identical_vectors_single_cluster(self):
        """全等向量折叠后归一簇（防栈溢出机制的平移验证）"""
        X = np.stack([_unit_vec(0.0)] * 5)
        labels, coords = process_cluster_worker(X)
        self.assertEqual(labels.tolist(), [0, 0, 0, 0, 0])
        self.assertIsNone(coords)  # 默认不需要坐标

    def test_cluster_worker_distant_groups_split(self):
        """距离远的两组被过分割切开（阈值 0.13 语义）"""
        X = np.stack([_unit_vec(0.0), _unit_vec(0.01),
                      _unit_vec(np.pi / 2), _unit_vec(np.pi / 2 + 0.01)])
        labels, _ = process_cluster_worker(X)
        self.assertEqual(len(set(labels.tolist())), 2)
        self.assertEqual(labels[0], labels[1])
        self.assertEqual(labels[2], labels[3])

    def test_cluster_worker_tiny_inputs(self):
        labels0, _ = process_cluster_worker(np.zeros((0, 8), dtype=np.float32))
        self.assertEqual(len(labels0), 0)
        labels1, _ = process_cluster_worker(_unit_vec(0.0)[None, :])
        self.assertEqual(labels1.tolist(), [0])

    def test_dpp_sample_small_matrix_returns_all(self):
        X = np.stack([_unit_vec(a) for a in (0.0, 0.5, 1.0)])
        self.assertEqual(dpp_sample(X, k=5), [0, 1, 2])

    def test_dpp_sample_diverse_selection(self):
        """采样结果覆盖多方向（多样性语义的平移验证）。

        注意构造需张成 ≥k 维的数据：若全部向量共面（本征维度 2），
        DPP 选满 2 个正交基后残差归零、提前停止是正确行为。
        """
        rng = np.random.default_rng(42)
        base = rng.normal(size=(20, 8)).astype(np.float32)
        X = base / np.linalg.norm(base, axis=1, keepdims=True)
        picked = dpp_sample(X, k=3)
        self.assertEqual(len(picked), 3)
        # 选出的向量两两夹角可观（互不相似）
        for i in range(3):
            for j in range(i + 1, 3):
                sim = float(X[picked[i]] @ X[picked[j]])
                self.assertLess(sim, 0.95)


class TestGatingInRegistry(unittest.TestCase):

    def test_gating_importable_and_functional(self):
        """门控平移后行为不变：免检档/灰度带核心路径抽查"""
        config = BandedGatingConfig(s_high=0.95, s_low=0.80, t_target=0.80, t_action=0.70)
        a = np.stack([_unit_vec(0.0), _unit_vec(0.01)])
        b = np.stack([_unit_vec(0.02), _unit_vec(0.03)])
        v = gate_cluster_pair(config, a, b, a, b, a, b)
        self.assertTrue(v.allowed)
        self.assertEqual(v.band, "free_pass")

        far = np.stack([_unit_vec(np.pi / 2)])
        v2 = gate_cluster_pair(config, a[:1], far, a[:1], far, a[:1], far)
        self.assertFalse(v2.allowed)
        self.assertEqual(v2.band, "free_block")


if __name__ == "__main__":
    unittest.main()
