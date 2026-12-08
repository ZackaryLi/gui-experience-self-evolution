# -*- coding: utf-8 -*-
"""聚类核心纯函数（自 trajectory_routing_pipeline_clustering_upgrade/pipeline.py 平移）。

包含过分割层次聚类 worker 与 DPP 多样性采样——供 intent_registry 的
当日新簇聚类（ingest）与候选池复审（review，P3）复用。
仅依赖 numpy/sklearn，不 import pipeline（规避其模块级 config.json 读取）。
"""

import typing as t

import numpy as np
from sklearn.cluster import AgglomerativeClustering


def process_cluster_worker(local_X: np.ndarray, need_coords: bool = False):
    """过分割层次聚类 worker（与升级版 pipeline 同版实现）。

    样本 L2 归一化 → 全等向量折叠去重（防层次聚类栈溢出）→
    complete linkage 距离阈值 0.13 过分割（相似度 ≥0.87 直接成簇，
    宁可错分不可错合）。
    """
    n_samples = len(local_X)

    # 1. 极小样本保护
    if n_samples == 0:
        return np.array([], dtype=int), np.empty((0, 2), dtype=np.float32)
    if n_samples == 1:
        return np.zeros(1, dtype=int), np.zeros((1, 2), dtype=np.float32)

    # 2. 样本级 L2 归一化
    norms = np.linalg.norm(local_X, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    normed_X = local_X / norms

    # 3. 全等重复向量先折叠去重再聚类
    rounded_X = np.round(normed_X, decimals=5)
    _, unique_indices, inverse_indices = np.unique(
        rounded_X, axis=0, return_index=True, return_inverse=True
    )
    unique_X = normed_X[unique_indices]
    n_unique = len(unique_X)

    if n_unique == 1:
        labels = np.zeros(n_samples, dtype=int)
    else:
        clustering = AgglomerativeClustering(
            n_clusters=None,
            metric='cosine',
            linkage='complete',
            distance_threshold=0.13
        )
        unique_labels = clustering.fit_predict(unique_X)
        labels = unique_labels[inverse_indices]

    # 4. 按需降维（registry 场景不需要坐标，默认直接返回）
    if not need_coords:
        return labels, None

    # 与升级版 pipeline 相同的按需降维逻辑（此处仅池复审可视化等场景使用）
    if n_unique < 2 or np.var(normed_X) < 1e-8:
        coords2d = np.zeros((n_samples, 2), dtype=np.float32)
    else:
        from sklearn.decomposition import PCA
        try:
            coords2d = PCA(n_components=2).fit_transform(normed_X)
            coords2d = np.nan_to_num(coords2d, nan=0.0, posinf=0.0, neginf=0.0)
        except Exception:
            coords2d = np.zeros((n_samples, 2), dtype=np.float32)

    return labels, coords2d


def dpp_sample(features_matrix: np.ndarray, k: int) -> t.List[int]:
    """贪心 DPP 多样性采样（与升级版 pipeline 同版实现）。

    重心归一化锚点 + 增量投影残差更新 + 二次 Gram-Schmidt 正交化，
    用于簇命名/复审的成员采样。
    """
    n_items = features_matrix.shape[0]
    if n_items <= k:
        return list(range(n_items))

    norms = np.linalg.norm(features_matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    normed_features = features_matrix / norms

    selected = []
    basis = []

    centroid = np.mean(normed_features, axis=0)
    c_norm = np.linalg.norm(centroid)
    if c_norm > 1e-9:
        centroid = centroid / c_norm

    first_idx = int(np.argmax(normed_features @ centroid))
    selected.append(first_idx)

    first_vec = normed_features[first_idx].copy()
    basis.append(first_vec / (np.linalg.norm(first_vec) + 1e-9))

    ortho_norms_sq = np.ones(n_items, dtype=np.float32)
    ortho_norms_sq[first_idx] = -1.0

    for _ in range(1, k):
        last_b = basis[-1]
        ortho_norms_sq -= (normed_features @ last_b) ** 2
        ortho_norms_sq[selected] = -1.0

        next_idx = int(np.argmax(ortho_norms_sq))
        if ortho_norms_sq[next_idx] < 1e-5:
            break

        selected.append(next_idx)

        new_vec = normed_features[next_idx].copy()
        for _ in range(2):
            for b in basis:
                new_vec -= (new_vec @ b) * b

        vec_norm = np.linalg.norm(new_vec)
        if vec_norm < 1e-6:
            break
        basis.append(new_vec / vec_norm)

    return selected
