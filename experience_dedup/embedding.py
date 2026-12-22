from __future__ import annotations

import asyncio
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Protocol, Sequence

import numpy as np


class EmbeddingError(RuntimeError):
    pass


class EmbeddingPort(Protocol):
    async def embed(
        self,
        texts: List[str],
        model: str = "bge-m3",
    ) -> List[List[float]]:
        ...


class MlOpsEmbeddingClient:
    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = "http://mlops.huawei.com/mlops-service/api/v2/agentService/v1",
        client: object = None,
        batch_size: int = 64,
        max_concurrency: int = 4,
        max_retries: int = 3,
    ) -> None:
        self._owns_client = client is None
        if client is None:
            if not api_key:
                raise ValueError("必须提供 Embedding API Key")
            try:
                from openai import AsyncOpenAI
            except ImportError as error:
                raise EmbeddingError("使用 MLOps Embedding 需要安装 openai") from error
            client = AsyncOpenAI(api_key=api_key, base_url=base_url)
        self.client = client
        self.batch_size = batch_size
        self.max_retries = max_retries
        self.semaphore = asyncio.Semaphore(max_concurrency)
        self.api_calls = 0

    async def _embed_batch(self, texts: List[str], model: str) -> List[List[float]]:
        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                async with self.semaphore:
                    self.api_calls += 1
                    response = await self.client.embeddings.create(
                        input=texts,
                        model=model,
                    )
                data = sorted(response.data, key=lambda item: item.index)
                vectors = [list(item.embedding) for item in data]
                if len(vectors) != len(texts):
                    raise EmbeddingError("Embedding 返回数量与输入数量不一致")
                return vectors
            except asyncio.CancelledError:
                raise
            except Exception as error:
                last_error = error
                if attempt + 1 < self.max_retries:
                    await asyncio.sleep(2 ** attempt)
        raise EmbeddingError(f"Embedding 请求失败: {type(last_error).__name__}: {last_error}")

    async def embed(self, texts: List[str], model: str = "bge-m3") -> List[List[float]]:
        if not texts:
            return []
        batches = [texts[index:index + self.batch_size] for index in range(0, len(texts), self.batch_size)]
        results = await asyncio.gather(*(self._embed_batch(batch, model) for batch in batches))
        return [vector for batch in results for vector in batch]

    async def close(self) -> None:
        if self._owns_client and hasattr(self.client, "close"):
            await self.client.close()


class VectorCache:
    def __init__(
        self,
        cache_dir: str | Path,
        model: str,
        normalization_version: str = "1",
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.model = model
        self.normalization_version = normalization_version
        self.vector_dir = self.cache_dir / "vectors"
        self.manifest_path = self.cache_dir / "manifest.json"
        self.entries: Dict[str, Dict[str, object]] = {}
        self.warnings: List[str] = []
        self._load_manifest()

    @staticmethod
    def cache_key(model: str, normalization_version: str, text: str) -> str:
        text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        raw = f"{model}\0{normalization_version}\0{text_hash}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _load_manifest(self) -> None:
        if not self.manifest_path.exists():
            return
        try:
            payload = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            entries = payload.get("entries", {})
            if not isinstance(entries, dict):
                raise ValueError("entries 不是对象")
            self.entries = entries
        except (OSError, ValueError, json.JSONDecodeError) as error:
            self.entries = {}
            self.warnings.append(f"缓存清单损坏，已重建内存索引: {type(error).__name__}")

    def get(self, key: str) -> Optional[np.ndarray]:
        entry = self.entries.get(key)
        if not isinstance(entry, dict):
            return None
        path = self.vector_dir / f"{key}.npy"
        try:
            vector = np.load(path, allow_pickle=False).astype(np.float32, copy=False)
            if vector.ndim != 1 or vector.size == 0 or not np.isfinite(vector).all():
                raise ValueError("向量维度或数值无效")
            if vector.size != int(entry.get("dimension", 0)):
                raise ValueError("向量维度与清单不一致")
            if float(np.linalg.norm(vector)) == 0:
                raise ValueError("零向量无效")
            return vector
        except (OSError, ValueError) as error:
            self.entries.pop(key, None)
            self.warnings.append(f"忽略损坏向量缓存 {key}: {type(error).__name__}")
            return None

    def put(self, key: str, text: str, vector: np.ndarray) -> None:
        self.vector_dir.mkdir(parents=True, exist_ok=True)
        path = self.vector_dir / f"{key}.npy"
        if not path.exists():
            descriptor, temporary_name = tempfile.mkstemp(
                prefix=f".{key}.",
                suffix=".tmp",
                dir=self.vector_dir,
            )
            try:
                with os.fdopen(descriptor, "wb") as temporary_file:
                    np.save(temporary_file, vector, allow_pickle=False)
                    temporary_file.flush()
                    os.fsync(temporary_file.fileno())
                os.replace(temporary_name, path)
            except BaseException:
                try:
                    os.unlink(temporary_name)
                except OSError:
                    pass
                raise
        self.entries[key] = {
            "model": self.model,
            "normalization_version": self.normalization_version,
            "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "dimension": int(vector.size),
        }

    def flush(self) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "model": self.model,
            "normalization_version": self.normalization_version,
            "entries": dict(sorted(self.entries.items())),
        }
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=".manifest.",
            suffix=".tmp",
            dir=self.cache_dir,
        )
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as temporary_file:
                json.dump(payload, temporary_file, ensure_ascii=False, indent=2)
                temporary_file.flush()
                os.fsync(temporary_file.fileno())
            os.replace(temporary_name, self.manifest_path)
        except BaseException:
            try:
                os.unlink(temporary_name)
            except OSError:
                pass
            raise


class CachedEmbedder:
    def __init__(
        self,
        embedder: EmbeddingPort,
        cache: Optional[VectorCache],
        model: str,
        normalization_version: str = "1",
    ) -> None:
        self.embedder = embedder
        self.cache = cache
        self.model = model
        self.normalization_version = normalization_version
        self.memory: Dict[str, np.ndarray] = {}
        self.stats = {
            "texts_requested": 0,
            "unique_texts": 0,
            "memory_hits": 0,
            "disk_cache_hits": 0,
            "embedding_texts": 0,
        }

    async def embed(self, texts: List[str], model: str | None = None) -> List[List[float]]:
        del model
        self.stats["texts_requested"] += len(texts)
        keys = [
            VectorCache.cache_key(self.model, self.normalization_version, text)
            for text in texts
        ]
        self.stats["unique_texts"] += len(set(keys))
        missing: Dict[str, str] = {}
        for text, key in zip(texts, keys):
            if not text.strip():
                raise EmbeddingError("空文本不能生成有效 Embedding")
            if key in self.memory:
                self.stats["memory_hits"] += 1
                continue
            cached = self.cache.get(key) if self.cache else None
            if cached is not None:
                self.memory[key] = cached
                self.stats["disk_cache_hits"] += 1
            else:
                missing.setdefault(key, text)

        if missing:
            missing_items = sorted(missing.items())
            vectors = await self.embedder.embed(
                [text for _, text in missing_items],
                model=self.model,
            )
            if len(vectors) != len(missing_items):
                raise EmbeddingError("Embedding 返回数量与去重输入数量不一致")
            for (key, text), raw_vector in zip(missing_items, vectors):
                vector = np.asarray(raw_vector, dtype=np.float32)
                if vector.ndim != 1 or vector.size == 0 or not np.isfinite(vector).all():
                    raise EmbeddingError("Embedding 返回了无效向量")
                if float(np.linalg.norm(vector)) == 0:
                    raise EmbeddingError("Embedding 返回了零向量")
                self.memory[key] = vector
                if self.cache:
                    self.cache.put(key, text, vector)
            self.stats["embedding_texts"] += len(missing_items)
            if self.cache:
                self.cache.flush()

        return [self.memory[key].tolist() for key in keys]

    async def close(self) -> None:
        if self.cache:
            self.cache.flush()
        close = getattr(self.embedder, "close", None)
        if close is not None:
            await close()
