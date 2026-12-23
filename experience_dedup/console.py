from __future__ import annotations

import sys
import time
from typing import Any, Dict, Optional


def _format_seconds(seconds: Optional[float]) -> str:
    if seconds is None:
        return "计算中"
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes:02d}:{seconds:02d}"


class _PlainProgressBar:
    def __init__(self, total, desc, **kwargs):
        self.total = total
        self.desc = desc
        self.n = 0
        self.unit = kwargs.get("unit", "it")
        self.leave = kwargs.get("leave", True)
        self.mininterval = kwargs.get("mininterval", 0.1)
        self.postfix = ""
        self.started = time.monotonic()
        self.last_refresh = 0.0
        self.closed = False
        self.refresh(force=True)

    def set_description(self, desc):
        self.desc = desc

    def set_postfix(self, **kwargs):
        self.postfix = ", " + ", ".join(f"{key}={value}" for key, value in kwargs.items())

    def refresh(self, force=False):
        if self.closed:
            return
        now = time.monotonic()
        if not force and now - self.last_refresh < self.mininterval and self.n < self.total:
            return
        self.last_refresh = now
        elapsed = max(0.0, now - self.started)
        percent = self.n / self.total * 100 if self.total else 0.0
        filled = int(percent / 100 * 24)
        rate = self.n / elapsed if self.n and elapsed else None
        remaining = (self.total - self.n) / rate if rate else None
        rate_text = f"{rate:.2f}{self.unit}/s" if rate is not None else "—"
        text = (
            f"\r{self.desc}: {percent:3.0f}%|{'█' * filled}{' ' * (24 - filled)}| "
            f"{self.n}/{self.total} {self.unit} "
            f"[已用 {_format_seconds(elapsed)}, 预计剩余 {_format_seconds(remaining)}, "
            f"{rate_text}{self.postfix}]"
        )
        print(text, end="", file=sys.stderr, flush=True)

    def close(self):
        if self.closed:
            return
        if self.leave:
            self.n = self.total
        self.refresh(force=True)
        self.closed = True
        print(file=sys.stderr, flush=True)


try:
    from tqdm import tqdm
except ImportError:
    tqdm = _PlainProgressBar


_OVERALL_BAR_FORMAT = (
    "{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} 阶段 "
    "[已用 {elapsed}, 预计剩余 {remaining}, {rate_fmt}{postfix}]"
)
_BATCH_BAR_FORMAT = (
    "  {desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} 批 "
    "[已用 {elapsed}, 预计剩余 {remaining}, {rate_fmt}{postfix}]"
)
_PHASE_NAMES = {
    "prepare": "准备输入",
    "within_new": "批次内评分",
    "within_merge": "批次内合并",
    "new_to_library": "跨文件评分",
    "finalize": "写出报告",
    "completed": "已完成",
}
_EMBEDDING_PHASE_NAMES = {
    "within_new.task": "批次内 task Embedding",
    "within_new.instructions": "批次内 instructions Embedding",
    "new_to_library.task": "跨文件 task Embedding",
    "new_to_library.instructions": "跨文件 instructions Embedding",
}


class TqdmProgress:
    def __init__(self) -> None:
        self.overall = tqdm(
            total=5,
            desc="经验去重 [准备输入]",
            unit="阶段",
            position=0,
            leave=True,
            dynamic_ncols=True,
            mininterval=0.1,
            bar_format=_OVERALL_BAR_FORMAT,
        )
        self.batch: Optional[Any] = None

    def on_event(self, event: Dict[str, Any], state: Dict[str, Any]) -> None:
        event_name = event.get("event")
        phase = str(event.get("phase", ""))
        if event_name in {
            "run_started",
            "run_resumed",
            "phase_changed",
            "run_completed",
            "run_failed",
        }:
            self._close_batch()
            self.overall.n = min(
                int(state.get("current_step", 0)),
                int(state.get("total_steps", 5)),
            )
            phase_name = "失败" if event_name == "run_failed" else _PHASE_NAMES.get(phase, phase)
            self.overall.set_description(f"经验去重 [{phase_name}]")
            self.overall.refresh()

        if event_name == "embedding_started":
            self._close_batch()
            embedding = state.get("embedding") or {}
            total_batches = int(embedding.get("total_batches", 0))
            if total_batches:
                self.batch = tqdm(
                    total=total_batches,
                    desc=_EMBEDDING_PHASE_NAMES.get(phase, phase),
                    unit="批",
                    position=1,
                    leave=False,
                    dynamic_ncols=True,
                    mininterval=0.1,
                    bar_format=_BATCH_BAR_FORMAT,
                )
                self.batch.set_postfix(
                    缓存=f"{embedding.get('cached_texts', 0)}/{embedding.get('total_texts', 0)}",
                    待计算=embedding.get("missing_texts", 0),
                )
                self.batch.refresh()

        if event_name == "embedding_batch_saved":
            embedding = state.get("embedding") or {}
            if self.batch is not None:
                self.batch.n = int(embedding.get("completed_batches", 0))
                self.batch.set_postfix(
                    缓存=f"{embedding.get('cached_texts', 0)}/{embedding.get('total_texts', 0)}"
                )
                self.batch.refresh()
            self.overall.refresh()

    def _close_batch(self) -> None:
        if self.batch is not None:
            self.batch.close()
            self.batch = None

    def close(self) -> None:
        self._close_batch()
        self.overall.close()
