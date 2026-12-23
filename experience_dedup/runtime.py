from __future__ import annotations

import hashlib
import html
import json
import math
import os
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .models import Decision, DedupConfig, ExperienceDataError, PairScore
from .storage import _atomic_write, atomic_write_json, atomic_write_jsonl


RUN_STATE_FILE = "运行状态.json"
PROGRESS_HTML_FILE = "progress.html"
EVENTS_FILE = "events.jsonl"
RUN_CHECKPOINT_FILE = "checkpoints/run.json"
EMBEDDING_CACHE_FILE = "checkpoints/embeddings.jsonl"
PAIR_CHECKPOINT_FILES = {
    "within_new": "checkpoints/within_pairs.json",
    "new_to_library": "checkpoints/cross_pairs.json",
}


def _now() -> str:
    return datetime.now().astimezone().isoformat()


def _read_json(path: Path) -> Dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ExperienceDataError(f"检查点读取失败 {path}: {error}") from error
    if not isinstance(payload, dict):
        raise ExperienceDataError(f"检查点必须是 JSON 对象: {path}")
    return payload


def _pair_to_checkpoint(pair: PairScore) -> Dict[str, Any]:
    return {
        "left_id": pair.left_id,
        "right_id": pair.right_id,
        "left_source_ref": pair.left_source_ref,
        "right_source_ref": pair.right_source_ref,
        "relation": pair.relation,
        "app_scopes": list(pair.app_scopes),
        "decision": pair.decision.value,
        "s_task": pair.s_task,
        "c_sym": pair.c_sym,
        "r_sym": pair.r_sym,
        "s_inst": pair.s_inst,
        "s_final": pair.s_final,
        "content_jaccard": pair.content_jaccard,
        "content_lcs": pair.content_lcs,
        "content_similarity": pair.content_similarity,
        "reasons": list(pair.reasons),
        "action": pair.action,
        "kept_id": pair.kept_id,
        "merged_id": pair.merged_id,
        "final_survivor_id": pair.final_survivor_id,
    }


def _pair_from_checkpoint(payload: Dict[str, Any]) -> PairScore:
    try:
        return PairScore(
            left_id=str(payload["left_id"]),
            right_id=str(payload["right_id"]),
            left_source_ref=str(payload["left_source_ref"]),
            right_source_ref=str(payload["right_source_ref"]),
            relation=str(payload["relation"]),
            app_scopes=tuple(str(item) for item in payload["app_scopes"]),
            decision=Decision(payload["decision"]),
            s_task=payload.get("s_task"),
            c_sym=payload.get("c_sym"),
            r_sym=payload.get("r_sym"),
            s_inst=payload.get("s_inst"),
            s_final=payload.get("s_final"),
            content_jaccard=payload.get("content_jaccard"),
            content_lcs=payload.get("content_lcs"),
            content_similarity=payload.get("content_similarity"),
            reasons=tuple(str(item) for item in payload.get("reasons", [])),
            action=str(payload.get("action", "")),
            kept_id=str(payload.get("kept_id", "")),
            merged_id=str(payload.get("merged_id", "")),
            final_survivor_id=str(payload.get("final_survivor_id", "")),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ExperienceDataError(f"经验对检查点格式无效: {error}") from error


def render_progress_html(state: Dict[str, Any]) -> str:
    status = str(state.get("status", "running"))
    running = status == "running"
    status_names = {"running": "运行中", "completed": "已完成", "failed": "失败"}
    status_classes = {"running": "running", "completed": "completed", "failed": "failed"}
    current_step = int(state.get("current_step", 0))
    total_steps = int(state.get("total_steps", 5))
    embedding = state.get("embedding") or {}
    batch_fraction = 0.0
    if running and embedding.get("total_batches"):
        batch_fraction = min(
            1.0,
            int(embedding.get("completed_batches", 0)) / int(embedding["total_batches"]),
        )
    percent = min(100.0, (current_step + batch_fraction) / total_steps * 100)
    if status == "completed":
        percent = 100.0
    refresh = '<meta http-equiv="refresh" content="2">' if running else ""
    rows = []
    for event in reversed((state.get("recent_events") or [])[-20:]):
        details = event.get("details") or {}
        detail_text = json.dumps(details, ensure_ascii=False) if details else ""
        rows.append(
            "<tr><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td><code>{}</code></td></tr>".format(
                html.escape(str(event.get("timestamp", ""))),
                html.escape(str(event.get("phase", ""))),
                html.escape(str(event.get("event", ""))),
                html.escape(str(event.get("message", ""))),
                html.escape(detail_text),
            )
        )
    if not rows:
        rows.append('<tr><td colspan="5" class="empty">暂无事件</td></tr>')
    embedding_text = "尚未开始 Embedding"
    if embedding:
        embedding_text = (
            f"文本 {embedding.get('cached_texts', 0)}/{embedding.get('total_texts', 0)} 已缓存；"
            f"缺失文本 {embedding.get('missing_texts', 0)}；"
            f"批次 {embedding.get('completed_batches', 0)}/{embedding.get('total_batches', 0)}"
        )
    error = state.get("error")
    error_html = ""
    if error:
        error_html = '<div class="error"><strong>{}</strong><br>{}</div>'.format(
            html.escape(str(error.get("type", "Error"))),
            html.escape(str(error.get("message", ""))),
        )
    report_link = '<a class="button" href="report.html">打开最终去重报告</a>' if status == "completed" else ""
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">{refresh}
<title>经验去重运行进度</title><style>
:root{{--bg:#f4f7fb;--panel:#fff;--text:#182230;--muted:#667085;--line:#e4eaf2;--primary:#315efb}}*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--text);font:14px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI","Microsoft YaHei",sans-serif}}.wrap{{max-width:1100px;margin:36px auto;padding:0 20px}}.panel{{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:24px;margin:16px 0;box-shadow:0 2px 12px rgba(16,24,40,.05)}}h1{{margin:0 0 6px;font-size:26px}}h2{{font-size:18px;margin:0 0 14px}}.muted{{color:var(--muted)}}.badge{{display:inline-block;padding:4px 11px;border-radius:999px;font-weight:600}}.badge.running{{background:#edf2ff;color:#315efb}}.badge.completed{{background:#ecfdf3;color:#067647}}.badge.failed{{background:#fef3f2;color:#b42318}}.progress{{height:14px;background:#e9eef6;border-radius:999px;overflow:hidden;margin:20px 0 7px}}.progress i{{display:block;height:100%;width:{percent:.2f}%;background:linear-gradient(90deg,#315efb,#6c8cff);transition:width .2s}}.stats{{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}}.stat{{border:1px solid var(--line);border-radius:9px;padding:12px}}.stat span{{display:block;color:var(--muted);font-size:12px}}.stat strong{{font-size:18px}}table{{border-collapse:collapse;width:100%;font-size:12px}}th,td{{padding:9px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}}th{{background:#f8fafc;color:#475467}}code{{white-space:pre-wrap;overflow-wrap:anywhere;color:#475467}}.error{{padding:13px;border-radius:9px;background:#fef3f2;color:#b42318;margin-top:15px}}.button{{display:inline-block;background:var(--primary);color:#fff;text-decoration:none;padding:9px 15px;border-radius:8px;margin-top:15px}}.empty{{text-align:center;color:var(--muted);padding:25px}}@media(max-width:700px){{.stats{{grid-template-columns:1fr}}.wrap{{margin:16px auto}}.panel{{padding:16px}}.table{{overflow:auto}}}}
</style></head><body><main class="wrap"><section class="panel"><span class="badge {status_classes.get(status, 'running')}">{html.escape(status_names.get(status, status))}</span><h1>经验去重运行进度</h1><div class="muted">{html.escape(str(state.get('message', '')))}</div><div class="progress"><i></i></div><div><strong>{percent:.1f}%</strong> · 阶段 {current_step}/{total_steps} · {html.escape(str(state.get('phase', '')))}</div>{error_html}{report_link}</section>
<section class="panel"><h2>当前运行</h2><div class="stats"><div class="stat"><span>开始时间</span><strong>{html.escape(str(state.get('started_at', '—')))}</strong></div><div class="stat"><span>最近更新</span><strong>{html.escape(str(state.get('updated_at', '—')))}</strong></div><div class="stat"><span>运行次数</span><strong>{state.get('run_count', 1)}</strong></div></div><p>{html.escape(embedding_text)}</p><p class="muted">新经验 {state.get('input', {}).get('new_experiences', 0)} 条 · 库内经验 {state.get('input', {}).get('library_experiences', 0)} 条 · 指纹 {html.escape(str(state.get('fingerprint', ''))[:16])}</p></section>
<section class="panel"><h2>实时事件</h2><div class="table"><table><thead><tr><th>时间</th><th>阶段</th><th>事件</th><th>说明</th><th>详情</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div></section>
</main></body></html>"""


class DedupRuntime:
    def __init__(
        self,
        output_dir: str | Path,
        new_records: Sequence[Dict[str, Any]],
        library_records: Sequence[Dict[str, Any]],
        config: DedupConfig,
        new_source_name: str,
        library_source_name: str,
        resume: bool,
        console: Any = None,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.checkpoint_dir = self.output_dir / "checkpoints"
        self.state_path = self.output_dir / RUN_STATE_FILE
        self.progress_path = self.output_dir / PROGRESS_HTML_FILE
        self.events_path = self.output_dir / EVENTS_FILE
        self.run_path = self.output_dir / RUN_CHECKPOINT_FILE
        self.embedding_path = self.output_dir / EMBEDDING_CACHE_FILE
        self.config = config
        self.resume = resume
        self.console = console
        self.cached_embeddings: Dict[str, List[float]] = {}
        self.fingerprint = self._fingerprint(
            new_records,
            library_records,
            new_source_name,
            library_source_name,
        )
        self.state: Dict[str, Any] = {
            "fingerprint": self.fingerprint,
            "status": "running",
            "phase": "prepare",
            "message": "准备输入与运行目录",
            "current_step": 0,
            "total_steps": 5,
            "started_at": _now(),
            "updated_at": _now(),
            "run_count": 0,
            "input": {
                "new_experiences": len(new_records),
                "library_experiences": len(library_records),
            },
            "recent_events": [],
            "embedding": None,
            "error": None,
        }

    def _fingerprint(
        self,
        new_records: Sequence[Dict[str, Any]],
        library_records: Sequence[Dict[str, Any]],
        new_source_name: str,
        library_source_name: str,
    ) -> str:
        payload = {
            "new_records": new_records,
            "library_records": library_records,
            "new_source_name": new_source_name,
            "library_source_name": library_source_name,
            "config": asdict(self.config),
        }
        serialized = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    def start(self) -> None:
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        if self.resume and self.run_path.exists():
            previous = _read_json(self.run_path)
            if previous.get("fingerprint") != self.fingerprint:
                raise ExperienceDataError(
                    "输入、来源或配置与已有检查点不一致，不能断点续跑；"
                    "请更换 output_dir 或设置 resume=False"
                )
            self.state["started_at"] = previous.get("started_at", self.state["started_at"])
            self.state["run_count"] = int(previous.get("run_count", 0)) + 1
            self.cached_embeddings = self._load_embeddings()
            resumed = True
        else:
            self.state["run_count"] = 1
            for filename in PAIR_CHECKPOINT_FILES.values():
                path = self.output_dir / filename
                if path.exists():
                    path.unlink()
            atomic_write_jsonl(self.embedding_path, [])
            atomic_write_jsonl(self.events_path, [])
            resumed = False
        atomic_write_json(self.run_path, {
            "fingerprint": self.fingerprint,
            "started_at": self.state["started_at"],
            "run_count": self.state["run_count"],
            "config": asdict(self.config),
        })
        self._emit(
            "run_resumed" if resumed else "run_started",
            "prepare",
            "从已有检查点继续运行" if resumed else "开始新的去重运行",
            current_step=0,
            cached_embeddings=len(self.cached_embeddings),
        )

    def _load_embeddings(self) -> Dict[str, List[float]]:
        if not self.embedding_path.exists():
            return {}
        vectors: Dict[str, List[float]] = {}
        lines = self.embedding_path.read_text(encoding="utf-8").splitlines()
        for line_number, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as error:
                if line_number == len(lines):
                    raw = self.embedding_path.read_bytes()
                    with self.embedding_path.open("r+b") as cache_file:
                        cache_file.truncate(raw.rfind(b"\n") + 1)
                    break
                raise ExperienceDataError(
                    f"Embedding 缓存损坏 {self.embedding_path}:{line_number}"
                ) from error
            if (
                not isinstance(payload, dict)
                or payload.get("model") != self.config.model
                or not isinstance(payload.get("text"), str)
                or not isinstance(payload.get("embedding"), list)
            ):
                raise ExperienceDataError(
                    f"Embedding 缓存格式无效 {self.embedding_path}:{line_number}"
                )
            vectors[payload["text"]] = payload["embedding"]
        return vectors

    def phase(self, phase: str, message: str, current_step: int, **details: Any) -> None:
        self.state["embedding"] = None
        self._emit("phase_changed", phase, message, current_step=current_step, **details)

    def embedding_started(
        self,
        phase: str,
        total_texts: int,
        cached_texts: int,
        batch_size: int,
    ) -> None:
        missing = total_texts - cached_texts
        self.state["embedding"] = {
            "total_texts": total_texts,
            "cached_texts": cached_texts,
            "missing_texts": missing,
            "completed_batches": 0,
            "total_batches": math.ceil(missing / batch_size) if missing else 0,
        }
        self._emit(
            "embedding_started",
            phase,
            f"准备 Embedding：{missing} 条待计算，{cached_texts} 条复用缓存",
            current_step=self.state["current_step"],
            total_texts=total_texts,
            cached_texts=cached_texts,
            missing_texts=missing,
        )

    def save_embeddings(
        self,
        phase: str,
        texts: Sequence[str],
        vectors: Sequence[Sequence[float]],
        completed_batches: int,
    ) -> None:
        self.embedding_path.parent.mkdir(parents=True, exist_ok=True)
        with self.embedding_path.open("a", encoding="utf-8", newline="\n") as output_file:
            for text, vector in zip(texts, vectors):
                values = [float(value) for value in vector]
                self.cached_embeddings[text] = values
                output_file.write(json.dumps({
                    "model": self.config.model,
                    "text": text,
                    "embedding": values,
                }, ensure_ascii=False) + "\n")
            output_file.flush()
            os.fsync(output_file.fileno())
        embedding = dict(self.state.get("embedding") or {})
        embedding["completed_batches"] = completed_batches
        embedding["cached_texts"] = int(embedding.get("cached_texts", 0)) + len(texts)
        self.state["embedding"] = embedding
        self._emit(
            "embedding_batch_saved",
            phase,
            f"Embedding 批次 {completed_batches}/{embedding.get('total_batches', 0)} 已落盘",
            current_step=self.state["current_step"],
            saved_texts=len(texts),
            completed_batches=completed_batches,
        )

    def save_pairs(
        self,
        relation: str,
        pairs: Sequence[PairScore],
        scoring_stats: Dict[str, int],
    ) -> None:
        path = self.output_dir / PAIR_CHECKPOINT_FILES[relation]
        atomic_write_json(path, {
            "fingerprint": self.fingerprint,
            "relation": relation,
            "pairs": [_pair_to_checkpoint(pair) for pair in pairs],
            "scoring_stats": dict(scoring_stats),
        })
        self._emit(
            "checkpoint_saved",
            relation,
            f"{relation} 评分检查点已保存",
            current_step=self.state["current_step"],
            pairs=len(pairs),
        )

    def load_pairs(
        self,
        relation: str,
    ) -> Optional[Tuple[List[PairScore], Dict[str, int]]]:
        path = self.output_dir / PAIR_CHECKPOINT_FILES[relation]
        if not path.exists():
            return None
        payload = _read_json(path)
        if payload.get("fingerprint") != self.fingerprint or payload.get("relation") != relation:
            raise ExperienceDataError(f"经验对检查点与当前运行不一致: {path}")
        raw_pairs = payload.get("pairs")
        stats = payload.get("scoring_stats")
        if not isinstance(raw_pairs, list) or not isinstance(stats, dict):
            raise ExperienceDataError(f"经验对检查点缺少必要字段: {path}")
        pairs = [_pair_from_checkpoint(item) for item in raw_pairs]
        return pairs, {key: int(value) for key, value in stats.items()}

    def complete(self, report: Dict[str, Any]) -> None:
        self.state["embedding"] = None
        self.state["output"] = dict(report.get("output") or {})
        self._emit(
            "run_completed",
            "completed",
            "去重完成，最终报告已生成",
            current_step=5,
            status="completed",
        )

    def fail(self, error: BaseException) -> None:
        self.state["embedding"] = None
        self.state["error"] = {"type": type(error).__name__, "message": str(error)}
        self._emit(
            "run_failed",
            self.state.get("phase", "unknown"),
            "运行失败，可使用相同输入和配置断点续跑",
            current_step=int(self.state.get("current_step", 0)),
            status="failed",
        )

    def _emit(self, event: str, phase: str, message: str, **details: Any) -> None:
        timestamp = _now()
        status = details.pop("status", None)
        current_step = details.pop("current_step", self.state.get("current_step", 0))
        self.state.update({
            "phase": phase,
            "message": message,
            "current_step": current_step,
            "updated_at": timestamp,
        })
        if status is not None:
            self.state["status"] = status
        event_payload = {
            "timestamp": timestamp,
            "event": event,
            "phase": phase,
            "message": message,
            "details": details,
        }
        self.events_path.parent.mkdir(parents=True, exist_ok=True)
        with self.events_path.open("a", encoding="utf-8", newline="\n") as output_file:
            output_file.write(json.dumps(event_payload, ensure_ascii=False) + "\n")
            output_file.flush()
            os.fsync(output_file.fileno())
        recent = list(self.state.get("recent_events") or [])
        recent.append(event_payload)
        self.state["recent_events"] = recent[-20:]
        atomic_write_json(self.state_path, self.state)
        _atomic_write(
            self.progress_path,
            lambda output_file: output_file.write(render_progress_html(self.state)),
        )
        if self.console is not None:
            self.console.on_event(event_payload, self.state)
