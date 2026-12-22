from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List

from .models import DedupResult, ExperienceDataError
from .report import render_report_html


NEW_EXPERIENCES_FILE = "去重后新增经验.jsonl"
HIGH_CONFIDENCE_FILE = "高置信重复对.jsonl"
LIBRARY_UPDATES_FILE = "库内经验指令合并.jsonl"
REVIEW_FILE = "疑似重复对.jsonl"
REPORT_FILE = "去重报告.json"
HTML_REPORT_FILE = "report.html"


def read_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    source = Path(path)
    records: List[Dict[str, Any]] = []
    with source.open("r", encoding="utf-8") as input_file:
        for line_number, line in enumerate(input_file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ExperienceDataError(
                    f"{source}:{line_number}: JSON 解析失败: {error.msg}"
                ) from error
            if not isinstance(record, dict):
                raise ExperienceDataError(f"{source}:{line_number}: 每行必须是 JSON 对象")
            records.append(record)
    return records


def _atomic_write(path: Path, write_content) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as output_file:
            write_content(output_file)
            output_file.flush()
            os.fsync(output_file.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except OSError:
            pass
        raise


def atomic_write_jsonl(path: str | Path, records: Iterable[Dict[str, Any]]) -> None:
    def write_content(output_file) -> None:
        for record in records:
            output_file.write(json.dumps(record, ensure_ascii=False) + "\n")

    _atomic_write(Path(path), write_content)


def atomic_write_json(path: str | Path, payload: Dict[str, Any]) -> None:
    def write_content(output_file) -> None:
        json.dump(payload, output_file, ensure_ascii=False, indent=2)
        output_file.write("\n")

    _atomic_write(Path(path), write_content)


def write_outputs(
    result: DedupResult,
    output_dir: str | Path,
    apply: bool = False,
) -> Dict[str, Path]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    paths = {
        "high_confidence": output / HIGH_CONFIDENCE_FILE,
        "review": output / REVIEW_FILE,
        "report": output / REPORT_FILE,
        "html_report": output / HTML_REPORT_FILE,
    }
    html_report = render_report_html(result, "apply" if apply else "report_only")
    atomic_write_jsonl(
        paths["high_confidence"],
        (pair.to_dict() for pair in result.high_confidence_pairs),
    )
    atomic_write_jsonl(
        paths["review"],
        (pair.to_dict(include_records=True) for pair in result.review_pairs),
    )
    if apply:
        paths["new_experiences"] = output / NEW_EXPERIENCES_FILE
        paths["library_updates"] = output / LIBRARY_UPDATES_FILE
        atomic_write_jsonl(paths["new_experiences"], result.new_records)
        atomic_write_jsonl(
            paths["library_updates"],
            (update.to_dict() for update in result.library_updates),
        )
    report = dict(result.report)
    report["mode"] = "apply" if apply else "report_only"
    atomic_write_json(paths["report"], report)
    _atomic_write(paths["html_report"], lambda output_file: output_file.write(html_report))
    return paths
