# -*- coding: utf-8 -*-
"""经验使用监控：召回、使用、难度分布、成功率与步骤曲线。

设计要点：
- events.jsonl 是权威明细，追加写，按 sessionid 去重，支持崩溃恢复。
- daily / curves / summary 均为派生报告，可随时从 events 重算。
- observe 在预处理阶段调用，observe_outcome 在 Verdict 阶段调用。
- difficulty 字段统一按字段统计（2026-12-22 口径修订）：不再区分"按经验 ID
  统计"与"难度分布桶"，每个合法取值（经验 ID PuE-xxx/PE-xxx/rule-xxx 或
  类别 easy/medium/hard/tool/new_task/blocked）都是独立统计键，获得同样的
  recall/used/success/failure/steps 指标；范围外归 other。
  多值为逗号分隔的经验 ID 列表（如 "PuE-1,PuE-2"，无前缀），同一条轨迹的
  结果计入列表中的每一条经验。
  历史提示：旧版 observe_outcome 跳过非 PuE-xxx 的轨迹，因此旧 events.jsonl
  中不存在这些轨迹的 outcome 明细——按 events 重算无法补齐，类别键的
  成败统计仅覆盖本改动之后处理的数据。
"""

import json
import re
import statistics
import typing as t
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

_PUE_PATTERN = re.compile(r"^PuE-\d+$")
_PE_PATTERN = re.compile(r"^PE-\d+$")
_RULE_PATTERN = re.compile(r"^rule-\d+$")

# difficulty 字段的合法取值（统一按字段统计口径，2026-12-22 修订）：
# - 经验 ID：PuE-xxx / PE-xxx / rule-xxx（数字后缀）
# - 类别值：easy / medium / hard / tool / new_task / blocked
# - 范围外（含空、无法解析、多值列表全非法）一律归 other
_DIFFICULTY_CATEGORIES = ("easy", "medium", "hard", "tool", "new_task", "blocked")
# 难度分布桶：经验 ID 归入各 *_used 桶，类别值独立成桶，范围外归 other
_DIFFICULTY_BUCKETS = (
    "easy", "medium", "hard",
    "pue_used", "pe_used", "rule_used",
    "tool", "new_task", "blocked", "other",
)
_OTHER_KEY = "other"


def _is_experience_id(value: t.Any) -> bool:
    """经验 ID 判定：PuE-xxx / PE-xxx / rule-xxx（数字后缀）"""
    if not isinstance(value, str):
        return False
    text = value.strip()
    return any(
        pattern.fullmatch(text)
        for pattern in (_PUE_PATTERN, _PE_PATTERN, _RULE_PATTERN)
    )


def _difficulty_category(key: str) -> str:
    """统计键 → 难度分布桶：经验 ID 归 *_used，类别值原样，other 原样"""
    for pattern, bucket in (
        (_PUE_PATTERN, "pue_used"),
        (_PE_PATTERN, "pe_used"),
        (_RULE_PATTERN, "rule_used"),
    ):
        if pattern.fullmatch(key):
            return bucket
    return key


def parse_difficulty(value: t.Any) -> t.List[str]:
    """解析 difficulty 字段为统计键列表（统一按字段统计）。

    两种形态（2026-12-22 确认：多值无前缀、逗号分隔）：
    - 多值：'PuE-123,PuE-456' → ['PuE-123', 'PuE-456']。**含逗号即视为多值**，
      列表项只接受经验 ID（PuE-xxx / PE-xxx / rule-xxx），非法项丢弃、重复
      去重（保持顺序）；全部非法 → ['other']。
      注意：类别值（easy/tool 等）不会出现在多值里，含逗号的类别串
      （如 'easy,medium'）按多值解析后无合法项，归 'other'。
    - 单值（不含逗号）：经验 ID 或类别值（easy/medium/hard/tool/new_task/
      blocked）→ 单键；范围外 → ['other']。

    返回值恒非空；每个键独立计入 used/难度分布/outcome/steps 统计
    （多值时同一条轨迹的结果计入列表中的每一条经验）。
    """
    if not isinstance(value, str):
        return [_OTHER_KEY]
    text = value.strip()
    if not text:
        return [_OTHER_KEY]

    # 含逗号 → 多值：按逗号拆分，逐项按经验 ID 过滤
    if "," in text:
        items = [item.strip() for item in text.split(",")]
        keys = [k for k in dict.fromkeys(items) if _is_experience_id(k)]
        return keys or [_OTHER_KEY]

    if _is_experience_id(text):
        return [text]
    lowered = text.lower()
    if lowered in _DIFFICULTY_CATEGORIES:
        return [lowered]
    return [_OTHER_KEY]


def has_experience_in_difficulty(value: t.Any) -> bool:
    """轨迹 difficulty 是否携带经验（簇级经验覆盖标记的判定谓词，2026-12-25）。

    口径与 parse_difficulty 同源（零漂移）：
    - difficulty 解析出至少一个经验 ID（PuE-xxx / PE-xxx / rule-xxx，含多值
      逗号分隔形态）→ 携带经验；
    - 类别值（easy/medium/hard/tool/new_task/blocked）、空、缺失、范围外
      （other）→ 不携带；
    - recall_pue 不参与判定（只看 difficulty，用户口径 2026-12-25）。
    """
    return any(_is_experience_id(key) for key in parse_difficulty(value))


def _normalize_recall_list(value: t.Any) -> t.List[str]:
    """recall_pue 规范化（2026-12-30 修复）：兼容三种历史与上游形态。

    背景：原始轨迹的 recallPuE 实际为 JSON 字符串（如 '["PuE-1","PuE-30"]'），
    旧实现对字符串迭代 = 逐字符遍历，_is_experience_id 逐字符过滤后
    recalled 恒空 → recall 统计静默归零、recall_missing_usage 全量误计。

    规范化规则：
    - 列表 → 逐项 str 化（保序去空）；
    - 字符串：
      - JSON 数组形态 → json.loads 解析为列表（解析成功且为列表）；
      - 裸逗号分隔串（'PuE-1,PuE-2'）→ 逗号拆分（与 parse_difficulty
        多值口径一致；坏 JSON 也走这条兜底）；
    - 其他标量/None → 空列表。

    单点收口于 _apply_observe 入口：新写入事件与历史 events.jsonl 回放
    （字符串形态已落盘）都经此规范化，历史数据重放时自愈。
    """
    if isinstance(value, list):
        return [str(x).strip() for x in value if x is not None and str(x).strip()]
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        if text.startswith("["):
            try:
                parsed = json.loads(text)
                if isinstance(parsed, list):
                    return [str(x).strip() for x in parsed
                            if x is not None and str(x).strip()]
            except json.JSONDecodeError:
                # 坏 JSON：剥掉首尾数组装饰符后按逗号兜底拆分
                #（'["PuE-1", PuE-30' → 'PuE-1'+'PuE-30'）
                text = text.lstrip("[").rstrip("]").strip()
        # 逗号拆分兜底：剥掉各项的 JSON 引号装饰（'"PuE-1"' → 'PuE-1'）
        return [x.strip().strip('"').strip("'").strip()
                for x in text.split(",") if x.strip().strip('"').strip("'").strip()]
    return []


def _default_daily_metrics() -> dict:
    return {
        "recall": 0,
        "used": 0,
        "success": 0,
        "failure": 0,
        "unknown_outcome": 0,
        "steps": [],
        "recall_missing_usage": 0,
        "step_missing": 0,
    }


def _default_difficulty_dist() -> dict:
    dist = {key: 0 for key in _DIFFICULTY_BUCKETS}
    dist["date_estimated"] = False
    return dist


def _step_stats(steps: t.List[int]) -> dict:
    if not steps:
        return {
            "avg_steps": None,
            "median_steps": None,
            "p90_steps": None,
            "step_count": 0,
        }
    sorted_steps = sorted(steps)
    p90_index = min(len(sorted_steps) - 1, int(len(sorted_steps) * 0.9))
    return {
        "avg_steps": round(statistics.mean(steps), 2),
        "median_steps": statistics.median(steps),
        "p90_steps": sorted_steps[p90_index],
        "step_count": len(steps),
    }


class ExperienceMonitor:
    """经验使用监控聚合器。

    事件格式：
    - observe:  {sessionid, type, stat_date, recall_pue, difficulty, total_step, date_estimated}
    - outcome:  {sessionid, type, stat_date, difficulty, task_completed, date_estimated}
    """

    def __init__(self, output_dir: str | Path):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.events_path = self.output_dir / "events.jsonl"
        self.daily_dir = self.output_dir / "daily"
        self.curves_dir = self.output_dir / "curves"
        self.daily_dir.mkdir(parents=True, exist_ok=True)
        self.curves_dir.mkdir(parents=True, exist_ok=True)

        # (stat_date, pue_id) -> metrics
        self.daily: t.Dict[t.Tuple[str, str], dict] = defaultdict(_default_daily_metrics)
        # stat_date -> difficulty distribution
        self.difficulty_dist: t.Dict[str, dict] = defaultdict(_default_difficulty_dist)

        self.processed_observes: t.Set[str] = set()
        self.processed_outcomes: t.Set[str] = set()

        self._load_events()
        self._events_file = open(self.events_path, "a", encoding="utf-8")

    # ------------------------------------------------------------------
    # 事件加载与写入
    # ------------------------------------------------------------------

    def _load_events(self):
        """回放历史事件（2026-12-30 加固）。

        防御性要求：单行毒丸不得中断全部回放——旧实现的单行 try 只护住
        json.loads，event["stat_date"] 缺键会在 _apply_observe 内 KeyError，
        炸出循环后被外层 except 整体吞掉（静默"从空状态开始"），历史数据
        全灭。现改为逐行 try（坏行跳过继续），外层 except 只兜文件级异常
        并打印异常类型。
        """
        if not self.events_path.exists():
            return
        try:
            with open(self.events_path, "r", encoding="utf-8") as f:
                for line_no, line in enumerate(f, 1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        event = json.loads(line)
                        if not isinstance(event, dict):
                            continue
                        sid = event.get("sessionid")
                        if not sid:
                            continue
                        event_type = event.get("type")
                        if event_type == "observe":
                            self.processed_observes.add(sid)
                            self._apply_observe(event)
                        elif event_type == "outcome":
                            self.processed_outcomes.add(sid)
                            self._apply_outcome(event)
                    except Exception as e:
                        # 单行毒丸：跳过该行继续回放，不中断全部历史
                        print(f"[ExperienceMonitor] events.jsonl 第{line_no}行回放失败，已跳过: {type(e).__name__}: {e}")
        except Exception as e:
            print(f"[ExperienceMonitor] 加载 events.jsonl 失败（文件级异常，将从空状态开始）: {type(e).__name__}: {e}")

    def _append_event(self, event: dict):
        try:
            self._events_file.write(json.dumps(event, ensure_ascii=False) + "\n")
            self._events_file.flush()
        except Exception as e:
            print(f"[ExperienceMonitor] 写入事件失败: {e}")

    # ------------------------------------------------------------------
    # 内部聚合
    # ------------------------------------------------------------------

    def _apply_observe(self, event: dict):
        # 2026-12-30 加固：缺 stat_date 的历史/异常事件回退当日（与 observe
        # 入口的估计逻辑一致），不再 KeyError 炸掉回放
        date = event.get("stat_date") or datetime.now().strftime("%Y-%m-%d")
        keys = parse_difficulty(event.get("difficulty"))
        # 2026-12-30 修复：recall_pue 可能是 JSON 字符串/裸逗号串/列表三种
        # 形态，统一规范化后再消费（历史 events 回放同样经过此处自愈）
        recall_list = _normalize_recall_list(event.get("recall_pue"))
        total_step = event.get("total_step")

        if event.get("date_estimated"):
            self.difficulty_dist[date]["date_estimated"] = True

        # 召回统计（同一轨迹内去重；PuE/PE/rule 均为经验 ID）
        recalled = set()
        for item in recall_list:
            if _is_experience_id(item):
                recalled.add(str(item).strip())
        for pue in recalled:
            self.daily[(date, pue)]["recall"] += 1

        # 统一按字段统计：每个解析键（经验 ID、类别值或 other）独立计入
        # used 与难度分布；多值时每个键各计一次
        for key in keys:
            self.difficulty_dist[date][_difficulty_category(key)] += 1
            metrics = self.daily[(date, key)]
            metrics["used"] += 1
            if _is_experience_id(key) and key not in recalled:
                metrics["recall_missing_usage"] += 1
            if isinstance(total_step, int) and total_step >= 0:
                metrics["steps"].append(total_step)
            else:
                metrics["step_missing"] += 1

    def _apply_outcome(self, event: dict):
        keys = parse_difficulty(event.get("difficulty"))
        # 2026-12-30 加固：同 _apply_observe 的 stat_date 回退
        date = event.get("stat_date") or datetime.now().strftime("%Y-%m-%d")
        task_completed = event.get("task_completed")
        # 多值时同一条轨迹的结果计入每一条经验；类别键同样获得成败统计
        for key in keys:
            metrics = self.daily[(date, key)]
            if task_completed is True:
                metrics["success"] += 1
            elif task_completed is False:
                metrics["failure"] += 1
            else:
                metrics["unknown_outcome"] += 1

    # ------------------------------------------------------------------
    # 对外接口
    # ------------------------------------------------------------------

    def observe(self, traj: dict):
        """预处理阶段调用：统计召回、使用、难度分布与步骤。"""
        sid = traj.get("sessionid")
        if not sid or sid in self.processed_observes:
            return

        stat_date = traj.get("stat_date")
        date_estimated = False
        if not stat_date:
            stat_date = datetime.now().strftime("%Y-%m-%d")
            date_estimated = True

        event = {
            "sessionid": sid,
            "type": "observe",
            "stat_date": stat_date,
            "recall_pue": traj.get("recall_pue") or [],
            "difficulty": traj.get("difficulty", ""),
            "total_step": traj.get("total_step"),
            "date_estimated": date_estimated,
        }
        self._apply_observe(event)
        self._append_event(event)
        self.processed_observes.add(sid)

    def observe_outcome(self, traj: dict, task_completed: t.Optional[bool]):
        """Verdict 阶段调用：统计带 difficulty 字段轨迹的成败。

        统一口径：所有合法取值（经验 ID 与类别值）都记录 outcome；
        范围外归 other，不再跳过非 PuE 轨迹。
        """
        sid = traj.get("sessionid")
        if not sid or sid in self.processed_outcomes:
            return

        stat_date = traj.get("stat_date")
        date_estimated = False
        if not stat_date:
            stat_date = datetime.now().strftime("%Y-%m-%d")
            date_estimated = True

        event = {
            "sessionid": sid,
            "type": "outcome",
            "stat_date": stat_date,
            "difficulty": traj.get("difficulty", ""),
            "task_completed": task_completed,
            "date_estimated": date_estimated,
        }
        self._apply_outcome(event)
        self._append_event(event)
        self.processed_outcomes.add(sid)

    # ------------------------------------------------------------------
    # 产物差集返补（2026-12-30 最终方案）
    # ------------------------------------------------------------------

    # 产物文件 → (task_completed, 是否有合法 Verdict 结果)。
    # success/failure 有 Verdict 结果（补 observe+outcome）；
    # rejection/parse_failed/ineffective 未进 Verdict（只补 observe）；
    # verdict_llm_failed 刻意不纳入（无业务结果，且断点语义本就排除它）。
    _PRODUCT_SOURCES: t.List[t.Tuple[str, t.Optional[bool]]] = [
        ("success_trajectories.jsonl", True),
        ("failure_trajectories.jsonl", False),
        ("rejected_trajectories.jsonl", None),      # 无 Verdict：只补 observe
        ("parse_failed_trajectories.jsonl", None),
        ("ineffective_plan_recall_trajectories.jsonl", None),
    ]

    def rebuild_from_products(self) -> dict:
        """从产物文件差集返补缺失事件（events 丢失/崩溃残留/断点 skipped）。

        机制（最终方案 2026-12-30）：
        - 产物文件是比 events.jsonl 更可靠的源（受断点语义保护）——
          success/failure/rejected/parse_failed/ineffective 五类产物行的
          轨迹数据含全部监控字段（difficulty/recall_pue/total_step/
          stat_date 由 trajectory_normalize 的 part_1 保留）；
        - 与 processed_observes/processed_outcomes 求差集，只补缺失的
          事件类型——幂等（events 健康时差集为空，零动作零污染）；
        - 字段全同源：返补事件的难度/步骤/成败全部来自同一次落盘的
          产物行，杜绝"上次成败记在本次解析标签下"的混源窗口；
        - 冲突处理：同 sid 出现于 success 与 failure（重跑口径变化）
          → 取末次出现的行为准并告警；
        - 返回统计 {observed: n, outcomed: n, conflicts: n, skipped_missing_products: n}。
        """
        products_dir = self.output_dir.parent  # monitor 挂在 save_path 下，产物是兄弟文件
        stats = {"observed": 0, "outcomed": 0, "conflicts": 0, "missing_products": 0}

        # 读取产物行：sid -> (行序, task_completed, traj_dict)
        # 行序用于同 sid 冲突时取末次出现
        latest: t.Dict[str, dict] = {}
        any_file_found = False
        for order, (filename, task_completed) in enumerate(self._PRODUCT_SOURCES):
            path = products_dir / filename
            if not path.exists():
                continue
            any_file_found = True
            try:
                with open(path, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            traj = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if not isinstance(traj, dict):
                            continue
                        sid = traj.get("sessionid")
                        if not sid:
                            continue
                        prev = latest.get(sid)
                        if prev is not None and prev["task_completed"] != task_completed:
                            stats["conflicts"] += 1
                            print(f"[ExperienceMonitor] 产物冲突：sessionid={sid} "
                                  f"同现于多个产物文件，以末次出现（{filename}）为准")
                        latest[sid] = {
                            "task_completed": task_completed,
                            "traj": traj,
                            "order": order,
                        }
            except Exception as e:
                print(f"[ExperienceMonitor] 读产物 {filename} 失败，跳过: {type(e).__name__}: {e}")

        if not any_file_found:
            stats["missing_products"] = len(latest)
            print("[ExperienceMonitor] ⚠️ 产物文件全部缺失，无法返补"
                  "（若 events 也为空，监控数据将不可恢复——请勿删除产物文件）")
            return stats

        # 差集返补：每条轨迹分别检查 observe/outcome 缺哪种补哪种
        for sid, entry in latest.items():
            traj = entry["traj"]

            if sid not in self.processed_observes:
                # observe 事件：字段全部取自产物行（同源）
                stat_date = traj.get("stat_date")
                date_estimated = False
                if not stat_date:
                    stat_date = datetime.now().strftime("%Y-%m-%d")
                    date_estimated = True
                observe_event = {
                    "sessionid": sid,
                    "type": "observe",
                    "stat_date": stat_date,
                    "recall_pue": _normalize_recall_list(traj.get("recall_pue")),
                    "difficulty": str(traj.get("difficulty", "") or "").strip(),
                    "total_step": traj.get("total_step"),
                    "date_estimated": date_estimated,
                    "rebuilt_from_products": True,
                }
                self._apply_observe(observe_event)
                self._append_event(observe_event)
                self.processed_observes.add(sid)
                stats["observed"] += 1

            # outcome：仅 success/failure 来源有合法 Verdict 结果
            if (entry["task_completed"] is not None
                    and sid not in self.processed_outcomes):
                stat_date = traj.get("stat_date")
                date_estimated = False
                if not stat_date:
                    stat_date = datetime.now().strftime("%Y-%m-%d")
                    date_estimated = True
                outcome_event = {
                    "sessionid": sid,
                    "type": "outcome",
                    "stat_date": stat_date,
                    "difficulty": str(traj.get("difficulty", "") or "").strip(),
                    "task_completed": entry["task_completed"],
                    "date_estimated": date_estimated,
                    "rebuilt_from_products": True,
                }
                self._apply_outcome(outcome_event)
                self._append_event(outcome_event)
                self.processed_outcomes.add(sid)
                stats["outcomed"] += 1

        if stats["observed"] or stats["outcomed"] or stats["conflicts"]:
            print(f"[ExperienceMonitor] 产物返补：补写 observe {stats['observed']} 条 / "
                  f"outcome {stats['outcomed']} 条 / 冲突告警 {stats['conflicts']} 处")
        return stats

    # ------------------------------------------------------------------
    # 报告生成
    # ------------------------------------------------------------------

    def _build_daily_payloads(self) -> t.Dict[str, dict]:
        by_date: t.Dict[str, dict] = defaultdict(dict)
        for (date, pue), metrics in self.daily.items():
            total_outcome = metrics["success"] + metrics["failure"]
            success_rate = (
                round(metrics["success"] / total_outcome, 4) if total_outcome else None
            )
            by_date[date][pue] = {
                "recall": metrics["recall"],
                "used": metrics["used"],
                "success": metrics["success"],
                "failure": metrics["failure"],
                "unknown_outcome": metrics["unknown_outcome"],
                "success_rate": success_rate,
                "recall_missing_usage": metrics["recall_missing_usage"],
                "step_missing": metrics["step_missing"],
                **_step_stats(metrics["steps"]),
            }

        payloads = {}
        for date, experiences in by_date.items():
            dist = dict(self.difficulty_dist.get(date, _default_difficulty_dist()))
            dist_total = sum(dist.get(k, 0) for k in _DIFFICULTY_BUCKETS)
            payloads[date] = {
                "date": date,
                "difficulty_distribution": {**dist, "total": dist_total},
                "experiences": experiences,
            }

        # 只有 difficulty 分布、没有按字段数据的日期也要落盘
        for date, dist in self.difficulty_dist.items():
            if date not in payloads:
                dist_total = sum(dist.get(k, 0) for k in _DIFFICULTY_BUCKETS)
                payloads[date] = {
                    "date": date,
                    "difficulty_distribution": {**dict(dist), "total": dist_total},
                    "experiences": {},
                }
        return payloads

    def _flush_daily(self, payloads: t.Dict[str, dict]):
        for date, payload in payloads.items():
            path = self.daily_dir / f"{date}.json"
            with open(path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)

    def _flush_curves(self, payloads: t.Dict[str, dict]):
        if not payloads:
            return
        all_dates = sorted(payloads.keys())
        latest = datetime.strptime(all_dates[-1], "%Y-%m-%d").date()
        dates = [(latest - timedelta(days=i)).strftime("%Y-%m-%d") for i in range(6, -1, -1)]

        all_pues = sorted({pue for payload in payloads.values() for pue in payload["experiences"]})
        success_rate = {pue: [] for pue in all_pues}
        avg_steps = {pue: [] for pue in all_pues}

        for date in dates:
            experiences = payloads.get(date, {}).get("experiences", {})
            for pue in all_pues:
                metrics = experiences.get(pue)
                if metrics is None:
                    success_rate[pue].append(None)
                    avg_steps[pue].append(None)
                else:
                    success_rate[pue].append(metrics["success_rate"])
                    avg_steps[pue].append(metrics["avg_steps"])

        curve_payload = {
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "dates": dates,
            "success_rate": success_rate,
            "avg_steps": avg_steps,
        }
        with open(self.curves_dir / "last_7d.json", "w", encoding="utf-8") as f:
            json.dump(curve_payload, f, ensure_ascii=False, indent=2)

    def _flush_summary(self, payloads: t.Dict[str, dict]):
        pue_totals: t.Dict[str, dict] = defaultdict(lambda: {"recall": 0, "used": 0})
        for payload in payloads.values():
            for pue, metrics in payload["experiences"].items():
                pue_totals[pue]["recall"] += metrics["recall"]
                pue_totals[pue]["used"] += metrics["used"]

        total_recall = sum(v["recall"] for v in pue_totals.values())
        total_used = sum(v["used"] for v in pue_totals.values())

        difficulty_total = _default_difficulty_dist()
        for payload in payloads.values():
            dist = payload["difficulty_distribution"]
            for key in _DIFFICULTY_BUCKETS:
                difficulty_total[key] += dist.get(key, 0)
            difficulty_total["date_estimated"] = (
                difficulty_total["date_estimated"] or dist.get("date_estimated", False)
            )

        summary = {
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "total_recall": total_recall,
            "total_used": total_used,
            "overall_usage_rate": round(total_used / total_recall, 4) if total_recall else None,
            "top_recalled": sorted(
                [{"pue": pue, "count": v["recall"]} for pue, v in pue_totals.items()],
                key=lambda x: -x["count"],
            )[:20],
            "top_used": sorted(
                [{"pue": pue, "count": v["used"]} for pue, v in pue_totals.items()],
                key=lambda x: -x["count"],
            )[:20],
            "difficulty_distribution": difficulty_total,
        }
        with open(self.output_dir / "summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

    def flush(self):
        """生成每日明细、近七天曲线与全局汇总。

        流程（2026-12-30 最终方案）：
        1. 产物差集返补（rebuild_from_products）——events 缺失/崩溃残留/
           断点 skipped 的轨迹从产物行重建事件，events 健康时零动作；
        2. 空数据显式告警——零事件时不再静默产出空报告（真机排查过的
           "三无"局面：events 删除 + 产物删除 + 断点跳过）；
        3. 覆盖率对照——observe/outcome 覆盖数 vs 产物轨迹总数，显式暴露
           返补也救不回的缺口（如 verdict_llm_failed 轨迹天然无 outcome）。
        """
        # 1. 返补（幂等：差集为空时零动作）
        rebuild_stats = self.rebuild_from_products()

        # 2. 空数据告警
        if not self.daily and not self.difficulty_dist:
            print("[ExperienceMonitor] ⚠️ 监控零事件（events 为空且产物无可返补数据）——"
                  "daily/curves/summary 将为空报告。可能原因：events.jsonl 丢失、"
                  "产物文件被删除、或本次运行全部轨迹被断点跳过且历史事件不存在。")

        # 3. 覆盖率对照（返补后的最终状态）
        observed = len(self.processed_observes)
        outcomed = len(self.processed_outcomes)
        print(f"[ExperienceMonitor] 覆盖率对照 -> observe 覆盖 {observed} 条 / "
              f"outcome 覆盖 {outcomed} 条"
              f"（本次返补：observe {rebuild_stats['observed']} / "
              f"outcome {rebuild_stats['outcomed']} / "
              f"冲突 {rebuild_stats['conflicts']}）")

        payloads = self._build_daily_payloads()
        self._flush_daily(payloads)
        self._flush_curves(payloads)
        self._flush_summary(payloads)

    def close(self):
        if getattr(self, "_events_file", None) and not self._events_file.closed:
            self._events_file.close()
