import re
import typing as t

# ==========================================
# 1. LLM 友好型失败归因分类体系（单一数据源）
# ==========================================

TAXONOMY_SCHEMA: t.Dict[str, t.Dict[str, t.Any]] = {
    "A": {
        "name": "指令与输入缺陷",
        "layer": "输入侧",
        "subcategories": {
            "A1": ("语义模糊/目标不明确", "用户指令本身存在歧义，难以唯一确定具体任务目标"),
            "A2": ("关键信息缺失", "完成任务必需的槽位（如收件人、时间、金额等）缺失，且 Agent 未向用户追问澄清"),
            "A3": ("多任务遗漏", "指令包含多个子目标，Agent 仅完成了其中一部分便结束"),
        },
    },
    "B": {
        "name": "显性外部阻断",
        "layer": "外部环境侧（严格要求轨迹中有明确证据）",
        "subcategories": {
            "B1": ("权限/账号/安全校验阻断", "轨迹明确遇到未登录、验证码、人脸识别、系统权限弹窗拒绝或隐私限制"),
            "B2": ("环境/系统异常", "轨迹明确出现网络超时、页面加载失败、App 闪退或无法打开目标 App"),
            "B3": ("明确的资源/内容不存在", "轨迹已进入正确页面或完成搜索，且界面明确提示无搜索结果、商品下架或未安装应用"),
        },
    },
    "C": {
        "name": "认知、生成与终止判断错误",
        "layer": "Agent认知侧",
        "subcategories": {
            "C1": ("意图理解偏差", "Agent 的思考过程或执行方向与用户原始指令明显不符"),
            "C2": ("槽位填充/内容生成错误", "输入或生成的文本出现错别字、漏填、多填、格式错误或搜索词错误"),
            "C3": ("幻觉完成（误判终止）", "Agent 主动结束任务并认为已完成，但对照轨迹末尾明显未达成最终条件（如未点击最终确认/发送/支付）"),
            "C4": ("记忆遗忘/约束丢失", "在长轨迹或跨应用切换后，Agent 忘记了用户最初的约束条件或已执行过的步骤"),
        },
    },
    "D": {
        "name": "探索、规划与交互执行失败",
        "layer": "Agent执行侧",
        "subcategories": {
            "D1": ("陷入死循环", "连续多步在相同页面或相同动作之间反复打转（如重复点击同一按钮、反复进入又返回）"),
            "D2": ("路径偏离/未找到入口", "Agent 一直在尝试探索或走了弯路，直至步数耗尽或主动放弃（无明确阻断证据时，未找到入口一律归此类）"),
            "D3": ("交互动作未生效/误触", "从前后步骤的思考可明显看出，上一步点击/滑动未达预期（如误触进入广告页、滑动未到位、输入框未聚焦）"),
        },
    },
    "E": {
        "name": "兜底类别",
        "layer": "证据不足",
        "subcategories": {
            "E1": ("证据不足无法归因", "轨迹日志残缺、关键步骤被截断或思考记录过少，无法从文本中合理推断失败原因"),
        },
    },
}

CATEGORY_NAME: t.Dict[str, str] = {
    code: info["name"] for code, info in TAXONOMY_SCHEMA.items()
}

SUBCATEGORY_NAME: t.Dict[str, str] = {
    sub_code: sub_name
    for info in TAXONOMY_SCHEMA.values()
    for sub_code, (sub_name, _) in info["subcategories"].items()
}


def _build_taxonomy_desc() -> str:
    lines = ["你需要从以下 taxonomy 中选择一个最合适的父类和子类："]
    for code, info in TAXONOMY_SCHEMA.items():
        lines.append(f"\n{code} {info['name']}（{info['layer']}）")
        for sub_code, (sub_name, sub_desc) in info["subcategories"].items():
            lines.append(f"  {sub_code} {sub_name}：{sub_desc}")
    return "\n".join(lines)


TAXONOMY_DESC: str = _build_taxonomy_desc()


# ==========================================
# 2. 判定结果安全解析与后处理校验
# ==========================================

def resolve_task_completed(verdict: t.Any) -> t.Tuple[t.Optional[bool], t.Optional[str]]:
    """
    显式解析 verdict 中的 task_completed 完成状态，校验布尔值与 completion_status 的一致性。

    返回 (task_completed, invalid_reason)：
    - task_completed 为 True/False 且无冲突时，invalid_reason 为 None，可直接用于 IND/OOD 分流；
    - 无法确定或字段自相矛盾时，task_completed 为 None，invalid_reason 说明原因。
      调用方应按解析失败/重试处理，严禁默认当作成功。
    """
    if not isinstance(verdict, dict):
        return None, f"verdict 结构异常（类型: {type(verdict).__name__}）"

    task_completed = verdict.get("task_completed")
    status_text = str(verdict.get("completion_status", "")).strip().lower()

    if isinstance(task_completed, bool):
        # 交叉校验：拦截 task_completed 与 completion_status 自相矛盾的脏数据
        if status_text in {"completed", "failed", "uncertain"}:
            if task_completed is True and status_text != "completed":
                return None, f"字段冲突：task_completed=True 但 completion_status={status_text!r}"
            if task_completed is False and status_text != "failed":
                return None, f"字段冲突：task_completed=False 但 completion_status={status_text!r}"
        return task_completed, None

    # 非布尔时尝试从 completion_status 文本兜底恢复
    if status_text == "completed":
        return True, None
    if status_text == "failed":
        return False, None
    if status_text == "uncertain":
        return None, "verdict 判定为 uncertain，完成状态无法确定"

    return None, f"verdict 缺少合法的 task_completed 布尔值（实际值: {task_completed!r}）"


def validate_and_normalize_verdict(
    verdict: t.Any,
) -> t.Tuple[t.Optional[t.Dict[str, t.Any]], t.List[str]]:
    """
    对单条 LLM 判定结果做规范化与防幻觉纠偏，返回 (normalized_verdict, warnings)。
    - 自动校验 task_completed 与 completion_status 一致性；
    - 任务成功时强制清空失败归因字段；
    - 任务失败时拦截体系外编码，并基于合法子类自动纠偏父类编码。
    """
    if not isinstance(verdict, dict):
        return None, [f"verdict 结构异常（类型: {type(verdict).__name__}）"]

    normalized = dict(verdict)
    warnings: t.List[str] = []

    task_completed, invalid_reason = resolve_task_completed(normalized)
    if invalid_reason is not None:
        warnings.append(invalid_reason)
    normalized["task_completed"] = task_completed

    # 规范化 is_cross_app 布尔字段
    if not isinstance(normalized.get("is_cross_app"), bool):
        normalized["is_cross_app"] = False

    if task_completed is True:
        normalized["completion_status"] = "completed"
        normalized["failure_analysis"] = ""
        normalized["primary_failure_parent_category"] = ""
        normalized["primary_failure_subcategory"] = ""
        normalized["secondary_failure_parent_categories"] = []
        normalized["secondary_failure_subcategories"] = []
        return normalized, warnings

    if task_completed is False:
        normalized["completion_status"] = "failed"

        # 1. 主失败类别校验与自动纠偏
        raw_parent = str(normalized.get("primary_failure_parent_category", "")).strip().upper()
        raw_sub = str(normalized.get("primary_failure_subcategory", "")).strip().upper()

        if raw_sub in SUBCATEGORY_NAME:
            expected_parent = raw_sub[0]
            if raw_parent and raw_parent != expected_parent:
                warnings.append(f"主分类父子不匹配（{raw_parent}/{raw_sub}），已自动纠偏父类为 {expected_parent}")
            normalized["primary_failure_parent_category"] = expected_parent
            normalized["primary_failure_subcategory"] = raw_sub
        else:
            if raw_sub:
                warnings.append(f"非法主失败子类编码: {raw_sub!r}，已清空")
            normalized["primary_failure_subcategory"] = ""
            if raw_parent in CATEGORY_NAME:
                normalized["primary_failure_parent_category"] = raw_parent
            else:
                if raw_parent:
                    warnings.append(f"非法主失败父类编码: {raw_parent!r}，已清空")
                normalized["primary_failure_parent_category"] = ""

        # 2. 次失败类别过滤非法编码、去重，并由合法子类派生父类
        raw_sec_subs = normalized.get("secondary_failure_subcategories")
        valid_sec_subs: t.List[str] = []
        if isinstance(raw_sec_subs, list):
            for item in raw_sec_subs:
                code = str(item).strip().upper()
                if code in SUBCATEGORY_NAME:
                    if code != normalized["primary_failure_subcategory"] and code not in valid_sec_subs:
                        valid_sec_subs.append(code)
                elif code:
                    warnings.append(f"忽略非法次失败子类编码: {code!r}")

        valid_sec_parents = list(dict.fromkeys(code[0] for code in valid_sec_subs))
        normalized["secondary_failure_subcategories"] = valid_sec_subs
        normalized["secondary_failure_parent_categories"] = valid_sec_parents

    return normalized, warnings


# ==========================================
# 3. 批量评估 Prompt 构建（支持 Prefix Caching 拆分）
# ==========================================

VERDICT_SYSTEM_PROMPT: str = f"""
你是 GUI Agent 执行轨迹任务完成判定与失败诊断专家。你需要批量分析多条 GUI Agent 执行轨迹。

对于提供的**每一条轨迹**，你需要严格依据轨迹文本中可观测到的证据，独立判断它是否完成了用户原始任务，并对失败轨迹进行根因归类。

====================
一、你需要判断的内容及判定规则
====================
1. 任务是否完成 (completion_status)：
   - completed / failed / uncertain
   - 规则：不可仅因 Agent 主动停止就判完成。必须根据轨迹观察内容看是否满足最终意图。若找对页面但未点击最终确认、仅完成部分任务等均判 failed。
2. 是否涉及跨应用任务 (is_cross_app)：
   - 布尔值 (true / false)，仅作为任务属性标记，不作为失败根因。
3. 若任务失败，具体失败的根因类别（请严格依据下方分类体系及防混淆规则）：

{TAXONOMY_DESC}

【防混淆核心规则（必须严格遵守）】
- 严禁脱离轨迹凭常识猜测“该 App 不支持此功能”。只有当轨迹中**明确出现**阻断信号（如登录墙、验证码、权限弹窗、报错提示、明确的无结果提示）时，才能归入 B 类；如果只是 Agent 没找到入口，一律归入 D2。
- 若 Agent 主动结束并声称已完成，但实际漏了最终确认或结果不对，归入 C3（幻觉完成），不要归入 D2。
- 若轨迹信息过少或被截断导致无法合理判断根因，请如实归入 E1，不要强行猜测。

====================
二、输出要求
====================
必须输出一个合法的 JSON 数组 (Array)，为每一条输入的轨迹生成对应的判定对象。不要 markdown 标记，不要额外解释。

[
  {{
    "id": "对应的轨迹ID",
    "task_completion_analysis": "分析过程，不少于40字，不多于100字",
    "completion_status": "completed/failed/uncertain",
    "is_cross_app": false,
    "failure_analysis": "失败的具体根因分析；若完成则为空",
    "primary_failure_parent_category": "A/B/C/D/E 或空",
    "primary_failure_subcategory": "如C3/D2，若无则为空",
    "secondary_failure_parent_categories": ["D"],
    "secondary_failure_subcategories": ["D1"],
    "task_completed": true,
    "key_evidence_steps": [1, 2],
    "final_judgement": "面向表格展示的一句话结论，不超过80字",
    "confidence": 0.92
  }}
]
""".strip()


def build_batch_verdict_user_prompt(trajectories: t.List[t.Dict[str, str]]) -> str:
    """
    仅构建批量轨迹的 User Prompt（可与 VERDICT_SYSTEM_PROMPT 配合使用以命中 API Prefix Caching）。
    """
    traj_ids = [str(item["id"]) for item in trajectories]
    trajectories_parts = [
        f"====================\n[轨迹 ID: {item['id']}]\n====================\n{item['trajectory_text']}"
        for item in trajectories
    ]
    trajectories_str = "\n\n".join(trajectories_parts)

    return (
        "====================\n"
        "三、待判定的批量轨迹\n"
        "====================\n"
        f"本次共需判定 {len(trajectories)} 条轨迹（ID 列表: {traj_ids}）。"
        f"请严格为每一个 ID 输出对应的判定对象，确保输出 JSON 数组长度等于 {len(trajectories)}。\n\n"
        f"{trajectories_str}"
    )


def build_batch_verdict_prompt(trajectories: t.List[t.Dict[str, str]]) -> str:
    """
    构建单条完整 Prompt（向下兼容非 system/user 拆分调用）。
    输入 trajectories 格式示例: [{"id": "traj_001", "trajectory_text": "..."}, ...]
    """
    return f"{VERDICT_SYSTEM_PROMPT}\n\n{build_batch_verdict_user_prompt(trajectories)}"


# ==========================================
# 4. 轨迹提取与文本化（Token 压缩 + 防爆窗）
# ==========================================

_STEP_KEY_PATTERN = re.compile(r"step_?(\d+)", re.IGNORECASE)


def get_sorted_steps(trajectory: t.Dict[str, t.Any]) -> t.List[t.Dict[str, t.Any]]:
    step_items = []
    for k, v in trajectory.items():
        if not isinstance(k, str) or not isinstance(v, dict):
            continue
        match = _STEP_KEY_PATTERN.fullmatch(k)
        if match:
            step_num = int(match.group(1))
            step_items.append((step_num, v))

    step_items.sort(key=lambda x: x[0])

    return [
        {"step_num": step_num, **step_data}
        for step_num, step_data in step_items
    ]


def _truncate_text(text: str, max_chars: t.Optional[int]) -> str:
    if max_chars is not None and max_chars > 0 and len(text) > max_chars:
        return f"{text[:max_chars]}...[已截断]"
    return text


def _clean_field(value: t.Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    return "" if text.lower() == "none" else text


def build_trajectory_text(
    trajectory: t.Dict[str, t.Any],
    max_steps: t.Optional[int] = 80,
    head_keep_steps: int = 20,
    max_field_chars: t.Optional[int] = 500,
) -> str:
    app = _clean_field(trajectory.get("app"))
    instruction = _clean_field(trajectory.get("instruction"))
    finish_reason = _clean_field(trajectory.get("finish_reason"))
    steps = get_sorted_steps(trajectory)

    # 1. 格式化所有非空步骤，跳过空值/None 字段以节省 Token，并对超长单字段做截断保护
    blocks: t.List[t.Tuple[int, str]] = []
    for step in steps:
        action = _clean_field(step.get("action"))
        thought = _clean_field(step.get("thought"))
        action_purpose = _clean_field(step.get("actionPurpose"))
        manager_action = _clean_field(step.get("manager_action"))
        role = _clean_field(step.get("role"))

        # 过滤完全空的无效 step
        if not action and not thought and not action_purpose:
            continue

        step_num = step["step_num"]
        step_lines = [f"[step{step_num}]"]
        if manager_action:
            step_lines.append(f"manager_action={_truncate_text(manager_action, max_field_chars)}")
        if thought:
            step_lines.append(f"thought={_truncate_text(thought, max_field_chars)}")
        if action:
            step_lines.append(f"action={_truncate_text(action, max_field_chars)}")
        if action_purpose:
            step_lines.append(f"action_purpose={_truncate_text(action_purpose, max_field_chars)}")
        if role:
            step_lines.append(f"role={role}")

        blocks.append((step_num, "\n".join(step_lines)))

    header_lines = [
        f"app: {app}",
        f"instruction: {instruction}",
        f"total_steps: {len(blocks)}",
    ]
    if finish_reason:
        header_lines.append(f"finish_reason: {finish_reason}")
    header_lines.extend(["", "轨迹如下："])

    # 2. 超长轨迹保留头部摘要 + 完整尾部，确保最终状态与收尾动作不被截断
    if max_steps is not None and max_steps > 0 and len(blocks) > max_steps:
        n_head = max(0, min(head_keep_steps, max_steps))
        n_tail = max(0, max_steps - n_head)
        head_blocks = blocks[:n_head]
        tail_blocks = blocks[len(blocks) - n_tail:] if n_tail > 0 else []
        omitted = len(blocks) - len(head_blocks) - len(tail_blocks)

        body_parts = [b[1] for b in head_blocks]
        body_parts.append(
            f"[中间省略 {omitted} 步：为保证完成度判定的准确性，已保留前 {len(head_blocks)} 步"
            f"与最后 {len(tail_blocks)} 步的完整执行记录，任务最终状态在尾部步骤中]"
        )
        body_parts.extend(b[1] for b in tail_blocks)
    else:
        body_parts = [b[1] for b in blocks]

    return "\n\n".join(header_lines + body_parts)