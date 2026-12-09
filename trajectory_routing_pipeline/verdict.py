import re
import typing as t

# ==========================================
# 1. LLM 友好型失败归因分类体系（基于轨迹可观测证据）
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
# 2. 判定结果安全解析
# ==========================================

def resolve_task_completed(verdict: t.Any) -> t.Tuple[t.Optional[bool], t.Optional[str]]:
    """
    显式解析 verdict 中的 task_completed 完成状态，只信任真正的布尔值。

    返回 (task_completed, invalid_reason)：
    - task_completed 为 True/False 时 invalid_reason 为 None，可直接用于 IND/OOD 分流；
    - 无法确定时 task_completed 为 None，invalid_reason 说明原因。调用方应按解析失败处理，
      严禁默认当作成功——否则未完成判定的轨迹会误入 success_trajectories，污染 IND 经验池。

    背景：旧写法 verdict.get('task_completed', "None") == "None" 只能拦住"键缺失"的情况；
    若 LLM 输出 JSON null（解析为 Python None），会绕过该校验，并因 "None is False"
    不成立而落入 success 分支，导致完成状态不明的轨迹被当作成功。
    """
    if not isinstance(verdict, dict):
        return None, f"verdict 结构异常（类型: {type(verdict).__name__}）"

    task_completed = verdict.get("task_completed")
    if isinstance(task_completed, bool):
        return task_completed, None

    # 非布尔时尝试从 completion_status 文本兜底恢复，
    # 避免 LLM 漏输出布尔字段导致整批轨迹直接报废
    status_text = str(verdict.get("completion_status", "")).strip().lower()
    if status_text == "completed":
        return True, None
    if status_text == "failed":
        return False, None
    if status_text == "uncertain":
        # LLM 明确判定"无法确定完成状态"：合法结果但不可用于 IND/OOD 分流
        return None, "verdict 判定为 uncertain，完成状态无法确定"

    return None, f"verdict 缺少合法的 task_completed 布尔值（实际值: {task_completed!r}）"


# ==========================================
# 3. 批量评估 Prompt 构建
# ==========================================

def build_batch_verdict_prompt(trajectories: t.List[t.Dict[str, str]]) -> str:
    """
    构建用于批量轨迹判定的 Prompt。
    输入 trajectories 格式示例: [{"id": "traj_001", "trajectory_text": "..."}, ...]
    """
    trajectories_parts = [
        f"====================\n[轨迹 ID: {item['id']}]\n====================\n{item['trajectory_text']}"
        for item in trajectories
    ]
    trajectories_str = "\n\n".join(trajectories_parts)

    prompt = f"""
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

====================
三、待判定的批量轨迹
====================
以下是需要你判定的多条轨迹。请务必为每一个 ID 输出对应的结果。

{trajectories_str}
""".strip()
    return prompt


# ==========================================
# 4. 轨迹提取与文本化
# ==========================================

def get_sorted_steps(trajectory: t.Dict[str, t.Any]) -> t.List[t.Dict[str, t.Any]]:
    step_items = []
    for k, v in trajectory.items():
        if re.fullmatch(r"step\d+", k) and isinstance(v, dict):
            step_num = int(k[4:])
            step_items.append((step_num, v))

    step_items.sort(key=lambda x: x[0])

    return [
        {"step_num": step_num, **step_data}
        for step_num, step_data in step_items
    ]


def build_trajectory_text(
    trajectory: t.Dict[str, t.Any],
    max_steps: t.Optional[int] = 80,
    head_keep_steps: int = 20,
) -> str:
    app = trajectory.get("app", "")
    instruction = trajectory.get("instruction", "")
    steps = get_sorted_steps(trajectory)

    header_lines = [
        f"app: {app}",
        f"instruction: {instruction}",
        "",
        "轨迹如下：",
    ]

    # 1. 格式化所有非空步骤
    blocks: t.List[t.Tuple[int, str]] = []
    for step in steps:
        action = str(step.get("action", "")).strip()
        thought = str(step.get("thought", "")).strip()
        role = str(step.get("role", "")).strip()
        manager_action = str(step.get("manager_action", "None")).strip()
        action_purpose = str(step.get("actionPurpose", "")).strip()

        # 过滤完全空的无效 step
        if not action and not thought and not action_purpose:
            continue

        step_num = step["step_num"]
        step_lines = [
            f"[step{step_num}]",
            f"manager_action={manager_action}",
            f"thought={thought}",
            f"action={action}",
            f"action_purpose={action_purpose}",
            f"role={role}",
        ]
        blocks.append((step_num, "\n".join(step_lines)))

    # 2. 超长轨迹保留头部摘要 + 完整尾部，确保最终状态与收尾动作不被截断
    if max_steps is not None and len(blocks) > max_steps:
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