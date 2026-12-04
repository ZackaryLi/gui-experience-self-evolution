# -*- coding: utf-8 -*-
"""改进 3（STAGE2_PREPROCESS_PERF_PLAN）等价性验证脚本。

不依赖 openai/sklearn（本 shell 解释器缺这些包）：从 pipeline 源码
exec 切出 trajectory_normalize / calc_valid_step / 预编译正则区，
构造覆盖全部判定分支的轨迹，验证"构建循环内携带的 valid_step_count"
与"原函数二次解析"的逐例相等。

用法：python verify_perf3_equivalence.py
全部 OK 输出 ALL PASS。
"""

import json
import re
from pathlib import Path

src = Path("trajectory_routing_pipeline/pipeline.py").read_text(encoding="utf-8")

# 组件一：预编译正则区（模块级常量）
z1, z2 = src.index("_VISION_TAG_PATTERN = re.compile"), src.index("def build_composite_text")
regex_block = src[z1:z2]

# 组件二：calc_valid_step（方法体降缩进为函数）
z3, z4 = src.index("    def calc_valid_step"), src.index("    def trajectory_normalize")
calc_src = src[z3:z4]
calc_fn = "\n".join(l[4:] if l.startswith("    ") else l for l in calc_src.splitlines())

# 组件三：trajectory_normalize（降缩进，self.log 换桩）
z5, z6 = src.index("    def trajectory_normalize"), src.index("    def _normalize_trajectory_with_validation")
norm_src = src[z5:z6]
norm_fn = "\n".join(l[4:] if l.startswith("    ") else l for l in norm_src.splitlines())
norm_fn = norm_fn.replace("self.log", "_log_stub")

# verdict.get_sorted_steps（calc_valid_step 的依赖）
vsrc = Path("trajectory_routing_pipeline/verdict.py").read_text(encoding="utf-8")
g1 = vsrc.index("def get_sorted_steps")
g2 = vsrc.index("def build_trajectory_text")
gss = vsrc[g1:g2]

ns = {"re": re, "json": json, "t": __import__("typing")}
exec("_log_calls = []\ndef _log_stub(*a, **k): _log_calls.append(a)", ns)
exec(regex_block, ns)
exec(gss, ns)
exec(calc_fn, ns)
exec(norm_fn, ns)

# trajectory_normalize 定义带 self 形参（原为实例方法）——包一层剥离
_raw_norm = ns["trajectory_normalize"]
trajectory_normalize = lambda raw: _raw_norm(None, raw)
calc_valid_step = ns["calc_valid_step"]


def make_traj(hist, last_action="done(任务完成)"):
    return {"sessionid": "s", "instruction": "测试指令", "plan": "", "ruleId": "",
            "intentScene": "", "targetAppName": "测试App", "lastHistory": hist,
            "lastAction": last_action, "actionPurpose": "目的", "lastModelInput": "m"}


# 覆盖分支：Thought 切换 / 等待 / do_nothing / 连续重复（字符串与 click 坐标两规则）/
# manager_action / 重新开头 / 多块类型（执行动作/手动操作/执行操作）/ 全重复 / 极少步
hist = ("[Thought: 想1][执行动作: 点击首页][Thought: 想2][执行动作: 点击设置]"
        "[执行动作: 输入文本][执行动作: 等待加载][执行动作: do_nothing()]"
        "[执行动作: 点击设置][执行动作: click([100,200])][执行动作: click([100,200])加滑动]"
        "[ManagerAgent: manager指令][执行动作: 重新开始]"
        "[执行动作: 点击提交][手动操作: 确认完成][执行操作: 收尾动作]")
cases = [
    make_traj(hist),
    make_traj("[执行动作: click([1,1])][执行动作: click([2,2])]"),
    make_traj("[执行动作: 打开应用]"),
    make_traj("[Thought: 计划1][执行动作: 步骤一][Thought: 计划2][执行动作: 步骤二]"),
    make_traj("[执行动作: A][执行动作: A][执行动作: A]"),
    make_traj("", last_action="done(直接完成)"),  # 空历史，仅末步
]

mismatch = 0
for i, raw in enumerate(cases):
    traj, ok = trajectory_normalize(raw)
    carried = traj.get("valid_step_count")
    recalced = calc_valid_step(traj)
    flag = "OK" if carried == recalced else "!!! MISMATCH"
    mismatch += (carried != recalced)
    print(f"case{i}: carried={carried} recalced={recalced} {flag}")

# vision 剔除短路等价性
raw_v = make_traj("前<|vision_start|>base64xyz<|vision_end|>后[执行动作: 看页面]点击A")
t1, _ = trajectory_normalize(raw_v)
ok_v = "base64xyz" not in str(t1) and t1.get("valid_step_count") is not None
print("vision剔除:", "OK" if ok_v else "FAIL")

print(f"\n{'ALL PASS' if mismatch == 0 and ok_v else 'HAS FAILURE'}")
raise SystemExit(0 if (mismatch == 0 and ok_v) else 1)
