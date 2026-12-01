# 意图聚类升级方案——从批处理聚类作业到意图资产管理体系

> 位置：`clustering_upgrade/`
> 需求侧输入：`PAIN_POINTS.md`（五大痛点）
> 技术讨论定稿：本文档（九条决策 + 数据 schema + 代码/工程架构 + 实施计划）
> 关联文档：`INTENT_CLUSTERING_IMPROVEMENT_PLAN.md`（单轮质量重构，本方案
> 复用其全部构件作为操作原语）

## 〇、一句话定位

把"每天全量重算的聚类批处理作业"升级为"**持久意图注册表 + 日增量
入典 + 长尾池复审**"的资产管理体系：簇从每轮计算的临时产物变成
注册在册、命名冻结、可增量演进的意图实体。

## 一、九条已确认决策（定稿清单）

| # | 决策 |
|---|---|
| D1 | 意图注册表（Intent Registry）为唯一权威资产；`intent_id` 稳定不复用；`canonical_name` 注册后冻结，变更只走显式修订事件 |
| D2 | 日增量三分流（高置信指派 / 灰度局部重算 / 无匹配进池）取代全量重算；全量重算保留为受控兜底 |
| D3 | 命名：小簇用字段拼接临时名，晋升复审时 LLM 定名并冻结；对齐 = 质心/名字相似度仅做候选检索，**裁决一律 LLM 看双方指令采样集**（禁止以名字相似度作裁决） |
| D4 | 冷启动 = 三分流在空注册表上的自然退化（全部走无匹配分支→当日聚类建册）；**禁止专用冷启动代码分支**；首次建册前先跑 purity 校准 |
| D5 | 指派判定用**绝对阈值、非 argmax**（低于 s_low 一律进池）；指派 s_high 比簇合并高一档（0.96–0.97 vs 0.95）；灰度带 t_target 从严；复合指令绝不直接指派进简单意图 |
| D6 | 长尾管理 = 候选池（磁盘全信息暂存）+ 7 天窗口全池重聚类（复用现有聚类→门控→裁决链路）+ 复审通过即晋升注册；"池参与每日匹配"（机制 A）后置按需 |
| D7 | 参数指纹强制化：不匹配触发受控重建（对齐迁移保 ID），不再静默短路；漂移探针定期抽样；注册表演进事件（MERGE/SPLIT/RETIRE）全程留痕 |
| D8 | 工程切分：`trajectory_routing_pipeline` 减法收缩为数据生产者（提取+embedding+verdict）；新建独立意图管理包消费数据、持有注册表；**文件契约先行，服务化后置** |
| D9 | 意图质量审查 V0 = 静态报告导出（HTML/CSV），人工标记回写触发修订事件；可视化界面远期 |
| D10 | （2026-12-01 补充）**双版本并行维护**：升级开发全部在 `trajectory_routing_pipeline_clustering_upgrade/`（原包的完整拷贝）上进行；原 `trajectory_routing_pipeline/` 冻结为稳定版，仅承接线上紧急修复 |
| D11 | （2026-12-01 补充）**暂不做人工校准**：注册表 v0 以从严占位阈值直接建册；质量风险由 D7 指纹受控重建兜底（后续补做 calibration 时改指纹触发重建）。此为对 D4"建册前先校准"的显式放宽，风险已知并接受 |

## 二、总体架构

```
┌─────────────────────────────────────────────────────┐
│ trajectory_routing_pipeline（生产者，做减法）          │
│  意图提取（结构化字段+任务指纹）→ embedding → 落盘      │
│  轨迹 verdict → 落盘                                  │
│  阶段二轨迹挂标签 → 只读消费注册表映射                   │
└──────────────┬──────────────────────────────────────┘
               │  文件契约（append-only JSONL）
               ▼
┌─────────────────────────────────────────────────────┐
│ intent_registry（消费者，新建包）                       │
│                                                      │
│  每日 ingest：新指令 → 三分流                          │
│    ① 高置信指派（质心+门控）→ 既有意图，计数+1，质心更新 │
│    ② 灰度带 → 局部重算（受溅意图 + 新指令，复用全链路）  │
│    ③ 无匹配 → 当日聚类 → 大簇即时定名入册 / 小簇进池    │
│                                                      │
│  候选池：磁盘全信息暂存 ──7天窗口──> 全池重聚类 → 晋升   │
│  治理：参数指纹 / 漂移探针 / MERGE·SPLIT·RETIRE 事件    │
│                                                      │
│  资产：intent_registry.jsonl（权威）                    │
│       instruction_intent_map.jsonl（指令→意图映射）    │
└──────────────┬──────────────────────────────────────┘
               │  只读映射文件
               ▼
        下游消费（IND/OOD 分流、经验生成、Plan Recall）
```

冷启动（D4）：注册表为空时①②无目标自动失效，全部数据走③的当日聚类
建册——第一天的流程与"用历史数据 Bootstrap 建册"是同一条代码路径。

## 三、数据 Schema

### 3.1 生产者产物契约（routing pipeline 输出）

**`intent_extractions.jsonl`**（指令级，每次提取 append 一行）：

```json
{
  "cache_key": "md5(app#normalized_instruction)",
  "app": "淘宝",
  "instruction": "打开淘宝App，进入成就中心，完成今日打卡…",
  "category": {"category": "签到", "reason": "…"},
  "core_action": "执行",
  "specific_target": "签到任务",
  "attributes": ["今日打卡", "成就中心", "多账号切换"],
  "task_fingerprint": "在成就中心页中循环执行签到任务…",
  "is_compound": true,
  "sub_intents": ["执行签到任务", "切换账号", "…"],
  "core_intent": "执行签到任务",
  "composite_embedding": [1024 floats],
  "target_embedding": [1024 floats],
  "action_embedding": [1024 floats],
  "extracted_at": "2026-12-01"
}
```

（即现有 `global_instruction_cache.jsonl` 条目格式直接沿用，字段已齐。）

**`trajectory_verdicts.jsonl`**（轨迹级）：现有 success/failure 等
JSONL 产物沿用，仅增加挂载的 `intent_id` 字段（见 3.4）。

### 3.2 意图注册表 `intent_registry.jsonl`（权威资产）

```json
{
  "intent_id": "I-000167",
  "canonical_name": "查看抖音月付",
  "card": {
    "name": "查看抖音月付",
    "scope": "在抖音我的钱包页查看月付额度与账单",
    "exclusions": "不含开通/关闭月付，不含还款操作"
  },
  "centroid": {"vector": [1024 floats], "version": 12, "updated_at": "…"},
  "member_count": 214,
  "status": "ACTIVE",            // ACTIVE | CANDIDATE | MERGED | RETIRED
  "provisional_name": null,       // CANDIDATE 期的字段拼接临时名
  "first_seen": "2026-11-20",
  "last_seen": "2026-12-01",
  "sample_instructions": ["…最多10条溯源采样…"],
  "events": [                     // 演进留痕（D7）
    {"event": "CREATED", "at": "2026-11-20", "detail": "…"},
    {"event": "CARD_REVISED", "at": "…", "detail": "…"}
  ],
  "fingerprint": "fp-v3:a1b2c3"   // 所属参数版本
}
```

**规则**：
- `intent_id` 单调分配（`I-000168` 永不复用已 RETIRE 的编号）；
- `MERGED` 状态的条目保留（指向合并目标 `merged_into`），下游可追溯
  历史关联迁移；
- 全局指纹头（首行）：`{"registry_fingerprint": "…", "schema_version": 1}`，
  成分为提取 prompt 版本 / 阈值集 / embedding 模型 / 类别表哈希（D7）。

### 3.3 候选池 `candidate_pool.jsonl`

```json
{
  "candidate_key": "md5(首条指令)",       // 池内条目标识
  "provisional_name": "执行 签到任务",     // core_action + target 拼接
  "instructions": [ …全量指令文本… ],
  "extractions": [ …完整提取产物引用/内嵌… ],
  "embeddings": { …composite/target/action 三路… },
  "member_count": 3,
  "first_seen": "2026-11-25",
  "last_reviewed": null,
  "status": "POOL"                        // POOL | PROMOTED(已晋升留痕)
}
```

池只在复审窗口整体加载进内存，平时纯磁盘（解内存痛点）。

### 3.4 指令映射 `instruction_intent_map.jsonl`

```json
{"cache_key": "…", "intent_id": "I-000167",
 "assigned_via": "free_assign | gated_assign | local_recluster | new_intent | pool_promotion",
 "assigned_at": "2026-12-01"}
```

routing pipeline 阶段二挂标签、下游全部经此文件查 `intent_id`——
**下游不再直接消费任何聚类临时输出**（D1 的落点）。

## 四、代码架构

### 4.1 新包 `intent_registry/` 模块划分

```
intent_registry/
├── __init__.py
├── registry.py          # 注册表加载/持久化/ID分配/事件追加（append-only + 原子写）
├── assignment.py        # 三分流：质心索引匹配 + 指派判定（绝对阈值，D5）
├── local_recluster.py   # 灰度带局部重算编排（受溅意图 + 新指令 → 全链路）
├── naming.py            # 命名协议：字段拼接临时名 / 晋升定名 / 候选检索对齐（D3）
├── pool.py              # 候选池 CRUD + 7 天复审窗口编排（全池重聚类）（D6）
├── governance.py        # 参数指纹校验 / 受控重建 / 漂移探针 / 事件（D7）
├── review_export.py     # 审查 V0：静态 HTML/CSV 报告导出（D9）
├── ingest.py            # 每日入口：读生产者契约文件 → 三分流 → 写映射与注册表
└── cli.py               # python -m intent_registry ingest / review / export / rebuild
```

### 4.2 现有构件平移清单（搬家，不重写）

| 现有构件（trajectory_routing_pipeline） | 去向 |
|---|---|
| `build_composite_text` / 双用途 embedding 拼段逻辑 | 生产者侧保留（提取产物的一部分） |
| `intent_gating.py` 全部（BandedGatingConfig / gate_cluster_pair / merge_gated_clusters） | **平移**至 intent_registry（指派判定与局部重算复用；指派配置独立一份 AssignmentConfig，s_high 高一档） |
| `build_batch_cluster_merge_verdict_prompt` + 批量裁决执行模式 | **平移**（局部重算、晋升复审、对齐裁决共用） |
| `parse_task_card_response` + 任务卡 prompt | **平移**（晋升定名 + 簇卡修订） |
| `_process_cluster_worker`（过分割层次聚类） | **平移**（当日新簇聚类 + 池复审共用） |
| `_dpp_sample` | **平移**（定名采样） |
| 聚类缓存短路 / `_run_global_clustering_on_cache` 编排 | **废弃**（被三分流取代；全量重算以"受控重建"形态在 governance 复活） |
| 旧簇名相似度合并 / 命名 temperature=0.2 | **废弃**（D1/D3） |

### 4.3 routing pipeline 减法清单（生产者收缩）

1. 删除阶段 1.2 全局聚类编排（构件平移后）；
2. 阶段 2 挂标签：`get_normalized_key` → 查 `instruction_intent_map.jsonl`
   （只读），无映射的指令标记 `intent_id=null`（当日尚未 ingest 的）；
3. 保留：提取流水线、embedding、轨迹标准化/拒答判定、verdict 全链路
   （含已修复的三态判定、失败分离、监控）。

### 4.4 关键实现纪律

- **禁止冷启动专用分支**（D4）：代码写"匹配→分流"通用形态，空表自然
  全走③；
- **禁止 argmax 指派**（D5）：`s_low` 之下与"最近的质心是谁"无关；
- **禁止名字相似度裁决**（D3）：名字/质心只检索候选，裁决只看指令集；
- **append-only + 原子写**：注册表与池全部 JSONL 追加写，坏行跳过
  （沿用现有缓存文件语义）。

## 五、参数初始值（从严起步，均待校准回调）

| 参数 | 初始值 | 说明 |
|---|---|---|
| assignment_s_high | 0.96 | 指派免检档（比合并的 0.95 高一档，污染入册不可逆） |
| assignment_s_low | 0.80 | 指派下限，低于即进池 |
| t_target（指派灰度带） | 0.82 | 比合并场景严一档 |
| 新簇即时定名门槛 | ≥5 当日成员 | 低于则字段临时名进池 |
| 池复审周期 | 7 天 | 窗口内全池重聚类 |
| 池晋升门槛 | ≥5 累计成员 | LLM 复审通过后晋升 |
| 漂移探针 | 每 7 天抽 200 条 | 分歧率/质心位移异常触发人工 |
| RETIRE 条件 | last_seen 距今 >90 天且 member_count < 5 | 归档不删 |

## 六、分阶段实施计划（每阶段独立交付、独立可回滚）

### P1 建册（Bootstrap）——解痛点一（命名漂移）
- 实现 registry.py + naming.py 的"当日聚类建册"路径；
- 用历史 `global_instruction_cache.jsonl` 跑一次建册 = 注册表 v0
  （**建册前先跑一次 purity 校准**，冻结前纠错成本最低）；
- 产出：intent_registry.jsonl v0 + instruction_intent_map.jsonl。
- **验收**：同一批指令隔天重跑 ingest，既有意图的 canonical_name
  逐字不变；注册表条目数 / 状态分布合理（ACTIVE 占比 > 60%）。

### P2 增量入典——解痛点二（规范化沉淀、免全量重算）
- assignment.py + local_recluster.py 上线，日运行切三分流；
- routing pipeline 完成减法收缩（4.3）；
- **验收**：单日 ingest 耗时与当日新增量成正比（不随累计量增长）；
  指派统计（各分流占比、指派后复审分歧率 < 5%）落监控。

### P3 长尾池——解痛点三（长尾成簇）
- pool.py + 7 天复审窗口 + 晋升定名（复用批量裁决）；
- **验收**：构造 3 天分批注入的同一小众意图（每天 2 条），第 7 天
  复审后晋升为单一 ACTIVE 意图（跨天累积闭环验证）。

### P4 治理——解痛点四（漂移与参数变更）
- governance.py：指纹校验 + 受控重建（对齐迁移保 ID）+ 漂移探针 +
  MERGE/SPLIT/RETIRE 事件；
- review_export.py：审查 V0 报告；
- **验收**：修改阈值指纹后 ingest 自动触发受控重建且既有意图 ID
  保留率 > 90%；审查报告可标记并回写修订事件。

## 七、风险与已知取舍（诚实记录）1. **指派污染不可完全避免**：绝对阈值+从严门控只能压低概率；残余
   误差靠漂移探针与复审兜底——增量模式的纠错从"自动"变"周期性"，
   这是有意识的代价（换全量成本）；
2. **池复审窗口的资源尖峰**：全池重聚类的瞬时内存 = 池大小。池若
   长期只进不出会膨胀——RETIRE 条件 + 复审消耗是两个出口，监控池
   规模趋势；
3. **双系统时序耦合**：routing pipeline 阶段二挂标签依赖"当日 ingest
   已完成"。V1 用文件契约时序约定（先 ingest 后跑轨迹），服务化时
   再解耦；
4. **提取质量仍是天花板**：注册表冻结的是名字与边界，提取字段
   （target 等）措辞漂移仍影响指派精度——漂移探针同时监控这一点。
5. **（D11）未校准即建册**：注册表 v0 的簇边界建立在从严占位阈值上，
   未经验证。兜底路径：后续补做 calibration → 更新参数 → 指纹变更 →
   受控重建（保 ID 对齐迁移）。在建册与重建之间的窗口期，边界误差
   会随指派沉淀——接受此风险换推进速度。

## 八、工程落地约定（2026-12-01 定稿，D8/D10 具体化）

### 8.1 代码组织（双版本并行）

```
trajectory_routing_pipeline/                    # 稳定版（冻结，仅紧急修复）
trajectory_routing_pipeline_clustering_upgrade/ # 升级版（所有开发在此）
intent_registry/                                # 意图管理系统（独立新包，D8）
clustering_upgrade/                             # 方案文档
```

- 升级版包由稳定版完整拷贝而来（内部相对导入，包名即目录名）；
- 构件平移（4.2 清单）发生时：**从升级版包移动到 intent_registry**，
  稳定版不动；
- 两版本测试相互独立：根目录既有 `test_intent_*`/`test_verdict_*` 等
  锁稳定版；升级版与 intent_registry 的新测试按 `test_ir_*` 前缀
  增补（避免 import 路径互扰）。

### 8.2 目录布局与文件契约

```
<运行根目录>/
├── routing_outputs/                     # 生产者产物（升级版 pipeline 写出）
│   ├── global_instruction_cache.jsonl   # 指令级提取产物（含三路 embedding）
│   ├── global_intent_cache.jsonl        # （升级版中将逐步退役）
│   └── success/failure/... .jsonl       # 轨迹级 verdict 产物
└── intent_registry_data/                # 意图系统资产目录（intent_registry 持有）
    ├── intent_registry.jsonl            # 权威注册表
    ├── candidate_pool.jsonl             # 候选池（P3）
    └── instruction_intent_map.jsonl     # 指令 → intent_id 映射（下游只读）
```

- 契约即文件：生产者只写 `routing_outputs/`，意图系统只写
  `intent_registry_data/`，互不越界；
- 映射文件是唯一交互点：升级版 pipeline 阶段二只读
  `instruction_intent_map.jsonl` 挂 `intent_id`。

### 8.3 调度方式（V1：手动 CLI，无守护进程）

| 操作 | 命令 | 触发 |
|---|---|---|
| 日增量入典（P2） | `python -m intent_registry ingest --inputs routing_outputs/... --data-dir intent_registry_data` | 跟随每日 pipeline 运行后手动执行 |
| 池复审（P3） | `python -m intent_registry review --data-dir intent_registry_data` | 每 7 天手动执行（或 Windows 任务计划程序挂同一命令） |
| 建册（P1，一次性） | `python -m intent_registry bootstrap --instruction-cache ... --intent-cache ... --output-dir intent_registry_data` | 已实现 |
| 审查报告（P4） | `python -m intent_registry export --data-dir intent_registry_data` | 按需 |

- 时序约定（手写进运行手册）：**先 ingest 后跑轨迹阶段**，否则当日
  新指令挂不到意图（挂空不计错，次日 ingest 补上）；
- 服务化（目录监听/常驻 API）推迟到双系统稳定运行后评估。
