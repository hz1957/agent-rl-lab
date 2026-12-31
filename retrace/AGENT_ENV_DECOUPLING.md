# ReTRACE Agent / Environment 解耦方案

本文档整理 ReTRACE 与 FinEnvs/RetroEnv 的架构差异，并给出将 ReTRACE 拆分为可替换的 Agent Harness 与 Retro Environment 的推荐方案。**实施状态：第 1–4 步已落地（in-process）；第 5 步（HTTP/MCP transport）留待按需实现。**

## 1. 现状结论

- ReTRACE 当前是 **agent loop 与化学工具环境在同一进程内紧密耦合** 的结构。
- 它不是不能拆，而是**尚未解耦**：agent 不仅调用工具，还直接按具体工具名、返回字段和自由文本做控制决策。
- 因此不能像 FinEnvs/RetroEnv 那样直接把"环境"抽出来复用或替换。

### 主要耦合点

| 耦合点 | 位置 | 说明 |
| --- | --- | --- |
| 工具是进程内对象 | `retrace/agent/tools/base.py` | `ToolRegistry` 是内存字典，`execute()` 直接调用 Python 工具对象，无 reset/step/observation 协议 |
| agent 硬编码工具语义 | `retrace/agent/core/agent.py` | 直接识别 `check_buyability`、`save_best_route`、`list_best_routes`、`score_route`、backtrack marker 等工具名与返回结构 |
| 配置混合构造 | `retrace/agent/core/agent_factory.py` | `build_agent()` 同时创建 LLM、工具、stock、template、precedent、verifier、neural_retro、memory |
| 缺少任务协议 | 全局 | 入口是 `agent.run(target_smiles)`，没有 `reset(task)` / `step(tool_call)` / `submit(routes)` / `score` |
| 评测直接访问内部工具 | `retrace/agent/core/evaluation.py` | 通过 `agent.tools.get("score_route")` 取评分工具，而不是通过环境接口 |
| 最终结果靠文本后处理 | agent loop | 依赖 `COMPLETE ROUTE FOUND:` 等自由文本标记 |

## 2. 职责边界

### Environment 侧

环境应持有"化学世界状态"和"任务判定"：

- 任务：target SMILES、约束、`max_depth`、路线数量要求、reference route（可选）
- 库存：stock 文件/索引、excluded stock、buyability
- 反应知识：reaction library、template library、precedent index
- 单步预测与外部服务：`neural_retro`、Retroplanner、reaction rater、condition predictor
- 路线校验与评分：`score_route`、合法性、成本、可行性、约束检查
- 工具执行与预算：调用次数限制、返回 observation、episode 状态
- 提交协议：接收结构化路线并返回 score

### Agent 侧

Agent 只持有"决策与记忆"：

- LLM client、prompt 管理
- ReAct / tool-calling 循环
- 消息历史、transcript
- todo、scratchpad、lessons learned
- result memory、上下文压缩
- 停止策略、迭代预算、分支探索策略
- 对工具返回结果的策略性解读

> 注意：todo、scratchpad、result store 属于 **agent 自身记忆工具**，不应进入环境协议，也不应让环境感知。

## 3. 备选方案对比

### 方案 A：仅增加 LocalRetroEnvAdapter

把现有工具包一层 adapter，暴露 `reset / tools / call / score`。

- 优点：改动最小，可作为过渡。
- 缺点：agent 仍按工具名和返回结构硬编码控制，耦合只是换了位置。
- 结论：**适合作为第一步，不适合作为最终架构。**

### 方案 B：拆分 Environment tools 与 Agent-local memory tools

- Environment tools：`inspect_molecule`、`validate_smiles`、`check_buyability` / `stock_retrieve`、`retro_decompose` / `apply_template` / `suggest_templates`、`neural_retro`、reaction rater、condition predictor、`score_route`。
- Agent-local memory tools：`todo_write` / `todo_read`、`save_best_route` / `list_best_routes`、`load_result`、`read_doc`、`backtrack_and_summarize`。
- 优点：职责清晰，环境可替换，记忆系统留在 agent。
- 缺点：若不配协议边界，agent 侧硬编码仍然存在。
- 结论：**推荐作为核心拆分方向。**

### 方案 C：完整环境 Server / 协议

引入独立环境进程/服务，环境负责 episode state、tool budget、终止判定与 score；提交改为结构化 action；配置彻底拆分；去掉工具名硬编码。

- 优点：环境可独立部署、可并行 rollout、可被多 agent 复用、可通过 MCP/HTTP 暴露。
- 缺点：序列化、超时重试、调试链路、数据加载迁移、单机延迟等成本高；在尚无并行 RL rollout / 跨进程复用需求前属于过度设计。
- 结论：**协议形态值得借鉴，但不宜现在就全面 server 化。**

## 4. 推荐方案：B+（职责拆分 + 薄协议边界 + 渐进 transport）

主流做法（Anthropic tool use / MCP、OpenEnv、Gymnasium、SWE-agent、SWE-bench harness）的共同结构是：

- Agent harness 负责策略、记忆与上下文；
- Environment 负责任务状态、工具、预算、终止与评分；
- 两者通过窄接口通信；
- in-process adapter 与远端 server 是同一接口的两种实现，按需替换。

### 4.1 第 1 层：定义 in-process 环境协议

```python
class RetroEnv:
    def reset(self, task: RetroTask) -> Observation: ...
    def tools(self) -> list[ToolSchema]: ...
    def call(self, name: str, args: dict) -> ToolResult: ...
    def submit(self, routes: RouteSubmission) -> Score: ...
    def close(self) -> None: ...
```

`ToolResult` 同时携带内容与结构化元数据，例如：

```python
ToolResult(
    content=...,
    status="ok" | "error" | "budget_exhausted",
    metadata={
        "buyable": True,
        "route_count": 2,
        "budget_remaining": 17,
        "violations": [...],
    },
)
```

Agent 读取结构化状态，而不是解析工具名与自由文本。

### 4.2 第 2 层：拆分工具所有权

- Environment tools 由环境注册与执行；
- Agent-local memory tools 由 agent 自己的 registry 管理；
- 工具 schema 由 `env.tools()` 提供，agent 只负责交给 LLM 并执行调用。

### 4.3 第 3 层：Agent 只依赖协议

- 不再 `if tool_name == "check_buyability"`，改读 `ToolResult.metadata`；
- 不再依赖 `COMPLETE ROUTE FOUND:` 文本判断结束，改由环境返回 `termination_recommended` 或 agent 显式 `submit`；
- `build_agent()` 拆为 `build_env(config)` 与 `build_agent(llm, env, config)`；
- 评测 driver 改为通过 `env.submit()` / `env.score()`；
- 配置拆分为 `EnvConfig` 与 `AgentConfig`。

### 4.4 第 4 层（按需）：替换 Transport

协议稳定后，可实现 `HttpRetroEnvClient` 或 `McpRetroEnv`，用于：

- 独立环境进程；
- 并行 rollout / RL 训练；
- MCP server 暴露；
- 多 agent 共享环境。

### 4.5 记忆层的边界

- **agent-local memory**：todo、scratchpad、result store、transcript、compaction，跟随 agent。
- **shared/durable memory**：跨 episode 的经验库、lessons learned、precedent DB，适合独立成 memory service。

不建议把所有能力都塞进环境，也不建议把所有能力都留在 agent。

## 5. 目标架构

```
Agent Harness
  ├── LLM loop
  ├── prompt / context / compaction
  ├── local memory (todo, scratchpad, result store, transcript)
  └── strategy / stopping
        │
        │  narrow protocol: reset / tools / call / submit / score
        ▼
Retro Environment
  ├── task state
  ├── stock / reaction / template / precedent
  ├── chemical tools & external services
  ├── budget & termination
  └── verifier / scorer
```

## 6. 不建议完全照搬 RetroEnv 的部分

ReTRACE 作为探索型 agent harness 的优势应保留：

- `explore_branches` 这类单次调用内并行展开分支的复合工具；
- `neural_retro` 多引擎聚合；
- agent 可主动调用的 `score_route` 反馈工具；
- 复杂 scratchpad / compact / backtrack 长程记忆；
- 多 benchmark driver 与自由后处理流程。

目标不是把 ReTRACE 变成 RetroEnv，而是：

> 把 ReTRACE 的化学世界与执行环境抽成可替换的 Env，把 agent harness 保留为独立策略层，两者通过窄协议连接；先 in-process，后 server。

## 7. 落地顺序

1. 做 B 的职责拆分：分离环境工具与 agent-local memory 工具，配置拆成 `EnvConfig` / `AgentConfig`。
2. 定义 `RetroEnv` 协议与 `InProcessRetroEnv`。
3. 将 agent 对工具名/文本的硬编码改为读取结构化 metadata 与显式 `submit`。
4. 评测 driver 改为通过协议运行。
5. 待出现并行 rollout 或外部复用需求后，再实现 `HttpRetroEnvClient` / MCP server。


## 8. 实施状态

- 已完成第 1 步：环境工具（`scope="env"`）与 agent-local memory 工具（`scope="agent"`）分离；配置拆分为 `EnvConfig` / `AgentConfig`，由扁平的 `RetraceConfig` 统一校验。
- 已完成第 2 步：新增 `RetroEnv` 协议与 `InProcessRetroEnv`，共享 payload 解析位于 `agent/env/payloads.py`。
- 已完成第 3 步：`execute_tools_concurrent` 返回结构化 `status` / `metadata` / `termination_recommended`；agent 按 payload metadata 追踪 buyability、响应 `termination_recommended`，并提供显式 `submit()` 调用 `env.submit()`。旧 `"COMPLETE ROUTE FOUND"` 路径仍保留兼容。
- 已完成第 4 步：`core/evaluation.py` 的路线评分改走 `env.submit()`（旧 scorer 路径保留兼容回退）。
- 清理与接线：`build_agent()` 已将 `build_env()` 产出的 `EnvRuntime` 包装为 `InProcessRetroEnv` 挂到 agent（生产 `agent.submit()` 与 `_score_route_via_env` 均走协议）；移除了 agent 中按工具名/原始 JSON 回退追踪 buyability 的遗留分支、重复状态重置、`InProcessRetroEnv._decode` 转发层以及 `todo.py` 中错误的 `scope` 声明位置；补充了真实 `build_agent()` 路径的协议测试。
- 待办第 5 步：出现并行 rollout 或外部进程复用需求时，再实现 `HttpRetroEnvClient` / MCP server。
