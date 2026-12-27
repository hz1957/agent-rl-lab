# Visual Web Agent RL

先用 **BrowserGym + MiniWoB++** 跑通通用视觉 Web Agent 的多轮在线训练。按单机 Linux、**4 张 H20（假设每张 96 GB）**规划。第一项交付是可复跑的冻结基座与均匀采样 GRPO 对照，包括浏览轨迹、环境评分和训练日志。当前已用 Qwen3-VL-4B 验证顺序点击和输入文本的多轮交互。

## Agent、环境、Benchmark 和 Harness

| 概念 | 负责什么 | 本项目里的对应组件 |
|---|---|---|
| 模型 | 根据输入生成下一步动作 | Qwen3-VL-4B-Instruct |
| Agent | 管理历史和动作预算，把观察发给模型，解析并校验模型动作 | 我们实现的模型调用与动作循环 |
| 环境（env） | 重置任务，执行动作，返回观察、奖励和结束信号 | 一个 BrowserGym 封装的 MiniWoB++ 任务实例，底层由 Chromium 打开任务页 |
| Benchmark | 定义一组任务及其评分方式，用于比较 Agent | MiniWoB++ 提供任务页面、任务指令和评分逻辑。VisualWebArena 可用于后续外部评测 |
| Harness（运行框架） | 按配置运行 Agent 和任务，管理并发、超时、日志与结果汇总 | Web 侧可用 AgentLab 或薄运行脚本。Harbor 是常见的容器任务运行框架 |
| 训练框架 | 根据带奖励的轨迹更新模型 | 首选验证 verl 的多模态 Agent Loop 和 LoRA GRPO 路径 |

**BrowserGym 提供环境接口和 benchmark 适配，Agent 决定点哪里。** 例如，MiniWoB++ 的 `click-test` 页面给出点按钮的任务。BrowserGym 返回任务指令和截图，Agent 输出坐标，BrowserGym 通过 Playwright 执行点击，再读取任务页面的评分。用脚本直接发送正确坐标也可以验收同一个环境。[BrowserGym](https://github.com/ServiceNow/BrowserGym) · [MiniWoB++ 任务列表](https://miniwob.farama.org/environments/list/)

一个 benchmark 可以配套页面、评分器和环境代码。运行时还需要浏览器、服务或容器把某一道题实例化。MiniWoB++ 可以加载本地 HTML，VisualWebArena 需要部署对应站点。Harbor 的任务格式通常包含指令、环境配置和测试脚本。Harbor 启动该环境、运行指定 Agent，再收集验证器评分。BrowserGym 主要负责浏览器交互，Harbor 主要负责容器任务的执行与验证。两者都可支撑评测，接口层次不同。本项目的 MiniWoB++ 路线直接使用 BrowserGym。[VisualWebArena 接入说明](https://github.com/ServiceNow/BrowserGym/blob/main/browsergym/visualwebarena/README.md) · [Harbor 任务格式](https://docs.harborframework.com/tasks/overview)

## 第一阶段 · 跑通现成任务

先在 CPU 上运行 `browsergym/miniwob.click-test`。验收脚本从同一环境重置三次，依次点中按钮、点击空白直到步数上限、再次点中按钮，并检查截图和逐步奖励。脚本通过 DOM 读取按钮的中心坐标，再用 BrowserGym 的坐标动作执行点击。每局的首尾截图和 `report.json` 保存在 `.local/click-test/`。[验收脚本](scripts/smoke_click_test.py)

以下命令在 `visual-web-agent-rl` 目录执行。MiniWoB++ 页面固定到 BrowserGym 接入文档给出的提交。[BrowserGym MiniWoB++ 安装说明](https://github.com/ServiceNow/BrowserGym/blob/main/browsergym/miniwob/README.md)

### Windows PowerShell

```powershell
uv --cache-dir .local/uv-cache venv --python 3.11
uv --cache-dir .local/uv-cache pip install --python .venv/Scripts/python.exe browsergym-miniwob==0.14.3
$env:PLAYWRIGHT_BROWSERS_PATH = Join-Path (Get-Location).Path '.local\playwright'
.venv\Scripts\python.exe -m playwright install chromium

$miniwobCommit = '7fd85d71a4b60325c6585396ec4f48377d049838'
Invoke-WebRequest -UseBasicParsing "https://codeload.github.com/Farama-Foundation/miniwob-plusplus/zip/$miniwobCommit" -OutFile '.local/miniwob-source.zip'
Expand-Archive -LiteralPath '.local/miniwob-source.zip' -DestinationPath '.local'
.venv\Scripts\python.exe scripts\smoke_click_test.py --miniwob-dir ".local/MiniWoB-plusplus-$miniwobCommit"
```

### Linux

```bash
uv --cache-dir .local/uv-cache venv --python 3.11
uv --cache-dir .local/uv-cache pip install --python .venv/bin/python browsergym-miniwob==0.14.3
export PLAYWRIGHT_BROWSERS_PATH="$PWD/.local/playwright"
.venv/bin/python -m playwright install chromium

git clone https://github.com/Farama-Foundation/miniwob-plusplus.git .local/miniwob-plusplus
git -C .local/miniwob-plusplus checkout --detach 7fd85d71a4b60325c6585396ec4f48377d049838
.venv/bin/python scripts/smoke_click_test.py
```

已有 MiniWoB++ checkout 时，可用 `--miniwob-dir` 指向对应版本。Linux 服务器缺少 Chromium 系统依赖时，按 Playwright 文档准备。运行通过时，正确点击的 `reward=1` 且 `terminated=true`。点击空白每步 `reward=0`，第二步由 Gymnasium 的步数上限标记为 `truncated=true`。[Playwright 浏览器依赖](https://playwright.dev/python/docs/browsers#install-system-dependencies)

**首轮实测。** Windows、BrowserGym MiniWoB++ 0.14.3、Playwright 1.44.0、Chromium 125.0.6422.26。三局的奖励依次为 `[1]`、`[0, 0]`、`[1]`。页面视口为 332 × 214 CSS 像素，截图为 498 × 321 像素。BrowserGym 坐标动作使用截图像素。脚本将 DOM 返回的按钮中心换算为截图坐标，验证点击命中。后续若缩放图像后发给模型，须将模型坐标映射回原始截图。

| 顺序 | 第一批任务 | 验收 |
|---|---|---|
| 1 | `click-test` | 同一任务分别执行正确点击和空白点击，检查终止、步数截断和奖励。记录截图和动作。连续重置时状态隔离 |
| 2 | `click-shape`、`click-color` | 检查截图像素、视口和点击坐标一致。冻结模型能提交合法动作 |
| 3 | `click-button-sequence`、`enter-text` | 验证顺序点击，以及点击输入框、打字、提交 |
| 4 | `form-sequence` | 验证拖拽滑块、点选复选框和提交 |

Agent 支持坐标点击、输入文本、按键、滚动、拖拽和鼠标移动。模型输出经过解析和参数校验再交给 BrowserGym。对任务 ID、种子、步骤与单步超时做统一配置。用 BrowserGym 适配层返回的任务评分，同时记录底层奖励和终止原因。浏览器崩溃、页面加载失败等基础设施故障单独统计。执行到任务步数上限仍未完成计为失败。

### 单题模型验收

在运行中的本地 Ollama 服务上拉取 `qwen3-vl:4b-instruct`。下面的 PowerShell 命令沿用前面的 Windows 环境和 MiniWoB++ 路径。Ollama 使用其他端口时，给脚本传入 `--ollama-url`。Linux 上将 Python 路径换成 `.venv/bin/python`，使用默认的 MiniWoB++ checkout 路径时可以省略 `--miniwob-dir`。[Ollama 模型页](https://ollama.com/library/qwen3-vl:4b-instruct)

```powershell
ollama pull qwen3-vl:4b-instruct
$env:PLAYWRIGHT_BROWSERS_PATH = Join-Path (Get-Location).Path '.local\playwright'
$miniwobCommit = '7fd85d71a4b60325c6585396ec4f48377d049838'
.venv\Scripts\python.exe scripts\run_qwen_click_test.py --miniwob-dir ".local/MiniWoB-plusplus-$miniwobCommit"
```

脚本只把任务指令、动作输出格式和完整首帧发给模型。模型输出一个归一化坐标点，脚本校验后将其映射回截图像素，再执行一次 `env.step()`。脚本在 `.local/qwen-click-test/` 保存模型的原始输出、实际点击、环境奖励和截图。模型输出无法解析或超出范围时，日志保留原始输出，点击不会执行。可用 `--seed` 换题面布局，用 `--output-dir` 分开保存运行结果。[单题模型脚本](scripts/run_qwen_click_test.py)

**本机实测。** 在 RTX 3070 Laptop GPU 上通过 Ollama 运行 Qwen3-VL-4B-Instruct 官方 GGUF，语言权重为 Q4_K_M，视觉编码权重为 FP16。种子 0 下模型输出 `{"x": 216, "y": 790}`，映射为 `mouse_click(107, 253)`，BrowserGym 返回 `reward=1.0` 和 `terminated=true`。复用本机已导入的模型时，在上述脚本命令后加 `--ollama-url http://127.0.0.1:21434 --model qwen3-vl-local:4b-instruct`。[Qwen 官方 GGUF](https://modelscope.cn/models/Qwen/Qwen3-VL-4B-Instruct-GGUF)

### 多轮 Agent loop

每轮把原始任务指令、当前截图、动作历史和输入框焦点状态发给模型。六种工具共用一份 JSON Schema，模型每轮自己选一个。下一轮使用 `env.step()` 返回的新截图。[工具定义](scripts/miniwob_actions.py) · [多轮脚本](scripts/run_qwen_agent_loop.py)

| 工具 | 模型输出 | Python 执行 |
|---|---|---|
| `click` | `action`、模型预测的 `target` 和归一化坐标 `x, y` | 把坐标换算为截图像素，再调用 `mouse_click` |
| `type` | `action` 和要输入的 `text` | 检查是否有可编辑字段获得焦点，再调用 `keyboard_type` |
| `press` | `action` 和 `key` | 校验后调用 `keyboard_press`，支持 Tab、Enter、方向键等 |
| `scroll` | `action`、归一化滚动位置 `x, y` 和有符号的截图像素增量 `dx, dy` | 调用 `scroll_at` |
| `drag` | `action`、归一化起点 `from_x, from_y` 和终点 `to_x, to_y` | 把两个点换算为截图像素，再调用 `mouse_drag_and_drop` |
| `move` | `action` 和归一化坐标 `x, y` | 调用 `mouse_move`，用于悬停等操作 |

焦点状态取自浏览器，只告诉模型 `type` 当前能否执行。没有焦点时，脚本会记录被拒绝的打字请求，模型可在下一轮根据报错和截图重新选择动作。

复用上述本机 Ollama 服务时，在项目目录运行。

```powershell
$env:PLAYWRIGHT_BROWSERS_PATH = Join-Path (Get-Location).Path '.local\playwright'
$miniwobCommit = '7fd85d71a4b60325c6585396ec4f48377d049838'
.venv\Scripts\python.exe scripts\run_qwen_agent_loop.py `
    --miniwob-dir ".local/MiniWoB-plusplus-$miniwobCommit" `
    --model qwen3-vl-local:4b-instruct --ollama-url http://127.0.0.1:21434 `
    --task enter-text --seed 0 --max-steps 6 --output-dir .local/qwen-enter-text-final-seed0
```

每轮保存模型输入的截图、模型原始输出、实际点击、奖励和执行后的截图。Python 在任务结束、环境截断或达到步数上限时停止。非法坐标和调用错误单独记录。奖励用于评测，由 Python 记录。

用 `enter-text` 验证模型能自行选择点击输入框、输入文字、点击提交。也可以用同一工具集跑 `click-button-sequence`，验证模型能连续两次选择点击。切换任务或种子时，可用 `--output-dir` 分开保存结果。

最初的点击和打字工具集已在本机 Qwen3-VL-4B 上验证。扩展后的工具集用实际浏览器操作单独验收。按 Tab 使输入框获得焦点，滚轮改变选择列表的滚动位置，拖动小方块到大方块内并提交可获得奖励，移动鼠标可打开子菜单。六道代表题的模型试跑保存在 `.local/miniwob-tools-pilot/`。

试跑中，`drag-box` 的模型轨迹首步已把小方块放进目标，之后重复拖拽且没有提交，属于模型决策失败。单独复验 `click-scroll-list` 的种子 0 时，普通点击会取消上一项选择，按住 Ctrl 再点击可保留两项并获得奖励。当前工具还缺少这种组合点击，属于已确认的工具缺口。

## 第二阶段 · 冻结模型基线

### 本机三题评测

先在同一个冻结模型上跑 `click-test`、`click-button-sequence` 和 `enter-text`，每题种子为 0–9。每局重新启动环境，使用同一套工具、提示词模板和解码配置。默认最多决策 6 次，整局时间预算为 120 秒。[批量评测入口](scripts/run_miniwob_baseline.py)

```powershell
$env:PLAYWRIGHT_BROWSERS_PATH = Join-Path (Get-Location).Path '.local\playwright'
$miniwobCommit = '7fd85d71a4b60325c6585396ec4f48377d049838'
.venv\Scripts\python.exe scripts\run_miniwob_baseline.py `
    --miniwob-dir ".local/MiniWoB-plusplus-$miniwobCommit" `
    --model qwen3-vl-local:4b-instruct --ollama-url http://127.0.0.1:21434
```

脚本每局启动一个独立进程。超时会结束该进程，记录 `episode_timeout` 后继续评测。默认结果保存到新的 `.local/baseline-<时间戳>/`，也可用 `--output-dir` 指定新目录。每局有截图、原始模型输出、执行动作和日志，汇总写到 `summary.md` 和 `summary.json`。

成功率以可评分的局数为分母。任务未完成、得分为 0 或模型输出无法解析，都算任务失败。模型服务异常、环境执行错误和整局超时单独计数。表中的平均耗时基于可评分的局。模型时间包括请求等待，环境时间包括重置、查询焦点状态和执行 `env.step()`，整局时间另计进程启动、文件保存和收尾。

本机首次跑完 30 局，28 局通过、1 局任务失败、1 局推理异常。可评分的 29 局中，单击题为 10/10，顺序点击为 9/10，文本输入为 9/9。推理异常由本机 Ollama 的 CUDA 显存不足引起，使用同样设置单独复跑后通过。首轮和复跑结果分别保存在 `.local/miniwob-baseline-3x10/` 与 `.local/miniwob-baseline-retry-enter-text-seed1/`。

### 全量单种子评测

批量脚本从 BrowserGym 的注册表发现任务，并检查对应 HTML 是否存在。当前版本注册了 125 种任务模板。`--list-tasks` 可查看任务清单。`--tasks all --seeds 0` 运行全部注册任务，每种跑一局。脚本在每局结束后更新汇总文件，并在 `summary.json` 记录各工具的实际调用次数。

```powershell
$env:PLAYWRIGHT_BROWSERS_PATH = Join-Path (Get-Location).Path '.local\playwright'
$miniwobCommit = '7fd85d71a4b60325c6585396ec4f48377d049838'
.venv\Scripts\python.exe scripts\run_miniwob_baseline.py `
    --miniwob-dir ".local/MiniWoB-plusplus-$miniwobCommit" `
    --model qwen3-vl-local:4b-instruct --ollama-url http://127.0.0.1:21434 `
    --tasks all --seeds 0 --max-steps 8 --episode-timeout 120 `
    --output-dir .local/miniwob-all-seed0
```

全量评测衡量当前六种工具下的端到端表现。模型选错目标、达到步数上限、评分失败和运行故障可以从轨迹区分。缺少哪种操作需要对照题面和页面行为确认，单凭 `reward=0` 无法判定工具缺口。

### 在 H20 上扩大评测

| 项目 | 起始配置 |
|---|---|
| 推理 | 单张 H20 加载 Qwen3-VL-4B-Instruct，优先验证 vLLM。并发从 4 个浏览器会话开始，测 4 与 8 的吞吐差异 |
| 观察 | 固定视口。每轮加入当前截图，先用 8 步以内的任务，限制图像像素与输出长度 |
| 题池 | 从约 8–12 个任务模板开始。训练与开发种子独立，另留若干未训练模板用于测试迁移 |
| 指标 | 按任务报告成功率、合法动作率、完成步数、生成与视觉 token、单轨迹耗时和环境故障率 |

先在相同模型与动作接口下比较完整截图和遮住关键区域的截图，判断模型是否从图像得到有效信息。采用同题、同种子的配对比较。若出现大量格式错误，先修动作接口，必要时用训练题的少量参考轨迹做 SFT；后续两组训练从同一个起点开始。[Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)

## 第三阶段 · 跑通在线 GRPO

1. **单题更新。** 在能产生成功和失败的训练题上，从相同初态独立采样 4 条轨迹，使用任务结束时的二值奖励。检查图像顺序、预处理、实际采样 token 和训练输入。工具观察与图像作为上下文，策略损失覆盖模型生成的动作 token。
2. **验证权重更新。** 检查至少一组有奖励差异的 rollout 能更新 LoRA 参数。更新后确认下一轮采样加载了新权重。保存初始配置、更新前后检查点和一组可回放轨迹。
3. **扩大到独立题池。** 从冻结视觉编码器、BF16、LoRA rank 16 和组大小 4 起步，先跑均匀采样。记录每卡峰值显存、GPU 利用率、浏览器耗时、生成吞吐和有奖励差异的采样组占比，再决定增加并发或尝试 8B。
4. **用相同条件复评。** 比较冻结基座与训练模型在留出种子和留出模板上的成功率、成本及失败类型。等真实训练闭环稳定以后，再复用已有 Thompson 调度器，与均匀采样做同起点、等生成 token 预算对照。[调度器实现](../coding-agent-rl/benchmarks/qbrl/scheduler.py)

训练先验证 **4 卡分时复用**，在同一节点轮流采样与更新。若所选后端的多轮图像或 LoRA 权重同步在此配置下无法通过验收，再测 **2 卡 rollout、2 卡训练**。进集群后用 `nvidia-smi` 和一次短跑核对每卡显存、互联与实际吞吐。上述数值是初始试验配置，具体的框架版本、后端和最大上下文以实测为准。OpenWebRL 可参考多轮视觉采样，其公开 4B 示例按 8 张 B200 配置。[verl 多轮 rollouts](https://github.com/verl-project/verl/blob/main/docs/sglang_multiturn/multiturn.rst) · [OpenWebRL 参考脚本](https://github.com/OpenWebRL/OpenWebRL/blob/main/scripts/run_browser_Qwen3VL_4B_Instruct.sh)

## 通用训练完成之后

- **通用外部评测。** 部署 VisualWebArena 的站点，先在少量任务上验收重置与评分，再用冻结配置做外部评测。[VisualWebArena](https://github.com/web-arena-x/visualwebarena)
- **自建视觉对照。** [背包交换图片样题](benchmarks/README.md) 留作后续诊断，用于测页面视觉证据改变后 Agent 是否相应改变动作。
- **电池材料评测。** 通用闭环跑通后，再从电解液添加剂证据检索或电极循环曲线取证中选一个业务场景。用有来源的图、表和原始数据核验实验组、测试条件、读数和引用。材料任务定义与标注等到选定场景后启动。
