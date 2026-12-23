# Agent RL Lab

这里收纳 Agent 强化学习项目、环境和评测实验。每个项目使用一个直接子目录，并在自己的目录里维护文档和运行配置。

| 项目 | 内容 |
|---|---|
| [Visual Web Agent RL](visual-web-agent-rl/README.md) | 筹备中。按 4 张 H20 规划，先用 BrowserGym 和 MiniWoB++ 跑通通用多轮训练。 |
| [Multimodal Terminal RL](multimodal-terminal-rl/README.md) | 筹备中。让 Agent 在终端查看图像、调用工具并提交可自动验收的文件。 |
| [QBRL](qbrl/README.md) | 已归档的 QuickBooks Online 沙盒项目，包含官方 CLI 配置和依赖清单。 |
| [Coding Agent RL](coding-agent-rl/CODE_AGENT_RL_PROJECT.md) | 多轮 Code Agent 后训练方案、任务难度调度器和模拟实验。 |
| [RetroEnv](retroenv/) | 逆合成 Agent RL 项目。上游源码检出位于 `retroenv/FineEnvs/09-retroenv`。 |

Web 项目从 [MiniWoB++ 环境验收](visual-web-agent-rl/README.md#第一阶段--跑通现成任务) 开始，依次完成浏览轨迹、冻结模型基线和在线 GRPO。

后续项目沿用小写、连字符分隔的目录名。
