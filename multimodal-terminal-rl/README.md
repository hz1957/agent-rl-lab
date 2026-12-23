# Multimodal Terminal RL

让 Agent 在终端中查看图像、运行命令、检查输出并提交文件。第一项研究问题是，**在相同的操作预算下，允许模型按需查看图像，能否提高最终文件的正确率？**

当前处于设计阶段。第一道题是 [从四格图片中裁出指定画面](benchmarks/README.md)。任务素材、容器、评分器和模型接入仍待实现。

## 从第一条轨迹开始

1. **手工完成样题。** 在本地生成一张四格 PNG，用 Python 和 Pillow 裁切目标区域。先确认正确文件、错误区域、尺寸偏差和空文件能被稳定区分。
2. **封装成 Harbor 任务。** 固定运行镜像和初始文件，每次从干净容器开始。在容器外保留原图、答案和评分代码。用参考解和空操作检验评分。
3. **接入冻结模型。** 提供 `shell(command)`、`view_image(path)` 和 `finish()`。确认发给模型的消息确实包含图像，保存一条从看图、执行命令到提交的完整回放。
4. **做输入对照。** 从相同初态运行下表中的三种配置。先检查具体错误和调用成本，再扩大任务集。

| 组别 | 观察方式 | 需要记录的行为 |
|---|---|---|
| 终端文本 | 读取命令输出，可用 Python 分析像素 | 使用哪些程序获取视觉信息 |
| 首轮给图 | 在终端文本基础上，第一轮附原始图片 | 是否能一次定位并正确裁切 |
| 按需看图 | 允许调用 `view_image` 查看输入和中间产物 | 何时看图、是否检查输出、能否纠错 |

三组共用模型、命令行工具、初始文件、最大动作数和超时设置。主动看图计一次动作。首轮附图单独计入图像成本。报告最终成功率、正确选区率、命令次数、图像输入量、生成 token 和总耗时。程序读取像素也是有效策略，分析时标明证据来源。

## 本地准备

先在 PowerShell 检查本机。第一条命令检查 Python 环境管理工具，第二条命令检查 Docker 客户端能否连接引擎。

```powershell
uv --version
docker version
```

手工裁图只需要 Pillow。下面的命令可在项目目录创建独立 Python 环境并验证裁切坐标。预期输出为 `(256, 256)`。

```powershell
uv venv --python 3.11
uv pip install pillow
.\.venv\Scripts\python.exe -c "from PIL import Image; im = Image.new('RGB', (512, 512)); print(im.crop((256, 0, 512, 256)).size)"
```

## 任务落地位置

第一题计划按 Harbor 的单容器任务格式实现。下列文件在实现时创建，Agent 只获得任务说明和执行环境中的输入。

```text
benchmarks/crop-panel/
├── instruction.md       给 Agent 的指令
├── task.toml            资源与超时设置
├── environment/
│   └── Dockerfile       安装 Python、Pillow，放置输入图
├── solution/
│   └── solve.sh         评分器验收用的参考解
└── tests/
    ├── test.sh          运行检查，写入 /logs/verifier/reward.txt
    └── verify.py        从独立参考图计算期望结果
```

将每次任务的图像观察和命令输出记入轨迹。后续接入 RL 时，只对模型生成的动作计算策略损失。沿用 [Coding Agent RL 的轨迹验收方案](../coding-agent-rl/CODE_AGENT_RL_PROJECT.md)，额外核对图像顺序、分辨率和对应的消息位置。

## 扩展顺序

先增加图片布局和目标关系的变体，再引入需要比较多张图或检查处理结果的任务。按素材来源和任务模板划分数据集，同一底图的不同排列归到同一集合。出现稳定、可复现的模型失误后，再比较均匀采样和按任务难度调度的 GRPO。

后续可以用多媒体文件任务检验迁移能力。终端界面截图与键鼠交互另有独立基准，第一版聚焦文件操作。[Harbor 任务格式](https://docs.harborframework.com/tasks/overview) · [MMTB](https://mm-tbench.github.io/multimedia-terminal-bench/) · [TerminalWorld Multimodal](https://arxiv.org/abs/2612.00173)
