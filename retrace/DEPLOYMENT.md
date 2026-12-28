# ReTRACE 服务复现指南

这份指南记录 2026-12-24 在 `retrace/agent` 使用的服务组合，对应代码提交 `46fd80f`。准备一台能访问所选 API 的 Linux 主机和一个已授权的 LLM 网关。复现 GPU 部署需要支持 CUDA 12.1 的 NVIDIA 驱动。ReTRACE 主程序使用 Python 3.11 或以上，RxNGraphormer 单独使用 Python 3.10。

## 服务与数据

| 组件 | 本次使用的服务或数据 | 配置入口 |
| --- | --- | --- |
| LLM 协调器、路线复审、可行性评审 | OpenAI 兼容网关，三个客户端均使用 `qwen3.8-max-0902` | `llm`、`postprocess`、`verifier.feasibility.judge`，凭据 `LLM_API_KEY` |
| GraphFP（USPTO-Full） | ChemEnzyRetroPlanner 单步远程 API | `neural_retro.retroplanner_http_url` |
| Pistachio Ringbreaker | 同一个单步远程 API，模板检索另读本地 `json.gz` | `neural_retro.pistachio_ringbreaker_url` 可单独指定，`templates.dataset_dir` 指向模板根目录 |
| RxNGraphormer（USPTO-Full） | 本地 `127.0.0.1:8030`，读取权重、参数和词表 | `neural_retro.rxngraphormer_url` |
| Reaction Rater | ChemEnzyRetroPlanner 远程 API，供 `score_route` 的可行性维度使用 | `verifier.feasibility.rater.http_url` |
| Condition Predictor | ChemEnzyRetroPlanner 远程 API，供 `score_route` 的绿色维度使用 | `verifier.greenness.condition_http_url` |
| 库存与先例 | 本地 BioNav、ZINC CSV 和 USPTO train 路线索引 | `stocks`、`precedent_recall.db_root` |

本次启用了 `graph_retrosyn`、`pistachio_ringbreaker`、`rxngraphormer`，未启用 ChemBART。GraphFP 权重、Reaction Rater 权重和 Ringbreaker `.mar` 已下载备用。复现这套接法只需要本地的 RxNGraphormer 权重、Ringbreaker 模板、两个库存表及先例索引。若要自行托管远程服务，按上游的部署说明启动服务，再把下文 YAML 的完整 POST URL 换成自己的地址。[ChemEnzyRetroPlanner 部署说明](https://github.com/wangxr0526/ChemEnzyRetroPlanner) · [API 文档](https://cadd.iddd.group/retroplanner/help)

## 1. 准备环境与资产

安装 `uv` 并克隆本仓库。从仓库根目录进入 `retrace/agent`，后续命令均从这里执行。

```bash
cd retrace/agent
uv sync --locked
cp -n ../deployment.example.yaml deployment.local.yaml
mkdir -p ../assets/rxngraphormer/dataset ../assets/stocks \
  ../assets/pistachio_ringbreaker precedent-db/_downloads/extracted/dataset
```

下载以下文件。资产大小、来源和校验值统一见 [资产清单](assets/MANIFEST.md)。

- `USPTO_full_model.zip` 和 `USPTO_full_dataset.zip`。[RxNGraphormer 的 Figshare 发布页](https://springernature.figshare.com/articles/dataset/Preprocessed_datasets_and_model_weights_for_RXNGraphormer/28356077) · [模型 ZIP 直链](https://ndownloader.figshare.com/files/53995949)
- `building_block_dataset.zip`。[ChemEnzyRetroPlanner 资产库](https://huggingface.co/xiaoruiwang/ChemEnzyRetroPlanner_metadata/tree/main)
- `retro.templates.pistachio_ringbreaker.json.gz`。取 `download_data.sh` 中对应模板的下载链接，保留 `.gz` 文件。[ASKCOS 下载脚本](https://gitlab.com/mlpds_mit/askcosv2/askcos2_core/-/blob/main/scripts/download_data.sh)
- `routes_train.pkl`。使用索引脚本开头的 Retro* / LLM-Syn-Planner 数据来源，从 `dataset.zip` 提取 `dataset/routes_train.pkl`。[索引脚本与输入说明](agent/scripts/build_precedent_index.py)

将下载的文件分别保存到下方 `unzip` 命令使用的位置，模板文件放到 `../assets/pistachio_ringbreaker/`。RxNGraphormer 的 `USPTO_full_dataset.zip` 只需解压词表。

```bash
unzip -n ../assets/rxngraphormer/USPTO_full_model.zip -d ../assets/rxngraphormer
unzip -n ../assets/rxngraphormer/dataset/USPTO_full_dataset.zip \
  USPTO_full/vocab_smiles.txt -d ../assets/rxngraphormer/dataset
unzip -jn ../assets/stocks/building_block_dataset.zip \
  '*/bionav_all_building_block.csv' \
  '*/zinc_stock_2021_10_3_canonical_smiles_total_10312151_add_8546.csv' \
  -d ../assets/stocks
test -e ../assets/bionav.csv || ln -s stocks/bionav_all_building_block.csv ../assets/bionav.csv
test -e ../assets/zinc.csv || ln -s \
  stocks/zinc_stock_2021_10_3_canonical_smiles_total_10312151_add_8546.csv ../assets/zinc.csv
```

将 `routes_train.pkl` 放入 `precedent-db/_downloads/extracted/dataset/`，再生成先例索引。评估时只用 train split 建索引，避免检索到 val 或 test 的参考路线。

```bash
USPTO_ROUTES_PKL="$PWD/precedent-db/_downloads/extracted/dataset/routes_train.pkl" \
  uv run --locked python scripts/build_precedent_index.py \
  --source uspto --out-dir precedent-db
```

输出包含 `routes.jsonl`、`target_fps.npy`、`source_masks.npz`、`target_index.json`。本次部署的索引有 299,201 条路线。

## 2. 启动本地 RxNGraphormer

以下是本机使用的主要依赖版本。PyG 扩展 wheel 对应 PyTorch 2.2 和 CUDA 12.1。[PyG wheel 列表](https://data.pyg.org/whl/torch-2.2.0+cu121.html)

```bash
uv venv --python 3.10 .venv-rxngraphormer
uv pip install --python .venv-rxngraphormer/bin/python \
  'torch==2.2.1' 'torch-geometric==2.6.1' 'OpenNMT-py==1.2.0' \
  'numpy==1.26.4' 'rdkit==2024.3.2' 'pandas==2.3.3' \
  'scikit-learn==1.7.2' 'python-box==7.3.2' 'tqdm==4.70.2'
uv pip install --python .venv-rxngraphormer/bin/python \
  --find-links 'https://data.pyg.org/whl/torch-2.2.0+cu121.html' \
  'torch-scatter==2.1.2+pt22cu121' 'torch-sparse==0.6.18+pt22cu121'

.venv-rxngraphormer/bin/python services/rxngraphormer_service.py \
  --host 127.0.0.1 --port 8030 --device cuda:0
```

服务默认读取 `../assets/rxngraphormer/USPTO_full/parameters.json`、同目录下的 `model/valid_checkpoint.pt` 和 `../assets/rxngraphormer/dataset/USPTO_full/vocab_smiles.txt`。文件放在其他位置时可传 `--config`、`--checkpoint` 和 `--vocab`。没有 GPU 时可以用 `--device cpu` 做功能验证。服务默认端口是 `8010`，上面的命令显式使用 `8030`，与下文 YAML 一致。

`127.0.0.1:8030` 只适合同机 worker。跨机时可在 worker 上运行 `ssh -N -L 127.0.0.1:8030:127.0.0.1:8030 user@model-host`，继续使用同一个 URL。服务没有内置鉴权，应保持回环绑定或通过受限的内网入口访问。

## 3. 配置 ReTRACE

将 `deployment.local.yaml` 改为以下内容，把 `llm.base_url` 换成已授权网关的 API base。路线复审和可行性评审在各自 `base_url` 留空时共用主网关。网关使用不同的 served model ID 时，同步修改三个 `model` 字段。将密钥注入 `LLM_API_KEY`，或从 `.env.example` 复制出 `retrace/agent/.env`。程序会自动读取 `retrace/agent/.env`，与启动时的工作目录无关；已导出的环境变量优先于 `.env`。YAML 中的相对路径以 `retrace/agent` 为基准。

```yaml
llm:
  base_url: https://gateway.example.com/v1
  model: qwen3.8-max-0902
  max_tokens: 65536
  fallback:
    enabled: false
postprocess:
  model: qwen3.8-max-0902
neural_retro:
  enabled: true
  engines: [graph_retrosyn, pistachio_ringbreaker, rxngraphormer]
  retroplanner_http_url: https://cadd.iddd.group/retroplanner/api/single_step
  rxngraphormer_url: http://127.0.0.1:8030/single_step
stocks:
  BioNav-stock: ../assets/bionav.csv
  Zinc_Fix-stock: ../assets/zinc.csv
templates:
  dataset_dir: ../assets
precedent_recall:
  enabled: true
  db_root: precedent-db
verifier:
  feasibility:
    judge:
      model: qwen3.8-max-0902
    rater:
      http_url: https://cadd.iddd.group/retroplanner/api/reaction_rater
  cost:
    enamine_index: null
    buyability_db: null
    legacy_csvs: null
    chemprice:
      enabled: true
  greenness:
    condition_http_url: https://cadd.iddd.group/retroplanner/api/condition_predictor
    condition_timeout_s: 60.0
    condition_retries: 2
    condition_model_dir: null
```

本次配置保留了默认的 `chemprice.enabled: true`。缺少定价客户端或供应商凭据时，叶子采购评分先查本地采购数据，查不到再用 RDKit 启发式估价。若要只按可购性给叶子打 0/1 分，设 `verifier.cost.chemprice.enabled: false`。若要查询供应商报价，配置 `verifier.cost.chemprice.verifier_repo` 和 MolPort 或 ChemSpace 凭据。`stocks` 中的本地库存 CSV 同时供 `check_buyability` 和 `score_route` 的成本维度使用；如需改用其他目录或文件，可显式设置 `verifier.cost.legacy_csvs`，其优先级高于 `stocks`。

部署前检查已有环境变量。`RETROPLANNER_HTTP_URLS` 和 `RETROPLANNER_HTTP_URL` 会覆盖共享单步地址，`RINGBREAKER_API_URL` 和大小写敏感的 `RXNGraphormer_URL` 会覆盖各自的单步地址。`REACTION_RATER_URL`、`CONDITION_PREDICTOR_URL`、`RETRO_TEMPLATE_DATASET_DIR` 同样优先于 YAML。只在本地保留 `deployment.local.yaml`、`.env` 和下载的资产；`.env.example` 列出了可用的凭据、路径和服务变量。

## 4. 验证与排障

先检查配置，再在另一个终端验证本地服务。`check-config` 默认离线校验合并后的配置，包括主模型 ID、启用的引擎及其运行模式、所用端点的 URL，不接触任何服务。加 `--online` 会进一步检查 LLM 与备用路由凭据是否已配置、本地资产是否齐备（`stocks`、模板、先例索引、采购数据），以及各服务端点的 `/health` 是否可达；`--timeout` 可调整单次探测超时（默认 5 秒）。在线检查不会输出密钥内容，有失败项时退出码为 1，404/405 等无法确认健康接口的端点记为警告。`/health` 应返回 `ready: true`，阿司匹林单步请求应返回 `status: success` 和非空的 `one_step_results.reactants`。

```bash
uv run --locked python main.py check-config --config deployment.local.yaml
uv run --locked python main.py check-config --config deployment.local.yaml --online
curl -fsS --max-time 10 http://127.0.0.1:8030/health
curl -fsS --max-time 60 http://127.0.0.1:8030/single_step \
  -H 'Content-Type: application/json' \
  --data '{"smiles":"CC(=O)Oc1ccccc1C(=O)O","savedOptions":{"topk":3,"oneStepModel":["RxNGormer (USPTO-Full)"]}}'
```

用同一个单步请求验证远程 API。GraphFP 服务支持的模型名随部署而异，ReTRACE 客户端会依次尝试 `DMPNNFP (USPTO-Full)` 和 `GraphFP (USPTO-Full)`。Ringbreaker 使用 `Pistachio Ringbreaker`，对部分分子会返回空候选。Reaction Rater 和 Condition Predictor 均使用 `{"reaction":"..."}` 请求，分别检查 `results.confidence` 和 `results.conditions`。[请求和响应示例](agent/docs/api_guide.md)

最后跑一条完整任务，查看 trace 中的工具调用和服务响应。单条任务只会调用规划时选中的工具，所以各端点仍需单独验证。

```bash
uv run --locked python main.py run 'CC(=O)Oc1ccccc1C(=O)O' \
  --config deployment.local.yaml --trace
```

| 现象 | 检查项 |
| --- | --- |
| `/health` 无响应 | 查看服务启动输出，确认 CUDA 设备、PyG 扩展版本、端口和三个模型文件。 |
| `check-config` 成功，运行时报 LLM 401 或模型不存在 | 检查 `LLM_API_KEY`、网关 API base、三个模型 ID 和调用权限。 |
| 模板为空或没有 `PistachioRingbreaker` 来源 | 检查 `templates.dataset_dir` 和其下的 `pistachio_ringbreaker/retro.templates.pistachio_ringbreaker.json.gz`。 |
| `check_buyability` 能查到，`score_route` 成本维度仍显示未查到 | 确认 `stocks` 指向的 CSV 存在且非空；未设置 `verifier.cost.legacy_csvs` 时，成本维度会自动使用 `stocks` 中的文件。若显式设置了 `legacy_csvs`，检查该路径是否包含所需库存。molbloom 缺少缓存时会告警并跳过。 |
| `condition prediction unavailable` 或绿色评分降级 | 检查条件预测 URL 和返回格式。配置 HTTP 地址时，失败的步骤会记为 0 分。CHEM21 溶剂表缺失也会单独标记降级。 |

复现实验时记录 Git 提交、LLM 模型 ID、远程服务版本（如可获得）、本地权重和库存版本、先例索引的输入 split，以及实际跳过或降级的工具。远程接口可用性与模型版本由提供方管理。
