# ReTRACE 外部资产清单

下载日期：2026-12-23。所有压缩包均已通过 `unzip -t` / `gzip -t` 校验，RXNGraphormer 压缩包另与 Figshare 公布的 MD5 一致。ChemBART 按要求跳过。

| 资产 | 路径 | 大小 (bytes) | 来源 |
|---|---|---:|---|
| GraphFP USPTO-Full checkpoint | `graphfp/saved_graph_rollout_state_1_DMPNNFP_init_lr_0.001_batch_size_1024_fp_lindim_512_graph_lindim_512_use_gru_False_massage_depth_3.ckpt` | 1,375,504,958 | HuggingFace `xiaoruiwang/ChemEnzyRetroPlanner_metadata/graph_retrosyn_metadata.zip` |
| Reaction Rater 模型 | `reaction_rater/filter_model_20250604_232451_state.pt` | 16,787,816 | HuggingFace `xiaoruiwang/ChemEnzyRetroPlanner_metadata/rxn_filter_metadata.zip` |
| BioNav building blocks | `stocks/bionav_all_building_block.csv`（符号链接 `bionav.csv`） | 3,037,589 | HuggingFace `xiaoruiwang/ChemEnzyRetroPlanner_metadata/building_block_dataset.zip` |
| ZINC building blocks | `stocks/zinc_stock_2021_10_3_canonical_smiles_total_10312151_add_8546.csv`（符号链接 `zinc.csv`） | 524,193,229 | 同上 |
| Pistachio Ringbreaker 模型 | `pistachio_ringbreaker/pistachio_ringbreaker.mar` | 130,936,578 | ASKCOS Dropbox 公共镜像（`template_relevance/scripts/download_trained_models.sh`） |
| Pistachio Ringbreaker 模板 | `pistachio_ringbreaker/retro.templates.pistachio_ringbreaker.json.gz` | 2,443,672 | ASKCOS Dropbox 公共镜像（`askcos2_core/scripts/download_data.sh`） |
| RXNGraphormer USPTO-Full 权重 | `rxngraphormer/USPTO_full/model/valid_checkpoint.pt`（配置 `rxngraphormer/USPTO_full/parameters.json`） | 219,551,892 | Figshare article 28356077, file 53995949 (`USPTO_full_model.zip`, MD5 `a00bb7e0d5aea3a809953b955acd9b57`) |
| RXNGraphormer USPTO-Full 数据集/词表 | `rxngraphormer/dataset/USPTO_full_dataset.zip`（已解压至 `rxngraphormer/dataset/USPTO_full/`，含 `vocab_smiles.txt`） | 28,330,590 | Figshare article 28356077 (`USPTO_full_dataset.zip`, MD5 `05fcb4d888841b12736271174f2c9c2b`) |

本地 RxNGraphormer HTTP 服务由 `agent/services/rxngraphormer_service.py` 提供，权重、配置和词表均取自上述资产。

## SHA256

```
9ef292b6d725076816329e359287c6ef55e70d12e5f246cebd577ba8ea108676  graphfp/saved_graph_rollout_state_1_DMPNNFP_init_lr_0.001_batch_size_1024_fp_lindim_512_graph_lindim_512_use_gru_False_massage_depth_3.ckpt
e57267576898f574adfb9c2dd4b8b37b3b5b09e01c47b5b78dac6129a8e2b3b4  reaction_rater/filter_model_20250604_232451_state.pt
ab16378092e9208ba74322ed750761deabe14c11e9f47b1bbd162bcc9f9daf97  stocks/bionav_all_building_block.csv
3bd4ed65bde4f0bac839cb146977d5601a198ef99c04c09170e07f53ebbc1cdb  stocks/zinc_stock_2021_10_3_canonical_smiles_total_10312151_add_8546.csv
f9235d0a2df9730d8d119df01252d4f5f360bd999926112f6a37fbaa96e023ab  pistachio_ringbreaker/pistachio_ringbreaker.mar
b4e9ce8912b1c9ed98365740cc593236f2ab90b3e7446719b9a5b5e08ae65982  pistachio_ringbreaker/retro.templates.pistachio_ringbreaker.json.gz
fb99e4477ad30d3c20fe3e963e752f78f17ae2760d7065bfd8ea897fd6012fe2  rxngraphormer/USPTO_full/model/valid_checkpoint.pt
029bdb677d4d6e0339b1acf8600fa9b2b03877d9a4452d5f6cd3fbcd90b03d30  rxngraphormer/USPTO_full/parameters.json
```
