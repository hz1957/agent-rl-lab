# RetroEnv

上游源码在 [FineEnvs/09-retroenv](FineEnvs/09-retroenv/)。本目录的 [retroenv_smiles.py](retroenv_smiles.py) 可以把自定义目标 SMILES 交给模型，沿用 RetroEnv 的工具和评分器。

## 运行一个自定义目标

在仓库根目录运行下面的命令。初次使用时先同步依赖并下载数据。

```powershell
Push-Location retroenv/FineEnvs/09-retroenv
try {
    uv sync --locked --extra eval
    if ($LASTEXITCODE -eq 0) {
        .\.venv\Scripts\hf.exe download LiteFold/RetroEnv-Curated --repo-type dataset --local-dir data/release/RetroEnv-Curated
    }
} finally {
    Pop-Location
}
```

设置 `OPENAI_API_KEY`，把 SMILES 和模型 ID 替换成你要测试的值。

```powershell
.\retroenv\FineEnvs\09-retroenv\.venv\Scripts\python.exe .\retroenv\retroenv_smiles.py --smiles 'CCOC(C)=O' --model '你的模型ID' --output retroenv/FineEnvs/09-retroenv/runs/custom-smiles.json
```

使用 OpenAI 兼容的模型服务时，加上 `--endpoint` 并填写该服务的模型 ID。如果服务需要密钥，通过 `--api-key-env` 指定保存密钥的环境变量名。

结果里的 `valid` 表示路线是否通过，`submission` 是路线树，`transcript` 是工具调用记录。Explorer 可以搜索已有题目，然后通过 **Try it** 手动调用工具。自定义目标的模型运行入口是上面的脚本。
