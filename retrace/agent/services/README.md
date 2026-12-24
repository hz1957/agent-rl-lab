# `services/`

Runtime services the loop uses; none of them talks to the model directly.

| File | Contents |
|---|---|
| `concurrent_tools.py` | parallel tool execution with per-tool timeouts |
| `compaction.py`, `autocompact.py` | context compaction (auto and micro thresholds) |
| `result_store.py` | persistent store for tool results referenced by id |
| `transcript.py` | event-level transcript writer (what the metric code reads) |
| `streaming.py` | streaming responses and auth headers |
| `anthropic_stream.py` | messages-protocol streaming adapter |
| `llm_models.py` | per-model request/response quirks |
| `config_schema.py`, `config_models.py` | schema validation for config overlays (the evaluation harness also validates the lean `agent` options here) |
| `precedent_db.py` | precedent route database behind `recall_similar_routes` |
| `reaction_ordering_review.py` | reaction-ordering review helper |
| `rxngraphormer_service.py` | local HTTP service exposing the downloaded RxNGormer USPTO-Full checkpoint as a ReTRACE `/single_step` endpoint |
| `rxngraphormer_vendor/` | vendored MIT-licensed RxNGraphormer/PyG model code used by the local service (upstream snapshot, no `/tmp` runtime dependency) |

## RxNGraphormer local service

Use the dedicated runtime environment (`.venv-rxngraphormer`, Python 3.10 + CUDA PyTorch 2.2.1) from `retrace/agent`:

```bash
.venv-rxngraphormer/bin/python services/rxngraphormer_service.py \
  --host 127.0.0.1 --port 8030 --device cuda:0
```

The service reads `assets/rxngraphormer/USPTO_full/parameters.json`, `assets/rxngraphormer/USPTO_full/model/valid_checkpoint.pt`, and `assets/rxngraphormer/dataset/USPTO_full/vocab_smiles.txt` by default. Check readiness with `curl http://127.0.0.1:8030/health`, then select `rxngraphormer` in `neural_retro.engines` and point `neural_retro.rxngraphormer_url` at `http://127.0.0.1:8030/single_step`. The endpoint accepts the same `{"smiles": ..., "savedOptions": {"topk": N, "oneStepModel": ["RxNGormer (USPTO-Full)"]}}` payload as the public ReTRACE single-step service.
