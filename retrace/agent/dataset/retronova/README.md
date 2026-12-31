# RetroNova benchmark adapter (ReTRACE own-tools mode)

Runs the ReTRACE agent on the RetroNova `v1.3` single-step benchmark
(`tier0b_reactions` 233 + `tier1_reactions` 96 + `tier2_gold` 72 = 401
questions) with ReTRACE's own tools and knowledge sources, then converts the
agent's final answer into RetroNova's `ranked-precursors-v2` route trees and
scores it with RetroEnv's `eval.run_benchmarks.report` (modes `all` and
`substrate`, metrics `hit@top3` and `mrr`).

## Files

- `config.yaml` — ReTRACE overlay config (single-step prompt, 16 iterations,
  `FINAL ANSWER:` stop marker, postprocess disabled). Contains no secrets.
- `prompts/retronova.md`, `prompts/retronova_user_kickoff.md` — single-step
  system prompt and user kickoff. The agent answers with
  `FINAL ANSWER:` followed by a JSON array of at most 3 precursor sets.
- `retronova_bridge.py` — runs under RetroEnv's venv. Subcommands:
  `questions` (dump the 401-question list with episode filenames) and
  `score` (call `run_benchmarks.report`).
- `run_benchmark.py` — driver under ReTRACE's venv. Loads
  `retrace/agent/deployment.local.yaml` as the base config and merges
  `config.yaml` on top, runs one spawned process per question, writes
  `episodes/<tier>-<stable_hash>.json` in RetroEnv's episode format, then
  invokes the bridge to write `scores.json` / `summary.json`.

## Usage

```bash
cd retrace/agent
.venv/bin/python dataset/retronova/run_benchmark.py \
    --limit 5 --workers 5 --output dataset/retronova/runs/smoke5
```

The API key is read from `LLM_API_KEY` if set, otherwise from
`retroenv/.env` (`RETROENV_MODEL_API_KEY`), and `NO_PROXY='*'` is set for the
Aliyun endpoint. Do not put keys in YAML.

## Outputs

- `identity.json` — model, tiers, benchmark manifest, prediction format.
- `episodes/*.json` — per-question transcript, submission, status, usage.
- `logs/*.log` — per-question ReTRACE logs.
- `scores.json`, `summary.json` — RetroEnv scoring output.
