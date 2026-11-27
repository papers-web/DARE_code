# DARE: Code and Data Materials

This repository accompanies *DARE: Aligning LLM Agents with the R Statistical Ecosystem via Distribution-Aware Retrieval*. It provides the code, curated RPKB retrieval dataset, RStatBench task suite, ChromaDB retrieval index, and pretrained MiniLM checkpoints needed to reproduce the DARE retrieval experiments and run RCodingAgent on RStatBench.

Run all commands below from the repository root using Python 3.11 or 3.12. Outputs are written under `outputs/`.

## 1. Environment Setup

```sh
python -m pip install -r requirements.txt
```

For GPU training or encoding benchmarks, install a CUDA-compatible build of PyTorch.

## 2. DARE Retrieval (RQ1–RQ3)

### Evaluate the bundled DARE (MiniLM) checkpoint

`data/retrieval/test_dataset.json` provides the 32,764 test queries and the full 8,191-function RPKB candidate corpus.

```sh
python retrieval/evaluate_retrieval.py \
  --test data/retrieval/test_dataset.json \
  --corpus data/retrieval/test_dataset.json \
  --models_json retrieval/dare_checkpoint.json \
  --output_csv outputs/retrieval/dare_minilm.csv
```

- Add `--measure_speed` to benchmark query-encoding latency and throughput on your hardware.
- Pass `--models_json retrieval/model_zoo.example.json` (or a custom JSON mapping) to compare additional embedding models.
- Use `--doc_variant doc_only` and `--query_variant cleaned` to evaluate documentation-only and cleaned-query input variants.

### Terminology-substitution robustness (Table 2)

```sh
python retrieval/experiments/lexical/run_experiment.py \
  --test data/retrieval/test_dataset.json \
  --corpus data/retrieval/test_dataset.json \
  --model-path models/dare_minilm \
  --output-dir outputs/retrieval/lexical
```

Add `--device cpu` to run without a GPU, or `--prepare-only` to inspect the 9,331 paired queries without running model inference.

### Train DARE with symmetric InfoNCE

```sh
WANDB_MODE=disabled python retrieval/train_dare.py \
  --train_path data/retrieval/train_dataset.json \
  --test_path data/retrieval/test_dataset.json \
  --output_dir outputs/training/dare_minilm
```

- Use `retrieval/train_backbones.py` to fine-tune other embedding backbones with model-specific prefixes, mixed precision (`--bf16`), and gradient checkpointing (`--gradient_checkpointing`). Full per-backbone hyperparameters and example commands for all nine models in Table 1 are documented in `retrieval/TRAINING.md`.

## 3. RStatBench and RCodingAgent (RQ4–RQ5)

Running RCodingAgent requires:
1. R (experiments used R 4.5.2) with the CRAN packages listed in `data/rstatbench/required_r_packages.txt`.
2. A Jupyter R kernel named `ir` (`Rscript -e 'IRkernel::installspec(user = TRUE)'`).
3. Credentials for an OpenAI-compatible LLM endpoint set via `R_AGENT_API_KEY`, `R_AGENT_BASE_URL`, and `R_AGENT_MODEL`.

Run generated R code in an isolated environment.

### Run a task with DARE retrieval

From the repository root, extract the bundled database before running with `--retrieval`:

```sh
unzip -n db/DARE_retrieval_database.zip
```

This restores `db/DARE_db/chroma.sqlite3` alongside the bundled ChromaDB vector index.

```sh
python agent/run_rstatbench.py \
  --model "$R_AGENT_MODEL" \
  --base_url "$R_AGENT_BASE_URL" \
  --target_ids 4807 \
  --retrieval \
  --log_path outputs/agent/with_dare \
  --session_path outputs/sessions/with_dare
```

### Run without retrieval

Omit `--retrieval` and write to separate log and session directories:

```sh
python agent/run_rstatbench.py \
  --model "$R_AGENT_MODEL" \
  --base_url "$R_AGENT_BASE_URL" \
  --target_ids 4807 \
  --log_path outputs/agent/without_dare \
  --session_path outputs/sessions/without_dare
```

Remove `--target_ids 4807` to run all 100 RStatBench tasks (use `--resume` to continue an interrupted run). Because LLM API responses are stochastic and subject to provider latency, re-running agent tasks may produce minor variations in outputs and wall-clock duration.

### Summarize agent runs

```sh
python analysis/summarize_agent_logs.py \
  outputs/agent/without_dare outputs/agent/with_dare \
  --output outputs/agent_metrics.csv
```

The output CSV reports run counts, completion counts, duration statistics (mean, median, 90th percentile), mean agent steps, and mean total tokens for each condition and model.

## 4. Repository Structure

| Path | Description |
| --- | --- |
| `retrieval/` | DARE training (`train_dare.py`, `train_backbones.py`, `TRAINING.md`), retrieval evaluation (`evaluate_retrieval.py`), and terminology-substitution evaluation (`experiments/lexical/`). |
| `agent/` | RCodingAgent runner (`run_rstatbench.py`), agent loop (`data_agent.py`), DARE ChromaDB retriever (`retriever.py`), R Jupyter sandbox (`jupyter_sandbox.py`), and prompts (`prompts.py`). |
| `analysis/` | Run-log aggregation utility (`summarize_agent_logs.py`). |
| `data/retrieval/` | RPKB training (`train_dataset.json`, 212,974 queries) and test (`test_dataset.json`, 32,764 queries) datasets across 8,191 R functions. |
| `data/rstatbench/` | RStatBench 100-task specification (`rstatbench_tasks.json`), per-task input data directories (`files/`), and required CRAN package list (`required_r_packages.txt`). |
| `models/dare_minilm/` | Pretrained MiniLM DARE checkpoint for RPKB retrieval evaluation. |
| `models/dare_agent_encoder/` | Pretrained MiniLM query encoder paired with `db/DARE_db/`. |
| `db/DARE_db/` | ChromaDB vector index and R function documentation store used by RCodingAgent. |
