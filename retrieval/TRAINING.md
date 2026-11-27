# DARE Retrieval Training Configuration

This document records the training hyperparameters and commands for all nine embedding backbones fine-tuned with DARE on RPKB (Table 1 of the manuscript). Run all commands from the repository root.

## Shared Setup

- **Dataset:** `data/retrieval/train_dataset.json` (212,974 query–function pairs) and `data/retrieval/test_dataset.json` (32,764 test queries over 8,191 candidate functions).
- **Objective:** Symmetric InfoNCE with L2-normalized embeddings and in-batch negatives; learnable log inverse temperature initialized to `2.659` and inverse temperature capped at `100`.
- **Batching & schedule:** `batch_size = 256` (`drop_last = True`), `max_seq_length = 256`, `100` epochs (831 optimizer steps/epoch; 83,100 total steps).
- **Optimizer:** AdamW (`betas = (0.9, 0.999)`, `eps = 1e-8`, `weight_decay = 0.01`) with linear warmup followed by linear decay.
- **Checkpoints:** Saved after every epoch under `<output_dir>/epoch_<n>/`.

## Backbone Hyperparameters

In the table below, `P` denotes the literal query prefix `"Represent this sentence for searching relevant passages: "` (including the trailing space). A `10%` warmup corresponds to 8,310 steps and `1%` to 831 steps.

| Backbone (`--base_model`) | Script | Precision | Learning rate | Warmup | Grad clip (`--max_grad_norm`) | Query prefix | Document prefix | `trust_remote_code` |
| --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |
| `sentence-transformers/all-MiniLM-L6-v2` | `train_dare.py` | FP32 | `1e-4` | 10% | None | None | None | No |
| `jinaai/jina-embeddings-v2-base-en` | `train_backbones.py` | BF16 | `1e-4` | 10% | `0.0` (none) | None | None | Yes |
| `Alibaba-NLP/gte-large-en-v1.5` | `train_backbones.py` | BF16 | `2e-5` | 1% | `1.0` | None | None | Yes |
| `sentence-transformers/all-mpnet-base-v2` | `train_backbones.py` | BF16 | `2e-5` | 1% | `1.0` | None | None | No |
| `WhereIsAI/UAE-Large-V1` | `train_backbones.py` | BF16 | `2e-5` | 1% | `1.0` | `P` | None | No |
| `mixedbread-ai/mxbai-embed-large-v1` | `train_backbones.py` | BF16 | `2e-5` | 1% | `1.0` | `P` | None | No |
| `BAAI/bge-m3` | `train_backbones.py` | BF16 | `2e-5` | 1% | `1.0` | None | None | No |
| `Snowflake/snowflake-arctic-embed-l` | `train_backbones.py` | BF16 | `2e-5` | 1% | `1.0` | `P` | None | Yes |
| `intfloat/e5-large-v2` | `train_backbones.py` | BF16 | `2e-5` | 1% | `1.0` | `"query: "` | `"passage: "` | No |

All eight `train_backbones.py` runs additionally pass `--bf16 --gradient_checkpointing --seed 42 --num_workers 2 --eval_batch_size 32`.

## Example Training Commands

### 1. MiniLM (bundled checkpoint `models/dare_minilm/`)

```sh
WANDB_MODE=disabled python retrieval/train_dare.py \
  --train_path data/retrieval/train_dataset.json \
  --test_path data/retrieval/test_dataset.json \
  --base_model sentence-transformers/all-MiniLM-L6-v2 \
  --batch_size 256 \
  --num_epochs 100 \
  --learning_rate 1e-4 \
  --output_dir outputs/training/dare_minilm
```

### 2. Instruction-prefixed backbone (e.g., `Snowflake/snowflake-arctic-embed-l`)

```sh
WANDB_MODE=disabled python retrieval/train_backbones.py \
  --train_path data/retrieval/train_dataset.json \
  --test_path data/retrieval/test_dataset.json \
  --base_model Snowflake/snowflake-arctic-embed-l \
  --query_prefix "Represent this sentence for searching relevant passages: " \
  --trust_remote_code \
  --max_seq_length 256 \
  --batch_size 256 \
  --eval_batch_size 32 \
  --num_epochs 100 \
  --learning_rate 2e-5 \
  --warmup_ratio 0.01 \
  --max_grad_norm 1.0 \
  --seed 42 \
  --num_workers 2 \
  --bf16 \
  --gradient_checkpointing \
  --wandb_run_name dare_snowflake_arctic_embed_l \
  --output_dir outputs/training/snowflake_arctic_embed_l
```

### 3. Dual-prefix backbone (`intfloat/e5-large-v2`)

```sh
WANDB_MODE=disabled python retrieval/train_backbones.py \
  --train_path data/retrieval/train_dataset.json \
  --test_path data/retrieval/test_dataset.json \
  --base_model intfloat/e5-large-v2 \
  --query_prefix "query: " \
  --document_prefix "passage: " \
  --max_seq_length 256 \
  --batch_size 256 \
  --eval_batch_size 32 \
  --num_epochs 100 \
  --learning_rate 2e-5 \
  --warmup_ratio 0.01 \
  --max_grad_norm 1.0 \
  --seed 42 \
  --num_workers 2 \
  --bf16 \
  --gradient_checkpointing \
  --wandb_run_name dare_e5_large_v2 \
  --output_dir outputs/training/e5_large_v2
```

## Evaluating Saved Checkpoints

Pass any saved epoch directory to `retrieval/evaluate_retrieval.py` via `--models_json`, using the same `query_prefix`, `document_prefix`, and `trust_remote_code` values used during training (see `retrieval/model_zoo.example.json` for the JSON format).

## Reference Training Environment

- **Software:** PyTorch `2.8.0`, `sentence-transformers` `5.1.0`, `transformers` `4.56.1`.
- **Hardware:** Single 80 GB NVIDIA A100 GPU (MiniLM, GTE, BGE-M3, Snowflake Arctic, E5) or single 80 GB NVIDIA A800 GPU (Jina, MPNet, UAE, MXBAI).
