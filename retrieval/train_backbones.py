"""Fine-tune embedding backbones with symmetric InfoNCE loss on RPKB."""

from __future__ import annotations

import argparse
import json
import logging
import random
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils.checkpoint
from sentence_transformers import SentenceTransformer, evaluation, util
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup


logging.basicConfig(format="%(asctime)s - %(levelname)s - %(message)s", level=logging.INFO)
LOGGER = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class RetrievalDataset(Dataset):
    """Dataset of query-document pairs with optional model-specific prefixes."""

    def __init__(self, json_path: str, query_prefix: str, document_prefix: str):
        with Path(json_path).open("r", encoding="utf-8") as handle:
            records = json.load(handle)

        self.pairs = []
        skipped = 0
        for record in records:
            document = str(record.get("ground_truth_doc", "")).strip()
            queries = record.get("queries", [])
            if not document or not queries:
                skipped += 1
                continue
            for query in queries:
                query = str(query).strip()
                if len(query) > 1:
                    self.pairs.append(
                        (query_prefix + query, document_prefix + document)
                    )

        if not self.pairs:
            raise ValueError(f"No training pairs loaded from {json_path}")
        LOGGER.info("Loaded %d pairs; skipped %d empty records", len(self.pairs), skipped)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        return self.pairs[index]


class SymmetricBiEncoder(nn.Module):
    def __init__(
        self,
        model_name: str,
        device: str,
        trust_remote_code: bool,
        max_seq_length: int,
        gradient_checkpointing: bool,
    ):
        super().__init__()
        self.device = device
        self.encoder = SentenceTransformer(
            model_name,
            device=device,
            trust_remote_code=trust_remote_code,
        )
        self.encoder.max_seq_length = max_seq_length
        if gradient_checkpointing:
            transformer = self.encoder[0]
            auto_model = getattr(transformer, "auto_model", None)
            if auto_model is None:
                raise RuntimeError(f"{model_name} does not expose gradient checkpointing")
            try:
                auto_model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            except ValueError as exc:
                if getattr(auto_model.config, "model_type", "") != "mpnet":
                    raise
                LOGGER.warning(
                    "Using a per-layer checkpoint fallback because MPNet does not "
                    "implement gradient_checkpointing_enable: %s",
                    exc,
                )
                for layer in auto_model.encoder.layer:
                    original_forward = layer.forward

                    def checkpointed_forward(
                        *layer_args,
                        _original_forward=original_forward,
                        **layer_kwargs,
                    ):
                        if not torch.is_grad_enabled():
                            return _original_forward(*layer_args, **layer_kwargs)
                        return torch.utils.checkpoint.checkpoint(
                            _original_forward,
                            *layer_args,
                            use_reentrant=False,
                            **layer_kwargs,
                        )

                    layer.forward = checkpointed_forward
            if hasattr(auto_model.config, "use_cache"):
                auto_model.config.use_cache = False
        self.logit_scale = nn.Parameter(torch.ones([]) * 2.659)

    def forward(self, batch_queries, batch_documents):
        query_features = {
            key: value.to(self.device)
            for key, value in self.encoder.tokenize(list(batch_queries)).items()
        }
        document_features = {
            key: value.to(self.device)
            for key, value in self.encoder.tokenize(list(batch_documents)).items()
        }
        query_embeddings = self.encoder.forward(query_features)["sentence_embedding"]
        document_embeddings = self.encoder.forward(document_features)["sentence_embedding"]
        return (
            nn.functional.normalize(query_embeddings, p=2, dim=1),
            nn.functional.normalize(document_embeddings, p=2, dim=1),
        )

    def save_pretrained(self, path: str):
        self.encoder.save(path)


def symmetric_contrastive_loss(
    query_embeddings: torch.Tensor,
    document_embeddings: torch.Tensor,
    logit_scale: torch.Tensor,
    loss_fn: nn.Module,
):
    scale = torch.clamp(logit_scale.exp(), max=100)
    scores = query_embeddings @ document_embeddings.T * scale
    labels = torch.arange(scores.shape[0], device=scores.device)
    query_to_document = loss_fn(scores, labels)
    document_to_query = loss_fn(scores.T, labels)
    loss = 0.5 * (query_to_document + document_to_query)
    return loss, query_to_document, document_to_query, scale


def create_val_evaluator(
    test_path: str,
    query_prefix: str,
    document_prefix: str,
    eval_batch_size: int,
):
    """Build a lightweight per-epoch evaluator against the full candidate corpus."""
    with Path(test_path).open("r", encoding="utf-8") as handle:
        records = json.load(handle)

    corpus = {}
    queries = {}
    relevant_docs = {}
    query_count = 0
    for record in records:
        doc_id = str(record["id"])
        corpus[doc_id] = document_prefix + str(record.get("ground_truth_doc", ""))
        for query in record.get("queries", []):
            if query_count >= 300:
                break
            query_id = f"q_{query_count}"
            queries[query_id] = query_prefix + str(query).strip()
            relevant_docs[query_id] = {doc_id}
            query_count += 1

    LOGGER.info("Evaluator: %d ordered queries searching %d documents", len(queries), len(corpus))
    return evaluation.InformationRetrievalEvaluator(
        queries=queries,
        corpus=corpus,
        relevant_docs=relevant_docs,
        name="val_set",
        batch_size=eval_batch_size,
        show_progress_bar=False,
        mrr_at_k=[10],
        ndcg_at_k=[10],
        accuracy_at_k=[1, 5, 10],
        score_functions={"cosine": util.cos_sim},
    )


def find_metric(metrics: dict[str, float], suffix: str) -> float:
    suffix = suffix.lower()
    for key, value in metrics.items():
        if key.lower().endswith(suffix):
            return float(value)
    raise KeyError(f"Metric ending in {suffix!r} was not returned: {sorted(metrics)}")


def autocast_context(args):
    return torch.autocast(
        device_type="cuda",
        dtype=torch.bfloat16,
        enabled=args.bf16 and args.device.startswith("cuda"),
    )


def run_preflight(args, model, loader, optimizer, loss_fn) -> None:
    model.train()
    batch_queries, batch_documents = next(iter(loader))
    optimizer.zero_grad(set_to_none=True)
    with autocast_context(args):
        query_embeddings, document_embeddings = model(batch_queries, batch_documents)
        loss, _, _, _ = symmetric_contrastive_loss(
            query_embeddings,
            document_embeddings,
            model.logit_scale,
            loss_fn,
        )
    loss.backward()
    if args.max_grad_norm > 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
    optimizer.step()
    allocated = torch.cuda.max_memory_allocated() / 1024**3 if torch.cuda.is_available() else 0
    reserved = torch.cuda.max_memory_reserved() / 1024**3 if torch.cuda.is_available() else 0
    LOGGER.info(
        "PREFLIGHT_OK loss=%.6f max_allocated_gib=%.2f max_reserved_gib=%.2f",
        loss.item(),
        allocated,
        reserved,
    )


def train(args) -> None:
    set_seed(args.seed)
    if args.bf16 and args.device.startswith("cuda") and not torch.cuda.is_bf16_supported():
        raise RuntimeError("The selected GPU does not support bfloat16")
    if args.device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "train_args.json").open("w", encoding="utf-8") as handle:
        json.dump(vars(args), handle, indent=2)

    dataset = RetrievalDataset(
        args.train_path,
        query_prefix=args.query_prefix,
        document_prefix=args.document_prefix,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=args.num_workers,
        pin_memory=args.device.startswith("cuda"),
    )
    steps_per_epoch = len(loader)
    total_steps = steps_per_epoch * args.num_epochs

    model = SymmetricBiEncoder(
        args.base_model,
        args.device,
        args.trust_remote_code,
        args.max_seq_length,
        args.gradient_checkpointing,
    )
    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate)
    loss_fn = nn.CrossEntropyLoss()

    if args.preflight_only:
        run_preflight(args, model, loader, optimizer, loss_fn)
        return

    evaluator = create_val_evaluator(
        args.test_path,
        args.query_prefix,
        args.document_prefix,
        args.eval_batch_size,
    )
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * args.warmup_ratio),
        num_training_steps=total_steps,
    )
    with (output_dir / "run_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "training_pairs": len(dataset),
                "steps_per_epoch": steps_per_epoch,
                "epochs": args.num_epochs,
                "total_optimizer_steps": total_steps,
                "warmup_ratio": args.warmup_ratio,
                "max_grad_norm": args.max_grad_norm,
                "val_queries": 300,
                "loss": "0.5 * (CE(query_to_document) + CE(document_to_query))",
                "selection_metric": "NDCG@10",
            },
            handle,
            indent=2,
        )

    import wandb

    wandb_run = wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity,
        name=args.wandb_run_name,
        group=args.wandb_group,
        config=vars(args),
    )
    wandb_run.config.update(
        {
            "training_pairs": len(dataset),
            "steps_per_epoch": steps_per_epoch,
            "total_optimizer_steps": total_steps,
        }
    )

    LOGGER.info("Training started: %d steps/epoch, %d total steps", steps_per_epoch, total_steps)
    global_step = 0
    best_epoch = None
    best_ndcg = float("-inf")
    for epoch in range(args.num_epochs):
        model.train()
        running_loss = 0.0
        progress = tqdm(loader, desc=f"Epoch {epoch + 1}/{args.num_epochs}")
        for batch_queries, batch_documents in progress:
            optimizer.zero_grad(set_to_none=True)
            with autocast_context(args):
                query_embeddings, document_embeddings = model(batch_queries, batch_documents)
                loss, loss_qd, loss_dq, scale = symmetric_contrastive_loss(
                    query_embeddings,
                    document_embeddings,
                    model.logit_scale,
                    loss_fn,
                )
            loss.backward()
            if args.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()
            scheduler.step()

            loss_value = loss.item()
            running_loss = 0.9 * running_loss + 0.1 * loss_value if running_loss else loss_value
            global_step += 1
            if global_step % args.wandb_log_every == 0:
                wandb_run.log(
                    {
                        "train/loss": loss_value,
                        "train/query_to_document_loss": loss_qd.item(),
                        "train/document_to_query_loss": loss_dq.item(),
                        "train/smoothed_loss": running_loss,
                        "train/logit_scale": scale.item(),
                        "train/learning_rate": scheduler.get_last_lr()[0],
                        "train/epoch": epoch + 1,
                    },
                    step=global_step,
                )
            progress.set_postfix(loss=f"{running_loss:.4f}", tmp=f"{scale.item():.1f}")

        LOGGER.info("Epoch %d finished; running validation", epoch + 1)
        model.eval()
        metrics = {key: float(value) for key, value in evaluator(model.encoder).items()}
        ndcg = find_metric(metrics, "ndcg@10")
        metric_record = {"epoch": epoch + 1, "global_step": global_step, **metrics}
        with (output_dir / "metrics.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(metric_record) + "\n")
        wandb_run.log(
            {f"val/{key}": value for key, value in metrics.items()}
            | {"val/epoch": epoch + 1},
            step=global_step,
        )

        if ndcg > best_ndcg:
            best_ndcg = ndcg
            best_epoch = epoch + 1
            with (output_dir / "best_checkpoint.json").open("w", encoding="utf-8") as handle:
                json.dump(
                    {
                        "epoch": best_epoch,
                        "global_step": global_step,
                        "selection_metric": "ndcg@10",
                        "selection_score": best_ndcg,
                        "evaluated_queries": 300,
                    },
                    handle,
                    indent=2,
                )
            wandb_run.summary["best/epoch"] = best_epoch
            wandb_run.summary["best/ndcg@10"] = best_ndcg

        model.save_pretrained(str(output_dir / f"epoch_{epoch + 1}"))

    wandb_run.finish()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train_path", default="train_dataset.json")
    parser.add_argument("--test_path", default="test_dataset.json")
    parser.add_argument("--base_model", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--query_prefix", default="")
    parser.add_argument("--document_prefix", default="")
    parser.add_argument("--trust_remote_code", action="store_true")
    parser.add_argument("--max_seq_length", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--eval_batch_size", type=int, default=32)
    parser.add_argument("--num_epochs", type=int, default=100)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--max_grad_norm", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--preflight_only", action="store_true")
    parser.add_argument("--wandb_project", default="dare")
    parser.add_argument("--wandb_entity", default=None)
    parser.add_argument("--wandb_run_name", required=True)
    parser.add_argument("--wandb_group", default="dare_backbones")
    parser.add_argument("--wandb_log_every", type=int, default=20)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
