"""Train the DARE MiniLM bi-encoder with symmetric InfoNCE loss."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from sentence_transformers import SentenceTransformer, evaluation
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup


logging.basicConfig(format="%(asctime)s - %(levelname)s - %(message)s", level=logging.INFO)
LOGGER = logging.getLogger(__name__)


class RetrievalDataset(Dataset):
    """Flatten the paper's function records into query-document pairs."""

    def __init__(self, json_path: str):
        with Path(json_path).open("r", encoding="utf-8") as handle:
            records = json.load(handle)

        self.pairs = []
        skipped = 0
        for record in records:
            document = record.get("ground_truth_doc", "")
            queries = record.get("queries", [])
            if not document or not queries:
                skipped += 1
                continue
            for query in queries:
                query = query.strip()
                if len(query) > 1:
                    self.pairs.append((query, document))

        if not self.pairs:
            raise ValueError(f"No training pairs loaded from {json_path}")
        LOGGER.info("Loaded %d pairs; skipped %d empty records", len(self.pairs), skipped)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        return self.pairs[index]


class SymmetricBiEncoder(nn.Module):
    def __init__(self, model_name: str, device: str):
        super().__init__()
        self.device = device
        self.encoder = SentenceTransformer(model_name)
        self.encoder.to(device)
        self.logit_scale = nn.Parameter(torch.ones([]) * 2.659)

    def forward(self, batch_queries, batch_documents):
        query_features = self.encoder.tokenize(batch_queries)
        document_features = self.encoder.tokenize(batch_documents)
        query_features = {key: value.to(self.device) for key, value in query_features.items()}
        document_features = {key: value.to(self.device) for key, value in document_features.items()}

        query_embeddings = self.encoder.forward(query_features)["sentence_embedding"]
        document_embeddings = self.encoder.forward(document_features)["sentence_embedding"]
        query_embeddings = nn.functional.normalize(query_embeddings, p=2, dim=1)
        document_embeddings = nn.functional.normalize(document_embeddings, p=2, dim=1)
        return query_embeddings, document_embeddings

    def save_pretrained(self, path: str):
        self.encoder.save(path)


def symmetric_contrastive_loss(
    query_embeddings: torch.Tensor,
    document_embeddings: torch.Tensor,
    logit_scale: torch.Tensor,
    loss_fn: nn.Module,
):
    """Average query-to-document and document-to-query cross entropy."""
    scale = torch.clamp(logit_scale.exp(), max=100)
    scores = query_embeddings @ document_embeddings.T * scale
    labels = torch.arange(scores.shape[0], device=scores.device)
    query_to_document = loss_fn(scores, labels)
    document_to_query = loss_fn(scores.T, labels)
    loss = 0.5 * (query_to_document + document_to_query)
    return loss, query_to_document, document_to_query, scale


def create_val_evaluator(test_path: str):
    """Build a lightweight per-epoch evaluator against the full candidate corpus."""
    with Path(test_path).open("r", encoding="utf-8") as handle:
        records = json.load(handle)

    corpus = {}
    queries = {}
    relevant_docs = {}
    max_eval_queries = 300
    query_count = 0

    for record in records:
        doc_id = str(record["id"])
        corpus[doc_id] = record.get("ground_truth_doc", "")
        for query in record["queries"]:
            if query_count >= max_eval_queries:
                break
            query_id = f"q_{query_count}"
            queries[query_id] = query.strip()
            relevant_docs[query_id] = {doc_id}
            query_count += 1

    LOGGER.info("Evaluator: %d ordered queries searching %d documents", len(queries), len(corpus))
    return evaluation.InformationRetrievalEvaluator(
        queries=queries,
        corpus=corpus,
        relevant_docs=relevant_docs,
        name="val_set",
        batch_size=32,
        show_progress_bar=False,
        mrr_at_k=[10],
        ndcg_at_k=[10],
        accuracy_at_k=[5],
    )


def find_metric(metrics: dict[str, float], suffix: str) -> float:
    suffix = suffix.lower()
    for key, value in metrics.items():
        if key.lower().endswith(suffix):
            return float(value)
    raise KeyError(f"Metric ending in {suffix!r} was not returned: {sorted(metrics)}")


def train(args):
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "train_args.json").open("w", encoding="utf-8") as handle:
        json.dump(vars(args), handle, indent=2)

    import wandb

    wandb_run = wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity,
        name=args.wandb_run_name,
        group=args.wandb_group,
        config=vars(args),
    )

    dataset = RetrievalDataset(args.train_path)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
    )
    steps_per_epoch = len(dataloader)
    total_steps = steps_per_epoch * args.num_epochs
    with (output_dir / "run_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "training_pairs": len(dataset),
                "steps_per_epoch": steps_per_epoch,
                "epochs": args.num_epochs,
                "total_optimizer_steps": total_steps,
                "val_queries": 300,
                "loss": "0.5 * (CE(query_to_document) + CE(document_to_query))",
            },
            handle,
            indent=2,
        )

    model = SymmetricBiEncoder(args.base_model, args.device)
    evaluator = create_val_evaluator(args.test_path)
    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * 0.1),
        num_training_steps=total_steps,
    )
    loss_fn = nn.CrossEntropyLoss()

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
        progress = tqdm(dataloader, desc=f"Epoch {epoch + 1}/{args.num_epochs}")
        for batch_queries, batch_documents in progress:
            optimizer.zero_grad()
            query_embeddings, document_embeddings = model(batch_queries, batch_documents)
            loss, loss_qd, loss_dq, scale = symmetric_contrastive_loss(
                query_embeddings,
                document_embeddings,
                model.logit_scale,
                loss_fn,
            )
            loss.backward()
            optimizer.step()
            scheduler.step()

            loss_value = loss.item()
            running_loss = 0.9 * running_loss + 0.1 * loss_value if running_loss else loss_value
            global_step += 1
            wandb_run.log(
                {
                    "train_loss": loss_value,
                    "query_to_document_loss": loss_qd.item(),
                    "document_to_query_loss": loss_dq.item(),
                    "smooth_loss": running_loss,
                    "temperature": scale.item(),
                    "lr": scheduler.get_last_lr()[0],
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
        wandb_run.log({**metrics, "epoch": epoch + 1}, step=global_step)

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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train_path", default="train_dataset.json")
    parser.add_argument("--test_path", default="test_dataset.json")
    parser.add_argument("--base_model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--num_epochs", type=int, default=100)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--wandb_project", default="dare")
    parser.add_argument("--wandb_entity", default=None)
    parser.add_argument("--wandb_run_name", default="dare_minilm")
    parser.add_argument("--wandb_group", default="dare_training")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
