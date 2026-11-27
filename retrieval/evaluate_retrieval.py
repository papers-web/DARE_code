"""Evaluate retrievers with test queries searching an explicit full corpus."""

from __future__ import annotations

import argparse
import gc
import json
import random
import time
from pathlib import Path

import pandas as pd
import torch
from sentence_transformers import SentenceTransformer, evaluation, util

from common import flatten_for_ir, load_json, save_json, validate_records


DEFAULT_MODELS = {
    "DARE (MiniLM)": {
        "path": "models/dare_minilm",
        "query_prefix": None,
        "trust_remote_code": False,
    },
    "Base all-MiniLM-L6-v2": {
        "path": "sentence-transformers/all-MiniLM-L6-v2",
        "query_prefix": None,
        "trust_remote_code": False,
    },
}


def load_model_zoo(path: str | None):
    return load_json(path) if path else DEFAULT_MODELS


def select_queries(queries, relevant_docs, max_queries, seed):
    if not max_queries or len(queries) <= max_queries:
        return queries, relevant_docs
    selected = set(random.Random(seed).sample(sorted(queries), max_queries))
    return (
        {qid: text for qid, text in queries.items() if qid in selected},
        {qid: docs for qid, docs in relevant_docs.items() if qid in selected},
    )


def synchronize(device: str):
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def measure_speed(model, sample_queries, batch_size, device):
    sample_queries = sample_queries[: min(len(sample_queries), 1000)]
    if not sample_queries:
        return None, None
    model.encode(sample_queries[: min(16, len(sample_queries))], batch_size=8, show_progress_bar=False)
    latency_queries = sample_queries[: min(100, len(sample_queries))]
    synchronize(device)
    start = time.perf_counter()
    model.encode(latency_queries, batch_size=1, show_progress_bar=False)
    synchronize(device)
    latency_ms = 1000 * (time.perf_counter() - start) / len(latency_queries)
    throughput_queries = (sample_queries * (1000 // len(sample_queries) + 1))[:1000]
    synchronize(device)
    start = time.perf_counter()
    model.encode(throughput_queries, batch_size=batch_size, show_progress_bar=False)
    synchronize(device)
    qps = len(throughput_queries) / max(time.perf_counter() - start, 1e-9)
    return latency_ms, qps


def metric_value(metrics, suffix):
    return next((value for key, value in metrics.items() if key.lower().endswith(suffix)), None)


def evaluate_one(name, config, queries, corpus, relevant_docs, args):
    model = SentenceTransformer(
        config["path"],
        trust_remote_code=config.get("trust_remote_code", config.get("trust_remote", False)),
        device=args.device,
    )
    prefix = config.get("query_prefix", config.get("instruct")) or ""
    model_queries = {qid: prefix + text for qid, text in queries.items()}
    document_prefix = config.get("document_prefix") or ""
    model_corpus = {doc_id: document_prefix + text for doc_id, text in corpus.items()}
    latency_ms, qps = (None, None)
    if args.measure_speed:
        latency_ms, qps = measure_speed(model, list(model_queries.values()), args.speed_batch_size, args.device)
    evaluator = evaluation.InformationRetrievalEvaluator(
        queries=model_queries,
        corpus=model_corpus,
        relevant_docs=relevant_docs,
        name="full_corpus",
        batch_size=args.batch_size,
        corpus_chunk_size=args.corpus_chunk_size,
        show_progress_bar=True,
        mrr_at_k=[10],
        ndcg_at_k=[10],
        accuracy_at_k=[1, 5, 10],
        score_functions={"cosine": util.cos_sim},
    )
    metrics = evaluator(model)
    row = {
        "Model": name,
        "ModelPath": config["path"],
        "NDCG@10": metric_value(metrics, "ndcg@10"),
        "MRR@10": metric_value(metrics, "mrr@10"),
        "Recall@1": metric_value(metrics, "accuracy@1"),
        "Recall@5": metric_value(metrics, "accuracy@5"),
        "Recall@10": metric_value(metrics, "accuracy@10"),
        "Latency_ms": latency_ms,
        "QPS": qps,
    }
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", required=True, help="JSON file supplying evaluation queries and positive fc_ids")
    parser.add_argument("--corpus", required=True, help="Complete retrieval corpus JSON file")
    parser.add_argument("--models_json")
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--query_variant", default="raw", choices=["raw", "cleaned"])
    parser.add_argument("--doc_variant", default="full", choices=["full", "doc_only", "profile_only", "profile_plus_doc"])
    parser.add_argument("--max_queries", type=int, default=0, help="Randomly sample this many queries; 0 evaluates all")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--corpus_chunk_size", type=int, default=10000)
    parser.add_argument("--measure_speed", action="store_true")
    parser.add_argument("--speed_batch_size", type=int, default=128)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    test_records = load_json(args.test)
    corpus_records = load_json(args.corpus)
    validate_records(test_records)
    validate_records(corpus_records, require_queries=False)
    queries, corpus, relevant_docs = flatten_for_ir(
        test_records,
        corpus_records,
        query_variant=args.query_variant,
        doc_variant=args.doc_variant,
    )
    queries, relevant_docs = select_queries(queries, relevant_docs, args.max_queries, args.seed)
    print(f"Evaluation task: {len(queries):,} queries searching {len(corpus):,} documents")

    rows = []
    for name, config in load_model_zoo(args.models_json).items():
        print(f"\n== {name} ==")
        try:
            rows.append(evaluate_one(name, config, queries, corpus, relevant_docs, args))
        except Exception as exc:
            print(f"FAILED: {exc}")
            rows.append({"Model": name, "ModelPath": config.get("path"), "error": str(exc)})

    frame = pd.DataFrame(rows)
    if "NDCG@10" in frame.columns:
        frame = frame.sort_values("NDCG@10", ascending=False, na_position="last")
    output_path = Path(args.output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_path, index=False)
    save_json(
        {
            **vars(args),
            "test": str(Path(args.test).resolve()),
            "corpus": str(Path(args.corpus).resolve()),
            "n_queries": len(queries),
            "n_corpus_documents": len(corpus),
        },
        output_path.with_suffix(".metadata.json"),
    )
    print(frame.to_string(index=False))
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
