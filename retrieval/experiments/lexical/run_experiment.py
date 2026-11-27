"""Paired evaluation of DARE retrieval under query terminology substitutions."""

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import random
import re
import sys

from rules import PROTECTED_RE, RULES, paraphrase


CONDITIONS = {
    "distribution_only": ("distribution",),
    "structure_only": ("structure",),
    "combined": ("distribution", "structure"),
}
METRICS = ("ndcg_at_10", "mrr_at_10", "recall_at_10", "recall_at_1")
STOP_WORDS = set("a an the and or of for to in on with without is are be by as at from "
                 "that this it its my i we data any unknown none unspecified".split())


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def tokens(text):
    return set(re.findall(r"[a-z]+", str(text).lower())) - STOP_WORDS


def profile_overlap(query, profile):
    profile_text = " ".join(str(value) for value in profile.values())
    query_tokens, profile_tokens = tokens(query), tokens(profile_text)
    intersection = len(query_tokens & profile_tokens)
    union = len(query_tokens | profile_tokens)
    return {"jaccard": intersection / union if union else 0.0,
            "shared_tokens": intersection,
            "profile_token_coverage": intersection / len(profile_tokens) if profile_tokens else 0.0}


def flatten(records):
    rows = []
    for record in records:
        fc_id = str(record.get("fc_id") or record.get("id"))
        for index, text in enumerate(record.get("queries", [])):
            query = str(text).strip()
            if query:
                rows.append({"case_id": f"{fc_id}__q{index}", "query": query,
                             "positive_fc_id": fc_id,
                             "data_profile": record.get("data_profile") or {}})
    return rows


def prepare(records, output):
    original = flatten(records)
    cases, counts, condition_counts = [], Counter(), Counter()
    for row in original:
        for condition, categories in CONDITIONS.items():
            rewritten, changes = paraphrase(row["query"], categories)
            if not changes:
                continue
            profile = row["data_profile"]
            profile_text = " ".join(str(value) for value in profile.values())
            shared_rules = sorted({change["rule"] for change in changes
                                   if re.search(next(rule.pattern for rule in RULES
                                                     if rule.name == change["rule"]),
                                                profile_text, re.IGNORECASE)})
            cases.append({**row, "condition": condition, "rewritten_query": rewritten,
                          "changes": changes, "profile_shared_rules": shared_rules,
                          "overlap_original": profile_overlap(row["query"], profile),
                          "overlap_rewritten": profile_overlap(rewritten, profile)})
            condition_counts[condition] += 1
            if condition == "combined":
                counts.update(change["rule"] for change in changes)
    with (output / "paired_queries.jsonl").open("w", encoding="utf-8") as handle:
        for row in cases:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    combined = [row for row in cases if row["condition"] == "combined"]
    sample = random.Random(20260928).sample(combined, min(100, len(combined)))
    write_csv(output / "sample_pairs.csv", [
        {"case_id": row["case_id"], "query": row["query"],
         "rewritten_query": row["rewritten_query"],
         "rules": ";".join(change["rule"] for change in row["changes"])} for row in sample])
    return original, cases, {"n_original_queries": len(original),
                             "n_changed_by_condition": dict(condition_counts),
                             "replacement_occurrences": dict(counts)}


def metric_values(rank):
    return {"ndcg_at_10": 1 / math.log2(rank + 1) if rank <= 10 else 0.0,
            "mrr_at_10": 1 / rank if rank <= 10 else 0.0,
            "recall_at_10": float(rank <= 10), "recall_at_1": float(rank == 1)}


def means(rows, rank_field):
    return {metric: sum(metric_values(row[rank_field])[metric] for row in rows) / len(rows)
            for metric in METRICS}


def clustered_delta_ci(rows, n_bootstrap=2000):
    import numpy as np

    grouped = defaultdict(list)
    for row in rows:
        before, after = metric_values(row["rank_original"]), metric_values(row["rank_rewritten"])
        grouped[row["positive_fc_id"]].append([after[key] - before[key] for key in METRICS])
    sums = np.array([np.sum(values, axis=0) for values in grouped.values()])
    counts = np.array([len(values) for values in grouped.values()])
    rng = np.random.default_rng(20260928)
    estimates = []
    for _ in range(n_bootstrap):
        draw = rng.integers(0, len(counts), len(counts))
        estimates.append(sums[draw].sum(axis=0) / counts[draw].sum())
    lower, upper = np.quantile(estimates, [0.025, 0.975], axis=0)
    return {key: [float(lower[index]), float(upper[index])]
            for index, key in enumerate(METRICS)}


def summarize(rows):
    before, after = means(rows, "rank_original"), means(rows, "rank_rewritten")
    return {"n_queries": len(rows), "n_source_functions": len({row["positive_fc_id"] for row in rows}),
            "original": before, "paraphrased": after,
            "delta_percentage_points": {key: 100 * (after[key] - before[key]) for key in METRICS},
            "cluster_bootstrap_delta_95_ci_percentage_points": {
                key: [100 * value for value in interval]
                for key, interval in clustered_delta_ci(rows).items()},
            "rank_improved": sum(row["rank_rewritten"] < row["rank_original"] for row in rows),
            "rank_unchanged": sum(row["rank_rewritten"] == row["rank_original"] for row in rows),
            "rank_worsened": sum(row["rank_rewritten"] > row["rank_original"] for row in rows),
            "new_token_truncation": sum(row["tokens_rewritten"] > row["max_seq_length"]
                                        and row["tokens_original"] <= row["max_seq_length"] for row in rows),
            "mean_profile_jaccard_original": sum(row["overlap_original"]["jaccard"] for row in rows) / len(rows),
            "mean_profile_jaccard_paraphrased": sum(row["overlap_rewritten"]["jaccard"] for row in rows) / len(rows),
            "mean_shared_profile_tokens_original": sum(row["overlap_original"]["shared_tokens"] for row in rows) / len(rows),
            "mean_shared_profile_tokens_paraphrased": sum(row["overlap_rewritten"]["shared_tokens"] for row in rows) / len(rows)}


def evaluate(args, original, cases):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    import torch
    from sentence_transformers import SentenceTransformer, evaluation, util
    from common import get_fc_id, validate_records

    corpus = json.loads(Path(args.corpus).read_text(encoding="utf-8"))
    validate_records(corpus, require_queries=False)
    ids = [get_fc_id(record) for record in corpus]
    docs = [str(record.get("ground_truth_doc") or record.get("document") or "").strip() for record in corpus]
    model = SentenceTransformer(args.model_path, device=args.device)
    model.eval()
    print(f"Corpus: {len(ids)} functions; max_seq_length: {model.max_seq_length}", flush=True)
    embeddings = model.encode_document(docs, batch_size=args.batch_size, convert_to_tensor=True,
                                       show_progress_bar=True)

    class PairedEvaluator(evaluation.InformationRetrievalEvaluator):
        def compute_metrics(self, query_results):
            self.details = []
            for query_id, results in zip(self.queries_ids, query_results):
                hits = sorted(results, key=lambda hit: hit["score"], reverse=True)
                relevant = self.relevant_docs[query_id]
                rank = next((index + 1 for index, hit in enumerate(hits)
                             if hit["corpus_id"] in relevant), 101)
                self.details.append({"case_id": query_id, "rank": rank,
                                     "top1_fc_id": hits[0]["corpus_id"]})
            return super().compute_metrics(query_results)

    def evaluate_cases(rows):
        evaluator = PairedEvaluator(
            queries={row["case_id"]: row["query"] for row in rows},
            corpus=dict(zip(ids, docs)),
            relevant_docs={row["case_id"]: {row["positive_fc_id"]} for row in rows},
            batch_size=args.batch_size, show_progress_bar=False,
            mrr_at_k=[10], ndcg_at_k=[10], accuracy_at_k=[1, 5, 10],
            score_functions={"cosine": util.cos_sim},
        )
        result = evaluator.compute_metrices(model, corpus_embeddings=embeddings)["cosine"]
        summary = {"n_queries": len(rows), "ndcg_at_10": float(result["ndcg@k"][10]),
                   "mrr_at_10": float(result["mrr@k"][10]),
                   "accuracy_at_1": float(result["accuracy@k"][1]),
                   "accuracy_at_10": float(result["accuracy@k"][10])}
        return summary, evaluator.details

    baseline_summary, baseline = evaluate_cases(original)
    write_csv(args.output_dir / "original_full_test_ranks.csv", baseline)
    print("Original full-test baseline:", json.dumps(baseline_summary), flush=True)
    if args.expected_baseline_ndcg is not None:
        if abs(100 * baseline_summary["ndcg_at_10"] - args.expected_baseline_ndcg) > 0.03:
            raise ValueError("Full-test NDCG does not reproduce the reported checkpoint within 0.03 pp")
    by_id = {row["case_id"]: row for row in baseline}
    token_lengths = {}
    texts = list(dict.fromkeys([row["query"] for row in original] + [row["rewritten_query"] for row in cases]))
    for start in range(0, len(texts), 256):
        batch = texts[start:start + 256]
        encoded = model.tokenizer(batch, truncation=False, padding=False)
        token_lengths.update(zip(batch, map(len, encoded["input_ids"])))
    detailed, summaries = [], {}
    for condition in CONDITIONS:
        paired = [row for row in cases if row["condition"] == condition]
        if not paired:
            continue
        evaluation_rows = [{**row, "query": row["rewritten_query"]} for row in paired]
        _, after = evaluate_cases(evaluation_rows)
        condition_rows = []
        for case, result in zip(paired, after):
            previous = by_id[case["case_id"]]
            condition_rows.append({**case, "rank_original": previous["rank"],
                                   "rank_rewritten": result["rank"],
                                   "top1_original": previous["top1_fc_id"],
                                   "top1_rewritten": result["top1_fc_id"],
                                   "tokens_original": token_lengths[case["query"]],
                                   "tokens_rewritten": token_lengths[case["rewritten_query"]],
                                   "max_seq_length": model.max_seq_length})
        summaries[condition] = summarize(condition_rows)
        shared = [row for row in condition_rows if row["profile_shared_rules"]]
        if shared:
            summaries[condition]["shared_profile_keyword_subset"] = summarize(shared)
        untruncated = [row for row in condition_rows if max(row["tokens_original"], row["tokens_rewritten"])
                       <= row["max_seq_length"]]
        if len(untruncated) != len(condition_rows):
            summaries[condition]["untruncated_pair_subset"] = summarize(untruncated)
        detailed.extend(condition_rows)
        print(condition, json.dumps(summaries[condition]), flush=True)
    with (args.output_dir / "per_query_results.jsonl").open("w", encoding="utf-8") as handle:
        for row in detailed:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_csv(args.output_dir / "per_query_results.csv", [
        {key: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value
         for key, value in row.items()} for row in detailed])
    save_json(args.output_dir / "summary.json", {
        "full_test_original": baseline_summary, "conditions": summaries,
        "corpus_functions": len(ids), "model_max_seq_length": model.max_seq_length,
        "rank_scope": "Actual sentence-transformers top-100 ranking; 101 denotes absent from top 100."})
    table_rows = []
    for condition, summary in summaries.items():
        for setting in ("original", "paraphrased"):
            table_rows.append({"condition": condition, "setting": setting,
                               "n_queries": summary["n_queries"],
                               **{metric: round(100 * summary[setting][metric], 6) for metric in METRICS}})
    write_csv(args.output_dir / "comparison.csv", table_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", required=True)
    parser.add_argument("--corpus")
    parser.add_argument("--model-path")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--expected-baseline-ndcg", type=float, default=None)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records = json.loads(Path(args.test).read_text(encoding="utf-8"))
    original, cases, metadata = prepare(records, args.output_dir)
    manifest = {
        **metadata,
        "test_path": str(Path(args.test).resolve()),
        "test_sha256": file_hash(Path(args.test)),
        "rules": [asdict(rule) for rule in RULES],
        "protected_expressions": PROTECTED_RE.pattern,
        "bootstrap_resamples": 2000,
        "seed": 20260928,
    }
    if not args.prepare_only:
        if not args.corpus or not args.model_path:
            parser.error("--corpus and --model-path are required for evaluation")
        manifest.update(
            {
                "corpus_path": str(Path(args.corpus).resolve()),
                "corpus_sha256": file_hash(Path(args.corpus)),
                "model_path": str(Path(args.model_path).resolve()),
                "device": args.device,
                "batch_size": args.batch_size,
            }
        )
    save_json(args.output_dir / "manifest.json", manifest)
    print(json.dumps(metadata, indent=2), flush=True)
    if not args.prepare_only:
        evaluate(args, original, cases)


if __name__ == "__main__":
    main()
