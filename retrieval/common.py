"""Shared helpers for DARE retrieval training and evaluation."""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple


PROFILE_TERMS_RE = re.compile(
    r"\b(high[- ]?dimensional|low[- ]?dimensional|p\s*>>\s*n|many features|"
    r"sparse|dense|zero[- ]?inflated|overdispersed|skewed|heavy[- ]?tailed|"
    r"gaussian|normal|non[- ]?gaussian|poisson|negative binomial|binomial|"
    r"log[- ]?concave|time[- ]?series|longitudinal|survival|censored|"
    r"genomic|sequence|tabular|categorical|numerical|binary|mixed|"
    r"missing values|NA values|NaN|complete cases)\b",
    flags=re.IGNORECASE,
)


def load_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save_json(obj: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=2, ensure_ascii=False)


def load_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on {path}:{line_number}: {exc}") from exc
    return rows


def save_jsonl(records: Iterable[Dict[str, Any]], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def get_fc_id(record: Dict[str, Any]) -> str:
    value = record.get("fc_id") or record.get("ChromaDB_ID")
    if value is None:
        value = record.get("id")
    if value is None or str(value).strip() == "":
        raise ValueError("Record has no fc_id/ChromaDB_ID/id")
    return str(value)


def get_package(record: Dict[str, Any]) -> str:
    value = record.get("package") or record.get("package_name") or record.get("Package_name")
    if value:
        return str(value)
    fc_id = get_fc_id(record)
    return fc_id.split("::", 1)[0] if "::" in fc_id else "unknown"


def validate_records(records: Sequence[Dict[str, Any]], require_queries: bool = True) -> Dict[str, int]:
    if not isinstance(records, list) or not records:
        raise ValueError("Dataset must be a non-empty JSON list")
    seen = set()
    query_count = 0
    empty_docs = 0
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"Record {index} is not an object")
        fc_id = get_fc_id(record)
        if fc_id in seen:
            raise ValueError(f"Duplicate fc_id: {fc_id}")
        seen.add(fc_id)
        if not str(record.get("ground_truth_doc") or record.get("document") or "").strip():
            empty_docs += 1
        queries = record.get("queries", [])
        if not isinstance(queries, list):
            raise ValueError(f"queries is not a list for {fc_id}")
        query_count += sum(bool(str(query).strip()) for query in queries)
    if empty_docs:
        raise ValueError(f"Found {empty_docs} records with empty documents")
    if require_queries and query_count == 0:
        raise ValueError("Dataset has no non-empty queries")
    return {"functions": len(records), "queries": query_count}


def strip_profile_from_doc(doc: str) -> str:
    """Remove the generated profile/task header while retaining R documentation."""
    text = (doc or "").strip()
    marker = re.search(r"(?:^|\n)\s*R Package\s*:", text, flags=re.IGNORECASE)
    if marker:
        return text[marker.start() :].lstrip()
    marker = re.search(r"\|\s*Function\s*:", text, flags=re.IGNORECASE)
    if marker:
        return text[marker.end() :].strip()
    return text


def profile_to_text(profile: Any, task_type: str | None = None) -> str:
    if isinstance(profile, str):
        try:
            profile = json.loads(profile)
        except json.JSONDecodeError:
            pass
    if not profile:
        return ""
    text = f"Data Constraints: {json.dumps(profile, ensure_ascii=False, sort_keys=True)}."
    if task_type:
        text += f" Task: {task_type}."
    return text


def build_doc(record: Dict[str, Any], variant: str) -> str:
    raw_doc = str(record.get("ground_truth_doc") or record.get("document") or "")
    profile_text = profile_to_text(record.get("data_profile"), record.get("task_type"))
    doc_only = strip_profile_from_doc(raw_doc)
    if variant in {"full", "stored_full"}:
        return raw_doc.strip()
    if variant == "doc_only":
        return doc_only
    if variant == "profile_only":
        return profile_text
    if variant == "profile_plus_doc":
        return f"{profile_text}\n{doc_only}".strip()
    raise ValueError(f"Unknown document variant: {variant}")


def clean_profile_terms(query: str) -> str:
    text = PROFILE_TERMS_RE.sub("", query or "")
    text = re.sub(r"\s+([,.;:])", r"\1", text)
    return re.sub(r"\s{2,}", " ", text).strip()


def build_query(query: str, record: Dict[str, Any], variant: str) -> str:
    text = str(query or "").strip()
    if variant == "raw":
        return text
    if variant == "cleaned":
        return clean_profile_terms(text)
    raise ValueError(f"Unknown query variant: {variant}")


def corpus_from_records(records: Sequence[Dict[str, Any]], doc_variant: str) -> Dict[str, str]:
    corpus = {}
    for record in records:
        fc_id = get_fc_id(record)
        if fc_id in corpus:
            raise ValueError(f"Duplicate corpus fc_id: {fc_id}")
        corpus[fc_id] = build_doc(record, doc_variant)
    return corpus


def flatten_for_ir(
    test_records: Sequence[Dict[str, Any]],
    corpus_records: Sequence[Dict[str, Any]],
    query_variant: str = "raw",
    doc_variant: str = "full",
) -> Tuple[Dict[str, str], Dict[str, str], Dict[str, set[str]]]:
    """Build an IR task with test queries searching the explicitly supplied corpus."""
    corpus = corpus_from_records(corpus_records, doc_variant)
    queries: Dict[str, str] = {}
    relevant_docs: Dict[str, set[str]] = {}
    for record in test_records:
        fc_id = get_fc_id(record)
        if fc_id not in corpus:
            raise ValueError(f"Positive document {fc_id} is absent from the evaluation corpus")
        for index, query in enumerate(record.get("queries", [])):
            text = build_query(query, record, query_variant)
            if len(text) < 2:
                continue
            qid = f"{fc_id}__q{index}"
            queries[qid] = text
            relevant_docs[qid] = {fc_id}
    if not queries:
        raise ValueError("No evaluable queries")
    return queries, corpus, relevant_docs


def sha256_strings(values: Iterable[str]) -> str:
    digest = hashlib.sha256()
    for value in sorted(map(str, values)):
        digest.update(value.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def bootstrap_mean_ci(values: Sequence[float], seed: int = 42, n_bootstrap: int = 2000):
    if not values:
        return None, None
    rng = random.Random(seed)
    means = []
    for _ in range(n_bootstrap):
        means.append(sum(rng.choice(values) for _ in values) / len(values))
    means.sort()
    return means[int(0.025 * n_bootstrap)], means[min(n_bootstrap - 1, int(0.975 * n_bootstrap))]


def wilson_interval(successes: int, total: int, z: float = 1.96):
    if total <= 0:
        return None, None
    proportion = successes / total
    denominator = 1 + z * z / total
    center = (proportion + z * z / (2 * total)) / denominator
    margin = z * math.sqrt(proportion * (1 - proportion) / total + z * z / (4 * total * total)) / denominator
    return center - margin, center + margin
