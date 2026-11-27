"""Summarize measured RStatBench run times, agent steps, and token usage."""

import argparse
import csv
import json
import math
import re
import sys
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
from statistics import mean, median, quantiles


STEP = re.compile(r"(?m)^\[Agent\] step \d+: call LLM")
MODE = ("off", "on")


def read_runs(inputs):
    seen = set()
    for path in inputs:
        files = sorted(path.glob("*_all.json")) if path.is_dir() else [path]
        if not files:
            raise ValueError(f"No aggregate logs in {path}")
        for file in files:
            records = json.loads(file.read_text(encoding="utf-8"))
            if not isinstance(records, list) or not records:
                raise ValueError(f"Expected a non-empty list of runs in {file}")
            fallback_model = re.sub(r"_\d{8}_all$", "", file.stem)
            for record in records:
                model = record.get("model") or fallback_model
                retrieval = record.get("retrieval")
                if isinstance(retrieval, bool):
                    mode = "on" if retrieval else "off"
                elif record.get("retrieval_mode") in MODE:
                    mode = record["retrieval_mode"]
                else:
                    raise ValueError(f"Unknown retrieval flag in {file}: {retrieval!r}")
                task = int(record["id"])
                key = (model, mode, task)
                if key in seen:
                    raise ValueError(f"Duplicate run {key}; select one log per model and mode")
                seen.add(key)

                seconds = record.get("duration")
                if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < 0:
                    raise ValueError(f"Invalid duration in {file}: task {task}")
                reasoning = record.get("reasoning")
                steps = len(STEP.findall(reasoning)) if isinstance(reasoning, str) else None
                tokens = (record.get("token_usage") or {}).get("total_tokens")
                if tokens is not None and (type(tokens) is not int or tokens < 0):
                    raise ValueError(f"Invalid token usage in {file}: task {task}")
                yield model, mode, (seconds, steps, tokens, record.get("finished") is True)


def summarize(runs):
    groups = defaultdict(list)
    for model, mode, sample in runs:
        groups[mode, model].append(sample)
        groups[mode, ""].append(sample)

    for (mode, model), samples in sorted(groups.items()):
        durations = [row[0] for row in samples]
        steps = [row[1] for row in samples if row[1] is not None]
        tokens = [row[2] for row in samples if row[2] is not None]
        p90 = quantiles(durations, n=10, method="inclusive")[-1] if len(durations) > 1 else durations[0]
        yield {
            "retrieval": mode,
            "model": model or "all_models",
            "runs": len(samples),
            "finished_runs": sum(row[3] for row in samples),
            "mean_seconds": mean(durations),
            "median_seconds": median(durations),
            "p90_seconds": p90,
            "runs_with_steps": len(steps),
            "mean_steps": mean(steps) if steps else None,
            "runs_with_token_usage": len(tokens),
            "mean_total_tokens": mean(tokens) if tokens else None,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "logs", type=Path, nargs="+", help="Aggregate JSON files or directories containing *_all.json"
    )
    parser.add_argument("--output", type=Path, help="Output CSV path (default: stdout)")
    args = parser.parse_args()
    try:
        rows = list(summarize(read_runs(args.logs)))
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
        target = args.output.open("x", encoding="utf-8", newline="") if args.output else nullcontext(sys.stdout)
        with target as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
