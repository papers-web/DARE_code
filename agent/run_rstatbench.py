import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path


AGENT_DIR = Path(__file__).resolve().parent
if str(AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(AGENT_DIR))

from cache import Cache
from data_agent import DataScienceAgent
from jupyter_sandbox import JupyterSandbox
from openai import OpenAI
from prompts import DSAgent_PROMPT_R, DSAgent_PROMPT_R_with_rag
from retriever import DareRetriever, ROOT


def select_query(raw_queries):
    if isinstance(raw_queries, list):
        if not raw_queries:
            raise ValueError("queries list is empty")
        return raw_queries[0]
    if isinstance(raw_queries, str):
        return raw_queries
    raise TypeError(f"Unsupported queries type: {type(raw_queries).__name__}")


def resolve_data_path(data_root, task_id):
    task_root = Path(data_root) / str(task_id)
    nested_data = task_root / "data"
    if nested_data.is_dir():
        return nested_data.resolve()
    if task_root.is_dir():
        return task_root.resolve()
    legacy_root = Path(data_root) / f"id{task_id}"
    if legacy_root.is_dir():
        return legacy_root.resolve()
    raise FileNotFoundError(f"No data directory found for task {task_id}")


def package_hint(packages):
    if isinstance(packages, str):
        names = [packages]
    else:
        names = list(packages or [])
    if not names:
        return ""
    joined = ", ".join(names)
    return (
        f"\nHint: The relevant R package(s) are {joined}. All required packages "
        "are installed; do not reinstall them."
    )


def parse_target_ids(value):
    if not value:
        return None
    return {int(item.strip()) for item in value.split(",") if item.strip()}


def task_log_prefix(args, task_id):
    safe_model = args.model.replace("/", "_")
    model_dir = Path(args.log_path) / args.model
    model_dir.mkdir(parents=True, exist_ok=True)
    return model_dir / f"{safe_model}_{task_id}"


def build_system_prompt(args, task, data_path, working_path, document=None):
    values = {
        "data_path": str(data_path),
        "working_path": str(working_path),
    }
    if not args.retrieval:
        return DSAgent_PROMPT_R.format(**values)

    return (
        DSAgent_PROMPT_R_with_rag.format(**values)
        + "\n\n======System Retrieval======\n"
        + document
        + package_hint(task.get("package"))
    )


def save_aggregate(args, workflow):
    Path(args.log_path).mkdir(parents=True, exist_ok=True)
    date_str = datetime.now().strftime("%Y%m%d")
    safe_model = args.model.replace("/", "_")
    output = Path(args.log_path) / f"{safe_model}_{date_str}_all.json"
    records = {}
    model_dir = Path(args.log_path) / args.model
    for task_log in model_dir.glob("*_log.json"):
        try:
            record = json.loads(task_log.read_text(encoding="utf-8"))
            records[int(record["id"])] = record
        except (OSError, ValueError, KeyError):
            continue
    for record in workflow:
        if "id" in record:
            records[int(record["id"])] = record
    merged = [records[task_id] for task_id in sorted(records)]
    output.write_text(json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Aggregate log saved to: {output}")


def run_workflow(args):
    tasks = json.loads(Path(args.qra_path).read_text(encoding="utf-8"))
    targets = parse_target_ids(args.target_ids)
    if targets is not None:
        tasks = [task for task in tasks if int(task["id"]) in targets]
    if args.limit is not None:
        tasks = tasks[: args.limit]

    if not tasks:
        raise RuntimeError("No tasks selected")

    retriever = DareRetriever(device=args.retriever_device) if args.retrieval else None
    client = OpenAI(
        api_key=args.api_key,
        base_url=args.base_url,
        default_headers={"User-Agent": args.user_agent},
    )
    workflow = []
    print(
        json.dumps(
            {
                "model": args.model,
                "base_url": args.base_url,
                "qra_path": str(args.qra_path),
                "task_count": len(tasks),
                "retrieval": args.retrieval,
                "top_k": args.top_k if args.retrieval else 0,
                "log_path": args.log_path,
                "max_iterations": args.max_it,
                "timeout": args.time_out,
            },
            indent=2,
        )
    )

    for index, task in enumerate(tasks, start=1):
        task_id = int(task["id"])
        log_prefix = task_log_prefix(args, task_id)
        completed_log = Path(str(log_prefix) + "_log.json")
        error_log = Path(str(log_prefix) + "_error.txt")
        if args.resume and completed_log.exists():
            try:
                existing_record = json.loads(completed_log.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                existing_record = None
            if (
                existing_record
                and existing_record.get("finished")
                and bool(existing_record.get("retrieval")) == args.retrieval
            ):
                workflow.append(existing_record)
                print(f"[{index}/{len(tasks)}] Skip completed task {task_id}")
                continue

        started = time.perf_counter()
        working_path = Path(
            Cache(base_path=str(Path(args.session_path).resolve())).session_cache_path
        )
        try:
            data_path = resolve_data_path(args.data_path, task_id)
            query = select_query(task["queries"])
            retrieved_ids = []
            document = None
            if retriever is not None:
                retrieved_ids, metadatas = retriever.retrieve(query, top_k=args.top_k)
                document = retriever.format_records(metadatas)

            system_prompt = build_system_prompt(
                args,
                task,
                data_path=data_path,
                working_path=working_path,
                document=document,
            )
            if args.retrieval:
                query += "\nHint: Use the provided tools to solve the problem."

            print(f"\n[{index}/{len(tasks)}] Running task {task_id}")
            with JupyterSandbox(args.time_out, kernel_name="ir") as sandbox:
                agent = DataScienceAgent(
                    client=client,
                    model=args.model,
                    system_prompt=system_prompt,
                    max_iterations=args.max_it,
                    is_multimodal=False,
                    language="r",
                )
                agent.reset_notebook_buffer()
                log_json, final_report = agent.run(
                    user_input=query,
                    working_path=str(working_path),
                    jupyter_sandbox=sandbox,
                    verbose=True,
                )
                notebook_path = Path(str(log_prefix) + "_code.ipynb")
                agent.save_notebook(str(notebook_path))

            duration = round(time.perf_counter() - started, 2)
            log_json.update(
                {
                    "id": task_id,
                    "model": args.model,
                    "fc_id": task.get("fc_id"),
                    "retrieval": args.retrieval,
                    "retrieved_fc_ids": retrieved_ids,
                    "log_path": str(log_prefix),
                    "working_path": str(working_path),
                    "notebook_path": str(notebook_path),
                    "duration": duration,
                }
            )
            workflow.append(log_json)
            completed_log.write_text(
                json.dumps(log_json, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            error_log.unlink(missing_ok=True)
            Path(str(log_prefix) + "_final_report.txt").write_text(
                final_report, encoding="utf-8"
            )
            print(f"Task {task_id} finished in {duration:.2f}s")
        except Exception as exc:
            duration = round(time.perf_counter() - started, 2)
            error_record = {
                "id": task_id,
                "model": args.model,
                "fc_id": task.get("fc_id"),
                "retrieval": args.retrieval,
                "finished": False,
                "error": repr(exc),
                "duration": duration,
            }
            workflow.append(error_record)
            error_log.write_text(repr(exc), encoding="utf-8")
            print(f"Task {task_id} failed after {duration:.2f}s: {exc!r}")

        save_aggregate(args, workflow)

    save_aggregate(args, workflow)
    return workflow


def build_parser():
    parser = argparse.ArgumentParser(description="Run RCodingAgent on RStatBench tasks")
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--api_key", default=os.environ.get("R_AGENT_API_KEY"), help=argparse.SUPPRESS
    )
    parser.add_argument("--base_url", required=True)
    parser.add_argument("--user_agent", default="curl/8.7.1")
    parser.add_argument("--qra_path", default=ROOT / "data/rstatbench/rstatbench_tasks.json")
    parser.add_argument("--data_path", default=ROOT / "data/rstatbench/files")
    parser.add_argument("--log_path", required=True)
    parser.add_argument("--session_path", default="outputs/sessions")
    parser.add_argument("--max_it", type=int, default=20)
    parser.add_argument("--time_out", type=int, default=6000)
    parser.add_argument("--target_ids")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--retrieval", action="store_true", help="Enable DARE function retrieval")
    parser.add_argument("--top_k", type=int, default=1, help="Number of functions to retrieve")
    parser.add_argument("--retriever_device", default="cpu")
    parser.add_argument("--resume", action="store_true")
    return parser


if __name__ == "__main__":
    parsed_args = build_parser().parse_args()
    if not parsed_args.api_key:
        raise SystemExit("R_AGENT_API_KEY or --api_key is required")
    run_workflow(parsed_args)
