"""CLI entry point to run the campaign recommendation agent and write output.csv."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from agent import CampaignAgent
from llm_client import DEFAULT_TEXT_MODEL, OllamaClient, UsageTracker
from tools import DataWarehouse


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = REPO_ROOT / "dataset" / "marketing_requests.csv"
DEFAULT_OUTPUT = REPO_ROOT / "output.csv"
DEFAULT_TRACES = Path(__file__).resolve().parent / "traces"
DEFAULT_USAGE_JSON = Path(__file__).resolve().parent / "evaluation" / "last_run_usage.json"

CSV_HEADER = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]


def run_pipeline(
    input_csv: Path,
    output_csv: Path,
    model: str = DEFAULT_TEXT_MODEL,
    limit: int | None = None,
    case_ids: list[str] | None = None,
    trace_dir: Path = DEFAULT_TRACES,
    resume: bool = False,
    usage_out: Path = DEFAULT_USAGE_JSON,
) -> None:
    with input_csv.open("r", encoding="utf-8", newline="") as f:
        requests = list(csv.DictReader(f))

    if case_ids:
        wanted = set(case_ids)
        requests = [r for r in requests if r["case_id"] in wanted]
    if limit is not None:
        requests = requests[:limit]

    existing_by_id: dict[str, dict[str, str]] = {}
    if resume and output_csv.exists():
        with output_csv.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                existing_by_id[row["case_id"]] = row

    tracker = UsageTracker()
    client = OllamaClient(tracker=tracker)
    warehouse = DataWarehouse()
    agent = CampaignAgent(warehouse=warehouse, client=client, model=model, trace_dir=trace_dir)

    results: list[dict[str, str]] = []
    try:
        total = len(requests)
        for idx, req in enumerate(requests, 1):
            cid = req["case_id"]
            if resume and cid in existing_by_id and (trace_dir / f"{cid}.json").exists():
                results.append(existing_by_id[cid])
                try:
                    t_data = json.loads((trace_dir / f"{cid}.json").read_text(encoding="utf-8"))
                    for st in t_data.get("steps") or []:
                        u = st.get("usage")
                        if isinstance(u, dict) and u.get("model"):
                            tracker.record(
                                u["model"],
                                int(u.get("prompt_tokens") or 0),
                                int(u.get("completion_tokens") or 0),
                                float(u.get("duration_s") or 0.0),
                                error=False,
                            )
                except Exception:
                    pass
                tracker.increment_requests(1)
                continue

            rec = agent.run_case(req)
            results.append(rec)
            tracker.increment_requests(1)

            # Flush incrementally so progress is preserved on long runs
            _write_csv(output_csv, results)
            tracker.save(usage_out)

            if idx % 10 == 0 or idx == total:
                s = tracker.summary()["totals"]
                print(
                    f"[{idx}/{total}] {cid} | tokens={s['total_tokens']} | elapsed={s['total_duration_s']}s",
                    flush=True,
                )
    finally:
        _write_csv(output_csv, results)
        tracker.save(usage_out)
        client.close()


def _write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_HEADER, lineterminator="\n")
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in CSV_HEADER})


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the campaign allocation & creative recommendation agent.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--model", type=str, default=DEFAULT_TEXT_MODEL)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--case-ids", nargs="*", default=None)
    parser.add_argument("--trace-dir", type=Path, default=DEFAULT_TRACES)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--usage-out", type=Path, default=DEFAULT_USAGE_JSON)
    args = parser.parse_args()

    run_pipeline(
        input_csv=args.input,
        output_csv=args.output,
        model=args.model,
        limit=args.limit,
        case_ids=args.case_ids,
        trace_dir=args.trace_dir,
        resume=args.resume,
        usage_out=args.usage_out,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
