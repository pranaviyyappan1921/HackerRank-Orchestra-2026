# Campaign Budget & Creative Recommendation Agent

An end-to-end tool-calling AI agent and evaluation suite for the **Are the Campaigns Working?** challenge, built using local Ollama LLM/VLM models (`qwen2.5:7b` for structured reasoning/orchestration and `qwen2.5vl:3b` for multimodal image/carousel/video inspection) backed by deterministic SQLite evidence tools and constrained budget optimization.

## Architecture

- **`main.py`**: CLI entry point that processes requests from `dataset/marketing_requests.csv`, writes `output.csv` at the repository root, records scored per-case agent traces under `traces/`, and saves token/latency metrics to `evaluation/last_run_usage.json`.
- **`agent.py` (`CampaignAgent`)**: Multi-step tool-calling agent:
  1. Retrieves the campaign brief and `as_of`-filtered delivery, outcome, secondary metric, and `ad_limits` records.
  2. Solves preliminary constraint-verified budget allocations and determines whether additional inspection tools (`get_ab_comparisons`, `get_video_segments`, `get_creative_and_peer_context`) are needed for the request.
  3. Synthesizes `creative_recommendations_json`, `comparisons_json`, `evidence_refs_json`, and `rationale` strictly from retrieved tool outputs, then runs final deterministic verification and allocation reconciliation.
- **`tools.py` (`DataWarehouse`)**: Read-only SQLite + Markdown + VLM-cache query layer enforcing strict `as_of` cutoffs (`delivery_date <= as_of`, `reported_on <= as_of`, `effective_on <= as_of`), latest settled report resolution, secondary metric limit checks (`<=` / `>=`), hierarchical scope & ad cap enforcement, and exclusive reservation / block-quote handling.
- **`media_analyzer.py`**: Extracts timestamped keyframes from `.mp4` videos via `ffmpeg` (aligned with `video_segment_metrics.sqlite`) and inspects `.jpg` / carousel / storyboard images using `qwen2.5vl:3b`, caching visual analyses in `cache/media_catalog.json`.
- **`llm_client.py`**: Thread-safe Ollama HTTP client with JSON format enforcement, retry handling, and token/cost tracking (`UsageTracker`).
- **`evaluation/main.py`**: Hybrid deterministic + optional LLM-as-a-judge evaluator auditing **Evidence** (cutoff adherence, source citation validity), **Reasoning** (metric consistency, A/B comparison structure, test budget/deadline alignment), and **Decision** (eligibility, secondary limits, scope/ad caps, budget reconciliation), generating `evaluation/evaluation.md` and `evaluation/usage_report.md`.

## Setup

1. Ensure **Ollama** is installed and running locally (`ollama serve`), with `qwen2.5:7b` and `qwen2.5vl:3b` pulled, and `ffmpeg`/`ffprobe` available on `PATH`.
2. Create a Python 3.12+ virtual environment and install dependencies:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r code/requirements.txt
```

## Reproducing `output.csv` and Evaluation Reports

1. *(Optional, pre-cached in `code/cache/media_catalog.json`)* Populate multimodal creative descriptions:

```bash
python code/media_analyzer.py
```

2. Run the agent across all 500 scored requests in `dataset/marketing_requests.csv` to generate `output.csv` at the repository root:

```bash
python code/main.py
```

3. Run the evaluator to generate `code/evaluation/evaluation.md` and `code/evaluation/usage_report.md`:

```bash
python code/evaluation/main.py
```

*(Pass `--llm-judge` to `code/evaluation/main.py` to include per-case Ollama semantic review alongside deterministic audits.)*

## How Comparisons Are Used

- **Completed A/B tests (`status: "analyzed"`):** Retrieved from `ab_tests.sqlite` with `reported_on <= as_of`. The agent inspects `assignment_method`, `changed_element`, and `held_fixed` to verify whether an observed lift isolates a single creative element or reflects confounded multi-variable changes (or non-disjoint re-exposures across multi-delivery arms).
- **Proposed follow-up tests (`status: "proposed"`):** When the request asks for a future test or more evidence, the agent specifies `arms`, `varied`, `held_fixed`, and a quantitative `decision_rule` tied to the primary and secondary metrics, plus `estimated_cost_usd`, `available_for_test_usd`, `fits_budget`, and `fits_deadline` when test pricing or decision dates are given.

## How the Evaluator Reviews Decisions

`code/evaluation/main.py` checks every scored `case_id` across three dimensions:
1. **Evidence:** Verifies agent trace completeness, valid `source_id` references, and zero leakage of records dated after `as_of`.
2. **Reasoning:** Recomputes `decision_metrics_json` from SQLite records to verify primary/secondary statuses and `meets_limit` flags, audits `comparisons_json` schema and test budget alignment, and optionally checks rationale/question alignment via LLM-as-a-judge.
3. **Decision:** Verifies JSON schema compliance, scope eligibility, secondary limit compliance, `scope.max_spend_usd` and `ad_limits.max_spend_usd` caps, and exact budget reconciliation (`allocations + unallocated_budget_usd == budget_usd`).

## Nondeterminism & Reproducibility Notes

- Local inference runs with `temperature=0.0` to minimize variance, though minor wording differences in `rationale`, `creative_recommendations_json`, and `comparisons_json` descriptions can occur across Ollama versions or GPU backends.
- Numerical metrics (`decision_metrics_json`), constraint checks, and verified budget splits (`allocations_json`, `unallocated_budget_usd`) are deterministically verified by `tools.py` after model tool-parameter selection.
