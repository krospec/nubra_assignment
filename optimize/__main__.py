from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

from optimize.runner import optimize_project


ROOT = Path(__file__).resolve().parents[1]


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Choose a budgeted model combination for the compliance pipeline.",
        epilog=(
            "Quality = accuracy * (1 - hallucination_rate). "
            "Model prices are ranked using 80% input-token and 20% output-token cost."
        ),
    )
    parser.add_argument(
        "--eval",
        dest="eval_path",
        type=Path,
        default=ROOT / "eval" / "scenarios.jsonl",
        help="Evaluation scenarios in JSONL format",
    )
    parser.add_argument(
        "--min-quality",
        type=float,
        default=0.8,
        help="Minimum full-evaluation quality target (default: 0.8)",
    )
    parser.add_argument(
        "--budget-usd",
        type=float,
        default=5.0,
        help="Hard total LLM spend cap across the search (default: 5.0)",
    )
    parser.add_argument(
        "--models",
        type=Path,
        default=ROOT / "config" / "models.yaml",
        help="Available models and per-step candidate routes",
    )
    parser.add_argument(
        "--pages",
        type=Path,
        default=ROOT / "data" / "index" / "clean_pages.jsonl",
        help="Cleaned pages used to verify citation quotes",
    )
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=ROOT / "data" / "index",
        help="Hybrid search index directory",
    )
    parser.add_argument(
        "--search-config",
        type=Path,
        default=ROOT / "config" / "search.yaml",
        help="Search configuration",
    )
    parser.add_argument(
        "--pipeline-config",
        type=Path,
        default=ROOT / "config" / "pipeline.yaml",
        help="Pipeline generation and request settings",
    )
    parser.add_argument(
        "--selected",
        type=Path,
        default=ROOT / "config" / "selected.yaml",
        help="Selected-model output YAML",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=ROOT / "reports" / "optimize.csv",
        help="Combination metrics CSV output",
    )
    parser.add_argument(
        "--screen-size",
        type=int,
        default=6,
        help="Number of scenarios for initial screening (default: 6)",
    )
    args = parser.parse_args()
    if not math.isfinite(args.min_quality) or not 0 <= args.min_quality <= 1:
        parser.error("--min-quality must be between 0 and 1")
    if not math.isfinite(args.budget_usd) or args.budget_usd <= 0:
        parser.error("--budget-usd must be finite and positive")
    if args.screen_size <= 0:
        parser.error("--screen-size must be positive")
    return args


def main() -> int:
    args = _arguments()
    try:
        outcome = optimize_project(
            scenarios_path=args.eval_path,
            models_path=args.models,
            pages_path=args.pages,
            index_directory=args.index_dir,
            search_config_path=args.search_config,
            pipeline_config_path=args.pipeline_config,
            min_quality=args.min_quality,
            budget_usd=args.budget_usd,
            screen_size=args.screen_size,
            selected_path=args.selected,
            report_path=args.report,
            progress=lambda message: print(message, flush=True),
        )
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Optimizer failed: {error}", file=sys.stderr)
        return 1

    state = "passed" if outcome.passed else "best effort; quality target not met"
    if outcome.budget_exhausted:
        state += "; search budget exhausted"
    print(
        f"Selection {state}: quality={outcome.metrics.quality:.3f}, "
        f"accuracy={outcome.metrics.accuracy:.3f}, "
        f"hallucination_rate={outcome.metrics.hallucination_rate:.3f}, "
        f"cost/answer=${outcome.metrics.cost_per_answer_usd:.6f}, "
        f"search_spend=${outcome.search_cost_usd:.6f}"
    )
    print(f"Selected models: {outcome.selected_models}")
    print(f"Wrote {args.selected} and {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
