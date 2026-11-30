"""Formal subprocess boundary. No execution of an evaluated Agent."""
from pathlib import Path
import argparse
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--benchmark-root", type=Path, required=True)
    parser.add_argument("--judge", choices=["env", "off", "replay"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    from evaluation.camact_eval.scoring_policy import LEGACY, POLICIES
    parser.add_argument("--scoring-policy", choices=POLICIES, default=LEGACY)
    parser.add_argument("--scoring-projection", type=Path)
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 13):
        raise RuntimeError("Formal CamAct evaluation requires Python 3.13")
    from evaluation.camact_eval.environment import evaluation_environment
    environment = evaluation_environment(require_formal=True)
    from evaluation.camact_eval.adapters import adapt_source
    from evaluation.camact_eval.evaluator import UnifiedEvaluator
    from evaluation.camact_eval.aggregation import aggregate_results
    from evaluation.camact_eval.schema import validate_evaluation_result_document
    from benchmark.paths import validate_release, use_dataset
    benchmark_root = validate_release(args.benchmark_root)
    with use_dataset(benchmark_root):
        artifacts = adapt_source(args.input, adapter="external", benchmark_root=benchmark_root)
    from harness.common.output_caps import configure_output_caps
    output_caps = configure_output_caps(args.input) if args.judge == "env" else {}
    if output_caps:
        environment['role_output_caps'] = output_caps
    results = UnifiedEvaluator(benchmark_root, judge=args.judge,
                               scoring_policy=args.scoring_policy,
                               scoring_projection=args.scoring_projection).evaluate_many(artifacts)
    document = {"schema_version": "camact.standard_evaluation_result.v1", "adapter": "external",
                "source": str(args.input), "judge": args.judge, "evaluations": results,
                "summary": aggregate_results(artifacts, results),
                "evaluation_environment": environment}
    # A provider may echo its key in a free-text decision reason. Keep the
    # original decisions for grading, but never write that value to even the
    # temporary score artifact.
    from harness.common.roles import public_config
    from benchmark.evaluator.judge import JudgeSettings
    settings = JudgeSettings.from_environment() if args.judge == "env" else None
    document = public_config(document, secrets=(settings.api_key,) if settings else ())
    validate_evaluation_result_document(document)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
