"""Run CLAR with the canonical task runner and evaluator."""
import os
from pathlib import Path
import time

from benchmark.paths import project_path

from harness.clar.io import read, sha
from harness.clar.model_policy import verified_model_aliases
from .config import ClarConfig


def main(argv=None):
    from harness.baseline import cli as baseline
    parser = baseline.build_parser()
    args = parser.parse_args(argv)
    args._scorer_module = "harness.clar.score_entry"
    if args.command != 'run':
        return args.function(args)
    frozen = read(project_path(args.config) if args.config else baseline.DEFAULT_CONFIG, {})
    config = ClarConfig()
    os.environ['CAMACT_CLAR_TASK_START_MONOTONIC'] = str(time.monotonic())
    os.environ['CAMACT_CLAR_TASK_TIMEOUT_SECONDS'] = str(args.task_timeout or frozen.get('limits', {}).get('task_timeout_seconds', 1800))
    args.save_artifacts, args.token_tracking = True, True
    baseline.OBSERVED_RUNNER = Path(__file__).with_name('runner.py')
    original_document, original_normalize, original_result = baseline._run_document, baseline._normalise_artifact, baseline._task_result

    def document(*values, **kwargs):
        configuration, manifest = original_document(*values, **kwargs)
        configuration['clar'] = {'method': 'CLAR', **config.document(), 'extra_model_roles': 0}
        configuration['canonical_baseline'].update(prompt_history_tools_modified=True,
            system_prompt_modified=False, tool_schema_modified=False, tool_execution_modified=False,
            loop_modified=False, clar_only_output_recovery=True, full_history_retained=True)
        manifest.update(method='CLAR', clar=configuration['clar'])
        return configuration, manifest

    def normalize(*values, **kwargs):
        artifact, path = original_normalize(*values, **kwargs)
        artifact.method = 'CLAR'
        artifact.diagnostics['clar'] = {**config.document(),
            'state_source': 'public task, actual observations, explicit fallible Agent judgments',
            'source_sha256': {p.name: sha(p) for p in Path(__file__).parent.glob('*.py')}}
        artifact.write(path)
        artifact.write(Path(values[0]) / 'standard_run_artifact.json')
        return artifact, path

    def task_result(*values, **kwargs):
        result = original_result(*values, **kwargs)
        result['method'] = 'CLAR'
        return result

    baseline._run_document, baseline._normalise_artifact, baseline._task_result = document, normalize, task_result
    try:
        with verified_model_aliases(baseline):
            return args.function(args)
    finally:
        baseline._run_document, baseline._normalise_artifact, baseline._task_result = original_document, original_normalize, original_result


if __name__ == '__main__':
    raise SystemExit(main())
