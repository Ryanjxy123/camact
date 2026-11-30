"""External runner for the canonical Python 3.13 scorer, with CamRoll decoding."""
from contextlib import nullcontext
import json
import os
from pathlib import Path
import subprocess

from .common import HERE, write


def evaluate_artifacts(source, benchmark_root, *, judge_role=None, judge_mode='env', output=None,
                       evaluation_python=None, scoring_policy='camact.scoring.legacy.v1', scoring_projection=None):
    from harness.common.artifacts import evaluation_executable
    from harness.common.roles import judge_environment, public_config
    from evaluation.camact_eval.schema import validate_evaluation_result_document
    from evaluation.camact_eval.scoring_policy import validate_policy
    if judge_mode == 'env' and judge_role is None:
        raise ValueError('Formal Judge configuration must be explicit')
    source = Path(source).resolve()
    output = Path(output).resolve() if output else source.parent / 'evaluation/result.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    executable = evaluation_executable(evaluation_python)
    command = [executable, '-B', str(HERE / 'score.py'), '--input', str(source),
               '--benchmark-root', str(Path(benchmark_root).resolve()), '--judge', judge_mode,
               '--output', str(output), '--scoring-policy', validate_policy(scoring_policy)]
    if scoring_projection:
        command.extend(['--scoring-projection', str(Path(scoring_projection).resolve())])
    secrets = [judge_role.get('api_key', '')] if judge_role else []
    with (judge_environment(judge_role) if judge_mode == 'env' else nullcontext()):
        completed = subprocess.run(command, env=os.environ.copy(), capture_output=True, text=True)
    write(output.parent / 'evaluator_invocation.json', {'argv': command, 'returncode': completed.returncode,
          'required_python': '3.13', 'canonical_score_entrypoint': 'harness.common.score_run.main',
          'camroll_input_decoder': 'harness.camroll.evidence',
          'stderr': public_config(completed.stderr, secrets=secrets)})
    if completed.returncode:
        raise RuntimeError('CamRoll formal evaluation failed; inspect evaluator_invocation.json')
    document = json.loads(output.read_text())
    validate_evaluation_result_document(document)
    return document
