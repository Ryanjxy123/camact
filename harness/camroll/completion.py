"""Task completion requires a canonical grade and a proven terminal Episode."""
import math
from pathlib import Path

from .common import ROOT, read


def terminal_artifacts(index, benchmark_root=None):
    from evaluation.camact_eval.adapters import adapt_source
    from evaluation.camact_eval.evaluator import _submission
    from benchmark.services.episode import episode_error
    artifacts = adapt_source(Path(index), adapter='external',
                             benchmark_root=Path(benchmark_root or ROOT / 'benchmark'))
    return bool(artifacts) and all(a.trajectory_class in {'finished', 'agent_failure'}
        and episode_error(_submission(a), a.final_state) is None for a in artifacts)


def result_class(output, *, user=None, task_id=None, benchmark_root=None):
    from evaluation.camact_eval.schema import validate_evaluation_result_document
    output = Path(output)
    if not (output / 'result.json').is_file():
        return 'interrupted'
    document = read(output / 'result.json')
    validate_evaluation_result_document(document)
    rows = document['evaluations']
    if len(rows) != 1 or rows[0].get('method') != 'camroll':
        raise ValueError('Task result identity mismatch')
    row = rows[0]
    if (user and row['user_id'] != user) or (task_id and row['task_id'] != task_id):
        raise ValueError('Task result identity mismatch')
    if row.get('failure_type') == 'evidence_unknown' or (row.get('visual_evidence_audit') or {}).get('status') == 'evidence_unknown':
        return 'evidence_unknown'
    if row.get('infrastructure_failure') or row.get('evaluation_infrastructure_failure') or row.get('status') == 'infrastructure_error':
        return 'infrastructure_failure'
    score = row.get('score')
    if type(score) not in (int, float) or not math.isfinite(score) or row.get('comparable') is not True:
        return 'infrastructure_failure'
    index = output / 'runs/execution/standard_run_artifacts.jsonl'
    if not index.is_file() or not terminal_artifacts(index, benchmark_root):
        return 'interrupted'
    return 'scored'


def require_completed(output, **identity):
    classification = result_class(output, **identity)
    if classification != 'scored':
        raise RuntimeError('task_not_validly_completed:' + classification)
    return classification
