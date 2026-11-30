import os
from pathlib import Path
from .config import load, HERE, METHOD
from harness.hipporag2.common import bootstrap, write, now, read


def result_class(output):
    import math
    from harness.hipporag2.common import read
    from harness.camroll.completion import terminal_artifacts
    from evaluation.camact_eval.schema import validate_evaluation_result_document
    path=Path(output)/'result.json'
    if not path.exists(): return 'interrupted'
    document=read(path); validate_evaluation_result_document(document)
    if len(document['evaluations'])!=1: raise ValueError('Expected one task score')
    row=document['evaluations'][0]
    if row['method']!=METHOD: raise ValueError('Wrong result method')
    if row.get('evaluation_infrastructure_failure') or row.get('infrastructure_failure'):
        return 'infrastructure_failure'
    if row.get('comparable') is not True or not isinstance(row.get('score'),(int,float)) or not math.isfinite(row['score']):
        return 'infrastructure_failure'
    if not terminal_artifacts(Path(output)/'runs/execution/standard_run_artifacts.jsonl'):
        return 'interrupted'
    return 'scored'


def task_run(config_path,user,task,output,benchmark_root=None):
    bootstrap()
    from harness.baseline import cli
    from .model_identity import install as identity
    identity(cli)
    from benchmark.paths import validate_release
    config=load(config_path, benchmark_root=benchmark_root)
    validate_release(config['formal']['benchmark_root'])
    os.environ['HIPPO_RAG_CONFIG']=str(Path(config['config_path']))
    os.environ['CAMROLL_PROVIDER_HEALTH_DIR'] = str(Path(output).parent / 'provider-health')
    cli.BENCHMARK_ROOT=Path(config['formal']['benchmark_root'])
    cli.OBSERVED_RUNNER=HERE/'worker.py'
    from harness.hipporag2.process import run_process
    cli._run_process=lambda command,environment,timeout:run_process(config,command,environment,timeout)
    original_normalize=cli._normalise_artifact
    def normalize(*args,**kwargs):
        artifact,target=original_normalize(*args,**kwargs)
        artifact.method=METHOD
        artifact.diagnostics.update(harness=METHOD,retrieval='task-initial official retrieve top10',native_task_business_tools=True,initial_original_images=True)
        artifact.write(target);artifact.write(Path(args[0])/'standard_run_artifact.json')
        return artifact,target
    cli._normalise_artifact=normalize
    original_document=cli._run_document
    def run_document(*args,**kwargs):
        cfg,doc=original_document(*args,**kwargs)
        cfg['canonical_baseline'].update(prompt_history_tools_modified=True,
            adaptation='Initial one-shot HippoRAG2 Top10 captions and original images; Task business tools and canonical prompt/history')
        cfg.update(harness=METHOD,roles={k:v for k,v in config['roles'].items() if k!='memory_vlm'},
                   effective_budget=config['effective_budget'])
        doc.update(method=METHOD,experiment_type='task-initial-multimodal-rag-business-tools')
        return cfg,doc
    cli._run_document=run_document
    from harness.common import artifacts
    from .evaluation import evaluate_artifacts
    artifacts.evaluate_artifacts=lambda source,benchmark_root,**kwargs:evaluate_artifacts(source,cli.BENCHMARK_ROOT,**kwargs)
    effective_formal=config['formal']
    effective_formal['roles']['agent']['model']=config['tested_agent_model']
    effective_path=Path(output).parent/(Path(output).name+'-effective-formal-config.json')
    write(effective_path,effective_formal)
    args=cli.build_parser().parse_args(['run','--config',str(effective_path),'--user-id',user,
        '--benchmark-root',str(cli.BENCHMARK_ROOT),'--tasks',task,'--parallel','1','--judge','env','--task-retry-attempts',
        str(config['limits']['infrastructure_attempts']),'--run-dir',str(output),'--token-tracking','--save-artifacts'])
    try:
        code=cli.cmd_run(args)
    finally:
        from harness.hipporag2.accounting import collect
        collect(output,Path(output)/'token_usage/roles.json')
    classification=result_class(output)
    write(Path(output)/'task_completion.json',{'classification':classification,'at':now()})
    return code if classification=='scored' else 3


