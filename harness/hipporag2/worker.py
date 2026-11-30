"""Canonical loop with one initial caption/image context and Task business tools."""
import os
for _name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_name]='1'
import sys
from pathlib import Path
if __package__ in {None,''}:
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from harness.hipporag2.common import bootstrap, configure_process_memory, read, write, sha, append
bootstrap()
configure_process_memory()


def main():
    import hashlib
    from contextlib import contextmanager
    from harness.hipporag2.config import load, METHOD, FORBIDDEN
    from harness.hipporag2.multimodal import build, inspect_body
    from harness.hipporag2.readonly import install
    from harness.hipporag2.retrieval import retrieve, query_from_environment
    from benchmark_runner import run_model, mllm_adapter as provider, run_task
    from harness.camroll.clients import Ledger, usage_from_payload
    from harness.camroll.provider import json_request
    from harness.camroll.finalize import execution_only
    from harness.hipporag2.admission import request_slot
    from harness.hipporag2.resources import DiskGuard
    from harness.baseline.visual_wire import capture_json_http
    from harness.common.usage import integration
    from harness.common.usage.integration import task_scope
    argv=sys.argv[1:]
    def arg(name): return argv[argv.index(name)+1]
    config=load(os.environ['HIPPO_RAG_CONFIG'], benchmark_root=os.environ['CAMACT_BENCHMARK_ROOT'])
    install(Path(config['memory_root']), Path(config['index_root']))
    if '--model' in sys.argv:
        sys.argv[sys.argv.index('--model')+1]=config['tested_agent_model']
    user,task,session=arg('--user-id'),arg('--task'),Path(arg('--session-dir'))
    task_dir=Path(config['formal']['benchmark_root'])/'tasks'/user/task
    declared=read(task_dir/'tools.json')['tools']
    expected={r['name']:r for r in declared if r['name'] not in FORBIDDEN}
    forbidden=FORBIDDEN
    if forbidden.intersection(expected):
        raise ValueError('Unexpected CamRoll tool in Task declarations')
    base_runtime=run_model.RuntimeEnvironment
    class NativeTaskRuntime(base_runtime):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            # Keep exact published business declarations and the native Runtime
            # implementation. Omitted album tools cannot be called indirectly.
            self.tools={tool.name:tool.model_dump(exclude={'name'}) for tool in self.task.tools if tool.name in expected}
            write(session/'runtime_tool_manifest.json',self.tools)
            write(session/'context.json',self.agent_context())
            for name,definition in self.tools.items():
                if definition['input_schema']!=expected[name]['input_schema']:
                    raise ValueError('Task tool schema drift: '+name)
            self._persist()
    run_model.RuntimeEnvironment=NativeTaskRuntime
    original_history=run_model.initial_history
    evidence={'text':None,'requests':0,'manifest':None}
    def initial_history(environment):
        history=original_history(environment)
        text=retrieve(config,user,query_from_environment(environment),session)
        evidence['text']=text
        # Extend the initial current user message; all prior role-preserving
        # history, later Simulator messages and the canonical loop stay intact.
        blocks,manifest=build(read(session/'retrieval.json')['results'],session,user)
        evidence['manifest']=manifest
        history[-1]['content'].extend(blocks)
        write(session/'initial_agent_history.json',history)
        return history
    run_model.initial_history=initial_history
    original_prompt=run_model.system_prompt
    expected_tools=[]
    def system_prompt(*args,**kwargs):
        text=original_prompt(*args,**kwargs)
        tools=kwargs['tools']
        names=[r['function']['name'] for r in tools]
        if set(names)!=set(expected)|{'finish'} or forbidden.intersection(names):
            raise ValueError('Agent tool allowlist mismatch')
        for row in tools:
            function=row['function']; name=function['name']
            if name!='finish' and (function['parameters']!=expected[name]['input_schema'] or
                                   function['description']!=expected[name]['description']):
                raise ValueError('Agent schema differs from tools.json: '+name)
        expected_tools.extend(tools)
        write(session/'agent_system_prompt.json',{'system_prompt':text,
            'canonical_builder':'benchmark_runner.system_prompt', 'tools':tools,
            'task_tools_sha256':sha(task_dir/'tools.json'),'native_execution':True})
        return text
    run_model.system_prompt=system_prompt
    run_model.finalize=execution_only
    secrets=[os.environ.get(r.get('api_key_env',''),'') for r in config['roles'].values()]
    ledger=Ledger(session/'role_requests.jsonl',{'phase':'online','user_id':user,'task_id':task,
        'session_id':str(session),'attempt_id':str(session),'experiment_id':config['archive']},secrets)
    seen,requests=set(),{}
    def started(cfg,event,body):
        rid,idx=event['request_id'],event['attempt_index']
        role='simulator' if event['component']=='simulator_model' else 'agent'
        identity={'logical_request_id':rid,'model_role':role,'model_name':cfg.model}
        if role=='agent':
            import json
            proof=inspect_body(json.loads(body),evidence['manifest'],expected_tools,evidence['text'])
            append(session/'multimodal_delivery_attempts.jsonl',{'request_id':rid,'attempt_index':idx,
                'request_sha256':hashlib.sha256(body).hexdigest(),'started_at':event['started_at'],**proof})
        if rid not in seen:
            seen.add(rid);ledger.append({**identity,'event':'logical_started','timestamp':event['started_at']})
        requests[(rid,idx)]=ledger.raw(rid+'-'+str(idx),'request',body)
        ledger.append({**identity,**usage_from_payload(b''),'event':'http_attempt','http_attempt_id':rid+':'+str(idx),
            'retry_of':rid+':'+str(idx-1) if idx>1 else None,'status':'in_flight','timestamp':event['started_at'],
            'request_sha256':hashlib.sha256(body).hexdigest(),'model_body_sha256':hashlib.sha256(__import__('json').dumps(__import__('json').loads(body),ensure_ascii=False,separators=(',',':')).encode()).hexdigest(),'request_body_file':requests[(rid,idx)]})
    original_record=provider._record_provider_attempt
    def record(cfg,event,body,response):
        original_record(cfg,event,body,response)
        rid,idx=event['request_id'],event['attempt_index']
        role='simulator' if event['component']=='simulator_model' else 'agent'
        ledger.append({'logical_request_id':rid,'model_role':role,'model_name':cfg.model,
            **usage_from_payload(response),'event':'http_attempt','http_attempt_id':rid+':'+str(idx),
            'retry_of':rid+':'+str(idx-1) if idx>1 else None,'timestamp':event['started_at'],
            'completed_at':event['ended_at'],'latency_seconds':event['latency_seconds'],
            'request_sha256':hashlib.sha256(body).hexdigest(),'model_body_sha256':hashlib.sha256(__import__('json').dumps(__import__('json').loads(body),ensure_ascii=False,separators=(',',':')).encode()).hexdigest(),'response_sha256':hashlib.sha256(response).hexdigest(),
            'request_body_file':requests.pop((rid,idx),None),
            'response_body_file':ledger.raw(rid+'-'+str(idx),'response',response),
            'status':event['status'],'http_status':event['http_status'],
            'provider_request_id':event.get('upstream_request_id'),'error':event.get('exception_type')})
    provider._record_provider_attempt=record
    def observed(url,body,headers,cfg,**kwargs):
        component=kwargs.get('component','agent_model')
        if (Path(config['archive'])/'manifest/provider_quota_block.json').exists():
            raise provider.ProviderInfrastructureError('provider_quota_blocked_before_network_request')
        if component=='agent_model':
            body={**body,**config['roles']['agent'].get('parameters',{})}
            proof=inspect_body(body,evidence['manifest'],expected_tools,evidence['text'])
            evidence['requests']+=1
            append(session/'agent_boundary_checks.jsonl',{'request':evidence['requests'],**proof})
        filename='simulator_provider_wire.jsonl' if component=='simulator_model' else 'visual_wire.jsonl'
        DiskGuard(config).wait()
        with request_slot(config,'qwen' if component=='simulator_model' else 'deepseek',session),capture_json_http(
                session/filename,url,cfg.api_key,component=component):
            return json_request(url,body,headers,cfg,attempt_observer=started,**kwargs)
    provider._json_request=observed
    @contextmanager
    def scope(args,session_dir):
        with task_scope(session_dir,True,run_id=os.environ.get('CAMACT_TOKEN_RUN_ID',str(session)),
                        harness_id=METHOD,user_id=user,task_id=task,provider=args.provider,model_id=args.model,secrets=secrets) as collector:
            yield collector
        from harness.common.usage.report import safe_report
        safe_report([session_dir/'token_usage'],session_dir/'token_usage')
    integration.baseline_scope=scope
    return run_model.main()


if __name__=='__main__':
    raise SystemExit(main())
