from collections import defaultdict
from contextlib import contextmanager
from dataclasses import asdict
import logging
from pathlib import Path
import time
from harness.hipporag2.common import bootstrap, read, write, sha, now
from .config import frozen_index_config


@contextmanager
def open_frozen(config, user, session, *, observe=True):
    from .frozen import base_config, check_index
    from harness.hipporag2.upstream import verify
    from harness.hipporag2.transport import observe_native
    from .readonly import relocate_manifest_lock
    bootstrap()
    verify()
    frozen = frozen_index_config(config)
    check_index(frozen,user)
    relocate_manifest_lock(session, config["index_root"])
    from hipporag import HippoRAG
    rag = HippoRAG(global_config=base_config(frozen,user))
    try:
        if config.get('online_embedding'):
            import os
            original = rag.embedding_model.client
            role = config['roles']['embedding']
            rag.embedding_model.client = original.with_options(
                base_url=role['base_url'], api_key=os.environ[role['api_key_env']])
            # The existing HTTP client is transferred to the replacement;
            # observe_native will install and own a fresh observed transport.
            write(Path(session)/'online_embedding_provider.json', {
                'base_url':role['base_url'], 'model':role['model'],
                'dimension':role['dimension'], 'api_key_env':role['api_key_env'],
                'frozen_build_identity':frozen['roles']['embedding'],
                'frozen_index_modified':False})
        cache = Path(session)/'recognition_cache'
        cache.mkdir(parents=True,exist_ok=True)
        rag.extraction_llm.cache_file_name = str(cache/'official_llm_cache.sqlite')
        if observe:
            observe_native(rag,config,Path(session)/'hipporag_requests.jsonl',
                           phase='online',user=user,session=session)
        yield rag
    finally:
        rag.close()


def query_from_environment(environment):
    # Deliberately no task spec, history, GT, simulator, rubric or future turn.
    query = environment.initial_message['content']
    if not isinstance(query,str) or not query.strip():
        raise ValueError('Initial visible user request is empty')
    return query.strip()


def map_results(solution, records, user, benchmark_root):
    by_document = defaultdict(list)
    for record in records:
        if record['user_id'] != user:
            raise ValueError('Cross-user frozen document')
        by_document[record['document']].append(record)
    results, errors = [], []
    for rank, document in enumerate(solution.docs,1):
        candidates = by_document[document]
        if len(candidates) != 1:
            errors.append({'rank':rank, 'document':document, 'reason':'non_unique_document_mapping',
                           'candidate_count':len(candidates)})
            continue
        row = candidates[0]
        try:
            album = (Path(benchmark_root) / 'users' / user / 'base_memory/images').resolve(strict=True)
            path = (album / row['canonical_id']).resolve(strict=True)
        except OSError as exc:
            errors.append({'rank':rank,'document_id':row['chunk_id'],'image_id':row['canonical_id'],
                'reason':'original_image_unavailable','error_type':type(exc).__name__})
            continue
        if path.parent != album or path.name != row['canonical_id']:
            errors.append({'rank':rank, 'document_id':row['chunk_id'], 'reason':'image_boundary_mismatch'})
            continue
        results.append({'rank':rank, 'document_id':row['chunk_id'], 'image_id':row['canonical_id'],
                        'caption':row['caption'], 'score':float(solution.doc_scores[rank-1]),
                        'caption_sha256':row['caption_sha256'], 'image_sha256':row['sha256']})
    return results, errors


from .multimodal import evidence_text


def retrieve(config,user,query,session):
    from .frozen import load_documents
    from .frozen import trace_retrieval, check_index
    session = Path(session)
    if (session/'retrieval_input.json').exists() or (session/'retrieval.json').exists():
        raise RuntimeError('Task already retrieved; refusing dynamic retrieval')
    records,_ = load_documents(config,user)
    handler = logging.FileHandler(session/'native_retrieval.log')
    logger = logging.getLogger('hipporag')
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    started = time.monotonic()
    write(session/'retrieval_input.json',{'user_id':user,'query':query,'top_k':10,
        'query_source':'initial_user_message.content','started_at':now(),'official_method':'HippoRAG.retrieve',
        'gold_docs_provided':False,'task_retrieval_ordinal':1})
    try:
        with open_frozen(config,user,session) as rag:
            calls = trace_retrieval(rag,session)
            solutions = rag.retrieve(queries=[query],num_to_retrieve=10)
            if len(solutions)!=1:
                raise ValueError('Expected one native query result')
            native = asdict(solutions[0])
            native['doc_scores'] = [float(x) for x in solutions[0].doc_scores]
            results,errors = map_results(solutions[0],records,user,config["formal"]["benchmark_root"])
            record = {'user_id':user,'query':query,'query_source':'initial_user_message.content',
                'top_k':10,'started_at':now(),'elapsed_seconds':time.monotonic()-started,
                'results':results,'mapping_errors':errors,'native_calls':calls,'native_result':native,
                'ppr_exercised':any(c['method']=='run_ppr' for c in calls),
                'official_dense_fallback':any(c['method']=='dense_passage_retrieval' for c in calls),
                'retrieval_count':1,'index_manifest_sha256':sha(Path(config['index_root'])/user/'build_manifest.json')}
            write(session/'retrieval.json',record)
            if errors:
                raise ValueError('Retrieval has unmapped image evidence; see mapping_errors')
            if len(solutions[0].docs)!=10 or len(results)!=10:
                raise ValueError('Official Top10 retrieval did not return ten complete mapped passages')
            text = evidence_text(results)
            write(session/'retrieved_context.json',{'text':text,'fields':['rank','image_id','caption'],
                'date_location_injected':False,'text_is_image_view':False})
            check_index(frozen_index_config(config),user)
            return text
    except BaseException as exc:
        write(session/'retrieval_failure.json',{'user_id':user,'query':query,'top_k':10,
            'error_type':type(exc).__name__,'elapsed_seconds':time.monotonic()-started,
            'native_calls':list(calls) if 'calls' in locals() else [],
            'request_ledger':str(session/'hipporag_requests.jsonl'),'finished_at':now()})
        raise
    finally:
        logger.removeHandler(handler)
        handler.close()
