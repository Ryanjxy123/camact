from __future__ import annotations
import copy
import threading
from functools import partial
from pathlib import Path
from .common import bootstrap, read, sha, write

REPLACED = frozenset({'album_search', 'album_browse', 'album_get_metadata', 'image_view', 'inspect_image', 'evidence_select'})
IMAGE_FIELDS = frozenset({'image', 'image_id', 'images', 'image_ids', 'attachments', 'reference_images', 'evidence'})
_binding_lock = threading.Lock()


def tool_manifest(declared):
    bootstrap()
    from camroll_agent.schemas import TOOLS
    from benchmark_runner.run_model import runtime_tool_definitions
    business = {k: copy.deepcopy(v) for k, v in declared.items() if k not in REPLACED}
    tools = runtime_tool_definitions(business)
    names = {t['function']['name'] for t in tools}
    if names & {t['function']['name'] for t in TOOLS}:
        raise ValueError('CamRoll/Task tool name collision')
    return tools + copy.deepcopy(TOOLS)


class ImageMapping:
    def __init__(self, mapping, user_id):
        self.mapping, self.user_id = mapping, user_id
        self.canonical = {r['canonical_id']: r for r in mapping.values()}
        if len(self.canonical) != len(mapping):
            raise ValueError('Non-unique canonical image mapping')
        if any(r['user_id'] != user_id for r in mapping.values()):
            raise ValueError('Cross-user mapping denied')

    def convert(self, value, evidence):
        if isinstance(value, list):
            return [self.convert(v, evidence) for v in value]
        if not isinstance(value, str):
            raise ValueError('Image reference must be a string')
        row = self.mapping.get(value) or self.canonical.get(value)
        if row is None:
            raise ValueError('Unknown image ID: ' + value)
        p = Path(row['original_path'])
        if not p.is_file() or p.name != row['canonical_id'] or sha(p) != row['sha256']:
            raise ValueError('Original image identity verification failed')
        evidence.append({'selected_id': value, **row})
        return row['canonical_id']

    def arguments(self, value, evidence, key=None):
        if key in IMAGE_FIELDS:
            return self.convert(value, evidence)
        if isinstance(value, dict):
            return {k: self.arguments(v, evidence, k) for k, v in value.items()}
        if isinstance(value, list):
            return [self.arguments(v, evidence) for v in value]
        return value


class MemoryTools:
    """One immutable user/client binding per task worker process."""
    def __init__(self, directory, vlm, embedding):
        bootstrap()
        from camroll_agent import vector
        if not _binding_lock.acquire(blocking=False):
            raise ValueError('Each CamRoll task must have its own process; a client is already bound here')
        self.directory, self.vlm = str(directory), vlm
        self.closed = False
        # search has no client argument. Bind the public query API's explicit client
        # in this isolated worker; no algorithm, ranking or environment mutation.
        self.previous_query = vector.query_vector_index
        vector.query_vector_index = partial(self.previous_query, embedding_client=embedding)

    def call(self, name, arguments):
        from camroll_agent.agent import _execute_tool
        from camroll_agent.prompts import format_observation
        result = _execute_tool(name, arguments, self.directory, self.vlm)
        if (isinstance(result, dict) and isinstance(result.get('error'), str)
                and result['error'].startswith('VLM call failed: model_request_failed:')):
            from benchmark_runner.mllm_adapter import ProviderInfrastructureError
            raise ProviderInfrastructureError(result['error'])
        return result, format_observation(name, arguments, result)

    def close(self):
        from camroll_agent import vector
        if not self.closed:
            vector.query_vector_index = self.previous_query
            self.closed = True
            _binding_lock.release()


def runtime_class(base, memory_tools, mapping, memory_manifest):
    from camroll_agent.schemas import TOOL_NAMES

    class CamRollRuntime(base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.camroll_native_tools = copy.deepcopy(self.tools)
            self.camroll_tools = tool_manifest(self.tools)
            self.tools = {t['function']['name']: {'description': t['function'].get('description', ''),
                          'input_schema': t['function']['parameters']}
                          for t in self.camroll_tools if t['function']['name'] != 'finish'}
            write(self.session_dir / 'tool_manifest.json', {'harness': 'camroll', 'tools': self.camroll_tools,
                  'native_task_tools': self.camroll_native_tools,
                  'removed_album_tools': sorted(set(self.camroll_native_tools) & REPLACED),
                  'business_schemas_unchanged': True})
            write(self.session_dir / 'memory_reference.json', memory_manifest)
            write(self.session_dir / 'initial_messages.json', self.initial_messages())

        def call_tool(self, name, arguments=None):
            args = arguments or {}
            if name in TOOL_NAMES:
                result, observation = memory_tools.call(name, args)
                response = {'ok': not (isinstance(result, dict) and 'error' in result),
                            'tool': name, 'observation': observation}
                self._record(kind='tool_call', name=name, request=args,
                             response={**response, 'original_result': result},
                             status='succeeded' if response['ok'] else 'error')
                return response
            proof = []
            try:
                translated = mapping.arguments(args, proof)
            except ValueError as e:
                response = {'ok': False, 'tool': name, 'error': str(e)}
                self._record(kind='tool_call', name=name, request=args, response=response, status='error')
                return response
            if proof:
                self._record(kind='image_id_mapping', name='camroll.image_id_mapping:' + name, request=args,
                             response={'runtime_arguments': translated, 'evidence': proof}, status='succeeded')
            return super().call_tool(name, translated)

        def build_submission(self, final_response, evidence=None):
            proof = []
            try:
                mapped = mapping.convert(evidence or [], proof)
            except ValueError:
                # Invalid evidence remains invalid under the unchanged grader; no guessing.
                mapped = evidence or []
            if proof:
                self._record(kind='image_id_mapping', name='camroll.image_id_mapping:finish', request={'evidence': evidence},
                             response={'evidence': proof}, status='succeeded')
            return super().build_submission(final_response, mapped)

    return CamRollRuntime
