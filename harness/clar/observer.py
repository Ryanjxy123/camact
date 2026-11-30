"""Task-process hooks around the unchanged canonical loop and trusted observer."""
from __future__ import annotations

from contextlib import contextmanager
import copy
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "benchmark"), str(ROOT)]

from harness.clar.config import ClarConfig
from harness.clar.io import dump, object_sha


class ClarSession:
    def save(self):
        dump(self.environment.session_dir / "clar/evidence_state.json", self.state.document())

    def complete(self, adapter, *, system_prompt, history, tools):
        for index in range(self.seen_history, len(history)):
            self.trace.event("canonical_history_append", index=index, message=history[index])
        self.seen_history = len(history)
        turn_number = self.environment.agent_turns + 1
        active = self.context.project(history, turn_number, self.environment.max_agent_turns)
        self.trace.event("model_request_projection", turn=turn_number, system_prompt=system_prompt,
                         tools_sha256=object_sha(tools), history_sha256=object_sha(active),
                         source_history_length=len(history), active_history_length=len(active))
        # All provider retries, output caps and telemetry remain owned by original adapter.
        turn = adapter.complete(system_prompt=system_prompt, history=active, tools=tools)
        self.context.delivered(turn_number)
        self.state.model_note(turn.text, turn_number, retrieval=self.config.retrieval)
        self.generated += 1
        self.trace.event("model_response", turn=turn_number, text=turn.text,
                         tool_calls=[{"id":c.id,"name":c.name,"arguments":c.arguments} for c in turn.tool_calls],
                         usage=turn.usage, finish_reason=turn.raw_finish_reason)
        self.save()
        return turn


@contextmanager
def installed(config: ClarConfig, session_factory):
    from benchmark_runner import mllm_adapter as provider
    from services.runtime_environment import RuntimeEnvironment
    sessions = []
    original_init = RuntimeEnvironment.__init__
    original_call = RuntimeEnvironment.call_tool
    original_user = RuntimeEnvironment.user_message
    original_record = RuntimeEnvironment.record_assistant_message
    original_create = provider.create_adapter

    def initialize(environment, *args, **kwargs):
        original_init(environment, *args, **kwargs)
        environment._clar_session = session_factory(environment, config)
        sessions.append(environment._clar_session)

    def call(environment, name, arguments=None):
        response = original_call(environment, name, arguments)
        session = environment._clar_session
        session.trace.event("tool_observation", turn=environment.agent_turns, name=name,
                            arguments=arguments, response=response)
        session.state.observe_tool(name, arguments or {}, response, environment.agent_turns)
        # Endpoint contracts and local executor method names are public Runtime
        # definitions. Local photo-library writes do not have HTTP endpoints.
        from services.local_tools import LocalToolExecutor
        endpoint = environment.task.get_endpoint_map().get(name)
        remote_write = endpoint is not None and str(endpoint.method).upper() not in {"GET", "HEAD", "OPTIONS"}
        local_write = (endpoint is None and name in environment.tools
            and hasattr(LocalToolExecutor, "_tool_" + name)
            and re.search(r"(?:^|_)(?:send|create|update|add|remove|delete|publish|book|write)(?:_|$)", name))
        if remote_write or local_write:
            session.state.observe_action(name, arguments or {}, response, environment.agent_turns)
        session.save()
        return response

    def user(environment, content):
        response = original_user(environment, content)
        if not environment.simulator_stopped:
            environment._clar_session.state.observe_user(response.get("content", ""))
        environment._clar_session.trace.event("simulator_exchange", content=content, response=response,
            simulator_rounds=environment.simulator_rounds, stopped=environment.simulator_stopped)
        return response

    def record(environment, content):
        # Internal factual notes remain in raw model/wire/history audit, but are
        # not dialogue addressed to the simulated user. Ordinary prose is verbatim.
        from harness.clar.frontier import NOTES
        def remove(match):
            try:
                return "" if isinstance(json.loads(match.group(1)), dict) else match.group(0)
            except ValueError:
                return match.group(0)
        substituted = NOTES.sub(remove, content)
        public = substituted.strip() if substituted != content else content
        if public != content:
            environment._clar_session.trace.diagnostic("working_note_kept_internal",
                turn=environment.agent_turns, original_text_sha256=object_sha(content))
        if public:
            return original_record(environment, public)

    class AgentAdapter:
        def __init__(self, adapter):
            self.adapter = adapter

        def __getattr__(self, name):
            return getattr(self.adapter, name)

        def complete(self, **kwargs):
            return sessions[-1].complete(self.adapter, **kwargs)

    def create(configuration):
        adapter = original_create(configuration)
        if configuration.api_key == os.environ.get("CAMACT_CANONICAL_BASELINE_API_KEY"):
            return AgentAdapter(adapter)
        return adapter

    RuntimeEnvironment.__init__ = initialize
    RuntimeEnvironment.call_tool = call
    RuntimeEnvironment.user_message = user
    RuntimeEnvironment.record_assistant_message = record
    provider.create_adapter = create
    try:
        yield sessions
    finally:
        for session in sessions:
            session.trace.event("terminal_state", state=copy.deepcopy(session.environment.state))
            session.save()
        RuntimeEnvironment.__init__ = original_init
        RuntimeEnvironment.call_tool = original_call
        RuntimeEnvironment.user_message = original_user
        RuntimeEnvironment.record_assistant_message = original_record
        provider.create_adapter = original_create

