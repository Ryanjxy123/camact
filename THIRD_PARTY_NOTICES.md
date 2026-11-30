# τ-bench User Simulator

`services/instruction_user_simulator.py` adapts the LLM user prompt and conversation mechanism from Sierra’s [τ-bench](https://github.com/sierra-research/tau-bench/blob/main/tau_bench/envs/user.py). CamAct changes the provider transport, loads the fixed public opening from TaskDefinition.prompt.text (normalizing legacy initial-message files at load time), and consumes the stop marker privately. This opening is injected once before Agent inference; the user model only generates subsequent replies.

MIT License

Copyright (c) 2024 Sierra

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.


# Claw-Eval Runtime and Mock Services

`services/task_definition.py`, `service_manager.py` and `mock_services/server.py` adapt the task/tool declarations, subprocess lifecycle, endpoint dispatch and fixture/reset/audit flow from [Claw-Eval](https://github.com/claw-eval/claw-eval/tree/5680b8b11ff2ee5dd2b07b89086a29a5c5c984d7) (`models/task.py`, `models/tool.py`, `runner/services.py`, `runner/dispatcher.py`, `runner/loop.py`, `mock_services/gmail/server.py`, `mock_services/calendar/server.py`). CamAct retains its own business rules, uses a standard-library HTTP server, and allocates isolated ports per session.

The task-owned `scoring_components`, `judge_rubric`, `reference_solution`, local `grader.py` organization and `evaluator/contracts.py` module-loading pattern also adapt Claw-Eval's `tasks/C12zh_ecommerce_operations/task.yaml`, `tasks/C17en_devops_sop_design/grader.py` and `src/claw_eval/graders/base.py` at that same fixed commit. Criterion-scoped evidence selection and structured grader results follow its grader/`DimensionScores` boundary. CamAct substitutes binary atomic results and independent Capability/Strict aggregation for Claw-Eval's continuous dimensions, safety multiplier and threshold pass rule; its existing state/workflow/Judge transport helpers are retained.

`benchmark_runner/system_prompt.py` additionally adapts `src/claw_eval/config.py` (`BehaviorRulesConfig`, `PromptConfig`) and `src/claw_eval/runner/system_prompt.py` (`_resolve_prompt_path`, `_render_tool_definitions`, `_render_tool_schemas`, `_render_behavior_rules`, workspace Source/content rendering and `build_system_prompt`) at the same pinned commit. CamAct replaces OpenClaw identity and workspace injection with read-only, tool-backed personal memory, omits OpenClaw-specific sections, and renders the same merged native tool definitions already used by its providers. The build-once placement follows `runner/loop.py`; native schema and assistant/tool-result handling was checked against `runner/providers/openai_compat.py` and retained in CamAct's existing adapters.

The incremental user-agent integration follows `models/task.py` (`Prompt`, `UserAgentTaskConfig`, `TaskDefinition`), `runner/loop.py` (initial user content, enabled gating, one-time public `system_prompt_suffix` append and implicit no-tool-call continuation), and `cli.py::_make_user_agent` with `config.py::UserAgentModelConfig` (separate simulator transport). CamAct refuses missing enabled-simulator configuration rather than silently returning no user agent. `runner/user_agent.py::_SYSTEM_PROMPT`, `_format_transcript`, `generate_response` and the enabled example `tasks/C12zh_ecommerce_operations/task.yaml` were inspected directly at the pinned commit. The already equivalent private-persona/dialogue boundary remains implemented by CamAct's existing tau-style simulator; its `###STOP###`, rejectable `finish`, and separate 50 Agent turns / 10 generated user replies are retained instead of adopting Claw-Eval's `[DONE]` and task budget defaults. No new upstream dependency is installed.

MIT License

Copyright (c) 2026 claw-eval

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

# Retrieval Baselines

## CamRoll

Personal AI Agent for Camera Roll VQA, by Thao Nguyen, Krishna Kumar Singh,
Donghyun Kim, Yong Jae Lee, and Yuheng Li. The CamAct adapter integrates the
upstream memory builder, retrieval tools, and index at revision
`4f7e5cf1cc597ef1f3877036724ed00a2ff9f2db`. CamAct connects these tools to its
action environment and binds image IDs and observations to task evidence.
[Repository](https://github.com/thaoshibe/camroll) · [Paper](https://arxiv.org/abs/2606.05275)

The upstream repository declares CC BY-NC-SA 4.0. Its `camroll-agent` package
metadata separately declares MIT and names Thao Nguyen as author. The CamRoll
framework is installed from upstream. The upstream root license text is
retained in [licenses/CamRoll.txt](licenses/CamRoll.txt). File-level applicability
to CamRoll-derived parts of the CamAct adapter, including the scope of the
package's MIT declaration, is pending confirmation from the rights holders.

## HippoRAG2

The multimodal adapter uses OSU-NLP-Group's HippoRAG code, installed separately
at `d5c8329422e0a0b834a15874545cb6a74b4f9b26`. The upstream license is retained in
[licenses/HippoRAG.txt](licenses/HippoRAG.txt). [Repository](https://github.com/OSU-NLP-Group/HippoRAG)

# Native Runtimes

The pinned versions of Claude Code, Codex, dsh, and OpenClaw are obtained from
their published npm packages. CamAct supplies the task integration and replay
helpers. Binary components installed or extracted locally remain subject to
the upstream terms.
