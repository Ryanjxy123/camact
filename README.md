# CamAct

CamAct evaluates whether a multimodal agent can retrieve relevant evidence from a
personal photo album and carry out the user's request in simulated applications.
Hard400 contains 400 tasks across 20 users, with single-turn, history-dependent,
and multi-turn interactions. CLAR maintains an evidence state over tool
observations and feeds retrieval and action progress back to the agent while
retaining the original conversation and visual inputs.

## Installation

Use Linux and Python 3.13. The formal evaluator uses the checked-in dependency
lock, verified with Python 3.13.11. Run the module commands from the checkout in
an activated virtual environment.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The default CamAct harness, CLAR, and the evaluator use these dependencies.
Install the optional runtime for a Baseline when you need it.

## Dataset preparation

Download the [CamAct Benchmark](https://huggingface.co/datasets/Ryanjxy/CamAct-Benchmark)
at revision `8db6589a9cfe0cffa8473d6221fea6412091eff7` (about 2.34 GB).

```bash
python scripts/download_benchmark.py
```

The script prints the verified snapshot location. The default is
`data/Ryanjxy--CamAct-Benchmark-7574a0301bfc/<revision>/snapshot/`.
The runtime and evaluator read `tasks/`, `users/`, `tasks.jsonl`, and scoring
metadata from that snapshot. Rerunning the downloader reuses verified files.
Use `--offline` to check an existing download cache.

Use `--data-dir` to place the cache elsewhere. To reuse a complete snapshot
downloaded independently with Hugging Face's `--local-dir`, verify it and set
the dataset location.

```bash
export CAMACT_BENCHMARK_ROOT="$(python scripts/download_benchmark.py --snapshot /path/to/snapshot)"
```

The run commands also accept `--benchmark-root`. You can set `benchmark_root`
in the role configuration. Relative dataset and optional runtime paths are
resolved from the checkout. Use the same snapshot for execution and scoring.

## Model configuration

```bash
cp configs/canonical.example.json configs/canonical.local.json
```

Set the Agent, Simulator, and Judge `base_url`, `model`, `protocol`, and
`api_key_env` in the local JSON file. Export the credentials under those names.
The Simulator is used by multi-turn tasks. The Simulator and Judge use
OpenAI-compatible Chat. The Agent template uses `deepseek-v4.1-flash`.
Choose a provider that supports the configured Agent protocol, tools, and images.
`limits` provides turn budgets, task timeouts, and default concurrency. Each role
has its own request timeout, retry count, and output token budget. See
[.env.example](.env.example) for environment variables.

## Quick start

```bash
python -m camact_harness run --config configs/canonical.local.json \
  --user-id 10129939_N08 --tasks task_001 --run-dir runs/canonical-one --save-artifacts

python -m harness.clar run --config configs/canonical.local.json \
  --user-id 10129939_N08 --tasks task_001 --run-dir runs/clar-one
```

Both commands invoke the official evaluator and write `result.json` and
`summary.json`. Use `--save-artifacts` to retain execution and visual evidence
for independent scoring. CLAR enables retention by default.

## Benchmark evaluation

The dispatcher accepts user IDs and task folders or canonical task IDs. Use
`--dry-run` to check the selection and resolved commands.

```bash
python scripts/run_benchmark.py --harness clar --config configs/canonical.local.json \
  --users 10129939_N08 --tasks task_001 task_003 --parallel 2 --output runs/clar-subset

python scripts/run_benchmark.py --harness canonical --config configs/canonical.local.json \
  --all-users --parallel 6 --output runs/canonical-hard400
```

The dispatcher uses the official task-level Step Reward and Pass Rate
aggregation. Its `summary.json` includes the effective scoring denominator
and missing or infrastructure-failed tasks.

Score external agent evidence through the Unified Evaluator. Set the Judge
variables in `.env.example` when using `--judge env`. An external input is a
Standard Run Artifact JSON or JSONL with a trusted episode, final state and
locatable attachments. The contract is defined in
[evaluation/camact_eval/schema.py](evaluation/camact_eval/schema.py).

```bash
python -m camact_eval evaluate --adapter external --judge env \
  --input runs/canonical-one/runs/execution/standard_run_artifacts.jsonl \
  --output runs/canonical-one/rescore.json

python -m harness.clar evaluate --config configs/canonical.local.json --run-dir runs/clar-one
```

Use `--judge off` for deterministic-only evaluation. Tasks that require
unavailable Judge or visual evidence are reported as infrastructure failures.

## Baselines

All examples use the same Hard400 publication. The frozen retrieval indexes
used in the paper require separately supplied resources. A newly built CamRoll
index uses the providers and source revision configured for that run.

### CamRoll

Place the upstream Git checkout at `external/camroll` or set `CAMROLL_SOURCE`.
The default revision is `4f7e5cf1cc597ef1f3877036724ed00a2ff9f2db`. If you
intentionally use a different revision, set `CAMROLL_REVISION` to match it.
Install CamRoll in a separate Python 3.13 environment. Its API SDK requires
a different IDNA version from the evaluator lock. The adapter loads the
upstream package from the checkout and can use its NumPy vector backend.

```bash
mkdir -p external
git clone https://github.com/thaoshibe/camroll external/camroll
git -C external/camroll checkout --detach 4f7e5cf1cc597ef1f3877036724ed00a2ff9f2db
python3.13 -m venv .venv-camroll
.venv-camroll/bin/python -m pip install -r harness/camroll/requirements.lock
export CAMACT_EVALUATOR_PYTHON="$PWD/.venv/bin/python"
cp configs/camroll.example.json configs/camroll.local.json
.venv-camroll/bin/python -m harness.camroll verify-source
```

Configure the memory VLM, embedding service, and canonical role config.
The online preflight and memory build make provider requests. The memory is
written to `memory_root`, which defaults to `indexes/camroll/memories`.
Use `--resume` with `memory-build` to continue an interrupted build.

```bash
.venv-camroll/bin/python -m harness.camroll --config configs/camroll.local.json \
  preflight --online --archive runs/camroll-protocol
.venv-camroll/bin/python -m harness.camroll --config configs/camroll.local.json \
  memory-build --user 10129939_N08
.venv-camroll/bin/python -m harness.camroll --config configs/camroll.local.json \
  memory-check --user 10129939_N08
python scripts/run_benchmark.py --harness camroll --config configs/camroll.local.json \
  --python .venv-camroll/bin/python --users 10129939_N08 --tasks task_001 --output runs/camroll-one
```

### HippoRAG2 MM-RAG

Install the upstream API backend into a separate Python 3.11 environment.
The adapter uses the pinned upstream graph retrieval and injects captions and
original images once per task.

```bash
mkdir -p external
git clone https://github.com/OSU-NLP-Group/HippoRAG external/HippoRAG
git -C external/HippoRAG checkout --detach d5c8329422e0a0b834a15874545cb6a74b4f9b26
python3.11 -m venv .venv-hipporag
.venv-hipporag/bin/python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
.venv-hipporag/bin/python -m pip install -r harness/hipporag2/requirements.lock -e external/HippoRAG
cp configs/hipporag.example.json configs/hipporag.local.json
export CAMACT_EVALUATOR_PYTHON="$PWD/.venv/bin/python"
```

Set `memory_root` to a frozen document export containing
`<user>/documents.json` and `<user>/caption_manifest.json`. Set `index_root`
to the corresponding native index with `<user>/build_manifest.json` and
the saved OpenIE, graph, and embedding stores. The adapter verifies the
configuration, commit, caption identity, and index file hashes. Configure
`openie`, `embedding`, and the model endpoints to match that index. If using a
separate query endpoint, `online_embedding` must use the same model and
dimension. These resources are required from a compatible external build.
`HIPPO_RAG_SOURCE` and `HIPPO_RAG_REVISION` select an alternate upstream
checkout and revision.

```bash
.venv-hipporag/bin/python -m harness.hipporag2 --config configs/hipporag.local.json \
  index-check --user 20198157_N00
python scripts/run_benchmark.py --harness hipporag2 --config configs/hipporag.local.json \
  --python .venv-hipporag/bin/python --users 20198157_N00 --tasks task_003 \
  --output runs/hipporag-one
```

### Claude Code, Codex, dsh, and OpenClaw

Use Linux x86-64 and Bubblewrap with user namespaces enabled. The installer
installs each selected official CLI under `.tools/` with its pinned Node runtime.
Use `--gvisor` to install the optional gVisor backend and set the selected
harness's `sandbox_backend` to `gvisor`. The sandbox requires a host that
allows its user namespaces and filesystem mounts. For exact Codex image replay, install
Rust 1.90.0 and pass `--codecs` when installing Codex. Some native visual record
types require the original pinned FFmpeg build, selectable via `CAMACT_FFMPEG`.

```bash
scripts/install_runtimes.sh codex
cp configs/native.example.json configs/native.local.json
python -m harness.native_harness.cli --config configs/native.local.json check-config
python scripts/run_benchmark.py --harness codex --config configs/native.local.json \
  --users 10129939_N08 --tasks task_001 --output runs/codex-one
```

The installer and dispatcher also accept `claude-code`, `dsh`, and
`openclaw`. Set the selected harness's `provider` settings for its protocol
(Anthropic Messages for Claude Code, OpenAI Responses for Codex,
DeepSeek Messages for dsh, and the configured compatible API for OpenClaw).
Set the Simulator and Judge settings in the same file. To supply an existing installation,
set `executable` and its dedicated `runtime_roots` in that harness entry.
The sandbox receives the current task's permitted album and public context.
Provider credentials are held by the host relay. OpenClaw uses a private tmpfs
when the configured temporary directory is outside ext4.

## Repository structure

| Path | Contents |
| --- | --- |
| `benchmark/` | Canonical task loop, simulated services, and scoring rules |
| `harness/` | CLAR, the default harness, and Baseline adapters |
| `evaluation/` | Unified Evaluator, artifact adapters, and visual verification |
| `configs/` | Local configuration templates |
| `scripts/` | Dataset, runtime installation, and benchmark entry points |

## Acknowledgements

CamAct uses components and ideas from CamRoll, HippoRAG2, τ-bench, and
Claw-Eval. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for attribution
and license terms.

## Citation and license

The CamAct paper citation and repository license are pending confirmation.
The [dataset page](https://huggingface.co/datasets/Ryanjxy/CamAct-Benchmark)
is the source for the released task data. See [LICENSE](LICENSE) for repository
license status.
