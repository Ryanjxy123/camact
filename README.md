<!-- Resource badge URLs
Paper = (add the arXiv URL after publication)
Project Page = https://ryanjxy123.github.io/camact/
Leaderboard = https://ryanjxy123.github.io/camact/leaderboard/
-->
<p align="center">
  <img src="https://img.shields.io/badge/arXiv-Paper%20%C2%B7%20Soon-FFCAD8?style=flat-square&amp;labelColor=FFE6ED&amp;logo=arxiv&amp;logoColor=A62D49" alt="arXiv Paper (coming soon)" height="18">
  <a href="https://huggingface.co/datasets/Ryanjxy/CamAct-Benchmark"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-CamAct--Benchmark-FFE36A?style=flat-square&amp;labelColor=FFF3BC" alt="Dataset | CamAct-Benchmark" height="18"></a>
  <img src="https://img.shields.io/badge/Project-Page%20%C2%B7%20Soon-C8ECAF?style=flat-square&amp;labelColor=E9F8DE&amp;logo=github&amp;logoColor=345B3A" alt="Project Page (coming soon)" height="18">
  <img src="https://img.shields.io/badge/%F0%9F%8F%86%20Benchmark-Leaderboard%20%C2%B7%20Soon-E3CFFF?style=flat-square&amp;labelColor=F3E9FF" alt="Benchmark Leaderboard (coming soon)" height="18">
</p>

<p align="center">
  <img src="assets/banner.png" alt="CamAct: From Personal Visual Memories to Actions" width="100%">
</p>

## Overview

CamAct evaluates whether an agent can draw on a personal photo album to carry out
a user's request in a simulated application. It extends personal camera roll VQA
from answering questions about photos to finding the visual evidence for an
action and completing it in an application. CamAct-CLAR is an agent harness that
uses visual evidence, user requirements, and action results to guide each turn.

## CamAct Benchmark

The **CamAct-Benchmark** test split contains **400 tasks** (20 per user), grounded in
**15,606 album photos** from **20 users**, with **2,424 rubric checks**. Each
task pairs an album and user request with a simulated workspace, application
tools, and a human-reviewed rubric.

| Task group | Requested outcomes |
| --- | --- |
| Share and communicate | Direct photo sharing, contextual replies, photo publishing, and cross-event storytelling |
| Curate and organize | Album organization and experience archiving |
| Plan and coordinate | Preparation checklists, scheduling, and service planning |

The benchmark includes **134 single-turn** tasks with requirements stated up
front, **133 history-dependent** tasks that refer to earlier conversations,
and **133 multi-turn** tasks where a simulated user can clarify or refine the
request before the agent acts.

The official evaluator uses both the interaction trace and the final application
state. Deterministic checks verify tool use, execution order, and saved records.
A model judge assesses requirements that call for semantic or visual interpretation.

- **Step Reward (/100)** averages task scores computed from weighted rubric checks.
- **Pass Rate (%)** is the percentage of tasks that earn full credit on every rubric check.

Valid agent failures count toward both metrics. Infrastructure failures are
reported separately and excluded from both denominators.

## CamAct-CLAR

**Closed-Loop Action-Guided Retrieval** connects album retrieval to progress on
the requested action. The agent can search metadata, browse thumbnail grids,
read a photo's metadata, and inspect originals through `album_search`,
`album_browse`, `album_get_metadata`, and `image_view`.

After tool results and user replies, an observer tracks candidate photos,
originals delivered to the model, user requirements, and application receipts.
The harness generates feedback from this record without an additional model
call. The agent receives it alongside the full interaction history and can
use it to decide whether to retrieve, clarify, act, or verify a saved result.

## Installation

Use Linux with Git, Bash, and Python 3.13 with `venv` and `pip`. The evaluator
dependency lock was verified on Python 3.13.11. Run commands from the repository
root in the activated environment.

```bash
git clone https://github.com/Ryanjxy123/camact.git
cd camact
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

This installs the dependencies for CLAR, the canonical harness, and the Unified
Evaluator. Additional runtimes are listed under [Optional harnesses](#optional-harnesses).

## Dataset Preparation

The CamAct benchmark dataset is available on [Hugging Face](https://huggingface.co/datasets/Ryanjxy/CamAct-Benchmark). Use the provided download script to retrieve the dataset and prepare it for evaluation.

```bash
python scripts/download_benchmark.py
```

The script downloads the current dataset by default and prints the verified
snapshot path. Evaluation uses the most recently prepared snapshot in the
default `data/` cache. Use `--revision REVISION` for a specific Hugging Face
commit, tag, or branch. Use `--offline` to verify the active cached snapshot.
With both options, specify a cached commit SHA.

Use `--data-dir` for an alternate cache or
`python scripts/download_benchmark.py --snapshot /path/to/snapshot` to verify
an existing dataset. Set `CAMACT_BENCHMARK_ROOT` to the printed snapshot path
when using an alternate location, or pass `--benchmark-root` to run and
evaluation commands.

## Model Configuration

```bash
cp configs/canonical.example.json configs/canonical.local.json
export DEEPSEEK_API_KEY='<agent-api-key>'
export CAMACT_QWEN_API_KEY='<simulator-and-judge-api-key>'
```

In `configs/canonical.local.json`, set each role's `base_url`, `model`,
`protocol`, and `api_key_env` for your provider. The agent needs image inputs
and native tool calling. Its supported protocols are `openai-chat`,
`openai-responses`, `anthropic-messages`, and `google-generative-language`.
The simulator is used for multi-turn tasks. Both the simulator and judge
use `openai-chat`. Export the credentials under the configured
`api_key_env` names. [Environment variables](.env.example)

## Quick Start

Run one benchmark task with CamAct-CLAR.

```bash
python -m harness.clar run --config configs/canonical.local.json \
  --user-id 10129939_N08 --tasks task_001 --run-dir runs/clar-one
```

CLAR runs the official evaluator, retains the execution and visual evidence,
and writes `result.json` and `summary.json` under `runs/clar-one/`. The canonical
entry point, `python -m camact_harness run`, accepts the same flags. Add
`--save-artifacts` to a canonical run to retain evidence for rescoring.

## Benchmark Evaluation

Use the dispatcher for a task subset or the full benchmark. It accepts task
folders or canonical task IDs with `--tasks`. Omit `--tasks` to run all tasks
for the selected users. Add `--dry-run` to preview selection and commands
without making model requests.

```bash
python scripts/run_benchmark.py --harness clar --config configs/canonical.local.json \
  --users 10129939_N08 --tasks task_001 task_003 --parallel 2 --output runs/clar-subset

python scripts/run_benchmark.py --harness clar --config configs/canonical.local.json \
  --all-users --parallel 6 --output runs/clar-benchmark
```

The output `summary.json` reports Step Reward, Pass Rate, the effective
denominator, and missing or infrastructure-failed tasks. Use `--harness canonical`
with the same config to run the canonical baseline.

To rescore the saved CLAR episode with the configured judge and the same
dataset snapshot, run the command below. The result is written to
`runs/clar-one/rescore/result.json`.

```bash
python -m harness.clar evaluate --config configs/canonical.local.json --run-dir runs/clar-one
```

### Optional harnesses

<details>
<summary>CamRoll</summary>

Use a separate Python 3.13 environment for CamRoll's locked dependencies
and keep the Unified Evaluator in the main environment.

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

Configure `camact_config`, `memory_vlm`, and `embedding` in the local template.
Set `memory_root` to a compatible frozen memory or build one with the configured
providers. Use `--resume` to continue a partial build.

```bash
.venv-camroll/bin/python -m harness.camroll --config configs/camroll.local.json \
  memory-build --user 10129939_N08
python scripts/run_benchmark.py --harness camroll --config configs/camroll.local.json \
  --python .venv-camroll/bin/python --users 10129939_N08 --tasks task_001 --output runs/camroll-one
```

</details>

<details>
<summary>HippoRAG2 MM-RAG</summary>

Install the pinned API backend in a separate Python 3.11 environment.

```bash
mkdir -p external
git clone https://github.com/OSU-NLP-Group/HippoRAG external/HippoRAG
git -C external/HippoRAG checkout --detach d5c8329422e0a0b834a15874545cb6a74b4f9b26
python3.11 -m venv .venv-hipporag
.venv-hipporag/bin/python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
.venv-hipporag/bin/python -m pip install -r harness/hipporag2/requirements.lock -e external/HippoRAG
export CAMACT_EVALUATOR_PYTHON="$PWD/.venv/bin/python"
cp configs/hipporag.example.json configs/hipporag.local.json
```

Set `memory_root` to the frozen per-user document exports and `index_root` to
their corresponding native indexes. Configure `camact_config`, `openie`, and
`embedding` in the local template to match these resources.

```bash
.venv-hipporag/bin/python -m harness.hipporag2 --config configs/hipporag.local.json \
  index-check --user 20198157_N00
python scripts/run_benchmark.py --harness hipporag2 --config configs/hipporag.local.json \
  --python .venv-hipporag/bin/python --users 20198157_N00 --tasks task_003 --output runs/hipporag-one
```

</details>

<details>
<summary>Claude Code, Codex, dsh, and OpenClaw</summary>

Use Linux x86-64 with Bubblewrap and user namespaces enabled. The installer
uses `tar` and installs the pinned Node runtime and the selected CLI under
`.tools/`. The installer and dispatcher accept `claude-code`, `codex`,
`dsh`, and `openclaw`.

```bash
bash scripts/install_runtimes.sh codex
cp configs/native.example.json configs/native.local.json
```

Configure the chosen harness's `provider` and the simulator and judge roles
in the local JSON. The template uses Anthropic Messages for Claude Code,
OpenAI Responses for Codex, DeepSeek Messages for dsh, and OpenAI-compatible
Chat for OpenClaw.

```bash
python -m harness.native_harness.cli --config configs/native.local.json check-config
python scripts/run_benchmark.py --harness codex --config configs/native.local.json \
  --users 10129939_N08 --tasks task_001 --output runs/codex-one
```

For exact Codex image replay, install Rust 1.90.0 and pass `--codecs` when
installing Codex. Some native visual records require the pinned FFmpeg build,
selectable via `CAMACT_FFMPEG`.

</details>

## Reproducing Results

For the paper's main comparison, use CamAct-Benchmark, DeepSeek-V4.1-Flash
as the agent, and Qwen3.8-27B at temperature 0 as both simulator and judge.
The paper uses 50 agent steps, 10 simulator replies, a 30-minute task timeout,
and an agent output budget of 2,048 tokens per request. These settings are in
`configs/canonical.example.json` and `configs/native.example.json`. Use the
full-benchmark command above with the corresponding harness and config.

| Harness | Pass Rate (%) | Step Reward (/100) | Agent tokens (M) |
| --- | ---: | ---: | ---: |
| CamAct-CLAR | **69.25** | **87.32** | 167.70 |
| Codex | 58.50 | 68.43 | 494.23 |
| CamRoll | 52.25 | 78.53 | 175.32 |

Matching the CamRoll and HippoRAG2 experiments requires the frozen retrieval
resources used in the paper. Self-RAG, LightMem, Mem0, and the CLAR tools-only
ablation require experiment code or configurations beyond this release.

## Repository Structure

```text
benchmark/              Task runtime, simulated services, and scoring
harness/clar/           CamAct-CLAR
harness/baseline/       Canonical agent harness
harness/camroll/        CamRoll adapter
harness/hipporag2/      HippoRAG2 multimodal adapter
harness/native_harness/ Native CLI harnesses
evaluation/camact_eval/ Unified Evaluator and visual verification
configs/                Model and runtime templates
scripts/                Dataset download, runtime install, and benchmark dispatch
```

## Acknowledgements

CamAct builds on CamRoll's work on personal camera roll VQA and uses its photo
albums. The CamRoll baseline connects the upstream memory builder and retrieval
tools to CamAct's simulated applications. [CamRoll project](https://github.com/thaoshibe/camroll)

CamAct also draws on HippoRAG2, τ-bench, and Claw-Eval. The repository license
covers original CamAct material. Upstream components retain their respective
terms and attribution. [Third-party notices](THIRD_PARTY_NOTICES.md)

## Citation

Coming soon.

## License

[Attribution-NonCommercial-ShareAlike 4.0 International](https://creativecommons.org/licenses/by-nc-sa/4.0/)
