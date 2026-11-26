# Decisions

## 2026-11-26: Ollama as the model server

Ollama serves both the LLM and the VLM. Its image is published for amd64 and
arm64, so the same compose file runs on the laptop and on any DGX model, it
supports vision and tool calling, and it exposes the OpenAI-compatible API.
vLLM stays as a stretch item for the throughput demo (`nvcr.io/nvidia/vllm`).

## 2026-11-26: one compose file, two env files

`local` and `dgx` run the same services. The difference is model size and
parallelism, which live in `.env.example` and `.env.dgx.example`.

## 2026-11-26: Apache 2.0 models only

Qwen3, Qwen3-VL and gpt-oss. Tags and sizes were checked against the Ollama
registry on this date.

## 2026-11-26: no agent framework

The orchestrator is a hand-written tool-calling loop. See `agent-demos.md`.

## 2026-11-26: SSE, not WebSockets

All live data flows server to browser only. SSE survives the Vite proxy
without extra configuration and reconnects on its own.

## 2026-11-26: Jupyter on the NGC PyTorch container

`nvcr.io/nvidia/pytorch:26.11-py3` is published for amd64 and arm64 and ships
CUDA and PyTorch built for the host. It is the container NVIDIA documents for DGX.

## 2026-11-26: target is the DGX Spark, session is remote

The target is the DGX Spark (arm64, 128 GB of unified memory). The session is
remote: the presenter runs the stack on a Spark and shares the screen, each
participant runs the same repo on their own, and everyone uses `localhost`.

Consequences:

- Participants build and run the repo themselves, so a clean clone must work
  by following `docs/guia-participante.md` and nothing else.
- Downloads (about 125 GB) happen on each participant's side the day before.
- Images are built on each Spark (arm64). A laptop only proves the amd64 path.
- Memory budget: LLM and VLM stay loaded (about 35 GB); the 65 GB showcase
  model is loaded on demand and evicts one of them (`OLLAMA_MAX_LOADED_MODELS=2`).
- GPU memory may not be reported per GPU on unified memory; the GPU panel
  falls back to host memory.

## Open questions

| Question | Why it matters |
|---|---|
| Is `qwen3-vl:32b` fast enough live on the Spark? | Measure tokens/s on a Spark; fall back to `qwen3-vl:8b` if the vision step drags. |
