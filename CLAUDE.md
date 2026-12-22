# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

**PromptMill** (v3.6.0) - a self-contained Gradio web UI plus REST API that generates
optimized prompts for image, video, audio, 3D and creative-writing targets. 194 prompt
templates across those five categories; the model that writes them is picked automatically
from the GPU's VRAM.

The canonical lists live in code, not here:

- targets/templates: `src/promptmill/infrastructure/persistence/` (`ROLES_DATA`)
- model tiers: `src/promptmill/infrastructure/config/` (`MODEL_CONFIGS`)
- routes/wiring: `src/promptmill/container.py`
- HTTP surface: `src/promptmill/presentation/api.py`

## Commands

```bash
./start.sh                              # detects GPU, pulls the GHCR image, waits for health
docker compose --profile gpu up -d      # NVIDIA CUDA, prebuilt image
docker compose --profile cpu up -d      # CPU only, prebuilt image

# Lint, format check and the full suite. No llama-cpp compile, no GPU.
docker compose -f docker-compose.yml -f docker-compose.build.yml \
  --profile test run --rm test

# Build from source instead of pulling
docker compose -f docker-compose.yml -f docker-compose.build.yml \
  --profile gpu up -d --build
```

UI on http://localhost:7610, OpenAPI docs on /docs. `PYTHONPATH=src` is required for any
direct invocation, the package uses a src layout.

`docker-compose.yml` only references the published images. Anything that builds lives in
`docker-compose.build.yml`, so a third party never triggers a CUDA compile by accident.

## Architecture

Hexagonal (ports and adapters) with DDD, pure Python 3.13+.

```
src/promptmill/
├── domain/           # entities, value objects, ports, exceptions - NO external imports
├── application/      # use cases + services
├── infrastructure/   # adapters (llama-cpp, huggingface_hub, nvidia-smi), config, roles data
└── presentation/     # Gradio UI, REST API, examples, session history, theme
```

**The domain layer imports nothing external.** That is the rule the whole structure exists
for: adapters implement the ports (`LLMPort`, `ModelRepositoryPort`, `GPUDetectorPort`,
`RoleRepositoryPort`), the domain only ever sees the port.

`container.py` is a hand-written DI container: `@property` per dependency, lazy singletons,
no framework. Adding a dependency means adding a property there and nothing else.

## Behavior worth knowing before changing it

- **Models load lazily and unload themselves.** `PromptService` drops the model after
  10 seconds of inactivity (RLock-guarded timer). A test that seems to hang on a loaded
  model is usually waiting on that timer.
- **Heavy imports are deferred.** `llama_cpp` and `huggingface_hub` are imported inside the
  adapters, not at module scope, so the domain and the tests import fast. Keep it that way.
  The test image deliberately omits `llama-cpp-python` for the same reason.
- **Generation is a generator** (streamed into Gradio and into `/api/generate/stream`), not
  a return value.
- **"Already loaded" means path, GPU split AND context length.** The GPU-layers slider is a real
  override, and tiers may share a file; a path-only comparison would silently ignore both.
- **At most `max_pending` (8) generations run or wait** (`PromptService`), then
  `ServiceBusyError`, a 503 in the API. Each waiter blocks a server thread.
- **The chat template comes from the GGUF.** `Model.chat_format=None` lets llama.cpp use
  the embedded template; set it only as an override. A wrong template produces garbage silently, never a crash.
- **Thinking is switched off in the adapter.** Qwen and Gemma templates think by default, so `load()` binds
  `enable_thinking=False` to the chat handler. Without it, thoughts end up in the prompt.
- **Replaced model files go into `RETIRED_FILES`** (`model_configs.py`), so **Delete All** can remove them.
- **Context grows with the tier** (8K up to 32K on 24GB and 32GB). `vram_required` is weights plus
  KV cache at that context, so it must be recomputed when a context length changes.
- Model selection is by VRAM tier, 8 uncensored builds from 2B to 27B
  (Qwen 3.5, Gemma 4, Qwen 3.8).
  Thresholds live once in `select_model_by_vram` (`model_configs.py`); the use case calls it.
- **UI state is per session.** Examples and history live in `gr.State`, never in the
  `GradioApp` instance, which is shared across all browsers.
- **`SecurityMiddleware` is the only access control** (`presentation/security.py`): password,
  host allowlist, cross-site block, body limit. Gradio's `api_visibility="private"` only unlists
  a handler, it stays callable by name.
- **Dependencies are locked in `uv.lock`,** all three Dockerfiles install from it. After a change in
  `pyproject.toml` run `uv lock`, CI uses `--locked`. The GPU image takes the locked
  llama-cpp-python version but compiles it.
- **Models are pinned by commit and SHA-256** in `model_configs.py`. Update both with `filename`.
- **The CPU image installs llama-cpp-python from the project's own wheel index,**
  `--no-build-package`. A PyPI source build of 0.3.35 links its ggml shared objects without
  libstdc++, so they fail to `dlopen` with an undefined C++ ABI symbol. The GPU image
  builds from source (CUDA 13 has no published wheel) and passes `-lstdc++` explicitly, plus
  `GGML_NATIVE=OFF` so the binary does not depend on the build host's CPU.
- **`libgomp1` is required in the GPU runtime stage.** The CUDA runtime base image has no
  OpenMP runtime, but ggml links against it.
- **A broken inference runtime is invisible until generation.** `llama_cpp` is imported
  lazily and loaded through ctypes, so the container starts healthy and only fails on the
  first prompt. CI imports it explicitly for that reason.

## Release and images

`ghcr.io/kekzl/promptmill:{cpu,gpu}` are published by `.github/workflows/publish.yml`.

A merge to `master` does **not** publish. The auto-merge workflow enables auto-merge with
`GITHUB_TOKEN`, and a merge performed that way triggers no further workflow runs, so the
`push: branches: [master]` trigger never fires for merged PRs. To publish:

- publish a GitHub release, or push a `v*` tag with your own credentials: also tags
  `:X.Y.Z-cpu` and `:X.Y-cpu`
- or `gh workflow run publish.yml --ref master`: refreshes `:cpu` and `:gpu` only

The GPU job took 92 minutes for v3.5.0. Each image gets an SBOM and a signed provenance:
`gh attestation verify oci://ghcr.io/kekzl/promptmill:gpu -R kekzl/PromptMill`.

Branch protection on `master` requires the status check contexts `Code Quality`, `Tests`
and `Docker Build`, matched by job **name**. The test matrix reports one context per Python
version, so an aggregator job carries the literal name `Tests`. Renaming a CI job without
updating protection blocks every PR indefinitely.

## Conventions

- Python 3.13+ features are used deliberately (`@override`, `StrEnum`, `type` aliases,
  pattern matching).
- Dataclasses are `frozen=True, slots=True`. Keep new value objects immutable.
- Ruff with strict rules, target `py313`.
- Tests mirror the layers: `tests/unit/{domain,application,infrastructure,presentation}`
  plus `tests/integration`.
- **Never assert a target or role count as a literal.** Derive it from `ROLES_DATA`, or
  adding one template breaks unrelated tests.
