<div align="center">

<picture>
  <source media="(prefers-color-scheme: light)" srcset="assets/logo-light.svg">
  <img src="assets/logo.svg" alt="PromptMill" width="280">
</picture>

<br/>

**AI-powered prompt generator for video, image, audio, 3D and creative content**

[![Python 3.13+](https://img.shields.io/badge/Python-3.13+-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![Gradio](https://img.shields.io/badge/Gradio-6.x-FF6F00?style=flat-square&logo=gradio&logoColor=white)](https://gradio.app)
[![Docker](https://img.shields.io/badge/Docker-Prebuilt%20images-2496ED?style=flat-square&logo=docker&logoColor=white)](https://github.com/kekzl/PromptMill/pkgs/container/promptmill)
[![Ruff](https://img.shields.io/badge/Ruff-Linted-D7FF64?style=flat-square&logo=ruff&logoColor=black)](https://docs.astral.sh/ruff/)
[![License: MIT](https://img.shields.io/badge/License-MIT-22c55e?style=flat-square)](LICENSE)
[![GitHub stars](https://img.shields.io/github/stars/kekzl/PromptMill?style=flat-square&logo=github)](https://github.com/kekzl/PromptMill)

[Quick Start](#-quick-start) · [Features](#-features) · [Supported Targets](#-supported-targets) · [Models](#-llm-options) · [REST API](#-rest-api) · [Configuration](#%EF%B8%8F-configuration)

</div>

---

## Overview

PromptMill is a self-contained web UI that runs **entirely locally** - no API keys, no cloud dependencies. It uses selectable LLMs (scaled by your GPU VRAM) to generate optimized prompts for AI video, image, audio, 3D and writing tools.

<div align="center">
<table>
<tr>
<td align="center"><b>194</b><br><sub>Prompt Targets</sub></td>
<td align="center"><b>8</b><br><sub>LLM Tiers</sub></td>
<td align="center"><b>2B-27B</b><br><sub>Parameters</sub></td>
<td align="center"><b>100%</b><br><sub>Local</sub></td>
</tr>
</table>
</div>

---

## 🚀 Quick Start

One command, nothing to compile. The images are prebuilt on GHCR.

```bash
git clone https://github.com/kekzl/PromptMill.git
cd PromptMill
./start.sh
```

`start.sh` detects whether the NVIDIA container runtime is available, pulls the matching image, waits for the health check and prints the URL. Stop it again with `./start.sh stop`.

<details>
<summary>Without the script</summary>

```bash
docker compose --profile gpu up -d    # NVIDIA GPU
docker compose --profile cpu up -d    # CPU only
```

Or without cloning anything, straight from the published image:

```bash
docker run -d --name promptmill -p 127.0.0.1:7610:7610 \
  -v promptmill-models:/app/models \
  ghcr.io/kekzl/promptmill:cpu

# GPU (needs nvidia-container-toolkit)
docker run -d --name promptmill --gpus all -p 127.0.0.1:7610:7610 \
  -v promptmill-models:/app/models \
  ghcr.io/kekzl/promptmill:gpu
```

</details>

Open **http://localhost:7610** - API docs at **http://localhost:7610/docs**.

> The prompt-writing model auto-downloads on first use and persists in the `promptmill-models` volume.

### Available images

| Image | Base | Use |
|:------|:-----|:----|
| `ghcr.io/kekzl/promptmill:cpu` | `python:3.14-slim-trixie` | No GPU required |
| `ghcr.io/kekzl/promptmill:gpu` | `nvidia/cuda:13.5.1-runtime-ubuntu26.04` | NVIDIA GPU, CUDA offload |

Version-pinned tags follow releases: `ghcr.io/kekzl/promptmill:3.6.0-cpu`.

Images carry an SBOM and a signed build provenance:

```bash
gh attestation verify oci://ghcr.io/kekzl/promptmill:cpu -R kekzl/PromptMill
```

### Building from source

```bash
docker compose -f docker-compose.yml -f docker-compose.build.yml \
  --profile gpu up -d --build
```

The CPU image installs `llama-cpp-python` from the project's own wheel index and needs no
compiler. The GPU image compiles it against CUDA, which takes a while.

---

## ✨ Features

- **Smart GPU Detection** - Automatically selects the best model for your VRAM
- **8 LLM Tiers** - From 2B (CPU) to 27B parameters (24GB+ VRAM) using uncensored Qwen and Gemma models
- **194 Specialized Targets** - Video (52), Image (46), Audio (32), 3D (30), Creative (34)
- **Category Filter** - Narrow 194 targets down to one category, or type to search
- **Per-Category Examples** - The starter ideas match the selected target, not just video
- **Session History** - The last 20 generations, restorable with their inputs
- **REST API** - Generate prompts from scripts, streaming or buffered
- **Model Cleanup** - Delete downloaded models to free disk space
- **Zero Config** - Prebuilt images, one start script
- **Offline After Setup** - No API keys, no telemetry, no internet needed after the first model download (only `/docs` loads its viewer from a CDN)
- **Safe Defaults** - Reachable from your machine only, optional password, pinned and checksum-verified models
- **Request Queue** - One generation at a time, up to 8 running or waiting, then a clear "busy" answer

---

## 📸 Screenshots

<div align="center">

### Main Interface
<img src="assets/screenshot-main.png" alt="PromptMill Main Interface" width="800">

*Category filter, matching examples and the generated prompt*

### Target Selection
<img src="assets/screenshot-models.png" alt="PromptMill target list filtered to Video" width="800">

*Filter 194 targets by category, or type to search*

</div>

---

## 🎯 Supported Targets

<table>
<tr>
<td width="50%">

### 🎬 Video (52)
Wan2.1, Wan2.2, Wan2.5, Hunyuan Video, Hunyuan Video 1.5, Runway Gen-3, Runway Gen-4.5, Kling AI, Kling 2.1, Kling 2.5, Kling Video O1, Pika Labs, Pika 2.1, Pika 2.2, Luma Dream Machine, Luma Ray2, Luma Ray3, Sora, Sora 2, Veo, Veo 3, Veo 3.1, Hailuo AI, Hailuo 02, Grok Imagine, Vidu Q1, Seedance, SkyReels V1, Mochi 1, CogVideoX, LTX Video, LTX-2, Open-Sora, MovieGen, Pyramid Flow, Allegro, Kling 3.0, Seedance 2.0, Wan 2.6, Hailuo 2.3, PixVerse V5, Midjourney Video, Runway Aleph, Kling 4.0, Seedance 2.5, Wan 3.0, HappyWan, LTX-2.5, PixVerse V7, Gemini Omni Flash, Runway Aleph 2, Muse Video 2

### 🖼️ Image (46)
Stable Diffusion, SDXL, SD 3.5, Midjourney, Midjourney v7, FLUX, FLUX 2, FLUX 2 Max, FLUX Pro, FLUX Kontext, DALL-E 3, ComfyUI, Ideogram, Ideogram 3, Leonardo AI, Adobe Firefly, Adobe Firefly 3, Recraft, Recraft V3, Imagen 3, Imagen 4, GPT-4o Images, GPT Image 1.5, Reve Image, HiDream-I1, Qwen-Image, Qwen-Image Edit, Grok Image, Hunyuan Image 3.0, Seedream 4.5, Gemini 3 Pro Image, Playground v3, Krea AI, Luma Photon, Z-Image, GPT Image 2, Nano Banana 2, Midjourney V8, Ideogram 4, Reve 2.1, GPT Image 2.6, Nano Banana 3, FLUX 3, Ideogram 4.6, Seedream 5.5, Qwen-Image-2.1

</td>
<td width="50%">

### 🔊 Audio (32)
Suno AI, Suno v4.5, Suno v5, Udio, Udio 2.0, ElevenLabs, ElevenLabs SFX, Eleven Music, Mureka AI, SOUNDRAW, Beatoven.ai, Stable Audio 2.0, Stable Audio 2.5, MusicGen, Google MusicFX, Riffusion, Bark, ACE Studio, AIVA, Boomy, Suno v5.5, Lyria 3, MiniMax Music 2.5, ElevenLabs v3, ACE-Step, MMAudio, Suno v6, Lyria 4, Eleven Music v2.5, ElevenLabs v4, Stable Audio 3.0, MiniMax Music 3.0

### 🧊 3D (30)
Meshy, Meshy 4, Meshy 5, Tripo AI, Tripo 2.0, Tripo 3.0, Rodin, Rodin Gen-2, Spline, Sloyd, 3DFY.ai, Luma Genie, Masterpiece X, Hunyuan3D, Hunyuan3D 2.1, Trellis, TripoSR, Unique3D, SF3D, InstantMesh, CSM 3D, Hunyuan3D 3.0, TRELLIS.2, SAM 3D, Meshy 6, Marble, Meshy 7.5, Hunyuan3D 3.6, Tripo H3.5, Rodin Gen-2.5

### ✍️ Creative (34)
Story Writer, Code Generator, Technical Writer, Marketing Copy, SEO Content, Screenplay Writer, Social Media, Podcast Script, UX Writer, Press Release, Poetry, Data Analysis, Business Plan, Academic Writer, Tutorial Writer, Newsletter, Legal Documents, Grant Writing, API Documentation, Course Content, Pitch Deck, Meeting Notes, Changelog, Recipe Writer, Travel Guide, Workout Plan, Resume/CV, Cover Letter, Product Description, Email Template, Speech Writer, FAQ Writer, Bio Writer, Testimonial

</td>
</tr>
</table>

---

## 🧠 LLM Options

PromptMill automatically selects a tier based on detected VRAM. All tiers are **uncensored** builds of Qwen 3.5, Gemma 4 and Qwen 3.8, with thinking switched off. The Needs column is the whole process measured on an RTX 5090 at the listed context length (the CPU row is an estimate). The chat template is read from the GGUF, not hardcoded.

| VRAM | Model | Context | Needs | Quality |
|:-----|:------|:--------|:------|:--------|
| CPU | Qwen 3.5 2B Q6_K | 8K | ~2GB | ⭐ |
| 4GB | Qwen 3.5 2B Q8 | 8K | ~3.1GB | ⭐⭐ |
| 6GB | Qwen 3.5 4B Q6_K | 8K | ~4.6GB | ⭐⭐⭐ |
| 8GB | Qwen 3.5 9B Q4_K_M | 8K | ~6.1GB | ⭐⭐⭐⭐ |
| 12GB | Qwen 3.5 9B Q8 | 8K | ~9.3GB | ⭐⭐⭐⭐ |
| 16GB | Gemma 4 12B Q6_K | 8K | ~12.9GB | ⭐⭐⭐⭐⭐ |
| 24GB | Qwen 3.8 27B Q4_K | 32K | ~18.1GB | ⭐⭐⭐⭐⭐ |
| 32GB+ | Qwen 3.8 27B Q6_K | 32K | ~23.1GB | ⭐⭐⭐⭐⭐ |

Upgrading from 3.5 or older: the new model is downloaded on first use. The old Dolphin files stay in the model volume until you press **Delete All** in the model management panel, which removes every downloaded model.

---

## 🔌 REST API

Everything the UI does is reachable over HTTP. Interactive docs: `http://localhost:7610/docs`.

| Method | Path | Purpose |
|:-------|:-----|:--------|
| `GET` | `/health` | Health and status for orchestration |
| `GET` | `/api/targets` | List targets, optional `?category=Video` |
| `GET` | `/api/models` | List LLM tiers and their download state |
| `POST` | `/api/generate` | Generate a prompt, returns JSON |
| `POST` | `/api/generate/stream` | Generate a prompt, streams plain text |

```bash
curl -s http://localhost:7610/api/generate \
  -H 'content-type: application/json' \
  -d '{"input": "a lone lighthouse in a storm at dusk", "target": "[Video] Sora 2"}'
```

```json
{
  "prompt": "Wide establishing shot of a lone lighthouse ...",
  "target": "[Video] Sora 2",
  "model": "32GB+ VRAM (RTX 5090)",
  "characters": 412,
  "words": 63
}
```

Optional fields: `model`, `temperature` (0.1-2.0), `max_tokens` (100-2000). Omitting `model` uses the VRAM-selected tier.

With `PROMPTMILL_PASSWORD` set, add `-H 'Authorization: Bearer <password>'`. `/health` never needs it.

| Status | Meaning |
|:-------|:--------|
| `401` | Password missing or wrong |
| `403` | Request came from another website |
| `404` | Unknown target, model or category |
| `411`, `413` | Body without `Content-Length`, or larger than 1 MiB |
| `422` | Invalid field, for example input over 10,000 characters |
| `503` | Generation failed, or the queue is full (then with `Retry-After`) |

Health response:

```json
{
  "status": "healthy",
  "version": "3.6.0",
  "model_loaded": false,
  "model_path": null,
  "roles_count": 194,
  "disk_usage_bytes": 0
}
```

---

## ⚙️ Configuration

The app auto-configures based on your hardware:

- **GPU detected** → Uses all layers on GPU, selects model by VRAM
- **No GPU** → CPU mode with the lightweight 2B model

The UI overrides both: pick any tier, and set GPU layers manually (changing it reloads the model with the new split).

### Environment Variables

| Variable | Default | Description |
|:---------|:--------|:------------|
| `PROMPTMILL_PORT` | `7610` | Host port published by docker compose |
| `PROMPTMILL_BIND` | `127.0.0.1` | Host address published by docker compose, `0.0.0.0` for the network |
| `PROMPTMILL_PASSWORD` | empty | Password for UI, API and docs. Browser: any user name. Scripts: `Authorization: Bearer <password>` |
| `ALLOWED_HOSTS` | empty | Comma-separated host names to answer to (DNS rebinding protection). `localhost` always works |
| `SERVER_HOST` | `127.0.0.1` (`0.0.0.0` in the images) | Server bind address |
| `SERVER_PORT` | `7610` | Port the app listens on |
| `MODELS_DIR` | `/app/models` | Directory for model storage |
| `LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR` |

Copy `.env.example` to `.env` to set them for docker compose.

> **Security Note**: PromptMill is reachable from the local machine only, both outside Docker and through docker compose. To use it from other devices, set `PROMPTMILL_BIND=0.0.0.0` together with `PROMPTMILL_PASSWORD`. Put an HTTPS reverse proxy in front for anything public, see [SECURITY.md](SECURITY.md).
>
> **Upgrading from 3.4 or older**: docker compose used to publish on all interfaces. Set `PROMPTMILL_BIND=0.0.0.0` to keep network access.

---

## 📁 Project Structure

```
PromptMill/
├── src/promptmill/          # Application source (Hexagonal Architecture)
│   ├── __main__.py          # Entry point
│   ├── container.py         # Dependency injection container
│   ├── domain/              # Domain layer (entities, ports, exceptions)
│   │   ├── entities/        # Model, Role, GPUInfo
│   │   ├── value_objects/   # PromptGenerationRequest/Result
│   │   ├── ports/           # Abstract interfaces (LLM, Repository)
│   │   └── exceptions.py    # Domain exceptions
│   ├── application/         # Application layer (use cases, services)
│   │   ├── use_cases/       # GeneratePrompt, LoadModel, etc.
│   │   └── services/        # PromptService, ModelService, HealthService
│   ├── infrastructure/      # Infrastructure layer (adapters, config)
│   │   ├── adapters/        # LlamaCpp, HuggingFace, NvidiaSmi adapters
│   │   ├── config/          # Settings, ModelConfigs
│   │   └── persistence/     # RolesData (194 prompt templates)
│   └── presentation/        # Presentation layer
│       ├── gradio_app.py    # Gradio UI
│       ├── api.py           # REST API router
│       ├── examples.py      # Per-category starter examples
│       ├── history.py       # Per-session prompt history
│       ├── security.py      # Password, host and cross-site checks
│       └── theme.py         # Dark theme configuration
├── tests/                   # Unit & integration tests
├── start.sh                 # One-command launcher
├── docker-compose.yml       # Runs the prebuilt GHCR images
├── docker-compose.build.yml # Build overlay for contributors
├── Dockerfile.gpu           # CUDA build
├── Dockerfile.cpu           # CPU build
├── Dockerfile.test          # Lint + test image (no llama-cpp compile)
├── pyproject.toml           # Project config & dependencies
└── uv.lock                  # Exact, hash-checked dependency versions
```

---

## 🛠️ Development

Everything runs in containers; no local Python toolchain needed.

```bash
# Lint, format check and the full test suite
docker compose -f docker-compose.yml -f docker-compose.build.yml \
  --profile test run --rm test

# Just the tests
docker compose -f docker-compose.yml -f docker-compose.build.yml \
  --profile test run --rm test pytest tests -q

# Lint and autofix
docker compose -f docker-compose.yml -f docker-compose.build.yml \
  --profile test run --rm test sh -c "ruff check --fix . && ruff format ."
```

<details>
<summary>Local toolchain instead (Python 3.13+ and <a href="https://docs.astral.sh/uv/">uv</a>)</summary>

```bash
uv sync --extra dev
uv run python -m promptmill
uv run ruff check --fix && uv run ruff format
uv run pytest tests -q
```

</details>

### Architecture

PromptMill uses **Hexagonal Architecture** (Ports and Adapters) with **Domain-Driven Design**:

- **Domain Layer**: Pure Python entities, value objects, and port interfaces. No external imports.
- **Application Layer**: Use cases and services orchestrating business logic
- **Infrastructure Layer**: Adapters implementing ports (LlamaCpp, HuggingFace, NvidiaSmi)
- **Presentation Layer**: Gradio UI and the REST API

---

## 🔧 Troubleshooting

### CUDA/GPU Errors
- Set GPU Layers to `0` in the UI for CPU-only mode
- Ensure NVIDIA drivers are installed: `nvidia-smi`
- For Docker, the nvidia-container-toolkit must be installed; `./start.sh` falls back to CPU when it is missing

### Model Download Issues
- Check internet connectivity
- Models live in the `promptmill-models` volume; inspect with `docker volume inspect promptmill_promptmill-models`
- Delete and re-download via "Model Management" in the UI

### Memory Issues
- Try a smaller model (lower VRAM tier)
- Close other GPU-intensive applications
- The model auto-unloads after 10 seconds of inactivity

### Not Reachable From Other Devices
The default is local access only. Set in `.env`, then run `./start.sh` again:
```bash
PROMPTMILL_BIND=0.0.0.0
PROMPTMILL_PASSWORD=<long random password>
```

### 403 "Cross-site request blocked" Behind a Proxy
The proxy must pass the original host name as `Host` or `X-Forwarded-Host`.

### Port Already in Use
```bash
PROMPTMILL_PORT=8080 ./start.sh
```

---

## 🤝 Contributing

Contributions welcome! Feel free to:
- Report bugs or request features via [Issues](https://github.com/kekzl/PromptMill/issues)
- Submit pull requests

---

## 📄 License

MIT License - see [LICENSE](LICENSE) for details.

---

<div align="center">

**[⬆ Back to top](#)**

Made with ❤️ for the AI creative community

</div>

## Author

Built by [Raph](https://github.com/kekzl), who also runs [AImeric](https://aimeric.de/?utm_source=github): online training on AI literacy, cyber security and data protection for companies (in German).
