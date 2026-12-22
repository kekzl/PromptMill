"""Model configurations by VRAM tier.

All tiers run Dolphin 3.0 (uncensored). ``vram_required`` is weights plus the
KV cache at the configured context length, not weights alone. The chat
template comes from the GGUF itself (``chat_format=None``). ``revision`` and
``sha256`` pin the exact file; update both when changing ``filename``.
"""

from promptmill.domain.entities.model import Model

# Model configurations organized by VRAM requirements
MODEL_CONFIGS: dict[str, Model] = {
    "cpu_only": Model(
        key="cpu_only",
        name="CPU Only (2-4GB RAM)",
        repo_id="bartowski/Dolphin3.0-Llama3.2-1B-GGUF",
        filename="Dolphin3.0-Llama3.2-1B-Q8_0.gguf",
        context_length=4096,
        n_gpu_layers=0,  # CPU only
        description="Dolphin 3.0 1B Q8 - Uncensored, lightweight",
        vram_required="~1.5GB",
        revision="617f94be9dfb802a3fa0ec64b12d7d085482a308",
        sha256="86c649e38e27f9bb492daab07b49093997d369d3c91cc1648414688917ceac4d",
    ),
    "4gb_vram": Model(
        key="4gb_vram",
        name="4GB VRAM (GTX 1650, RTX 3050)",
        repo_id="bartowski/Dolphin3.0-Llama3.2-3B-GGUF",
        filename="Dolphin3.0-Llama3.2-3B-Q4_K_M.gguf",
        context_length=4096,
        n_gpu_layers=-1,  # All layers on GPU
        description="Dolphin 3.0 3B Q4_K_M - Uncensored, good balance",
        vram_required="~2.5GB",
        revision="ac6b1ee98e3864ebd5998216f800a07d74b166b5",
        sha256="5d6d02eeefa1ab5dbf23f97afdf5c2c95ad3d946dc3b6e9ab72e6c1637d54177",
    ),
    "6gb_vram": Model(
        key="6gb_vram",
        name="6GB VRAM (RTX 2060, RTX 3060)",
        repo_id="bartowski/Dolphin3.0-Llama3.2-3B-GGUF",
        filename="Dolphin3.0-Llama3.2-3B-Q8_0.gguf",
        context_length=4096,
        n_gpu_layers=-1,
        description="Dolphin 3.0 3B Q8 - Uncensored, high quality",
        vram_required="~4GB",
        revision="ac6b1ee98e3864ebd5998216f800a07d74b166b5",
        sha256="d7a51f65ebd35e7e7da5632274183c9b54f38330e015a6c73adca0bf3523fdae",
    ),
    "8gb_vram": Model(
        key="8gb_vram",
        name="8GB VRAM (RTX 3070, RTX 4060, RTX 5060)",
        repo_id="bartowski/Dolphin3.0-Llama3.1-8B-GGUF",
        filename="Dolphin3.0-Llama3.1-8B-Q4_K_M.gguf",
        context_length=8192,
        n_gpu_layers=-1,
        description="Dolphin 3.0 8B Q4_K_M - Uncensored, excellent",
        vram_required="~6GB",
        revision="a6274707ba8c5f12d4521eabbce1b318bb2f27f5",
        sha256="268390e07edd407ad93ea21a868b7ae995b5950e01cad0db9e1802ae5049d405",
    ),
    "12gb_vram": Model(
        key="12gb_vram",
        name="12GB VRAM (RTX 3060 12GB, RTX 4070, RTX 5070)",
        repo_id="bartowski/Dolphin3.0-Llama3.1-8B-GGUF",
        filename="Dolphin3.0-Llama3.1-8B-Q6_K_L.gguf",
        context_length=8192,
        n_gpu_layers=-1,
        description="Dolphin 3.0 8B Q6_K_L - Uncensored, premium",
        vram_required="~8GB",
        revision="a6274707ba8c5f12d4521eabbce1b318bb2f27f5",
        sha256="c4467663657bede7468585c2963f7b5be68b267d2c7bea25cf558ac16ae8f74d",
    ),
    "16gb_vram": Model(
        key="16gb_vram",
        name="16GB VRAM (RTX 4080, RTX 5070 Ti, RTX 5080)",
        repo_id="bartowski/Dolphin3.0-Llama3.1-8B-GGUF",
        filename="Dolphin3.0-Llama3.1-8B-Q8_0.gguf",
        context_length=16384,
        n_gpu_layers=-1,
        description="Dolphin 3.0 8B Q8 - Uncensored, maximum quality",
        vram_required="~10GB",
        revision="a6274707ba8c5f12d4521eabbce1b318bb2f27f5",
        sha256="9461345d22b4e2b41939821613f3fd631e019e5364c0d4332fc88983b4ba0df3",
    ),
    "24gb_vram": Model(
        key="24gb_vram",
        name="24GB VRAM (RTX 3090, RTX 4090)",
        repo_id="bartowski/cognitivecomputations_Dolphin3.0-Mistral-24B-GGUF",
        filename="cognitivecomputations_Dolphin3.0-Mistral-24B-Q4_K_M.gguf",
        context_length=32768,
        n_gpu_layers=-1,
        description="Dolphin 3.0 Mistral 24B Q4_K_M, 32K context - Uncensored, large model",
        vram_required="~21GB",
        revision="e06c915c2847a92c183407f4b5b9efb51af882a1",
        sha256="6f193bbf98628140194df257c7466e2c6f80a7ef70a6ebae26c53b2f2ef21994",
    ),
    "32gb_vram": Model(
        key="32gb_vram",
        name="32GB+ VRAM (RTX 5090)",
        repo_id="bartowski/cognitivecomputations_Dolphin3.0-Mistral-24B-GGUF",
        filename="cognitivecomputations_Dolphin3.0-Mistral-24B-Q6_K_L.gguf",
        context_length=32768,
        n_gpu_layers=-1,
        description="Dolphin 3.0 Mistral 24B Q6_K_L, 32K context - Uncensored, maximum quality",
        vram_required="~25GB",
        revision="e06c915c2847a92c183407f4b5b9efb51af882a1",
        sha256="19341028840a9636c287ebe847f7e340eb6ebbd2fb5831db66e41070ec5417d8",
    ),
}

# Ordered list of model keys for display
MODEL_KEYS_ORDERED: list[str] = [
    "cpu_only",
    "4gb_vram",
    "6gb_vram",
    "8gb_vram",
    "12gb_vram",
    "16gb_vram",
    "24gb_vram",
    "32gb_vram",
]


def get_model_by_key(key: str) -> Model | None:
    """Get a model by its key.

    Args:
        key: Model configuration key.

    Returns:
        Model if found, None otherwise.
    """
    return MODEL_CONFIGS.get(key)


def get_model_by_name(name: str) -> Model | None:
    """Get a model by its display name.

    Args:
        name: Model display name.

    Returns:
        Model if found, None otherwise.
    """
    for model in MODEL_CONFIGS.values():
        if model.name == name:
            return model
    return None


def get_all_models() -> list[Model]:
    """Get all models in order.

    Returns:
        List of all Model configurations.
    """
    return [MODEL_CONFIGS[key] for key in MODEL_KEYS_ORDERED]


def get_model_names() -> list[str]:
    """Get all model display names in order.

    Returns:
        List of model display names.
    """
    return [MODEL_CONFIGS[key].name for key in MODEL_KEYS_ORDERED]


def select_model_by_vram(vram_mb: int) -> Model:
    """Select the optimal model based on available VRAM.

    Args:
        vram_mb: Available VRAM in megabytes.

    Returns:
        Best model for the available VRAM.
    """
    vram_gb = vram_mb / 1024

    match vram_gb:
        case v if v >= 28:
            return MODEL_CONFIGS["32gb_vram"]
        case v if v >= 22:
            return MODEL_CONFIGS["24gb_vram"]
        case v if v >= 14:
            return MODEL_CONFIGS["16gb_vram"]
        case v if v >= 10:
            return MODEL_CONFIGS["12gb_vram"]
        case v if v >= 7:
            return MODEL_CONFIGS["8gb_vram"]
        case v if v >= 5:
            return MODEL_CONFIGS["6gb_vram"]
        case v if v >= 3:
            return MODEL_CONFIGS["4gb_vram"]
        case _:
            return MODEL_CONFIGS["cpu_only"]
