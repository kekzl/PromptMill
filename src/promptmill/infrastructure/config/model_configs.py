"""Model configurations by VRAM tier.

All tiers run uncensored Qwen 3.5/3.8 or Gemma 4 variants. ``vram_required`` is weights plus the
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
        repo_id="HauhauCS/Qwen3.5-2B-Uncensored-HauhauCS-Aggressive",
        filename="Qwen3.5-2B-Uncensored-HauhauCS-Aggressive-Q6_K.gguf",
        context_length=8192,
        n_gpu_layers=0,
        description="Qwen 3.5 2B Q6_K - Uncensored, lightweight",
        vram_required="~2GB",
        revision="2bcf35c1ebf62c837c12c1aa90b578ff4717e831",
        sha256="ce45f35db3cc4b9b81867b9f2359dbfe18ddee37e560a308efb0b9f3eace41f4",
    ),
    "4gb_vram": Model(
        key="4gb_vram",
        name="4GB VRAM (GTX 1650, RTX 3050)",
        repo_id="HauhauCS/Qwen3.5-2B-Uncensored-HauhauCS-Aggressive",
        filename="Qwen3.5-2B-Uncensored-HauhauCS-Aggressive-Q8_0.gguf",
        context_length=8192,
        n_gpu_layers=-1,
        description="Qwen 3.5 2B Q8 - Uncensored, good balance",
        vram_required="~3.1GB",
        revision="2bcf35c1ebf62c837c12c1aa90b578ff4717e831",
        sha256="3d6ba5655ffb7be0108607b8764ba33920ad23335f08d683806bfa979d838793",
    ),
    "6gb_vram": Model(
        key="6gb_vram",
        name="6GB VRAM (RTX 2060, RTX 3060)",
        repo_id="HauhauCS/Qwen3.5-4B-Uncensored-HauhauCS-Aggressive",
        filename="Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-Q6_K.gguf",
        context_length=8192,
        n_gpu_layers=-1,
        description="Qwen 3.5 4B Q6_K - Uncensored, high quality",
        vram_required="~4.6GB",
        revision="c09cdbcdb1fefad6d335809d445621b5f5ba0c6e",
        sha256="ba93c21300854075ab42655bc30dca82c7c6c958f511d1ec9ea2b3e750b4b75f",
    ),
    "8gb_vram": Model(
        key="8gb_vram",
        name="8GB VRAM (RTX 3070, RTX 4060, RTX 5060)",
        repo_id="HauhauCS/Qwen3.5-9B-Uncensored-HauhauCS-Aggressive",
        filename="Qwen3.5-9B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf",
        context_length=8192,
        n_gpu_layers=-1,
        description="Qwen 3.5 9B Q4_K_M - Uncensored, excellent",
        vram_required="~6.1GB",
        revision="0a41c68809d375475f954be12ba7c40efa56c2a9",
        sha256="2ca636d9e81d3d23ca9b60c234fe185d30ec082eeba69ce770fdb0c76559a4f5",
    ),
    "12gb_vram": Model(
        key="12gb_vram",
        name="12GB VRAM (RTX 3060 12GB, RTX 4070, RTX 5070)",
        repo_id="HauhauCS/Qwen3.5-9B-Uncensored-HauhauCS-Aggressive",
        filename="Qwen3.5-9B-Uncensored-HauhauCS-Aggressive-Q8_0.gguf",
        context_length=8192,
        n_gpu_layers=-1,
        description="Qwen 3.5 9B Q8 - Uncensored, premium",
        vram_required="~9.3GB",
        revision="0a41c68809d375475f954be12ba7c40efa56c2a9",
        sha256="99e7f2201c0046b05d2825e4d8be6a2efad2b87b071cd55d37bdd9fbe201a58b",
    ),
    "16gb_vram": Model(
        key="16gb_vram",
        name="16GB VRAM (RTX 4080, RTX 5070 Ti, RTX 5080)",
        repo_id="culturerevolt/gemma-4-12b-heretic-abliterated-GGUF",
        filename="gemma-4-12b-heretic-Q6_K.gguf",
        context_length=8192,
        n_gpu_layers=-1,
        description="Gemma 4 12B Q6_K - Uncensored, maximum quality",
        vram_required="~12.9GB",
        revision="ca1e60be3a69f79a699ff85c9c3f97a1614e5617",
        sha256="ea50ec1e6065576314a09f4f2051e07d5bf61d8d6cce11c09249c155217aeeab",
    ),
    "24gb_vram": Model(
        key="24gb_vram",
        name="24GB VRAM (RTX 3090, RTX 4090)",
        repo_id="huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF",
        filename="Huihui-Qwen3.8-27B-abliterated-Q4_K.gguf",
        context_length=32768,
        n_gpu_layers=-1,
        description="Qwen 3.8 27B Q4_K, 32K context - Uncensored, large model",
        vram_required="~18.1GB",
        revision="c4b90228246aef7ecc6cb2be9d80575a911a0f3a",
        sha256="6c2c13cef89238c3604d756b07b3ef5fafebbd61095feb8553ff449c95e4c1c6",
    ),
    "32gb_vram": Model(
        key="32gb_vram",
        name="32GB+ VRAM (RTX 5090)",
        repo_id="huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF",
        filename="Huihui-Qwen3.8-27B-abliterated-Q6_K.gguf",
        context_length=32768,
        n_gpu_layers=-1,
        description="Qwen 3.8 27B Q6_K, 32K context - Uncensored, maximum quality",
        vram_required="~23.1GB",
        revision="c4b90228246aef7ecc6cb2be9d80575a911a0f3a",
        sha256="a5c159519d7bdba523578977d649dbfc48f2e47277ec77edd77670003b5b2492",
    ),
}

# Files that earlier releases downloaded. No tier uses them any more, but they
# still fill the model volume, so model management offers to delete them.
RETIRED_FILES: tuple[str, ...] = (
    "Dolphin3.0-Llama3.2-1B-Q8_0.gguf",
    "Dolphin3.0-Llama3.2-3B-Q4_K_M.gguf",
    "Dolphin3.0-Llama3.2-3B-Q8_0.gguf",
    "Dolphin3.0-Llama3.1-8B-Q4_K_M.gguf",
    "Dolphin3.0-Llama3.1-8B-Q6_K_L.gguf",
    "Dolphin3.0-Llama3.1-8B-Q8_0.gguf",
    "cognitivecomputations_Dolphin3.0-Mistral-24B-Q4_K_M.gguf",
    "cognitivecomputations_Dolphin3.0-Mistral-24B-Q6_K_L.gguf",
)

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
        case v if v >= 11:
            return MODEL_CONFIGS["12gb_vram"]
        case v if v >= 7:
            return MODEL_CONFIGS["8gb_vram"]
        case v if v >= 5:
            return MODEL_CONFIGS["6gb_vram"]
        case v if v >= 3.5:
            return MODEL_CONFIGS["4gb_vram"]
        case _:
            return MODEL_CONFIGS["cpu_only"]
