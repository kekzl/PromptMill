"""LlamaCpp adapter implementing LLMPort."""

import functools
import gc
import logging
import secrets
from collections.abc import Iterator
from pathlib import Path
from typing import Any, override

from promptmill.domain.exceptions import GenerationError, ModelLoadError, ModelNotLoadedError
from promptmill.domain.ports.llm_port import LLMPort

logger = logging.getLogger(__name__)


class LlamaCppAdapter(LLMPort):
    """Adapter for llama-cpp-python LLM inference.

    This adapter implements the LLMPort interface using llama-cpp-python
    for local LLM inference.
    """

    __slots__ = (
        "_batch_size",
        "_context_length",
        "_default_chat_format",
        "_gpu_layers",
        "_llm",
        "_model_path",
    )

    def __init__(
        self,
        chat_format: str | None = None,
        batch_size: int = 512,
    ) -> None:
        """Initialize the adapter.

        Args:
            chat_format: Fallback chat template for models without an override.
                None lets llama.cpp use the template embedded in the GGUF.
            batch_size: Batch size for inference.
        """
        self._llm: Any = None  # Llama instance, Any to avoid import at module level
        self._model_path: str | None = None
        self._gpu_layers: int | None = None
        self._context_length: int | None = None
        self._default_chat_format = chat_format
        self._batch_size = batch_size

    @override
    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
    ) -> Iterator[str]:
        """Generate text with streaming output.

        Args:
            system_prompt: The system prompt defining the AI's role.
            user_prompt: The user's input to respond to.
            temperature: Sampling temperature.
            max_tokens: Maximum tokens to generate.

        Yields:
            Text chunks as they are generated.

        Raises:
            ModelNotLoadedError: If no model is loaded.
            GenerationError: If the runtime fails mid-generation.
        """
        if self._llm is None:
            raise ModelNotLoadedError()

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        logger.debug(f"Generating with temp={temperature}, max_tokens={max_tokens}")

        try:
            response = self._llm.create_chat_completion(
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=True,
            )

            for chunk in response:
                choices = chunk.get("choices", [])
                if choices:
                    delta = choices[0].get("delta", {})
                    content = delta.get("content")
                    if content:
                        yield content

        except Exception as e:
            logger.error(f"Generation error: {e}")
            raise GenerationError(str(e)) from e

    @override
    def is_loaded(self) -> bool:
        """Check if a model is currently loaded.

        Returns:
            True if a model is loaded and ready for inference.
        """
        return self._llm is not None

    @override
    def get_loaded_model_path(self) -> str | None:
        """Get the path of the currently loaded model.

        Returns:
            Path string if a model is loaded, None otherwise.
        """
        return self._model_path

    @override
    def get_loaded_gpu_layers(self) -> int | None:
        """Get the GPU layer count the current model was loaded with.

        Returns:
            Layer count if a model is loaded, None otherwise.
        """
        return self._gpu_layers

    @override
    def get_loaded_context_length(self) -> int | None:
        """Get the context window the current model was loaded with.

        Returns:
            Context length if a model is loaded, None otherwise.
        """
        return self._context_length

    @override
    def load(
        self,
        model_path: str,
        n_gpu_layers: int,
        context_length: int,
        chat_format: str | None = None,
    ) -> None:
        """Load a model for inference.

        Args:
            model_path: Path to the model file.
            n_gpu_layers: Number of layers to offload to GPU (-1 for all).
            context_length: Maximum context window size.
            chat_format: Chat template name, or None for the adapter default
                (the GGUF-embedded template unless configured).

        Raises:
            FileNotFoundError: If model file doesn't exist.
            ModelLoadError: If model loading fails.
        """
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")

        # Unload any existing model first
        if self._llm is not None:
            self.unload()

        effective_chat_format = chat_format or self._default_chat_format

        logger.info(f"Loading model: {model_path}")
        logger.info(
            f"Config: n_gpu_layers={n_gpu_layers}, n_ctx={context_length}, "
            f"chat_format={effective_chat_format or 'gguf'}"
        )

        try:
            # Lazy import to avoid loading llama_cpp until needed
            from llama_cpp import Llama, llama_chat_format

            self._llm = Llama(
                model_path=model_path,
                n_ctx=context_length,
                n_gpu_layers=n_gpu_layers,
                n_batch=self._batch_size,
                chat_format=effective_chat_format,
                flash_attn=True,
                # Keep the full window cache: with swa_full=False Gemma 4 Q5 fell into
                # word loops in 12 of 44 runs, against 0 of 52 with it.
                swa_full=True,
                # The library default is one fixed seed, so every reload would repeat
                # the same prompt for the same input.
                seed=secrets.randbelow(2**32 - 1) + 1,
                verbose=False,
            )
            # Qwen and Gemma templates think by default, which would end up in the
            # prompt. create_chat_completion takes no template arguments, so bind
            # the switch to the handler; templates without it ignore the variable.
            handler = (
                self._llm.chat_handler
                or self._llm._chat_handlers.get(self._llm.chat_format)
                or llama_chat_format.get_chat_completion_handler(self._llm.chat_format)
            )
            self._llm.chat_handler = functools.partial(handler, enable_thinking=False)
            self._model_path = model_path
            self._gpu_layers = n_gpu_layers
            self._context_length = context_length
            logger.info("Model loaded successfully")

        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            self._llm = None
            self._model_path = None
            self._gpu_layers = None
            self._context_length = None
            raise ModelLoadError(model_path, str(e)) from e

    @override
    def unload(self) -> None:
        """Unload the current model and free resources."""
        if self._llm is not None:
            logger.info(f"Unloading model: {self._model_path}")
            del self._llm
            self._llm = None
            self._model_path = None
            self._gpu_layers = None
            self._context_length = None
            gc.collect()
            logger.info("Model unloaded, memory freed")
