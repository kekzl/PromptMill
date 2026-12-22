"""HuggingFace Hub adapter implementing ModelRepositoryPort."""

import contextlib
import hashlib
import logging
import shutil
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import override

from promptmill.domain.entities.model import Model
from promptmill.domain.exceptions import ModelDownloadError
from promptmill.domain.ports.model_repository_port import ModelRepositoryPort

logger = logging.getLogger(__name__)


class HuggingFaceAdapter(ModelRepositoryPort):
    """Adapter for HuggingFace Hub model repository.

    This adapter implements the ModelRepositoryPort interface using
    huggingface_hub for downloading models.
    """

    __slots__ = ("_models_dir",)

    def __init__(self, models_dir: Path) -> None:
        """Initialize the adapter.

        Args:
            models_dir: Base directory for model storage.
        """
        self._models_dir = models_dir
        self._models_dir.mkdir(parents=True, exist_ok=True)

    @override
    def get_model_path(self, model: Model) -> Path | None:
        """Get local path if model exists.

        Args:
            model: The model to locate.

        Returns:
            Path to local model file, or None if not downloaded.
        """
        path = self._models_dir / model.filename
        return path if path.exists() else None

    @override
    def download_model(
        self,
        model: Model,
        progress_callback: Callable[[float], None] | None = None,
    ) -> Path:
        """Download model and return local path.

        Args:
            model: The model to download.
            progress_callback: Optional callback for progress updates (0.0-1.0).

        Returns:
            Path to the downloaded model file.

        Raises:
            ModelDownloadError: If download fails.
        """
        logger.info(f"Downloading model: {model.name}")
        logger.info(f"  Repo: {model.repo_id}")
        logger.info(f"  File: {model.filename}")

        try:
            # Lazy import to avoid loading huggingface_hub until needed
            from huggingface_hub import hf_hub_download

            # huggingface_hub 1.x dropped local_dir_use_symlinks; with local_dir
            # set it now always writes a real file, which is what we want.
            local_path = hf_hub_download(  # nosec B615
                repo_id=model.repo_id,
                filename=model.filename,
                revision=model.revision,
                local_dir=self._models_dir,
            )

            result_path = Path(local_path)
            self._verify(model, result_path)
            logger.info(f"Model downloaded: {result_path}")

            if progress_callback:
                progress_callback(1.0)

            return result_path

        except Exception as e:
            logger.error(f"Download failed: {e}")
            raise ModelDownloadError(model.name, str(e)) from e

    @staticmethod
    def _verify(model: Model, path: Path) -> None:
        """Compare the file with the pinned digest and remove it on mismatch.

        Raises:
            ValueError: If the digest differs.
        """
        if model.sha256 is None:
            return
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        if digest != model.sha256:
            path.unlink()
            raise ValueError(f"checksum mismatch: expected {model.sha256}, got {digest}")

    @override
    def delete_model(self, model: Model) -> bool:
        """Delete model from local storage.

        Args:
            model: The model to delete.

        Returns:
            True if model was deleted, False if it didn't exist.
        """
        path = self._models_dir / model.filename
        if path.exists():
            path.unlink()
            logger.info(f"Model deleted: {path}")
            return True
        return False

    @override
    def find_files(self, filenames: Iterable[str]) -> list[str]:
        """Return those of the given file names that exist in local storage."""
        return [name for name in filenames if (self._models_dir / name).is_file()]

    @override
    def delete_files(self, filenames: Iterable[str]) -> int:
        """Delete the given files from local storage and return how many existed."""
        found = self.find_files(filenames)
        for name in found:
            (self._models_dir / name).unlink()
            logger.info(f"Retired model file deleted: {name}")
        return len(found)

    @override
    def get_disk_usage(self) -> int:
        """Get total disk usage of all models in bytes.

        Returns:
            Total size in bytes of all model files.
        """
        total = 0
        for file in self._models_dir.rglob("*"):
            if file.is_file():
                with contextlib.suppress(OSError):
                    total += file.stat().st_size
        return total

    @override
    def get_available_space(self) -> int:
        """Get available disk space in bytes.

        Returns:
            Available space in bytes on the models partition.
        """
        try:
            usage = shutil.disk_usage(self._models_dir)
            return usage.free
        except OSError:
            return 0

    def format_size(self, size_bytes: int) -> str:
        """Format size in human-readable format.

        Args:
            size_bytes: Size in bytes.

        Returns:
            Human-readable size string (e.g., "4.5 GB").
        """
        size = float(size_bytes)
        for unit in ("B", "KB", "MB", "GB", "TB"):
            if abs(size) < 1024:
                return f"{size:.1f} {unit}"
            size /= 1024
        return f"{size:.1f} PB"
