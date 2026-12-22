"""Tests for infrastructure adapters."""

import hashlib
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from promptmill.domain.entities.model import Model
from promptmill.domain.exceptions import ModelDownloadError, ModelNotLoadedError
from promptmill.infrastructure.adapters.gpu_detector_adapter import NvidiaSmiAdapter
from promptmill.infrastructure.adapters.huggingface_adapter import HuggingFaceAdapter
from promptmill.infrastructure.adapters.llama_cpp_adapter import LlamaCppAdapter
from promptmill.infrastructure.adapters.role_repository_adapter import RoleRepositoryAdapter
from promptmill.infrastructure.persistence.roles_data import ROLES_DATA


class TestLlamaCppAdapter:
    """Tests for LlamaCppAdapter."""

    def test_initial_state(self) -> None:
        """Test adapter starts unloaded."""
        adapter = LlamaCppAdapter()
        assert adapter.is_loaded() is False
        assert adapter.get_loaded_model_path() is None

    def test_generate_not_loaded_raises(self) -> None:
        """Test generation raises when no model loaded."""
        adapter = LlamaCppAdapter()
        with pytest.raises(ModelNotLoadedError):
            list(adapter.generate("system", "user", 0.7, 256))

    def test_load_file_not_found(self, tmp_path: Path) -> None:
        """Test loading non-existent file raises."""
        adapter = LlamaCppAdapter()
        with pytest.raises(FileNotFoundError):
            adapter.load(
                str(tmp_path / "nonexistent.gguf"),
                n_gpu_layers=-1,
                context_length=4096,
            )

    def test_load_success(self, mock_model_file: Path, _patch_llama) -> None:
        """Test successful model loading."""
        adapter = LlamaCppAdapter()
        adapter.load(
            str(mock_model_file),
            n_gpu_layers=-1,
            context_length=4096,
        )

        assert adapter.is_loaded() is True
        assert adapter.get_loaded_model_path() == str(mock_model_file)

    def test_thinking_is_switched_off(self, mock_model_file: Path, _patch_llama) -> None:
        """The chat handler gets enable_thinking=False, or thoughts leak into prompts."""
        original = _patch_llama.return_value.chat_handler
        adapter = LlamaCppAdapter()
        adapter.load(str(mock_model_file), n_gpu_layers=-1, context_length=4096)

        _patch_llama.return_value.chat_handler(messages=[])
        original.assert_called_once_with(enable_thinking=False, messages=[])

    def test_every_load_gets_its_own_seed(self, mock_model_file: Path, _patch_llama) -> None:
        """A fixed seed would repeat the same prompt after every reload."""
        for _ in range(3):
            LlamaCppAdapter().load(str(mock_model_file), n_gpu_layers=-1, context_length=4096)

        assert len({call.kwargs["seed"] for call in _patch_llama.call_args_list}) == 3

    def test_full_window_cache(self, mock_model_file: Path, _patch_llama) -> None:
        """The reduced window cache made Gemma 4 repeat itself."""
        LlamaCppAdapter().load(str(mock_model_file), n_gpu_layers=-1, context_length=4096)
        assert _patch_llama.call_args.kwargs["swa_full"] is True

    def test_unload_success(self, mock_model_file: Path, _patch_llama) -> None:
        """Test successful model unloading."""
        adapter = LlamaCppAdapter()
        adapter.load(str(mock_model_file), n_gpu_layers=-1, context_length=4096)

        adapter.unload()

        assert adapter.is_loaded() is False
        assert adapter.get_loaded_model_path() is None

    def test_unload_when_not_loaded(self) -> None:
        """Test unloading when nothing loaded is safe."""
        adapter = LlamaCppAdapter()
        adapter.unload()  # Should not raise
        assert adapter.is_loaded() is False


class TestHuggingFaceAdapter:
    """Tests for HuggingFaceAdapter."""

    def test_get_model_path_not_found(
        self,
        tmp_path: Path,
        sample_model: Model,
    ) -> None:
        """Test get_model_path returns None when not downloaded."""
        adapter = HuggingFaceAdapter(tmp_path)
        path = adapter.get_model_path(sample_model)
        assert path is None

    def test_get_model_path_found(
        self,
        tmp_path: Path,
        sample_model: Model,
    ) -> None:
        """Test get_model_path returns path when downloaded."""
        model_file = tmp_path / sample_model.filename
        model_file.write_text("mock data")

        adapter = HuggingFaceAdapter(tmp_path)
        path = adapter.get_model_path(sample_model)

        assert path == model_file

    def test_delete_model_success(
        self,
        tmp_path: Path,
        sample_model: Model,
    ) -> None:
        """Test successful model deletion."""
        model_file = tmp_path / sample_model.filename
        model_file.write_text("mock data")

        adapter = HuggingFaceAdapter(tmp_path)
        result = adapter.delete_model(sample_model)

        assert result is True
        assert not model_file.exists()

    def test_delete_model_not_found(
        self,
        tmp_path: Path,
        sample_model: Model,
    ) -> None:
        """Test deleting non-existent model."""
        adapter = HuggingFaceAdapter(tmp_path)
        result = adapter.delete_model(sample_model)
        assert result is False

    def test_get_disk_usage(self, tmp_path: Path) -> None:
        """Test disk usage calculation."""
        # Create some files
        (tmp_path / "file1.gguf").write_bytes(b"x" * 1000)
        (tmp_path / "file2.gguf").write_bytes(b"x" * 2000)

        adapter = HuggingFaceAdapter(tmp_path)
        usage = adapter.get_disk_usage()

        assert usage == 3000

    def test_format_size(self, tmp_path: Path) -> None:
        """Test size formatting."""
        adapter = HuggingFaceAdapter(tmp_path)

        assert adapter.format_size(500) == "500.0 B"
        assert adapter.format_size(1024) == "1.0 KB"
        assert adapter.format_size(1024 * 1024) == "1.0 MB"
        assert adapter.format_size(1024 * 1024 * 1024) == "1.0 GB"


class TestNvidiaSmiAdapter:
    """Tests for NvidiaSmiAdapter."""

    def test_detect_no_nvidia_smi(self) -> None:
        """Test detection when nvidia-smi not available."""
        with patch("subprocess.run") as mock_run:
            mock_run.side_effect = FileNotFoundError()

            adapter = NvidiaSmiAdapter()
            result = adapter.detect()

            assert result is None

    def test_detect_nvidia_smi_error(self) -> None:
        """Test detection when nvidia-smi returns error."""
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(returncode=1, stdout="")

            adapter = NvidiaSmiAdapter()
            result = adapter.detect()

            assert result is None

    def test_detect_success(self) -> None:
        """Test successful GPU detection."""
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(
                returncode=0,
                stdout="NVIDIA GeForce RTX 4090, 24576, 535.154.05\n",
            )

            adapter = NvidiaSmiAdapter()
            result = adapter.detect()

            assert result is not None
            assert result.name == "NVIDIA GeForce RTX 4090"
            assert result.vram_mb == 24576
            assert result.driver_version == "535.154.05"

    def test_is_cuda_available_true(self) -> None:
        """Test CUDA availability check when GPU present."""
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(
                returncode=0,
                stdout="RTX 4090, 24576, 535.0\n",
            )

            adapter = NvidiaSmiAdapter()
            assert adapter.is_cuda_available() is True

    def test_is_cuda_available_false(self) -> None:
        """Test CUDA availability check when no GPU."""
        with patch("subprocess.run") as mock_run:
            mock_run.side_effect = FileNotFoundError()

            adapter = NvidiaSmiAdapter()
            assert adapter.is_cuda_available() is False


def test_delete_files_only_touches_the_given_names(tmp_path: Path) -> None:
    """A user's own GGUF in the same folder survives."""
    adapter = HuggingFaceAdapter(tmp_path)
    for name in ("old.gguf", "mine.gguf"):
        (tmp_path / name).touch()

    assert adapter.find_files(["old.gguf", "absent.gguf"]) == ["old.gguf"]
    assert adapter.delete_files(["old.gguf", "absent.gguf"]) == 1
    assert [p.name for p in tmp_path.glob("*.gguf")] == ["mine.gguf"]


class TestHuggingFaceDownload:
    """Tests for the download path.

    These patch with ``autospec=True`` on purpose: the mock then enforces the
    real ``hf_hub_download`` signature, so a kwarg that upstream removed fails
    here instead of at a user's first model download.
    """

    def test_download_matches_upstream_signature(self, tmp_path: Path) -> None:
        """The call binds against the installed huggingface_hub."""
        model = Model(
            key="test",
            name="Test",
            repo_id="test/repo",
            filename="test.gguf",
            context_length=4096,
            n_gpu_layers=-1,
            description="Test",
            vram_required="~1GB",
            revision="main",
        )
        adapter = HuggingFaceAdapter(tmp_path)

        with patch("huggingface_hub.hf_hub_download", autospec=True) as download:
            download.return_value = str(tmp_path / model.filename)
            result = adapter.download_model(model)

        assert result == tmp_path / model.filename
        download.assert_called_once()
        assert download.call_args.kwargs["repo_id"] == "test/repo"
        assert download.call_args.kwargs["local_dir"] == tmp_path

    def test_download_reports_progress(self, tmp_path: Path) -> None:
        """A progress callback is driven to completion."""
        model = Model(
            key="test",
            name="Test",
            repo_id="test/repo",
            filename="test.gguf",
            context_length=4096,
            n_gpu_layers=-1,
            description="Test",
            vram_required="~1GB",
        )
        adapter = HuggingFaceAdapter(tmp_path)
        seen: list[float] = []

        with patch("huggingface_hub.hf_hub_download", autospec=True) as download:
            download.return_value = str(tmp_path / model.filename)
            adapter.download_model(model, progress_callback=seen.append)

        assert seen == [1.0]

    @pytest.mark.parametrize("content", [b"good", b"tampered"])
    def test_download_checks_the_digest(self, tmp_path: Path, content: bytes) -> None:
        """A file that differs from the pinned digest is removed, not loaded."""
        model = Model(
            key="test",
            name="Test",
            repo_id="test/repo",
            filename="test.gguf",
            context_length=4096,
            n_gpu_layers=-1,
            description="Test",
            vram_required="~1GB",
            sha256=hashlib.sha256(b"good").hexdigest(),
        )
        adapter = HuggingFaceAdapter(tmp_path)
        path = tmp_path / model.filename
        path.write_bytes(content)

        with patch("huggingface_hub.hf_hub_download", autospec=True) as download:
            download.return_value = str(path)
            if content == b"good":
                assert adapter.download_model(model) == path
            else:
                with pytest.raises(ModelDownloadError, match="checksum mismatch"):
                    adapter.download_model(model)

        assert path.exists() is (content == b"good")

    def test_download_failure_is_wrapped(self, tmp_path: Path) -> None:
        """Transport errors surface as ModelDownloadError."""
        model = Model(
            key="test",
            name="Test",
            repo_id="test/repo",
            filename="test.gguf",
            context_length=4096,
            n_gpu_layers=-1,
            description="Test",
            vram_required="~1GB",
        )
        adapter = HuggingFaceAdapter(tmp_path)

        with (
            patch("huggingface_hub.hf_hub_download", autospec=True) as download,
            pytest.raises(ModelDownloadError),
        ):
            download.side_effect = OSError("network down")
            adapter.download_model(model)


class TestRoleRepositoryAdapter:
    """Tests for RoleRepositoryAdapter."""

    def test_get_all_roles(self) -> None:
        """Test getting all roles."""
        adapter = RoleRepositoryAdapter()
        roles = adapter.get_all()

        assert len(roles) > 0
        assert all(role.system_prompt for role in roles)

    def test_get_by_display_name(self) -> None:
        """Test getting role by display name."""
        adapter = RoleRepositoryAdapter()

        # Get first role
        all_roles = adapter.get_all()
        first_role = all_roles[0]

        # Look it up
        found = adapter.get_by_display_name(first_role.display_name)
        assert found is not None
        assert found.name == first_role.name

    def test_get_by_display_name_not_found(self) -> None:
        """Test getting non-existent role returns None."""
        adapter = RoleRepositoryAdapter()
        result = adapter.get_by_display_name("[Video] NonExistent")
        assert result is None

    def test_get_by_category(self) -> None:
        """Test getting roles by category."""
        from promptmill.domain.entities.role import RoleCategory

        adapter = RoleRepositoryAdapter()
        video_roles = adapter.get_by_category(RoleCategory.VIDEO)

        assert len(video_roles) > 0
        assert all(role.category == RoleCategory.VIDEO for role in video_roles)

    def test_get_display_names(self) -> None:
        """Test getting all display names."""
        adapter = RoleRepositoryAdapter()
        names = adapter.get_display_names()

        assert len(names) > 0
        assert all("[" in name and "]" in name for name in names)

    def test_count(self) -> None:
        """Test counting total roles."""
        adapter = RoleRepositoryAdapter()
        count = adapter.count()

        # Count follows the data set, not a copied-in literal.
        assert count == len(ROLES_DATA)

    def test_get_categories(self) -> None:
        """Test getting available categories."""
        from promptmill.domain.entities.role import RoleCategory

        adapter = RoleRepositoryAdapter()
        categories = adapter.get_categories()

        assert RoleCategory.VIDEO in categories
        assert RoleCategory.IMAGE in categories
        assert RoleCategory.AUDIO in categories
        assert RoleCategory.THREE_D in categories
        assert RoleCategory.CREATIVE in categories
