"""Unit and local-model tests for ONNX INT8 E5 backend, warmup flag, and idle unload."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from apps.main_api.config import MainSettings
from apps.main_api.errors import RetrievalUnavailable
from apps.main_api.main import _warm_embedder
from apps.main_api.services.embeddings import (
    E5_DIMENSION,
    LocalE5Embedder,
    _RustTokenizerAdapter,
    _mean_pool_and_normalize,
    _resolve_onnx_model_file,
)

ONNX_MODEL_DIR = Path("ai/results/e5-base-onnx-int8")


@pytest.mark.unit
def test_embedding_settings_defaults_and_env_aliases(monkeypatch):
    monkeypatch.setenv("FISHORA_DATABASE_URL", "postgresql+psycopg://u:p@db:5432/fishora")
    for key in (
        "FISHORA_EMBEDDING_BACKEND",
        "FISHORA_EMBEDDING_ONNX_DIR",
        "FISHORA_EMBEDDING_WARMUP",
        "FISHORA_EMBEDDING_IDLE_UNLOAD_SECONDS",
    ):
        monkeypatch.delenv(key, raising=False)

    defaults = MainSettings()
    assert defaults.embedding_backend == "torch"
    assert defaults.embedding_onnx_dir is None
    assert defaults.embedding_warmup is True
    assert defaults.embedding_idle_unload_seconds == 0.0

    monkeypatch.setenv("FISHORA_EMBEDDING_BACKEND", "onnx")
    monkeypatch.setenv("FISHORA_EMBEDDING_ONNX_DIR", "/opt/models/e5-onnx")
    monkeypatch.setenv("FISHORA_EMBEDDING_WARMUP", "0")
    monkeypatch.setenv("FISHORA_EMBEDDING_IDLE_UNLOAD_SECONDS", "120")

    configured = MainSettings()
    assert configured.embedding_backend == "onnx"
    assert str(configured.embedding_onnx_dir) == "/opt/models/e5-onnx"
    assert configured.embedding_warmup is False
    assert configured.embedding_idle_unload_seconds == 120.0


@pytest.mark.unit
def test_embedder_rejects_invalid_backend_and_negative_idle_timeout():
    with pytest.raises(ValueError, match="unsupported embedding backend"):
        LocalE5Embedder(backend="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="idle_unload_seconds"):
        LocalE5Embedder(idle_unload_seconds=-1.0)


@pytest.mark.unit
def test_warm_embedder_respects_embedding_warmup_flag():
    skipped = threading.Event()
    app_off = SimpleNamespace(
        state=SimpleNamespace(
            settings=SimpleNamespace(embedding_warmup=False),
            deps=SimpleNamespace(embedder=SimpleNamespace(warmup=lambda: skipped.set())),
        )
    )
    _warm_embedder(app_off)
    assert not skipped.wait(timeout=0.1)

    called = threading.Event()
    app_on = SimpleNamespace(
        state=SimpleNamespace(
            settings=SimpleNamespace(embedding_warmup=True),
            deps=SimpleNamespace(embedder=SimpleNamespace(warmup=lambda: called.set())),
        )
    )
    _warm_embedder(app_on)
    assert called.wait(timeout=1.0)


@pytest.mark.unit
def test_mean_pool_and_normalize_ignores_padding_and_unit_normalizes():
    hidden = np.zeros((1, 4, E5_DIMENSION), dtype=np.float32)
    hidden[0, 0, :] = 2.0
    hidden[0, 1, :] = 4.0
    hidden[0, 2, :] = 999.0  # padding token must be masked out
    hidden[0, 3, :] = -999.0
    mask = np.array([[1, 1, 0, 0]], dtype=np.int64)

    pooled = _mean_pool_and_normalize(hidden, mask)
    assert pooled.shape == (1, E5_DIMENSION)
    assert np.isclose(np.linalg.norm(pooled[0]), 1.0, atol=1e-5)
    assert np.allclose(pooled[0], np.full(E5_DIMENSION, 1.0 / np.sqrt(E5_DIMENSION)), atol=1e-5)


@pytest.mark.unit
def test_rust_tokenizer_adapter_disables_and_restores_padding_and_truncation():
    events: list[str] = []

    class FakeRawTokenizer:
        def __init__(self):
            self.padding = {"pad_id": 1, "pad_token": "<pad>"}
            self.truncation = {"max_length": 512}

        def no_padding(self):
            events.append("no_padding")
            self.padding = None

        def no_truncation(self):
            events.append("no_truncation")
            self.truncation = None

        def enable_padding(self, **kwargs):
            events.append("enable_padding")
            self.padding = kwargs

        def enable_truncation(self, **kwargs):
            events.append("enable_truncation")
            self.truncation = kwargs

        def encode(self, text, add_special_tokens=False):
            assert add_special_tokens is False
            assert self.padding is None
            assert self.truncation is None
            return SimpleNamespace(ids=[1, 2, 3])

        def decode(self, ids, skip_special_tokens=True):
            assert skip_special_tokens is True
            return "decoded"

    raw = FakeRawTokenizer()
    adapter = _RustTokenizerAdapter(raw)
    assert adapter.encode("ikan tuna", add_special_tokens=False) == [1, 2, 3]
    assert raw.padding == {"pad_id": 1, "pad_token": "<pad>"}
    assert raw.truncation == {"max_length": 512}
    assert events == ["no_padding", "no_truncation", "enable_padding", "enable_truncation"]
    assert adapter.decode([1, 2, 3], skip_special_tokens=True) == "decoded"


@pytest.mark.unit
def test_onnx_missing_dir_model_and_tokenizer_raise_domain_error(tmp_path):
    embedder_no_dir = LocalE5Embedder(backend="onnx", onnx_dir=None)
    with pytest.raises(RetrievalUnavailable, match="FISHORA_EMBEDDING_ONNX_DIR"):
        embedder_no_dir.embed_query("ikan")

    with pytest.raises(RetrievalUnavailable, match="no ONNX E5 model file"):
        _resolve_onnx_model_file(tmp_path)

    (tmp_path / "model_int8.onnx").write_bytes(b"stub")
    embedder_no_tok = LocalE5Embedder(backend="onnx", onnx_dir=tmp_path)
    with pytest.raises(RetrievalUnavailable, match="tokenizer.json not found"):
        embedder_no_tok.embed_query("ikan")


@pytest.mark.unit
def test_empty_embed_passages_does_not_load_model():
    embedder = LocalE5Embedder(backend="onnx", onnx_dir=None)
    assert embedder.embed_passages([]) == []
    assert embedder.is_loaded is False


@pytest.mark.unit
def test_idle_unload_releases_resets_on_use_and_reloads():
    embedder = LocalE5Embedder(idle_unload_seconds=0.2)
    load_count = 0

    class FakeModel:
        def embed_query(self, _text):
            return [0.0] * E5_DIMENSION

    def fake_load_torch():
        nonlocal load_count
        if embedder._model is None:
            load_count += 1
            embedder._model = FakeModel()
        return embedder._model

    embedder._load_torch = fake_load_torch  # type: ignore[method-assign]

    vec = embedder.embed_query("ikan kembung")
    assert len(vec) == E5_DIMENSION
    assert embedder.is_loaded is True
    assert load_count == 1

    # Active call resets idle timer so model remains loaded past the original deadline.
    time.sleep(0.12)
    embedder.embed_query("ikan bandeng")
    time.sleep(0.12)
    assert embedder.is_loaded is True
    assert load_count == 1

    time.sleep(0.25)
    assert embedder.is_loaded is False

    embedder.embed_query("ikan tuna")
    assert embedder.is_loaded is True
    assert load_count == 2
    embedder.unload()
    assert embedder.is_loaded is False


@pytest.mark.unit
def test_failed_embed_load_does_not_schedule_idle_timer():
    embedder = LocalE5Embedder(backend="onnx", onnx_dir=None, idle_unload_seconds=60.0)
    with pytest.raises(RetrievalUnavailable, match="FISHORA_EMBEDDING_ONNX_DIR"):
        embedder.embed_query("ikan")
    assert embedder.is_loaded is False
    assert embedder._unload_timer is None


@pytest.mark.unit
def test_stale_unload_timer_does_not_overwrite_newer_timer():
    embedder = LocalE5Embedder(idle_unload_seconds=0.1)

    class SlowFakeModel:
        def embed_query(self, _text):
            time.sleep(0.15)
            return [0.0] * E5_DIMENSION

    embedder._load_torch = lambda: setattr(embedder, "_model", SlowFakeModel()) or embedder._model  # type: ignore[method-assign]
    try:
        embedder.embed_query("first")
        time.sleep(0.05)
        embedder.embed_query("second")
        active_timer = embedder._unload_timer
        assert active_timer is not None
        time.sleep(0.02)
        assert embedder._unload_timer is active_timer
        assert embedder.is_loaded is True
    finally:
        embedder.unload()


@pytest.mark.skipif(
    not (ONNX_MODEL_DIR / "model_int8.onnx").is_file(),
    reason="local ONNX INT8 E5 model not downloaded",
)
def test_real_onnx_int8_e5_batch_parity_ranking_and_untruncated_chunking():
    embedder = LocalE5Embedder(backend="onnx", onnx_dir=ONNX_MODEL_DIR)
    try:
        short = "Ikan kembung segar."
        longer = "Tuna sirip kuning (Thunnus albacares) adalah ikan pelagis besar bernilai ekspor tinggi di perairan Indonesia."
        unrelated = "Cara membuat kue bolu pandan kukus membutuhkan tepung terigu, telur, gula pasir, dan santan."

        # Dynamic INT8 quantizes activations per batch, so identical batches match
        # tightly while variable-length batches stay >0.985 cosine.
        dup_batch = embedder.embed_passages([short, short])
        batch = embedder.embed_passages([short, longer, unrelated])
        single_short = embedder.embed_passages([short])[0]
        assert all(len(v) == E5_DIMENSION for v in batch)
        assert all(np.isclose(np.linalg.norm(v), 1.0, atol=1e-5) for v in batch)
        assert float(np.dot(dup_batch[0], single_short)) > 0.9999
        assert float(np.dot(batch[0], single_short)) > 0.985

        query = np.asarray(embedder.embed_query("ciri ikan kembung segar untuk dilelang"))
        sims = [float(np.dot(query, np.asarray(v))) for v in batch]
        assert sims[0] > sims[1] > sims[2]

        # Chunking tokenizer must not silently truncate beyond 512 tokens.
        long_text = "Ikan tuna sirip kuning banyak ditemukan di perairan dalam Indonesia. " * 60
        token_ids = embedder.tokenizer.encode(long_text, add_special_tokens=False)
        assert len(token_ids) > 512
        # Confirm batch embedding still truncates cleanly at 512 tokens afterwards.
        long_vec = embedder.embed_passages([long_text])[0]
        assert len(long_vec) == E5_DIMENSION
        assert np.all(np.isfinite(long_vec))
    finally:
        embedder.unload()
        assert embedder.is_loaded is False
