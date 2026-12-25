"""Local E5 embeddings supporting PyTorch (default) and ONNX Runtime INT8.

Vectors come from the local model cache; no remote embedding endpoint is ever
called. The model is loaded lazily on the first embed/tokenizer access. When
``idle_unload_seconds > 0``, the loaded weights are released after a period of
inactivity (plus ``gc.collect()`` and glibc ``malloc_trim(0)`` on Linux) so
memory-constrained hosts reclaim RSS when RAG is idle.

Heavy dependencies (``langchain-huggingface`` / ``torch``, ``onnxruntime`` /
``tokenizers`` / ``numpy``) are imported lazily so tests and API deployments
using only one backend do not need the other installed.
"""

from __future__ import annotations

import ctypes
import gc
import logging
import sys
import threading
import time
from pathlib import Path
from typing import Literal, Sequence

from apps.main_api.errors import RetrievalUnavailable

logger = logging.getLogger(__name__)

try:  # production torch dependency; absent in onnx-only or minimal environments
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:  # pragma: no cover - exercised only in minimal environments
    HuggingFaceEmbeddings = None  # type: ignore[assignment,misc]

E5_MODEL_NAME = "intfloat/multilingual-e5-base"
E5_DIMENSION = 768
E5_MAX_LENGTH = 512
ONNX_MODEL_CANDIDATES = ("model_int8.onnx", "model_quantized.onnx", "model.onnx")


def _trim_memory() -> None:
    """Release freed Python objects and ask glibc (Linux) to return pages."""
    gc.collect()
    if sys.platform.startswith("linux"):
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except OSError:
            pass


def _mean_pool_and_normalize(last_hidden_state, attention_mask):
    """Mean-pool token embeddings over active tokens and L2-normalize rows."""
    import numpy as np

    hidden = np.asarray(last_hidden_state, dtype=np.float32)
    mask = np.asarray(attention_mask, dtype=np.float32)
    expanded = mask[..., None]
    summed = np.sum(hidden * expanded, axis=1)
    counts = np.clip(np.sum(expanded, axis=1), a_min=1e-9, a_max=None)
    pooled = summed / counts
    norms = np.clip(np.linalg.norm(pooled, axis=1, keepdims=True), a_min=1e-12, a_max=None)
    return pooled / norms


class _RustTokenizerAdapter:
    """Matches the minimal ``encode``/``decode`` interface expected by chunking.

    Reuses the single loaded ``tokenizers.Tokenizer`` instance (avoiding a second
    ~380 MB XLM-R vocab allocation) by temporarily disabling padding and
    truncation so chunking sees true unpadded, untruncated token counts.
    """

    def __init__(self, tokenizer, lock: threading.RLock | None = None):
        self._tokenizer = tokenizer
        self._lock = lock or threading.RLock()

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        with self._lock:
            saved_padding = self._tokenizer.padding
            saved_truncation = self._tokenizer.truncation
            if saved_padding is not None:
                self._tokenizer.no_padding()
            if saved_truncation is not None:
                self._tokenizer.no_truncation()
            try:
                return list(self._tokenizer.encode(text, add_special_tokens=add_special_tokens).ids)
            finally:
                if saved_padding is not None:
                    self._tokenizer.enable_padding(**saved_padding)
                if saved_truncation is not None:
                    self._tokenizer.enable_truncation(**saved_truncation)

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        with self._lock:
            return self._tokenizer.decode(list(ids), skip_special_tokens=skip_special_tokens)


class E5QueryPassageFormatter:
    """E5 prompting: queries carry ``query: `` and passages ``passage: ``."""

    def query(self, text: str) -> str:
        return f"query: {text}"

    def passage(self, text: str) -> str:
        return f"passage: {text}"


def _resolve_onnx_model_file(onnx_dir: Path) -> Path:
    for name in ONNX_MODEL_CANDIDATES:
        candidate = onnx_dir / name
        if candidate.is_file():
            return candidate
    raise RetrievalUnavailable(
        f"no ONNX E5 model file found in {onnx_dir} (expected one of {ONNX_MODEL_CANDIDATES})"
    )


class LocalE5Embedder:
    """768-dimensional normalized E5 vectors from local model files."""

    model_name = E5_MODEL_NAME
    dimension = E5_DIMENSION
    _formatter = E5QueryPassageFormatter()

    def __init__(
        self,
        model_name: str = E5_MODEL_NAME,
        device: str | None = None,
        local_files_only: bool = True,
        backend: Literal["torch", "onnx"] = "torch",
        onnx_dir: Path | str | None = None,
        idle_unload_seconds: float = 0.0,
    ):
        if model_name != E5_MODEL_NAME:
            raise ValueError("Fishora ingestion and query embeddings require intfloat/multilingual-e5-base")
        if backend not in ("torch", "onnx"):
            raise ValueError(f"unsupported embedding backend {backend!r}; expected 'torch' or 'onnx'")
        if idle_unload_seconds < 0:
            raise ValueError("idle_unload_seconds must be >= 0")

        self._device = device
        # Deployment mode: only the locally cached model is used; nothing is
        # downloaded implicitly. Opt out explicitly to fetch from the hub.
        self._local_files_only = local_files_only
        self._backend = backend
        self._onnx_dir = Path(onnx_dir) if onnx_dir is not None else None
        self._idle_unload_seconds = float(idle_unload_seconds)

        self._lock = threading.RLock()
        self._model = None  # sentence-transformers wrapper (torch backend)
        self._session = None  # onnxruntime.InferenceSession (onnx backend)
        self._ort_tokenizer = None  # raw tokenizers.Tokenizer (onnx backend)
        self._tokenizer_adapter: _RustTokenizerAdapter | None = None
        self._last_used = 0.0
        self._unload_timer: threading.Timer | None = None

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def is_loaded(self) -> bool:
        with self._lock:
            return self._model is not None or self._session is not None

    def _schedule_unload_locked(self, delay: float | None = None) -> None:
        if self._unload_timer is not None:
            self._unload_timer.cancel()
        if self._idle_unload_seconds <= 0:
            self._unload_timer = None
            return
        wait = self._idle_unload_seconds if delay is None else max(0.05, float(delay))
        timer = threading.Timer(wait, self._maybe_unload_if_idle)
        timer.daemon = True
        self._unload_timer = timer
        timer.start()

    def _touch(self) -> None:
        self._last_used = time.monotonic()
        self._schedule_unload_locked()

    def _maybe_unload_if_idle(self) -> None:
        with self._lock:
            # Ignore stale timers superseded by a newer embed/tokenizer call or unload().
            if self._unload_timer is not threading.current_thread():
                return
            if not self.is_loaded:
                return
            idle_for = time.monotonic() - self._last_used
            if idle_for >= self._idle_unload_seconds:
                self.unload()
            else:
                self._schedule_unload_locked(delay=self._idle_unload_seconds - idle_for)

    def unload(self) -> None:
        """Release loaded model weights and return freed memory to the OS."""
        with self._lock:
            if self._unload_timer is not None:
                self._unload_timer.cancel()
                self._unload_timer = None
            had_model = (
                self._model is not None
                or self._session is not None
                or self._ort_tokenizer is not None
            )
            self._model = None
            self._session = None
            self._ort_tokenizer = None
            self._tokenizer_adapter = None
        if had_model:
            _trim_memory()
            logger.info("released %s embedding model (%s backend)", self.model_name, self._backend)

    def _load_torch(self):
        if HuggingFaceEmbeddings is None:
            # A domain error, not a bare RuntimeError: unhandled it became a 500
            # whose body named an internal package to whoever called the API.
            raise RetrievalUnavailable(
                "langchain-huggingface is not installed; install the fishora production dependencies"
            )
        if self._model is None:
            self._model = HuggingFaceEmbeddings(
                model=self.model_name,
                model_kwargs={
                    "device": self._device,
                    "local_files_only": self._local_files_only,
                },
                encode_kwargs={"normalize_embeddings": True},
            )
        return self._model

    def _load_onnx(self):
        if self._session is not None and self._ort_tokenizer is not None:
            return self._session, self._ort_tokenizer
        if self._onnx_dir is None:
            raise RetrievalUnavailable(
                "FISHORA_EMBEDDING_ONNX_DIR must be set when FISHORA_EMBEDDING_BACKEND=onnx"
            )
        try:
            import onnxruntime as ort
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise RetrievalUnavailable(
                "onnxruntime/tokenizers is not installed; install the fishora[onnx] extra"
            ) from exc

        model_file = _resolve_onnx_model_file(self._onnx_dir)
        tokenizer_file = self._onnx_dir / "tokenizer.json"
        if not tokenizer_file.is_file():
            raise RetrievalUnavailable(f"tokenizer.json not found in {self._onnx_dir}")

        raw_tokenizer = Tokenizer.from_file(str(tokenizer_file))
        raw_tokenizer.enable_truncation(max_length=E5_MAX_LENGTH)
        pad_id = raw_tokenizer.token_to_id("<pad>")
        raw_tokenizer.enable_padding(pad_id=pad_id if pad_id is not None else 1, pad_token="<pad>")

        sess_opts = ort.SessionOptions()
        # Keep memory footprint predictable on small hosts instead of reserving an arena.
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        sess_opts.enable_cpu_mem_arena = False
        sess_opts.enable_mem_pattern = False
        sess_opts.intra_op_num_threads = 2
        session = ort.InferenceSession(
            str(model_file),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self._session = session
        self._ort_tokenizer = raw_tokenizer
        self._tokenizer_adapter = _RustTokenizerAdapter(raw_tokenizer, lock=self._lock)
        return self._session, self._ort_tokenizer

    def _embed_onnx(self, texts: Sequence[str]) -> list[list[float]]:
        import numpy as np

        if not texts:
            return []
        session, raw_tokenizer = self._load_onnx()
        # Disable padding while computing chunk token lengths elsewhere; encode_batch
        # pads consistently to the longest item in this batch.
        encoded = raw_tokenizer.encode_batch(list(texts), add_special_tokens=True)
        input_ids = np.asarray([e.ids for e in encoded], dtype=np.int64)
        attention_mask = np.asarray([e.attention_mask for e in encoded], dtype=np.int64)

        input_names = {inp.name for inp in session.get_inputs()}
        feeds = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if "token_type_ids" in input_names:
            feeds["token_type_ids"] = np.zeros_like(input_ids, dtype=np.int64)

        outputs = session.run(None, feeds)
        normalized = _mean_pool_and_normalize(outputs[0], attention_mask)
        return [[float(value) for value in row] for row in normalized]

    def _load(self):
        return self._load_torch()

    def warmup(self) -> None:
        """Load the weights and run one query, so the first card request does
        not pay the model load (about 11 s cold on torch, much faster on ONNX)."""
        self.embed_query("warmup")

    @property
    def tokenizer(self):
        """Real tokenizer (encode/decode) of the loaded model, for chunking."""
        with self._lock:
            if self._backend == "onnx":
                if self._ort_tokenizer is None:
                    self._load_onnx()
                self._touch()
                return self._tokenizer_adapter
            model = self._load_torch()
            self._touch()
            client = getattr(model, "client", None) or model._client
            return client.tokenizer

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        formatted = [self._formatter.passage(text) for text in texts]
        with self._lock:
            try:
                if self._backend == "onnx":
                    return self._embed_onnx(formatted)
                values = self._load_torch().embed_documents(formatted)
                return [[float(value) for value in row] for row in values]
            finally:
                if self.is_loaded:
                    self._touch()

    def embed_query(self, text: str) -> list[float]:
        formatted = self._formatter.query(text)
        with self._lock:
            try:
                if self._backend == "onnx":
                    return self._embed_onnx([formatted])[0]
                value = self._load_torch().embed_query(formatted)
                return [float(item) for item in value]
            finally:
                if self.is_loaded:
                    self._touch()
