"""Local embeddings via sentence-transformers, for any model preset in notbug.config.MODEL_PRESETS.

The model is downloaded once from Hugging Face into the local cache and then runs entirely
on this machine (set HF_HUB_OFFLINE=1 after the first download to forbid any network use).

Stored (historical) tickets are encoded as documents (with the preset's doc_prompt, if any) and the
ticket being searched as a query (with the preset's query_prompt, e.g. Qwen's task instruction or
Arctic's "query: " prefix), as recommended by each model's authors.
"""
from __future__ import annotations

import logging
from typing import Sequence

import numpy as np

log = logging.getLogger(__name__)


class EmbeddingError(Exception):
    pass


def _transformers_major() -> int:
    try:
        import transformers

        return int(transformers.__version__.split(".")[0])
    except Exception:
        return 4


class Embedder:
    def __init__(
        self,
        model_name: str,
        expected_dim: int,
        device: str | None = None,
        max_seq_length: int = 2048,
        batch_size: int = 8,
        query_prompt: str | None = None,
        doc_prompt: str | None = None,
        trust_remote_code: bool = False,
        padding_left: bool = False,
    ) -> None:
        self.model_name = model_name
        self.expected_dim = expected_dim
        self.device = device
        self.max_seq_length = max_seq_length
        self.batch_size = batch_size
        self.query_prompt = query_prompt or None
        self.doc_prompt = doc_prompt or None
        self.trust_remote_code = trust_remote_code
        self.padding_left = padding_left
        self._model = None

    @classmethod
    def from_preset(cls, preset, device: str | None = None, max_seq_length: int = 2048,
                    batch_size: int = 8, model_path: str | None = None) -> "Embedder":
        """model_path: load the model files from this local folder instead of the Hugging Face cache."""
        return cls(model_path or preset.hf_id, preset.dim, device=device, max_seq_length=max_seq_length, batch_size=batch_size,
                   query_prompt=preset.query_prompt, doc_prompt=preset.doc_prompt,
                   trust_remote_code=preset.trust_remote_code, padding_left=preset.padding_left)

    def _load(self):
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover
            raise EmbeddingError("sentence-transformers is not installed. Run: pip install -r requirements.txt") from exc

        import inspect

        import torch

        try:  # no "Loading weights" progress bars in logs / CLI output
            from transformers.utils import logging as hf_logging
            hf_logging.disable_progress_bar()
        except Exception:
            pass

        log.info("Loading embedding model %s (the first run downloads it, ~1-2 GB) ...", self.model_name)
        device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        # bfloat16 is slow and less precise on most CPUs -> force float32 there.
        dtype = torch.float32 if device == "cpu" else "auto"
        init_params = inspect.signature(SentenceTransformer.__init__).parameters
        padding_kw = "processor_kwargs" if "processor_kwargs" in init_params else "tokenizer_kwargs"
        dtype_kw = "dtype" if _transformers_major() >= 5 else "torch_dtype"
        try:
            extra = {padding_kw: {"padding_side": "left"}} if self.padding_left else {}
            model = SentenceTransformer(
                self.model_name,
                device=device,
                trust_remote_code=self.trust_remote_code,
                model_kwargs={dtype_kw: dtype},
                **extra,
            )
        except Exception as exc:
            raise EmbeddingError(f"Could not load embedding model {self.model_name}: {exc}") from exc
        model.max_seq_length = self.max_seq_length
        get_dim = getattr(model, "get_embedding_dimension", None) or model.get_sentence_embedding_dimension
        dim = get_dim()
        if dim != self.expected_dim:
            raise EmbeddingError(
                f"Model {self.model_name} produces {dim}-dim vectors but {self.expected_dim} were expected "
                "(check the preset / EMBEDDING_DIM)."
            )
        log.info("Embedding model ready on %s (dim=%d, max_seq_length=%d)", model.device, dim, self.max_seq_length)
        self._model = model
        return model

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode(texts, prompt=self.doc_prompt)

    def embed_query(self, text: str) -> np.ndarray:
        return self._encode([text], prompt=self.query_prompt)[0]

    def _encode(self, texts: Sequence[str], prompt: str | None) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.expected_dim), dtype=np.float32)
        model = self._load()
        try:
            vectors = model.encode(
                list(texts),
                prompt=prompt,
                batch_size=self.batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        except Exception as exc:
            raise EmbeddingError(f"Embedding failed: {exc}") from exc
        vectors = np.asarray(vectors, dtype=np.float32)
        if not np.all(np.isfinite(vectors)):
            raise EmbeddingError("Model returned non-finite values (NaN/inf) in embeddings.")
        return vectors
