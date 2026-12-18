"""Local dense embedding wrapper using HuggingFace transformers on CPU."""

from __future__ import annotations

import os
from typing import Sequence

import numpy as np

# Disable TensorFlow import inside transformers to avoid slow startup and noisy oneDNN logs.
os.environ.setdefault("USE_TORCH", "1")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("TRANSFORMERS_NO_FLAX", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class DenseEmbedder:
    """Produces L2-normalized sentence embeddings locally via BAAI/bge-small-en-v1.5."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", seed: int = 42) -> None:
        self.model_name = model_name
        self.seed = seed
        self._tokenizer = None
        self._model = None
        self._torch = None
        self.available = False
        self.mode_label = f"local/{model_name}"

    def _ensure_loaded(self) -> None:
        if self._model is not None or self.model_name.lower() in {"none", ""}:
            return
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer

            torch.manual_seed(self.seed)
            self._torch = torch
            try:
                self._tokenizer = AutoTokenizer.from_pretrained(self.model_name, local_files_only=True)
                self._model = AutoModel.from_pretrained(self.model_name, local_files_only=True)
            except OSError:
                self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
                self._model = AutoModel.from_pretrained(self.model_name)
            self._model.eval()
            self.available = True
        except Exception:
            self.available = False
            self.mode_label = "local/bm25-tfidf"

    def encode(self, texts: Sequence[str], is_query: bool = False, batch_size: int = 32) -> np.ndarray:
        """Encode texts into L2-normalized float32 embeddings (N, D)."""
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)

        self._ensure_loaded()
        if not self.available or self._model is None or self._tokenizer is None or self._torch is None:
            return np.zeros((len(texts), 0), dtype=np.float32)

        prepared = [
            (BGE_QUERY_PREFIX + t if (is_query and "bge" in self.model_name.lower()) else t)
            for t in texts
        ]
        torch = self._torch
        vectors: list[np.ndarray] = []
        with torch.no_grad():
            for idx in range(0, len(prepared), batch_size):
                batch = prepared[idx : idx + batch_size]
                encoded = self._tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=256,
                    return_tensors="pt",
                )
                outputs = self._model(**encoded)
                if "bge" in self.model_name.lower():
                    emb = outputs.last_hidden_state[:, 0]
                else:
                    mask = encoded["attention_mask"].unsqueeze(-1).expand(outputs.last_hidden_state.size()).float()
                    emb = (outputs.last_hidden_state * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
                emb = torch.nn.functional.normalize(emb, p=2, dim=1)
                vectors.append(emb.cpu().numpy().astype(np.float32))
        return np.vstack(vectors)
