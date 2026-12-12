"""Pinned MiniLM encoder and tokenizer-aligned, non-truncating windows."""

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
WINDOW_TOKENS = 192
OVERLAP_TOKENS = 32


@dataclass(frozen=True)
class Window:
    start: int
    end: int
    tokens: int


class Encoder(Protocol):
    key: str

    def windows(self, text: str) -> list[Window]: ...

    def encode(self, texts: list[str]) -> np.ndarray: ...


class MiniLM:
    key = f"{MODEL_ID}@{MODEL_REVISION}/cosine-f32/{WINDOW_TOKENS}-{OVERLAP_TOKENS}"

    def __init__(self, cache: Path, *, prepare: bool = False):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(
            MODEL_ID,
            revision=MODEL_REVISION,
            device="cpu",
            local_files_only=not prepare,
            cache_folder=str(cache),
            trust_remote_code=False,
            model_kwargs={"use_safetensors": True},
        )
        self.tokenizer = self.model.tokenizer
        if not self.tokenizer.is_fast:
            raise ValueError("MiniLM requires a tokenizer with character offsets")

    def windows(self, text: str) -> list[Window]:
        offsets = self.tokenizer(
            text, add_special_tokens=False, truncation=False, return_offsets_mapping=True, verbose=False
        )["offset_mapping"]
        if not offsets:
            return []
        token_limit = self.model.max_seq_length - self.tokenizer.num_special_tokens_to_add(pair=False)
        size = min(WINDOW_TOKENS, token_limit)
        step = size - OVERLAP_TOKENS
        if step <= 0:
            raise ValueError("Embedding token limit is too small for the configured overlap")
        windows: list[Window] = []
        for first in range(0, len(offsets), step):
            last = min(first + size, len(offsets))
            start_offset, end_offset = offsets[first][0], offsets[last - 1][1]
            actual = len(self.tokenizer(text[start_offset:end_offset], truncation=False)["input_ids"])
            if actual > self.model.max_seq_length:
                raise ValueError("The re-tokenized evidence window exceeds the embedding limit")
            windows.append(Window(start_offset, end_offset, actual))
            if last == len(offsets):
                break
        return windows

    def encode(self, texts: list[str]) -> np.ndarray:
        for text in texts:
            if len(self.tokenizer(text, truncation=False, verbose=False)["input_ids"]) > self.model.max_seq_length:
                raise ValueError("Embedding input exceeds the model token limit")
        vectors = self.model.encode(texts, batch_size=16, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vectors, dtype="<f4")
