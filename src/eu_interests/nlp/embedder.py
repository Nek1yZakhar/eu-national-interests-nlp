"""CUDA-enforced embedding generator with atomic Parquet cache (TICKET-05)."""

import gc
import os
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
from sentence_transformers import SentenceTransformer

from eu_interests.config import AppSettings
from eu_interests.schemas import CorpusDocument


def ensure_cuda_available(settings: AppSettings) -> str:
    """Verify NVIDIA CUDA availability when require_cuda is enabled."""
    if settings.require_cuda and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required (REQUIRE_CUDA=true), but torch.cuda.is_available() is False."
        )
    return "cuda" if torch.cuda.is_available() else settings.embedding_device


def load_corpus_documents(settings: AppSettings) -> list[CorpusDocument]:
    """Load and validate PlenaryEP and EUR-Lex CELLAR corpus JSONL files."""
    corpus_paths = (
        settings.data_raw_dir / "plenaryep_subset.jsonl",
        settings.data_raw_dir / "cellar_acts.jsonl",
    )
    missing = [str(p) for p in corpus_paths if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing required corpus JSONL file(s): {', '.join(missing)}. "
            "Run `fetch-corpus` first."
        )

    documents: list[CorpusDocument] = []
    seen_ids: set[str] = set()
    for path in corpus_paths:
        with open(path, encoding="utf-8") as handle:
            for line_num, raw_line in enumerate(handle, start=1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    doc = CorpusDocument.model_validate_json(stripped)
                except Exception as exc:
                    raise ValueError(
                        f"Invalid CorpusDocument at {path}:{line_num}: {exc}"
                    ) from exc
                if doc.doc_id not in seen_ids:
                    seen_ids.add(doc.doc_id)
                    documents.append(doc)

    if not documents:
        raise ValueError("Loaded 0 CorpusDocument records from raw corpus JSONL files.")
    return documents


def _encode_with_oom_fallback(
    model: SentenceTransformer,
    texts: list[str],
    initial_batch_size: int = 8,
    fallback_batch_size: int = 4,
) -> np.ndarray:
    """Encode texts in inference mode, falling back from batch_size=8 to 4 on CUDA OOM."""
    with torch.inference_mode():
        try:
            vectors = model.encode(
                texts,
                batch_size=initial_batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        except torch.cuda.OutOfMemoryError:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            vectors = model.encode(
                texts,
                batch_size=fallback_batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] != len(texts):
        raise ValueError(
            f"Unexpected embedding matrix shape {arr.shape} for {len(texts)} documents."
        )
    return arr


def save_embeddings_parquet(
    doc_ids: list[str],
    embeddings: np.ndarray,
    output_path: Path,
) -> Path:
    """Persist (doc_id, embedding) to a single Parquet file atomically."""
    if len(doc_ids) != embeddings.shape[0]:
        raise ValueError(
            f"Length mismatch: {len(doc_ids)} doc_ids vs {embeddings.shape[0]} embeddings."
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(f"{output_path.name}.tmp")
    vectors_f32 = np.asarray(embeddings, dtype=np.float32)
    df = pl.DataFrame(
        {
            "doc_id": pl.Series(doc_ids, dtype=pl.String),
            "embedding": pl.Series(vectors_f32.tolist(), dtype=pl.List(pl.Float32)),
        }
    )
    try:
        df.write_parquet(tmp_path)
        os.replace(tmp_path, output_path)
    finally:
        tmp_path.unlink(missing_ok=True)
    return output_path


def load_embeddings_parquet(path: Path) -> tuple[list[str], np.ndarray]:
    """Load cached embeddings Parquet into aligned doc_ids and float32 matrix."""
    if not path.exists():
        raise FileNotFoundError(f"Embeddings file not found: {path}. Run `embed` first.")
    df = pl.read_parquet(path)
    if df.is_empty():
        raise ValueError(f"Embeddings file is empty: {path}")
    doc_ids = [str(item) for item in df["doc_id"].to_list()]
    matrix = np.asarray(df["embedding"].to_list(), dtype=np.float32)
    return doc_ids, matrix


def load_sentence_transformer(settings: AppSettings, device: str) -> SentenceTransformer:
    """Instantiate SentenceTransformer in fp16 with max_seq_length=512."""
    model_kwargs: dict[str, Any] = (
        {"torch_dtype": torch.float16} if device == "cuda" else {}
    )
    model = SentenceTransformer(
        settings.embedding_model,
        device=device,
        model_kwargs=model_kwargs,
    )
    model.max_seq_length = 512
    return model


def cleanup_model_vram(model: SentenceTransformer | None) -> None:
    """Release model reference and reclaim CUDA VRAM."""
    if model is not None:
        del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_embedding_pipeline(settings: AppSettings) -> str:
    """Generate and atomically cache L2-normalized CUDA embeddings for all corpus documents."""
    device = ensure_cuda_available(settings)
    documents = load_corpus_documents(settings)
    doc_ids = [doc.doc_id for doc in documents]
    texts = [doc.text for doc in documents]

    model: SentenceTransformer | None = None
    try:
        model = load_sentence_transformer(settings, device=device)
        embeddings = _encode_with_oom_fallback(
            model, texts, initial_batch_size=8, fallback_batch_size=4
        )
    finally:
        cleanup_model_vram(model)

    out_path = settings.data_processed_dir / "embeddings.parquet"
    save_embeddings_parquet(doc_ids, embeddings, out_path)
    return (
        f"Embedded {len(doc_ids)} docs (dim={embeddings.shape[1]}, device={device}, "
        f"model={settings.embedding_model}) -> {out_path}"
    )
