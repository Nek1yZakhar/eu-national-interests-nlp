"""Anchor phrases and cosine axis projection (TICKET-05, TICKET-07)."""

from dataclasses import dataclass

import numpy as np

from eu_interests.config import AppSettings
from eu_interests.nlp.embedder import (
    _encode_with_oom_fallback,
    cleanup_model_vram,
    ensure_cuda_available,
    load_sentence_transformer,
)

# Exact 8+8 anchor phrases from TICKET-05.md § 3.3
AXIS_X_POS_ANCHORS: tuple[str, ...] = (
    "Strict binding regulation and mandatory compliance audits for AI systems",
    "Preventive risk assessment, algorithmic transparency, and fundamental rights protection",
    "Harmonized EU supervisory authority with fines for non-compliance",
    "Mandatory data governance, content moderation, and platform accountability",
    "Precautionary principle over rapid market deployment",
    "Strict antitrust enforcement and gatekeeper obligations",
    "Mandatory sustainability reporting and supply chain due diligence",
    "Public oversight and regulatory guardrails for digital markets",
)

AXIS_X_NEG_ANCHORS: tuple[str, ...] = (
    "Cut red tape and reduce regulatory burden on startups and SMEs",
    "Pro-innovation deregulation to boost European competitiveness and productivity",
    "Lower corporate taxes and flexible labor markets to attract foreign capital",
    "Market-driven growth and light-touch governance for emerging technologies",
    "Avoid overregulation that drives tech investment to the United States",
    "Simplify licensing and accelerate industrial permitting",
    "Entrepreneurial freedom, venture capital, and digital single market scale",
    "Regulatory sandboxes instead of rigid ex-ante prohibitions",
)

AXIS_Y_POS_ANCHORS: tuple[str, ...] = (
    "Deeper European integration and qualified majority voting in the Council",
    "Stronger European Parliament powers and federal fiscal capacity",
    "Common EU industrial policy and joint European borrowing",
    "European strategic autonomy through unified supranational institutions",
    "EU-level solidarity mechanism for asylum and migration sharing",
    "Abolish national veto in foreign and tax policy",
    "Pooling sovereignty to act as a unified geopolitical power",
    "Harmonized European Union rules superseding national fragmentation",
)

AXIS_Y_NEG_ANCHORS: tuple[str, ...] = (
    "Protect national sovereignty and member state veto rights",
    "Strict national border control and zero mandatory migrant quotas",
    "Taxation and fiscal policy must remain strictly national competences",
    "Subsidiarity and returning powers from Brussels to national parliaments",
    "Prevent excessive EU centralisation and bureaucratic overreach",
    "Defend national industrial interests and energy mix autonomy",
    "Frugal budget discipline without EU-wide debt mutualisation",
    "National constitutional identity takes precedence over supranational mandates",
)


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    """L2-normalize matrix rows with explicit norm > 0 guard."""
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > 0.0, norms, 1.0)
    normalized = np.where(norms > 0.0, arr / safe_norms, 0.0)
    return normalized


def _centroid(embeddings: np.ndarray) -> np.ndarray:
    """Compute L2-normalized centroid of anchor embeddings with norm > 0 guard."""
    normed = _normalize_rows(embeddings)
    mean_vec = np.mean(normed, axis=0)
    norm = float(np.linalg.norm(mean_vec))
    if norm > 0.0:
        return mean_vec / norm
    return np.zeros_like(mean_vec, dtype=np.float64)


def zscore_standardize(values: np.ndarray) -> np.ndarray:
    """Standardize 1D array to zero mean and unit std, returning 0.0 if std == 0."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return arr
    mean = float(np.mean(arr))
    std = float(np.std(arr))
    if std == 0.0 or not np.isfinite(std):
        return np.zeros_like(arr, dtype=np.float64)
    standardized = (arr - mean) / std
    return np.where(np.isfinite(standardized), standardized, 0.0)


def compute_raw_anchor_scores(
    doc_embeddings: np.ndarray,
    pos_embs: np.ndarray,
    neg_embs: np.ndarray,
) -> np.ndarray:
    """Compute raw cos(e_d, c_pos) - cos(e_d, c_neg) cosine projection scores."""
    docs = np.asarray(doc_embeddings, dtype=np.float64)
    pos = np.asarray(pos_embs, dtype=np.float64)
    neg = np.asarray(neg_embs, dtype=np.float64)
    if docs.ndim != 2 or pos.ndim != 2 or neg.ndim != 2:
        raise ValueError("doc_embeddings, pos_embs, and neg_embs must be 2D matrices.")
    if docs.shape[0] == 0:
        return np.empty(0, dtype=np.float64)
    if pos.shape[0] == 0 or neg.shape[0] == 0:
        raise ValueError("Positive and negative anchor matrices must be non-empty.")

    safe_docs = _normalize_rows(docs)
    c_pos = _centroid(pos)
    c_neg = _centroid(neg)
    cos_pos = safe_docs @ c_pos
    cos_neg = safe_docs @ c_neg
    return cos_pos - cos_neg


def compute_anchor_scores(
    doc_embeddings: np.ndarray,
    pos_embs: np.ndarray,
    neg_embs: np.ndarray,
) -> np.ndarray:
    """Project documents onto pole centroids and return z-score standardized axis values."""
    raw = compute_raw_anchor_scores(doc_embeddings, pos_embs, neg_embs)
    return zscore_standardize(raw)


def embed_anchor_phrases(settings: AppSettings) -> dict[str, np.ndarray]:
    """Embed all 32 anchor phrases on CUDA using the configured embedding model."""
    device = ensure_cuda_available(settings)
    all_phrases = [
        *AXIS_X_POS_ANCHORS,
        *AXIS_X_NEG_ANCHORS,
        *AXIS_Y_POS_ANCHORS,
        *AXIS_Y_NEG_ANCHORS,
    ]
    model = None
    try:
        model = load_sentence_transformer(settings, device=device)
        vectors = _encode_with_oom_fallback(
            model, all_phrases, initial_batch_size=8, fallback_batch_size=4
        )
    finally:
        cleanup_model_vram(model)

    return {
        "x_pos": vectors[0:8],
        "x_neg": vectors[8:16],
        "y_pos": vectors[16:24],
        "y_neg": vectors[24:32],
    }


def score_documents_on_axes(
    doc_embeddings: np.ndarray,
    settings: AppSettings,
) -> tuple[np.ndarray, np.ndarray]:
    """Embed anchor phrases on CUDA and compute z-scored Axis X and Axis Y projections."""
    anchors = embed_anchor_phrases(settings)
    axis_x = compute_anchor_scores(doc_embeddings, anchors["x_pos"], anchors["x_neg"])
    axis_y = compute_anchor_scores(doc_embeddings, anchors["y_pos"], anchors["y_neg"])
    return axis_x, axis_y


@dataclass(frozen=True)
class DualAnchorScores:
    """Raw cosine differences plus global and EP-only z-standardized axis scores."""

    raw_x: np.ndarray
    raw_y: np.ndarray
    z_all_x: np.ndarray
    z_all_y: np.ndarray
    z_ep_x: np.ndarray
    z_ep_y: np.ndarray


def build_dual_scores_from_raw(
    raw_x: np.ndarray,
    raw_y: np.ndarray,
    ep_mask: np.ndarray,
) -> DualAnchorScores:
    """Standardize raw axis scores across all documents and strictly within EP speeches."""
    rx = np.asarray(raw_x, dtype=np.float64)
    ry = np.asarray(raw_y, dtype=np.float64)
    mask = np.asarray(ep_mask, dtype=bool)
    if rx.shape != ry.shape or rx.shape != mask.shape:
        raise ValueError("raw_x, raw_y, and ep_mask must share the exact same 1D shape.")

    z_all_x = zscore_standardize(rx)
    z_all_y = zscore_standardize(ry)

    z_ep_x = np.full(rx.shape, np.nan, dtype=np.float64)
    z_ep_y = np.full(ry.shape, np.nan, dtype=np.float64)
    if np.any(mask):
        z_ep_x[mask] = zscore_standardize(rx[mask])
        z_ep_y[mask] = zscore_standardize(ry[mask])

    return DualAnchorScores(
        raw_x=rx,
        raw_y=ry,
        z_all_x=z_all_x,
        z_all_y=z_all_y,
        z_ep_x=z_ep_x,
        z_ep_y=z_ep_y,
    )


def compute_dual_anchor_scores(
    doc_embeddings: np.ndarray,
    pos_x_embs: np.ndarray,
    neg_x_embs: np.ndarray,
    pos_y_embs: np.ndarray,
    neg_y_embs: np.ndarray,
    ep_mask: np.ndarray,
) -> DualAnchorScores:
    """Compute raw, global-z, and EP-only-z axis projections from precomputed anchor vectors."""
    raw_x = compute_raw_anchor_scores(doc_embeddings, pos_x_embs, neg_x_embs)
    raw_y = compute_raw_anchor_scores(doc_embeddings, pos_y_embs, neg_y_embs)
    return build_dual_scores_from_raw(raw_x, raw_y, ep_mask)


def score_documents_dual_axes(
    doc_embeddings: np.ndarray,
    ep_mask: np.ndarray,
    settings: AppSettings,
) -> DualAnchorScores:
    """Embed anchor phrases on CUDA and compute raw, global-z, and EP-only-z axis scores."""
    anchors = embed_anchor_phrases(settings)
    return compute_dual_anchor_scores(
        doc_embeddings,
        anchors["x_pos"],
        anchors["x_neg"],
        anchors["y_pos"],
        anchors["y_neg"],
        ep_mask,
    )
