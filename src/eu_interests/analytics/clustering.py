"""2D UMAP + HDBSCAN + c-TF-IDF clustering (TICKET-05)."""

from dataclasses import dataclass

import hdbscan
import numpy as np
import umap
from sklearn.feature_extraction.text import CountVectorizer

from eu_interests.schemas import ClusteringSummary


@dataclass(frozen=True)
class ClusteringResult:
    """Outputs of UMAP dimensionality reduction, HDBSCAN clustering, and c-TF-IDF labeling."""

    coords_2d: np.ndarray
    cluster_ids: np.ndarray
    doc_labels: list[str]
    summary: ClusteringSummary


def compute_ctfidf_labels(
    texts: list[str],
    cluster_ids: np.ndarray | list[int],
    *,
    top_k: int = 3,
) -> dict[str, str]:
    """Compute class-based TF-IDF descriptive labels ONLY for clusters >= 0."""
    ids_arr = np.asarray(cluster_ids, dtype=int)
    if len(texts) != len(ids_arr):
        raise ValueError(f"Length mismatch: {len(texts)} texts vs {len(ids_arr)} cluster_ids.")

    valid_clusters = sorted({int(c) for c in ids_arr if int(c) >= 0})
    if not valid_clusters:
        return {}

    cluster_docs: list[str] = []
    for cid in valid_clusters:
        joined = " ".join(
            text.strip()
            for text, assigned in zip(texts, ids_arr, strict=True)
            if int(assigned) == cid and text.strip()
        )
        cluster_docs.append(joined)

    if not any(cluster_docs):
        return {str(cid): f"cluster_{cid}" for cid in valid_clusters}

    vectorizer = CountVectorizer(
        stop_words="english",
        max_features=5000,
        token_pattern=r"(?u)\b[a-zA-Z]{3,}\b",
    )
    try:
        tf_matrix = vectorizer.fit_transform(cluster_docs).toarray().astype(np.float64)
        terms = vectorizer.get_feature_names_out()
    except ValueError:
        return {str(cid): f"cluster_{cid}" for cid in valid_clusters}

    if tf_matrix.shape[1] == 0:
        return {str(cid): f"cluster_{cid}" for cid in valid_clusters}

    row_sums = tf_matrix.sum(axis=1, keepdims=True)
    safe_row_sums = np.where(row_sums > 0.0, row_sums, 1.0)
    tf_norm = np.where(row_sums > 0.0, tf_matrix / safe_row_sums, 0.0)

    df_terms = tf_matrix.sum(axis=0)
    non_empty_rows = row_sums[row_sums > 0.0]
    avg_words_per_cluster = float(np.mean(non_empty_rows)) if non_empty_rows.size > 0 else 0.0

    safe_df = np.where(df_terms > 0.0, df_terms, 1.0)
    idf_ratio = np.where(df_terms > 0.0, avg_words_per_cluster / safe_df, 0.0)
    idf = np.log1p(np.maximum(idf_ratio, 0.0))

    ctfidf = tf_norm * idf

    labels: dict[str, str] = {}
    for row_idx, cid in enumerate(valid_clusters):
        scores = ctfidf[row_idx]
        if not np.any(scores > 0.0):
            labels[str(cid)] = f"cluster_{cid}"
            continue
        top_indices = np.argsort(scores)[::-1][:top_k]
        chosen_terms = [str(terms[i]) for i in top_indices if scores[i] > 0.0]
        labels[str(cid)] = "_".join(chosen_terms) if chosen_terms else f"cluster_{cid}"
    return labels


def run_umap_hdbscan(
    embeddings: np.ndarray,
    texts: list[str],
    *,
    random_seed: int = 42,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
    min_cluster_size: int = 15,
    min_samples: int = 5,
) -> ClusteringResult:
    """Run 2D cosine UMAP + HDBSCAN clustering and assign c-TF-IDF cluster labels."""
    matrix = np.asarray(embeddings, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[0] == 0:
        raise ValueError("embeddings must be a non-empty 2D matrix.")
    if len(texts) != matrix.shape[0]:
        raise ValueError(f"Length mismatch: {len(texts)} texts vs {matrix.shape[0]} embeddings.")

    n_docs = matrix.shape[0]
    if n_docs < 4:
        coords = np.zeros((n_docs, 2), dtype=np.float64)
        cluster_ids = np.full(n_docs, -1, dtype=int)
    else:
        effective_neighbors = min(n_neighbors, n_docs - 1)
        reducer = umap.UMAP(
            n_components=2,
            metric="cosine",
            n_neighbors=effective_neighbors,
            min_dist=min_dist,
            random_state=random_seed,
        )
        coords = np.asarray(reducer.fit_transform(matrix), dtype=np.float64)

        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=min_samples,
        )
        cluster_ids = np.asarray(clusterer.fit_predict(coords), dtype=int)

    cluster_labels = compute_ctfidf_labels(texts, cluster_ids)
    doc_labels = [
        "noise" if int(cid) == -1 else cluster_labels.get(str(int(cid)), f"cluster_{int(cid)}")
        for cid in cluster_ids
    ]

    n_noise = int(np.sum(cluster_ids == -1))
    noise_pct = round(100.0 * n_noise / n_docs, 2) if n_docs > 0 else 0.0
    summary = ClusteringSummary(
        n_clusters=len(cluster_labels),
        n_noise=n_noise,
        noise_pct=noise_pct,
        cluster_labels=cluster_labels,
    )
    return ClusteringResult(
        coords_2d=coords,
        cluster_ids=cluster_ids,
        doc_labels=doc_labels,
        summary=summary,
    )
