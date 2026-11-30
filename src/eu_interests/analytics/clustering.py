"""BERTopic-style 5D+2D UMAP + HDBSCAN + c-TF-IDF clustering (TICKET-05, TICKET-07)."""

from dataclasses import dataclass

import hdbscan
import numpy as np
import umap
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer

from eu_interests.schemas import ClusteringSummary

EP_PROCEDURAL_STOP_WORDS: frozenset[str] = frozenset(
    {
        "european",
        "union",
        "europe",
        "president",
        "member",
        "members",
        "state",
        "states",
        "commission",
        "council",
        "parliament",
        "thank",
        "mr",
        "mrs",
        "ms",
        "madam",
        "dear",
        "colleagues",
        "colleague",
        "today",
        "need",
        "needs",
        "must",
        "also",
        "want",
        "would",
        "could",
        "should",
        "make",
        "people",
        "country",
        "countries",
        "year",
        "years",
        "new",
        "one",
        "two",
        "like",
        "know",
        "think",
        "say",
        "said",
        "well",
        "many",
        "much",
        "time",
        "way",
        "work",
        "right",
        "rights",
        "policy",
        "policies",
        "europeans",
        "regulation",
        "directive",
        "article",
        "shall",
        "pursuant",
        "however",
        "therefore",
        "order",
        "really",
        "very",
        "just",
        "now",
        "even",
        "still",
        "get",
        "take",
        "come",
        "going",
        "see",
        "let",
        "believe",
        "important",
        "clear",
        "first",
        "second",
        "last",
        "part",
        "point",
        "question",
        "issue",
        "issues",
        "debate",
        "report",
        "proposal",
        "decision",
        "support",
        "million",
        "billion",
    }
)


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

    combined_stop_words = sorted(ENGLISH_STOP_WORDS | EP_PROCEDURAL_STOP_WORDS)
    vectorizer = CountVectorizer(
        stop_words=combined_stop_words,
        ngram_range=(1, 2),
        min_df=1,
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
        sorted_indices = np.argsort(scores)[::-1]
        chosen_terms: list[str] = []
        used_tokens: set[str] = set()
        for idx in sorted_indices:
            if scores[idx] <= 0.0:
                break
            term = str(terms[idx])
            tokens = set(term.split())
            if tokens & used_tokens:
                continue
            chosen_terms.append(term.replace(" ", "_"))
            used_tokens.update(tokens)
            if len(chosen_terms) >= top_k:
                break
        labels[str(cid)] = " | ".join(chosen_terms) if chosen_terms else f"cluster_{cid}"
    return labels


def run_umap_hdbscan(
    embeddings: np.ndarray,
    texts: list[str],
    *,
    random_seed: int = 42,
    n_neighbors: int = 15,
    min_dist: float = 0.08,
    min_cluster_size: int = 15,
    min_samples: int = 5,
) -> ClusteringResult:
    """Run BERTopic-style 5D UMAP + HDBSCAN clustering, 2D UMAP projection, and c-TF-IDF."""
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
        cluster_dim = min(5, max(2, n_docs - 2))
        cluster_reducer = umap.UMAP(
            n_components=cluster_dim,
            metric="cosine",
            n_neighbors=effective_neighbors,
            min_dist=0.0,
            random_state=random_seed,
        )
        cluster_coords = np.asarray(cluster_reducer.fit_transform(matrix), dtype=np.float64)

        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=min_samples,
            metric="euclidean",
        )
        cluster_ids = np.asarray(clusterer.fit_predict(cluster_coords), dtype=int)

        n_clusters_init = len({int(c) for c in cluster_ids if int(c) >= 0})
        noise_pct_init = 100.0 * float(np.sum(cluster_ids == -1)) / n_docs
        if (n_clusters_init < 3 or noise_pct_init > 35.0) and min_cluster_size > 12:
            fallback_clusterer = hdbscan.HDBSCAN(
                min_cluster_size=12,
                min_samples=min(4, min_samples),
                metric="euclidean",
            )
            fb_ids = np.asarray(fallback_clusterer.fit_predict(cluster_coords), dtype=int)
            fb_clusters = len({int(c) for c in fb_ids if int(c) >= 0})
            if fb_clusters >= n_clusters_init:
                cluster_ids = fb_ids

        vis_reducer = umap.UMAP(
            n_components=2,
            metric="cosine",
            n_neighbors=effective_neighbors,
            min_dist=min_dist,
            random_state=random_seed,
        )
        coords = np.asarray(vis_reducer.fit_transform(matrix), dtype=np.float64)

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
