# NLP Methodology, CUDA & Statistical Validation Rules

## 1. Hardware & Reproducibility Invariants
- **CUDA Mandatory**: All embedding generation (`sentence-transformers` / `torch`) MUST run on NVIDIA CUDA (`EMBEDDING_DEVICE=cuda`, `REQUIRE_CUDA=true`). Raise a clear `RuntimeError` if `torch.cuda.is_available()` is `False` — never silently fall back to CPU.
- **VRAM Budget (4 GB RTX 3050)**: Default to `microsoft/harrier-oss-v1-0.6b` in `fp16` with conservative batch sizes (`batch_size=8..16`). Reserve `Qwen3-Embedding-4B/8B` for 8–16+ GB VRAM hosts.
- **Fixed Seed**: `RANDOM_SEED = 42` for UMAP, HDBSCAN, and bootstrap resampling.

## 2. Persistence & Resumability
- Persist embeddings to `data/processed/embeddings.parquet` and `.npy`.
- Run local Ollama (`qwen3:8b`, `temperature=0.0`, `think=false`, `format=DocumentAnnotation.model_json_schema()`) and append each raw JSON response to `data/processed/llm_annotations_raw.jsonl` immediately for crash resumability.

## 3. Quantitative & Convergent Validation
- **Method 1 (Anchor Axes)**: 8–10 anchor phrases per pole for Axis X (Regulatory Control `+` vs. Deregulation/Growth `-`) and Axis Y (Supranational Federalism `+` vs. National Sovereignty `-`); z-score standardized `cos(e_d, c_pos) - cos(e_d, c_neg)`.
- **Method 2 (Clustering)**: 2D UMAP (`metric="cosine"`, `random_state=42`) + HDBSCAN + c-TF-IDF cluster labels.
- **Method 3 (Convergent Validity)**: Compute Spearman `rho` and Pearson `r` between embedding axes and LLM scores, 95% bootstrap CIs (1,000 resamples), and Kruskal-Wallis / Mann-Whitney U tests across countries and corpora.

## 4. Publication Figures
- Export all 6 figures (`01`..`06`) as both **300 DPI PNG** and **SVG** in `outputs/figures/` with Russian labels, clean academic light theme, and source attribution footers.

