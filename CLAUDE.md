# CLAUDE.md

Guidance for Claude Code in this repository. `README.md` is the user-facing overview;
this file keeps what an agent needs to change the code.

## Project overview

Neurosymbolic analogy reasoning on microbial knowledge-graph embeddings. Vector arithmetic
predicts relationships between taxa and their physical growth preferences:

```
query_taxon - physical_preference + opposite_physical_preference = predicted_taxon
```

Example: `E. coli - aerobe + anaerobe = ?` finds taxa similar to E. coli but anaerobic.

Trait types and opposite pairs:
- **Oxygen**: aerobe ↔ anaerobe, facultative_anaerobe ↔ aerobe, microaerophile ↔ aerobe
- **Salinity**: halophilic ↔ non_halophilic, moderately_halophilic ↔ non_halophilic
- **pH optimum**: high ↔ low, mid1 ↔ mid2
- **Temperature optimum**: high ↔ low, mid1 ↔ mid4, mid2 ↔ mid3

## Setup

```bash
pip install -r requirements.txt   # pandas numpy scikit-learn matplotlib seaborn scipy
pip install faiss-cpu annoy       # ultra-fast script only (faiss-gpu for GPU)
```

Python 3.7+ (tested with 3.10+).

## Three implementations

| Script (class) | Technique | Speed | Use for |
|---|---|---|---|
| `analogy_reasoning.py` (`AnalogyReasoner`) | sklearn `cosine_similarity` baseline | ~5-10 queries/s | development, accuracy checks, small data |
| `analogy_reasoning_optimized.py` (`OptimizedAnalogyReasoner`) | pre-normalised embeddings + dot product (5-10x), cached trait vectors (10-50x), pre-filtered targets (2-5x), optional float16 | ~50-150 queries/s | production, medium data (<1M nodes) |
| `analogy_reasoning_ultra_fast.py` (`UltraFastAnalogyReasoner`) | approximate nearest neighbours, FAISS/Annoy (10-100x), optional float16 | ~500-2000 queries/s | >1M nodes, real-time use |

## Core API (`AnalogyReasoner`)

```python
reasoner = AnalogyReasoner(
    embeddings_path="path/to/embeddings.tsv.gz",
    data_dir="../",      # trait data paths resolve against this
    output_dir="./",     # results are written here
)
```

- `load_embeddings()`: loads the DeepWalk embeddings into a matrix.
- `load_trait_data_from_kg()`: what every `main()` uses. Reads trait edges from merged
  kg-microbe `merged-kg_nodes.tsv`/`merged-kg_edges.tsv`, searching a list of HPC, absolute and
  relative paths and taking the last match in sorted path order; falls back to
  `load_trait_data()` when none is found.
- `load_trait_data()`: loads oxygen, salinity, pH and temperature from the trait files below.
- `get_taxa_with_traits()`: taxa that have both an embedding and trait data.
- `perform_analogy_reasoning(query_taxon, trait_type, trait_value)`: builds each trait's
  representative vector (mean of all taxa with that value), computes
  `query - trait + opposite_trait`, and returns the 10 closest nodes by cosine similarity
  with the self-match baseline.
- `run_comprehensive_analysis()` (`..._optimized()` / `..._ultra_fast()` in the other
  scripts): every taxon-trait combination.

Concepts:
- **Self-match score**: similarity between the query taxon and the analogy result vector.
  It is the quality baseline; a prediction is high-quality when its `similarity_score`
  exceeds it.
- **Node filtering**: results are limited to `NCBITaxon:*` and `strain:*` (organisms) and
  `ph_*` and `nacl_*` (concept nodes for environmental conditions).

## Data (not in the repository)

Data files are gitignored for size; supply your own.

- **Embeddings** (required): TSV.gz with a header; first column `node_id`, then the
  dimensions (~1.55M nodes × 500, ~20 MB compressed). The path is used as given (relative to
  the working directory, not `data_dir`) and is set in each script's `main()`:
  `../output/DeepWalkSkipGramEnsmallen_degreenorm_embedding_500_2025-07-30_22_21_15.tsv.gz`;
  `example_usage.py` still uses the 2025-04-07 build.
- **Trait files** (`load_trait_data()`, paths relative to `data_dir`): oxygen `output/NCBITaxon_to_oxygen.tsv`, salinity
  `taxa_media/NCBITaxon_to_salinity_v3.tsv`, pH `taxa_media/taxa_pH_opt_mapping_adjusted_v2.tsv`,
  temperature `taxa_media/NCBITaxon_to_temp_opt_v2.tsv`.

To change data paths, edit `load_trait_data()` or `load_trait_data_from_kg()`.

## Running

```bash
python analogy_reasoning.py             # baseline
python analogy_reasoning_optimized.py   # recommended for most use
python analogy_reasoning_ultra_fast.py  # ANN version; its main() runs a 1,000-query benchmark
python example_usage.py                 # single queries: loading, reading predictions and self-match scores, checking a taxon has data
python performance_benchmark.py         # similarity methods, filtering, memory, parallelism on this hardware
python test_analogy_fix.py              # the analogy equation and self-match scoring
```

A full run needs 4-8 GB of RAM for the embedding matrix and takes 10-30 min with the
baseline, less with the optimized versions.

Outputs land in `output_dir`, each name ending in the run timestamp:
- baseline: `analogy_reasoning_results_*.csv` (all queries), `high_quality_matches_detailed_*.csv`
  and `high_quality_matches_summary_*.json` (predictions above self-match),
  `analysis_stats_*.json`, and `analogy_reasoning_analysis_*` / `high_quality_matches_analysis_*`
  plots (.png, .pdf);
- optimized: only `analogy_reasoning_results_optimized_*.csv` and
  `high_quality_matches_{detailed,summary}_optimized_*`;
- ultra-fast: `main()` writes `ultra_fast_benchmark_results_*.json`;
  `run_comprehensive_analysis_ultra_fast()` writes `analogy_reasoning_results_ultra_fast_*.csv`
  and `ultra_fast_analysis_summary_*.json`.

Results CSV columns: `query_taxon` (NCBITaxon ID), `trait_type` (oxygen, salinity, ph_opt,
temp_opt), `trait_value`, `opposite_trait`, `rank` (1-10), `predicted_taxon`,
`similarity_score` (to the analogy vector), `self_match_score`, `above_self_match` (bool).

## Development notes

- **Trait opposites**: edit `base_trait_opposites` in `AnalogyReasoner.__init__()`.
  Opposites for quantitative traits (high ↔ low for pH, temperature, ...) are computed
  automatically.
- **New trait**: load it in `load_trait_data()`; add its opposites to
  `base_trait_opposites` (categorical) or the trait to `quantitative_traits`; make sure
  `run_comprehensive_analysis()` covers the new trait type; keep the trait file format
  `taxon_id<TAB>trait_value`.
- **Performance**: profile with `performance_benchmark.py` first. For medium datasets start
  with the optimized script; use the ANN (ultra-fast) script only when dataset size demands
  it. Pre-normalisation, trait-vector caching and pre-filtering are already implemented;
  `PERFORMANCE_OPTIMIZATION_GUIDE.md` explains them.
