# MKQA Evaluation Scripts

This directory contains evaluation scripts for the **MKQA (Multilingual Knowledge Questions & Answers)** benchmark.

## Dataset Information

- **Languages**: 26 languages (en, ar, fi, ja, ko, ru, es, sv, he, th, da, de, fr, it, nl, pl, pt, hu, vi, ms, km, no, tr, zh_cn, zh_hk, zh_tw)
- **Split**: test
- **Corpus**: BeIR/NQ (same for all languages)
- **Metric**: QA Recall@20
- **Dataset**: [Shitao/bge-m3-data](https://huggingface.co/datasets/Shitao/bge-m3-data) (MKQA queries)

## Available Scripts

### 1. Dense Retrieval Only
```bash
bash eval_mkqa_dense.sh
```
Uses only dense embeddings from BGE-M3 for retrieval.

### 2. Sparse Retrieval Only
```bash
bash eval_mkqa_sparse.sh
```
Uses only sparse (lexical) embeddings from BGE-M3 for retrieval.

### 3. ColBERT Retrieval Only
```bash
bash eval_mkqa_colbert.sh
```
Uses only ColBERT (multi-vector) embeddings from BGE-M3 for retrieval.

### 4. Dense + Sparse Hybrid
```bash
bash eval_mkqa_dense_sparse.sh
```
Combines dense and sparse retrieval with weights:
- Dense weight: 0.4
- Sparse weight: 0.3

### 5. All Hybrid (Dense + Sparse + ColBERT)
```bash
bash eval_mkqa_all.sh
```
Full hybrid retrieval as described in M3 paper with weights:
- Dense weight: 1.0
- Sparse weight: 0.3
- ColBERT weight: 1.0
- Rerank top-200 candidates

### 6. Dense + Reranker
```bash
bash eval_mkqa_with_reranker.sh
```
Two-stage retrieval:
1. Dense retrieval (top-1000)
2. Cross-encoder reranking (top-100)

## Configuration

### Selecting Languages

Edit the `dataset_names` variable in each script:

```bash
# Single language
dataset_names="en"

# Multiple languages
dataset_names="en zh_cn ja ko"

# All 26 languages
dataset_names="en ar fi ja ko ru es sv he th da de fr it nl pl pt hu vi ms km no tr zh_cn zh_hk zh_tw"
```

