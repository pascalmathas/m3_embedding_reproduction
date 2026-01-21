# MLDR Evaluation Scripts

This directory contains evaluation scripts for the **MLDR (Multilingual Long-Document Retrieval)** benchmark.

## Dataset Information

- **Languages**: 13 languages (ar, de, en, es, fr, hi, it, ja, ko, pt, ru, th, zh)
- **Split**: test
- **Document Length**: Up to 8192 tokens
- **Metric**: NDCG@10
- **Dataset**: [Shitao/MLDR](https://huggingface.co/datasets/Shitao/MLDR)

## Available Scripts

### 1. Dense Retrieval Only
```bash
bash eval_mldr_dense.sh
```
Uses only dense embeddings from BGE-M3 for retrieval.

### 2. Sparse Retrieval Only
```bash
bash eval_mldr_sparse.sh
```
Uses only sparse (lexical) embeddings from BGE-M3 for retrieval.

### 3. ColBERT Retrieval Only
```bash
bash eval_mldr_colbert.sh
```
Uses only ColBERT (multi-vector) embeddings from BGE-M3 for retrieval.

### 4. Dense + Sparse Hybrid
```bash
bash eval_mldr_dense_sparse.sh
```
Combines dense and sparse retrieval with weights:
- Dense weight: 0.4
- Sparse weight: 0.3

### 5. All Hybrid (Dense + Sparse + ColBERT)
```bash
bash eval_mldr_all.sh
```
Full hybrid retrieval as described in M3 paper with weights:
- Dense weight: 1.0
- Sparse weight: 0.3
- ColBERT weight: 1.0
- Rerank top-200 candidates

### 6. Dense + Reranker
```bash
bash eval_mldr_with_reranker.sh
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
dataset_names="ar de en es fr"

# All languages
dataset_names="ar de en es fr hi it ja ko pt ru th zh"
```