# MIRACL Evaluation Scripts

This directory contains evaluation scripts for the **MIRACL (Multilingual Information Retrieval Across a Continuum of Languages)** benchmark.

## Dataset Information

- **Languages**: 18 languages (ar, bn, de, en, es, fa, fi, fr, hi, id, ja, ko, ru, sw, te, th, yo, zh)
- **Split**: dev
- **Metric**: NDCG@10, Recall@100
- **Dataset**: [miracl/miracl](https://huggingface.co/datasets/miracl/miracl)

## Available Scripts

### 1. Dense Retrieval Only
```bash
bash eval_miracl_dense.sh
```
Uses only dense embeddings from BGE-M3 for retrieval.

### 2. Sparse Retrieval Only
```bash
bash eval_miracl_sparse.sh
```
Uses only sparse (lexical) embeddings from BGE-M3 for retrieval.

### 3. ColBERT Retrieval Only
```bash
bash eval_miracl_colbert.sh
```
Uses only ColBERT (multi-vector) embeddings from BGE-M3 for retrieval.

### 4. Dense + Sparse Hybrid
```bash
bash eval_miracl_dense_sparse.sh
```
Combines dense and sparse retrieval with weights:
- Dense weight: 0.4
- Sparse weight: 0.3

### 5. All Hybrid (Dense + Sparse + ColBERT)
```bash
bash eval_miracl_all.sh
```
Full hybrid retrieval as described in M3 paper with weights:
- Dense weight: 1.0
- Sparse weight: 0.3
- ColBERT weight: 1.0
- Rerank top-200 candidates

## Configuration

### Selecting Languages

Edit the `dataset_names` variable in each script:

```bash
# Single language
dataset_names="en"

# Multiple languages
dataset_names="bn sw te"

# All languages
dataset_names="ar bn de en es fa fi fr hi id ja ko ru sw te th yo zh"
```

