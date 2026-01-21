# M3-Embedding Revisited: Efficient Adaptation and Generalization Across Architectures

This repository contains the code we used for our paper that reproduces and extends the publication: *Multi-Lingual, Multi-Functionality, Multi-Granularity Text Embeddings Through Self-Knowledge Distillation (Chen et al., 2025)*

The original paper and codebase are available here:
[![View PDF](https://img.shields.io/badge/Paper-PDF-red)](https://arxiv.org/pdf/2402.03216)
[![GitHub Repo](https://img.shields.io/badge/Code-GitHub-black?logo=github)](https://github.com/FlagOpen/FlagEmbedding)

---

## Abstract

In this paper, we reproduce and extend the M3-Embedding framework, a unified multilingual embedding architecture that supports dense, sparse, and multi-vector retrieval within a single model. The main results of a subset of languages of the key retrieval benchmarks MIRACL, MKQA, and MLDR are reproduced, verifying the original results. The original work is extended by validating the training paradigm's generalizability by applying it to mBERT with LoRA fine-tuning on only 10\% of the data. We show that using an external teacher instead of self-knowledge distillation results in slight performance gains for the combined retrieval ensemble, though individual heads show decreased performance. We further optimize this external teacher, utilizing various techniques to improve performance, and demonstrate cross-domain generalization to the NanoBEIR Multilingual benchmark.


## Replication

### Running Evaluations

All scripts use relative paths and should be run from the root directory.

#### Table 1: MIRACL dev set (nDCG@10)

```bash
bash scripts/evaluation/miracl/eval_miracl_dense.sh         # Dense only
bash scripts/evaluation/miracl/eval_miracl_sparse.sh        # Sparse only
bash scripts/evaluation/miracl/eval_miracl_colbert.sh       # ColBERT only
bash scripts/evaluation/miracl/eval_miracl_dense_sparse.sh  # Dense + Sparse
bash scripts/evaluation/miracl/eval_miracl_all.sh           # All
```

#### Table 2: MKQA dev set (Recall@20)

```bash
bash scripts/evaluation/mkqa/eval_mkqa_dense.sh         # Dense only
bash scripts/evaluation/mkqa/eval_mkqa_sparse.sh        # Sparse only
bash scripts/evaluation/mkqa/eval_mkqa_colbert.sh       # ColBERT only
bash scripts/evaluation/mkqa/eval_mkqa_dense_sparse.sh  # Dense + Sparse
bash scripts/evaluation/mkqa/eval_mkqa_all.sh           # All
```

#### Table 3: MLDR test set (nDCG@10)

```bash
bash scripts/evaluation/mldr/eval_mldr_dense.sh         # Dense only
bash scripts/evaluation/mldr/eval_mldr_sparse.sh        # Sparse only
bash scripts/evaluation/mldr/eval_mldr_colbert.sh       # ColBERT only
bash scripts/evaluation/mldr/eval_mldr_dense_sparse.sh  # Dense + Sparse
bash scripts/evaluation/mldr/eval_mldr_all.sh           # All
```

### Configuration

The scripts can be configured in the following ways:
- **Languages**: Change `dataset_names` variable (e.g., `dataset_names="bn sw te"`)
- **Data location**: Change `--dataset_dir`
- **Output location**: Change `--output_dir` and `--eval_output_path`
- **GPU device**: Change `--devices cuda:0` to your GPU

## Extensions

### Cross-Architecture Validation: mBERT with Self-Distillation

To train mBERT with self-distillation (Table 4):

```bash
python scripts/extensions/train_mbert.py \
    --experiment_name mbert_selfdistill \
    --train_data ./data/bge_m3_training_data \
    --output_dir ./outputs \
    --use_self_distill
```

### External Teacher Distillation

To train mBERT with external teacher distillation (Table 5 and 6):

```bash
# KL Divergence with optimized temperature
python scripts/extensions/train_mbert.py \
    --experiment_name mbert_teacher_opt_temp \
    --train_data ./data/bge_m3_training_data \
    --output_dir ./outputs \
    --knowledge_distillation \
    --teacher_temperature 2.0 \
    --temperature 0.05

# Adaptive temperature
python scripts/extensions/train_mbert.py \
    --experiment_name mbert_teacher_ada_temp \
    --train_data ./data/bge_m3_training_data \
    --output_dir ./outputs \
    --knowledge_distillation \
    --use_adaptive_temperature \
    --adaptive_temp_min 2.0 \
    --adaptive_temp_max 12.0 \
    --temperature 0.05

# MarginMSE loss
python scripts/extensions/train_mbert.py \
    --experiment_name mbert_teacher_marginmse \
    --train_data ./data/bge_m3_training_data \
    --output_dir ./outputs \
    --knowledge_distillation \
    --loss_function margin_mse \
    --teacher_temperature 5.0 \
    --temperature 0.1

```

### Cross-Domain Validation: NanoBEIR Multilingual

To reproduce Table 7 results on NanoBEIR-multilingual dev set (nDCG@10):

```bash
python scripts/evaluation/eval_nanobeir.py \
    --model_path ./outputs/mbert_selfdistill/mbert_selfdistill \
    --data_dir ./data/nanobeir \
    --output_dir ./results/nanobeir
```

### Merge PEFT Adapter

To evaluate the fine-tuned models, the PEFT adapater needs to be merged with the base model, use the script as shown.

```bash
python scripts/extensions/merge_peft_adapter.py \
  --base_model {BAAI/bge-m3 | bert-base-multilingual-cased} \
  --peft_model /path/to/checkpoint-XXXX \
  --output_dir /path/to/merged-model
```

**note**: The `merge_peft_adapter.py` script automatically copies additional layer files (`colbert_linear.pt` and `sparse_linear.pt`) if they exist in the PEFT adapter directory. 

### Figure 2 of the paper 

To recreate `Figure 2: Performance overview of the All model variant for each fine-tuning experiment`  of the paper, run:

```bash
python scripts/extensions/graphs/extension_performance_chart.py --save_path /path/to/custom/output.png
```

## Requirements

This project requires Python 3.9+ and a CUDA-capable GPU. Install dependencies and set up the local `FlagEmbedding` module:

```bash
pip install -r requirements.txt
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
export SCRATCH_CORPUS_EMBD_DIR="./corpus_embd"
```

Sparse and hybrid retrieval modes use [Pyserini](https://github.com/castorini/pyserini), which requires **Java 11+**.
Dense-only retrieval (`eval_*_dense.sh`) does not require Java.

**Note:** All scripts should be run from the repository root directory.

## Authors

- @anetey-abbey
- @pascalmathas
- @ales1708
- @RickHaakman
