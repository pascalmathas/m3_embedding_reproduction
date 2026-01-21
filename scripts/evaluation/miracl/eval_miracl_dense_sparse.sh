#!/bin/bash
#===============================================================================
# MIRACL Evaluation - Dense+Sparse Hybrid Retrieval Mode
#===============================================================================
# Hybrid retrieval combining dense and sparse methods:
#   1. Run dense retrieval -> top-k candidates
#   2. Run sparse retrieval -> top-k candidates
#   3. Union of candidates, combine scores
#
# From M3 paper: "For the hybrid retrieval of dense method and sparse method
# (denoted as Dense+Sparse), we set w1=1, w2=0.3 and w3=0 to re-rank the union
# set of top-1000 candidates from Dense and top-1000 candidates from Sparse."
#
# Formula: s_rank = w1 * s_dense + w2 * s_sparse
# Default weights: dense=1.0, sparse=0.3
#
# Requirements:
#   - Java (module load Java/17 or similar)
#   - Pyserini (pip install pyserini)
#===============================================================================

# Use HUGGINGFACE_HUB_CACHE if set (from job files), otherwise fall back to HF_HUB_CACHE or default
if [ -n "$HUGGINGFACE_HUB_CACHE" ]; then
    export HF_HUB_CACHE="$HUGGINGFACE_HUB_CACHE"
elif [ -z "$HF_HUB_CACHE" ]; then
    export HF_HUB_CACHE="$HOME/.cache/huggingface/hub"
fi

# Check Java is available (required for Pyserini)
if ! command -v java &> /dev/null; then
    echo "⚠ Warning: Java not found. Pyserini requires Java."
    echo "  Try: module load Java/17"
fi

dataset_names="bn sw te"

# Hybrid weights (paper: w1=1, w2=0.3, w3=0)
DENSE_WEIGHT=1.0
SPARSE_WEIGHT=0.3

# Use scratch storage for corpus embeddings if available
if [ -n "$SCRATCH_CORPUS_EMBD_DIR" ]; then
    CORPUS_EMBD_DIR="$SCRATCH_CORPUS_EMBD_DIR/miracl/dense_sparse"
else
    CORPUS_EMBD_DIR="/scratch-shared/$USER/miracl/corpus_embd/dense_sparse"
fi
mkdir -p $CORPUS_EMBD_DIR

eval_args="\
    --eval_name miracl \
    --dataset_dir ./miracl/data \
    --dataset_names $dataset_names \
    --splits dev \
    --corpus_embd_save_dir $CORPUS_EMBD_DIR \
    --output_dir ./miracl/search_results/dense_sparse \
    --search_top_k 1000 --rerank_top_k 100 \
    --cache_path $HF_HUB_CACHE \
    --overwrite False \
    --k_values 10 100 \
    --eval_output_method markdown \
    --eval_output_path ./miracl/eval_results_dense_sparse.md \
    --eval_metrics ndcg_at_10 recall_at_100 \
    --retrieval_mode dense+sparse \
    --dense_weight $DENSE_WEIGHT \
    --sparse_weight $SPARSE_WEIGHT \
"

model_args="\
    --embedder_name_or_path BAAI/bge-m3 \
    --devices cuda:0 \
    --cache_dir $HF_HUB_CACHE \
    --reranker_max_length 1024 \
    --use_bf16 \
"
    # --reranker_name_or_path BAAI/bge-reranker-v2-m3 \


echo "============================================================"
echo "MIRACL Evaluation - Dense+Sparse Hybrid Retrieval"
echo "============================================================"
echo "Languages: $dataset_names"
echo "Mode: dense+sparse"
echo "Weights: dense=$DENSE_WEIGHT, sparse=$SPARSE_WEIGHT"
echo "Formula: score = ${DENSE_WEIGHT}*dense + ${SPARSE_WEIGHT}*sparse"
echo ""

cmd="python -m FlagEmbedding.evaluation.miracl \
    $eval_args \
    $model_args \
"

echo "Command:"
echo $cmd
echo ""
eval $cmd

