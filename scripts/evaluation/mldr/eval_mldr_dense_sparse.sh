#!/bin/bash
#===============================================================================
# MLDR Evaluation - Dense + Sparse Hybrid Retrieval
#===============================================================================
# Hybrid retrieval combining dense and sparse (no ColBERT):
#   1. Dense retrieval to get top-k candidates
#   2. Compute dense and sparse scores via compute_score()
#   3. Combine with weights
#
# Formula: s_rank = w1 * s_dense + w2 * s_sparse
# Default weights: dense=0.4, sparse=0.3
#===============================================================================

# Use HUGGINGFACE_HUB_CACHE if set (from job files), otherwise fall back to HF_HUB_CACHE or default
if [ -n "$HUGGINGFACE_HUB_CACHE" ]; then
    export HF_HUB_CACHE="$HUGGINGFACE_HUB_CACHE"
elif [ -z "$HF_HUB_CACHE" ]; then
    export HF_HUB_CACHE="$HOME/.cache/huggingface/hub"
fi

dataset_names="ar es ko"

# Hybrid weights
DENSE_WEIGHT=0.4
SPARSE_WEIGHT=0.3

# Number of dense candidates to rerank
RERANK_TOP_K=200

# Use scratch storage for corpus embeddings if available
if [ -n "$SCRATCH_CORPUS_EMBD_DIR" ]; then
    CORPUS_EMBD_DIR="$SCRATCH_CORPUS_EMBD_DIR/mldr/dense_sparse"
else
    CORPUS_EMBD_DIR="/scratch-shared/$USER/mldr/corpus_embd/dense_sparse"
fi
mkdir -p $CORPUS_EMBD_DIR

eval_args="\
    --eval_name mldr \
    --dataset_dir ./mldr/data \
    --dataset_names $dataset_names \
    --splits test \
    --corpus_embd_save_dir $CORPUS_EMBD_DIR \
    --output_dir ./mldr/search_results/dense_sparse \
    --search_top_k 1000 --rerank_top_k $RERANK_TOP_K \
    --cache_path $HF_HUB_CACHE \
    --overwrite False \
    --k_values 10 100 \
    --eval_output_method markdown \
    --eval_output_path ./mldr/eval_results_dense_sparse.md \
    --eval_metrics ndcg_at_10 \
    --retrieval_mode dense+sparse \
    --dense_weight $DENSE_WEIGHT \
    --sparse_weight $SPARSE_WEIGHT \
"

model_args="\
    --embedder_name_or_path BAAI/bge-m3 \
    --devices cuda:0 \
    --cache_dir $HF_HUB_CACHE \
    --embedder_passage_max_length 8192 \
    --use_bf16 \
"

echo "============================================================"
echo "MLDR Evaluation - Dense + Sparse Hybrid Retrieval"
echo "============================================================"
echo "Languages: $dataset_names"
echo "Mode: dense+sparse"
echo "Weights: dense=$DENSE_WEIGHT, sparse=$SPARSE_WEIGHT"
echo "Rerank top-k: $RERANK_TOP_K candidates"
echo "Formula: score = ${DENSE_WEIGHT}*dense + ${SPARSE_WEIGHT}*sparse"
echo ""

cmd="python -m FlagEmbedding.evaluation.mldr \
    $eval_args \
    $model_args \
"

echo "Command:"
echo $cmd
echo ""
eval $cmd

