#!/bin/bash
#===============================================================================
# MKQA Evaluation - All Hybrid Retrieval Mode
#===============================================================================
# Full hybrid retrieval combining dense, sparse, and ColBERT:
#   1. Dense retrieval to get top-k candidates
#   2. Compute all three scores via compute_score()
#   3. Combine with weights
#
# From M3 paper: "For the hybrid retrieval of all three methods (denoted as All),
# we set w1=1, w2=0.3 and w3=1 to re-rank the top-200 candidates from Dense."
#
# Formula: s_rank = w1 * s_dense + w2 * s_sparse + w3 * s_colbert
# Default weights: dense=1.0, sparse=0.3, colbert=1.0
#===============================================================================

# Use HUGGINGFACE_HUB_CACHE if set (from job files), otherwise fall back to HF_HUB_CACHE or default
if [ -n "$HUGGINGFACE_HUB_CACHE" ]; then
    export HF_HUB_CACHE="$HUGGINGFACE_HUB_CACHE"
elif [ -z "$HF_HUB_CACHE" ]; then
    export HF_HUB_CACHE="$HOME/.cache/huggingface/hub"
fi

dataset_names="en zh_cn"

# Use scratch storage for corpus embeddings if available
if [ -n "$SCRATCH_CORPUS_EMBD_DIR" ]; then
    CORPUS_EMBD_DIR="$SCRATCH_CORPUS_EMBD_DIR/mkqa/all"
else
    CORPUS_EMBD_DIR="/scratch-shared/$USER/mkqa/corpus_embd/all"
fi
mkdir -p $CORPUS_EMBD_DIR

# Hybrid weights (paper: w1=1, w2=0.3, w3=1)
DENSE_WEIGHT=1.0
SPARSE_WEIGHT=0.3
COLBERT_WEIGHT=1.0

# Number of dense candidates to rerank with all three methods (paper: 200)
RERANK_TOP_K=200

eval_args="\
    --eval_name mkqa \
    --dataset_dir ./mkqa/data \
    --dataset_names $dataset_names \
    --splits test \
    --corpus_embd_save_dir $CORPUS_EMBD_DIR \
    --output_dir ./mkqa/search_results/all \
    --search_top_k 1000 --rerank_top_k $RERANK_TOP_K \
    --cache_path $HF_HUB_CACHE \
    --overwrite False \
    --k_values 20 \
    --eval_output_method markdown \
    --eval_output_path ./mkqa/eval_results_all.md \
    --eval_metrics qa_recall_at_20 \
    --retrieval_mode all \
    --dense_weight $DENSE_WEIGHT \
    --sparse_weight $SPARSE_WEIGHT \
    --colbert_weight $COLBERT_WEIGHT \
"

model_args="\
    --embedder_name_or_path BAAI/bge-m3 \
    --devices cuda:0 \
    --cache_dir $HF_HUB_CACHE \
    --use_bf16 \
"

echo "============================================================"
echo "MKQA Evaluation - All Hybrid Retrieval"
echo "============================================================"
echo "Languages: $dataset_names"
echo "Mode: all (dense + sparse + colbert)"
echo "Weights: dense=$DENSE_WEIGHT, sparse=$SPARSE_WEIGHT, colbert=$COLBERT_WEIGHT"
echo "Rerank top-k: $RERANK_TOP_K candidates"
echo "Formula: score = ${DENSE_WEIGHT}*dense + ${SPARSE_WEIGHT}*sparse + ${COLBERT_WEIGHT}*colbert"
echo ""

cmd="python -m FlagEmbedding.evaluation.mkqa \
    $eval_args \
    $model_args \
"

echo "Command:"
echo $cmd
echo ""
eval $cmd

