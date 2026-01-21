#!/bin/bash
#===============================================================================
# MIRACL Evaluation - ColBERT Retrieval Mode
#===============================================================================
# Two-stage ColBERT retrieval:
#   Stage 1: Dense retrieval to get top-k candidates
#   Stage 2: ColBERT late-interaction reranking
#
# From M3 paper: "For the multi-vector method considering its heavy cost,
# we use it as reranker to re-rank the top-200 candidates from dense method."
#
# ColBERT scoring: s_mul = (1/N) * sum_i max_j E_q[i] · E_p^T[j]
#===============================================================================

# Use HUGGINGFACE_HUB_CACHE if set (from job files), otherwise fall back to HF_HUB_CACHE or default
if [ -n "$HUGGINGFACE_HUB_CACHE" ]; then
    export HF_HUB_CACHE="$HUGGINGFACE_HUB_CACHE"
elif [ -z "$HF_HUB_CACHE" ]; then
    export HF_HUB_CACHE="$HOME/.cache/huggingface/hub"
fi

dataset_names="bn sw te"

# ColBERT-specific settings
# rerank_top_k: Number of dense candidates to rerank with ColBERT (paper recommends 200)
RERANK_TOP_K=200

# Use scratch storage for corpus embeddings if available
if [ -n "$SCRATCH_CORPUS_EMBD_DIR" ]; then
    CORPUS_EMBD_DIR="$SCRATCH_CORPUS_EMBD_DIR/miracl/colbert"
else
    CORPUS_EMBD_DIR="/scratch-shared/$USER/miracl/corpus_embd/colbert"
fi
mkdir -p $CORPUS_EMBD_DIR

eval_args="\
    --eval_name miracl \
    --dataset_dir ./miracl/data \
    --dataset_names $dataset_names \
    --splits dev \
    --corpus_embd_save_dir $CORPUS_EMBD_DIR \
    --output_dir ./miracl/search_results/colbert \
    --search_top_k 1000 --rerank_top_k $RERANK_TOP_K \
    --cache_path $HF_HUB_CACHE \
    --overwrite False \
    --k_values 10 100 \
    --eval_output_method markdown \
    --eval_output_path ./miracl/eval_results_colbert.md \
    --eval_metrics ndcg_at_10 recall_at_100 \
    --retrieval_mode colbert \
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
echo "MIRACL Evaluation - ColBERT Retrieval"
echo "============================================================"
echo "Languages: $dataset_names"
echo "Mode: colbert"
echo "Rerank top-k: $RERANK_TOP_K candidates"
echo ""

cmd="python -m FlagEmbedding.evaluation.miracl \
    $eval_args \
    $model_args \
"

echo "Command:"
echo $cmd
echo ""
eval $cmd

