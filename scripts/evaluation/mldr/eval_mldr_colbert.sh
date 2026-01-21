#!/bin/bash
#===============================================================================
# MLDR Evaluation - ColBERT Retrieval Only
#===============================================================================
# Uses ColBERT (multi-vector) embeddings from M3 for retrieval
#===============================================================================

# Use HUGGINGFACE_HUB_CACHE if set (from job files), otherwise fall back to HF_HUB_CACHE or default
if [ -n "$HUGGINGFACE_HUB_CACHE" ]; then
    export HF_HUB_CACHE="$HUGGINGFACE_HUB_CACHE"
elif [ -z "$HF_HUB_CACHE" ]; then
    export HF_HUB_CACHE="$HOME/.cache/huggingface/hub"
fi

dataset_names="ar es ko"

# Rerank top-k: 200 candidates (following M3 paper)
RERANK_TOP_K=200

# Use scratch storage for corpus embeddings if available
if [ -n "$SCRATCH_CORPUS_EMBD_DIR" ]; then
    CORPUS_EMBD_DIR="$SCRATCH_CORPUS_EMBD_DIR/mldr/colbert"
else
    CORPUS_EMBD_DIR="/scratch-shared/$USER/mldr/corpus_embd/colbert"
fi
mkdir -p $CORPUS_EMBD_DIR

eval_args="\
    --eval_name mldr \
    --dataset_dir ./mldr/data \
    --dataset_names $dataset_names \
    --splits test \
    --corpus_embd_save_dir $CORPUS_EMBD_DIR \
    --output_dir ./mldr/search_results/colbert \
    --search_top_k 1000 --rerank_top_k $RERANK_TOP_K \
    --cache_path $HF_HUB_CACHE \
    --overwrite False \
    --k_values 10 100 \
    --eval_output_method markdown \
    --eval_output_path ./mldr/eval_results_colbert.md \
    --eval_metrics ndcg_at_10 \
    --retrieval_mode colbert \
"

model_args="\
    --embedder_name_or_path BAAI/bge-m3 \
    --devices cuda:0 \
    --cache_dir $HF_HUB_CACHE \
    --embedder_passage_max_length 8192 \
    --embedder_batch_size 4 \
    --use_bf16 \
"

echo "============================================================"
echo "MLDR Evaluation - ColBERT Retrieval"
echo "============================================================"
echo "Languages: $dataset_names"
echo "Mode: colbert (two-stage: dense -> colbert rerank)"
echo "Passage max length: 8192 (full long document support)"
echo "Rerank top-k: $RERANK_TOP_K candidates"
echo "Batch size: 4 (encoding), 1 (scoring - for memory safety)"
echo ""

cmd="python -m FlagEmbedding.evaluation.mldr \
    $eval_args \
    $model_args \
"

echo "Command:"
echo $cmd
echo ""
eval $cmd

