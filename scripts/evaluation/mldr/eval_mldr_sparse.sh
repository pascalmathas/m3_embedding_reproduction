#!/bin/bash
#===============================================================================
# MLDR Evaluation - Sparse Retrieval Only
#===============================================================================
# Uses sparse (lexical) embeddings from M3 for retrieval
#===============================================================================

# Use HUGGINGFACE_HUB_CACHE if set (from job files), otherwise fall back to HF_HUB_CACHE or default
if [ -n "$HUGGINGFACE_HUB_CACHE" ]; then
    export HF_HUB_CACHE="$HUGGINGFACE_HUB_CACHE"
elif [ -z "$HF_HUB_CACHE" ]; then
    export HF_HUB_CACHE="$HOME/.cache/huggingface/hub"
fi

dataset_names="ar es ko"

# Use scratch storage for corpus embeddings if available
if [ -n "$SCRATCH_CORPUS_EMBD_DIR" ]; then
    CORPUS_EMBD_DIR="$SCRATCH_CORPUS_EMBD_DIR/mldr/sparse"
else
    CORPUS_EMBD_DIR="/scratch-shared/$USER/mldr/corpus_embd/sparse"
fi
mkdir -p $CORPUS_EMBD_DIR

eval_args="\
    --eval_name mldr \
    --dataset_dir ./mldr/data \
    --dataset_names $dataset_names \
    --splits test \
    --corpus_embd_save_dir $CORPUS_EMBD_DIR \
    --output_dir ./mldr/search_results/sparse \
    --search_top_k 1000 \
    --cache_path $HF_HUB_CACHE \
    --overwrite False \
    --k_values 10 100 \
    --eval_output_method markdown \
    --eval_output_path ./mldr/eval_results_sparse.md \
    --eval_metrics ndcg_at_10 \
    --retrieval_mode sparse \
"

model_args="\
    --embedder_name_or_path BAAI/bge-m3 \
    --devices cuda:0 \
    --cache_dir $HF_HUB_CACHE \
    --embedder_passage_max_length 8192 \
    --use_bf16 \
"

echo "============================================================"
echo "MLDR Evaluation - Sparse Retrieval"
echo "============================================================"
echo "Languages: $dataset_names"
echo "Mode: sparse"
echo ""

cmd="python -m FlagEmbedding.evaluation.mldr \
    $eval_args \
    $model_args \
"

echo "Command:"
echo $cmd
echo ""
eval $cmd

