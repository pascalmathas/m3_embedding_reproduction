#!/bin/bash
#===============================================================================
# MKQA Evaluation - Dense Retrieval Only
#===============================================================================
# Uses only dense embeddings for retrieval
#===============================================================================

# Use HUGGINGFACE_HUB_CACHE if set (from job files), otherwise fall back to HF_HUB_CACHE or default
if [ -n "$HUGGINGFACE_HUB_CACHE" ]; then
    export HF_HUB_CACHE="$HUGGINGFACE_HUB_CACHE"
elif [ -z "$HF_HUB_CACHE" ]; then
    export HF_HUB_CACHE="$HOME/.cache/huggingface/hub"
fi

# Available languages: en ar fi ja ko ru es sv he th da de fr it nl pl pt hu vi ms km no tr zh_cn zh_hk zh_tw
dataset_names="en zh_cn ja"

# Use scratch storage for corpus embeddings if available
if [ -n "$SCRATCH_CORPUS_EMBD_DIR" ]; then
    CORPUS_EMBD_DIR="$SCRATCH_CORPUS_EMBD_DIR/mkqa/dense"
else
    CORPUS_EMBD_DIR="/scratch-shared/$USER/mkqa/corpus_embd/dense"
fi
mkdir -p $CORPUS_EMBD_DIR

eval_args="\
    --eval_name mkqa \
    --dataset_dir ./mkqa/data \
    --dataset_names $dataset_names \
    --splits test \
    --corpus_embd_save_dir $CORPUS_EMBD_DIR \
    --output_dir ./mkqa/search_results/dense \
    --search_top_k 1000 \
    --cache_path $HF_HUB_CACHE \
    --overwrite False \
    --k_values 20 \
    --eval_output_method markdown \
    --eval_output_path ./mkqa/eval_results_dense.md \
    --eval_metrics qa_recall_at_20 \
    --retrieval_mode dense \
"

model_args="\
    --embedder_name_or_path BAAI/bge-m3 \
    --devices cuda:0 \
    --cache_dir $HF_HUB_CACHE \
    --use_bf16 \
"

echo "============================================================"
echo "MKQA Evaluation - Dense Retrieval"
echo "============================================================"
echo "Languages: $dataset_names"
echo "Mode: dense"
echo ""

cmd="python -m FlagEmbedding.evaluation.mkqa \
    $eval_args \
    $model_args \
"

echo "Command:"
echo $cmd
echo ""
eval $cmd

