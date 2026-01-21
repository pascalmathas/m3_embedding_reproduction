#!/bin/bash
#===============================================================================
# MIRACL Evaluation - Dense Retrieval Mode
#===============================================================================
# Dense retrieval using FAISS + embeddings
#===============================================================================

# Use HUGGINGFACE_HUB_CACHE if set (from job files), otherwise fall back to HF_HUB_CACHE or default
if [ -n "$HUGGINGFACE_HUB_CACHE" ]; then
    export HF_HUB_CACHE="$HUGGINGFACE_HUB_CACHE"
elif [ -z "$HF_HUB_CACHE" ]; then
    export HF_HUB_CACHE="$HOME/.cache/huggingface/hub"
fi

dataset_names="bn sw te"

# Use scratch storage for corpus embeddings if available
if [ -n "$SCRATCH_CORPUS_EMBD_DIR" ]; then
    CORPUS_EMBD_DIR="$SCRATCH_CORPUS_EMBD_DIR/miracl/dense"
else
    CORPUS_EMBD_DIR="/scratch-shared/$USER/miracl/corpus_embd/dense"
fi
mkdir -p $CORPUS_EMBD_DIR

eval_args="\
    --eval_name miracl \
    --dataset_dir ./miracl/data \
    --dataset_names $dataset_names \
    --splits dev \
    --corpus_embd_save_dir $CORPUS_EMBD_DIR \
    --output_dir ./miracl/search_results/dense \
    --search_top_k 1000 --rerank_top_k 100 \
    --cache_path $HF_HUB_CACHE \
    --overwrite False \
    --k_values 10 100 \
    --eval_output_method markdown \
    --eval_output_path ./miracl/eval_results_dense.md \
    --eval_metrics ndcg_at_10 recall_at_100 \
    --retrieval_mode dense \
"

model_args="\
    --embedder_name_or_path BAAI/bge-m3 \
    --devices cuda:0 \
    --cache_dir $HF_HUB_CACHE \
    --reranker_max_length 1024 \
    --use_bf16 \
"


echo "============================================================"
echo "MIRACL Evaluation - Dense Retrieval"
echo "============================================================"
echo "Languages: $dataset_names"
echo "Mode: dense"
echo ""

cmd="python -m FlagEmbedding.evaluation.miracl \
    $eval_args \
    $model_args \
"

echo "Command:"
echo $cmd
echo ""
eval $cmd

