# Use HUGGINGFACE_HUB_CACHE if set (from job files), otherwise fall back to HF_HUB_CACHE or default
if [ -n "$HUGGINGFACE_HUB_CACHE" ]; then
    export HF_HUB_CACHE="$HUGGINGFACE_HUB_CACHE"
elif [ -z "$HF_HUB_CACHE" ]; then
    export HF_HUB_CACHE="$HOME/.cache/huggingface/hub"
fi

dataset_names="bn" # the languages

# Use scratch storage for corpus embeddings if available
if [ -n "$SCRATCH_CORPUS_EMBD_DIR" ]; then
    CORPUS_EMBD_DIR="$SCRATCH_CORPUS_EMBD_DIR/miracl"
else
    CORPUS_EMBD_DIR="/scratch-shared/$USER/miracl/corpus_embd"
fi
mkdir -p $CORPUS_EMBD_DIR

eval_args="\
    --eval_name miracl \
    --dataset_dir ./miracl/data \
    --dataset_names $dataset_names \
    --splits dev \
    --corpus_embd_save_dir $CORPUS_EMBD_DIR \
    --output_dir ./miracl/search_results \
    --search_top_k 1000 --rerank_top_k 100 \
    --cache_path $HF_HUB_CACHE \
    --overwrite True \
    --k_values 10 100 \
    --eval_output_method markdown \
    --eval_output_path ./miracl/miracl_eval_results.md \
    --eval_metrics ndcg_at_10 recall_at_100 \
"

model_args="\
    --embedder_name_or_path BAAI/bge-m3 \
    --reranker_name_or_path BAAI/bge-reranker-v2-m3 \
    --devices cuda:0 \
    --cache_dir $HF_HUB_CACHE \
    --reranker_max_length 1024 \
    --use_bf16 \
"

cmd="python -m FlagEmbedding.evaluation.miracl \
    $eval_args \
    $model_args \
"

echo $cmd
eval $cmd
