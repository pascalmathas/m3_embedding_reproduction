#!/usr/bin/env python

import argparse
import subprocess


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate model on NanoBEIR multilingual benchmark",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument("--model_path", type=str, required=True,
                        help="Path to the model to evaluate")
    parser.add_argument("--data_dir", type=str, default="./data/nanobeir",
                        help="Directory containing NanoBEIR data")
    parser.add_argument("--output_dir", type=str, default="./results/nanobeir",
                        help="Directory for search results and embeddings")

    args = parser.parse_args()

    dataset_names = [
        "NanoQuoraRetrieval_ar",
        "NanoQuoraRetrieval_de",
        "NanoQuoraRetrieval_en",
        "NanoQuoraRetrieval_es",
        "NanoQuoraRetrieval_fr",
        "NanoQuoraRetrieval_it",
        "NanoQuoraRetrieval_no",
        "NanoQuoraRetrieval_pt",
        "NanoQuoraRetrieval_sv",
    ]

    cmd = [
        "python", "-m", "FlagEmbedding.evaluation.nanobeir",
        "--eval_name", "nanobeir",
        "--dataset_dir", args.data_dir,
        "--dataset_names", *dataset_names,
        "--splits", "test",
        "--corpus_embd_save_dir", f"{args.output_dir}/corpus_embeddings",
        "--output_dir", f"{args.output_dir}/search_results",
        "--search_top_k", "1000",
        "--rerank_top_k", "100",
        "--overwrite", "False",
        "--k_values", "10", "100",
        "--eval_output_method", "markdown",
        "--eval_output_path", f"{args.output_dir}/nanobeir_eval_results.md",
        "--eval_metrics", "ndcg_at_10", "recall_at_100",
        "--embedder_name_or_path", args.model_path,
        "--embedder_model_class", "encoder-only-m3",
        "--devices", "cuda:0",
    ]

    print(f"Evaluating model: {args.model_path}")
    print(f"Output directory: {args.output_dir}")
    print(f"Command: {' '.join(cmd)}")

    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
