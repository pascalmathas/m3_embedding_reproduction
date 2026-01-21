#!/usr/bin/env python

import os
import json
import torch
import argparse
from tqdm import tqdm
from FlagEmbedding import LightWeightFlagLLMReranker

MODEL_NAME = "BAAI/bge-reranker-v2.5-gemma2-lightweight"


def main():
    parser = argparse.ArgumentParser(
        description="Generate teacher scores using bge-reranker-v2.5-gemma-lightweight",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument("--input_file", type=str, required=True,
                        help="Path to input JSONL file with query/pos/neg data")
    parser.add_argument("--output_file", type=str, required=True,
                        help="Path to output JSONL file with added scores")

    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("WARNING: CUDA not detected.")
    else:
        print(f"Running on GPU: {torch.cuda.get_device_name(0)}")

    print(f"Loading Teacher Model: {MODEL_NAME}...")
    reranker = LightWeightFlagLLMReranker(MODEL_NAME, use_fp16=False, use_bf16=True)

    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)

    print(f"Processing: {args.input_file} -> {args.output_file}")

    with open(args.input_file, "r", encoding="utf-8") as f_in, \
         open(args.output_file, "w", encoding="utf-8") as f_out:

        for line in tqdm(f_in, desc="Processing"):
            if not line.strip():
                continue

            data = json.loads(line)
            query = data["query"]
            pos_docs = data["pos"]
            neg_docs = data["neg"]

            all_pairs = []
            for p in pos_docs:
                all_pairs.append([query, p])
            for n in neg_docs:
                all_pairs.append([query, n])

            if not all_pairs:
                data["pos_scores"] = []
                data["neg_scores"] = []
                f_out.write(json.dumps(data, ensure_ascii=False) + "\n")
                f_out.flush()
                continue

            scores = reranker.compute_score(
                all_pairs,
                batch_size=8,
                max_length=8192,
                compress_ratio=2,
                compress_layers=[8, 16],
                cutoff_layers=[20],
                normalize=False
            )

            if isinstance(scores, float):
                scores = [scores]

            num_pos = len(pos_docs)
            data["pos_scores"] = scores[:num_pos]
            data["neg_scores"] = scores[num_pos:]

            f_out.write(json.dumps(data, ensure_ascii=False) + "\n")
            f_out.flush()

    print(f"Done! Saved to: {args.output_file}")


if __name__ == "__main__":
    main()
