#!/usr/bin/env python

import argparse
import os
import subprocess


def main():
    parser = argparse.ArgumentParser(
        description="Train mBERT with M3-Embedding framework",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument("--experiment_name", type=str, required=True,
                        help="Name for this experiment (used for output dir)")
    parser.add_argument("--output_dir", type=str, default="./outputs",
                        help="Base output directory (experiment_name will be appended)")
    parser.add_argument("--train_data", type=str, default="./data/bge_m3_training_data",
                        help="Path to training data")
    parser.add_argument("--knowledge_distillation", action="store_true",
                        help="Use external teacher distillation")
    parser.add_argument("--use_self_distill", action="store_true",
                        help="Use self-distillation")
    parser.add_argument("--loss_function", type=str, default="distill",
                        choices=["distill", "margin_mse"],
                        help="Distillation loss function")
    parser.add_argument("--teacher_temperature", type=float, default=1.0,
                        help="Temperature for teacher softmax")
    parser.add_argument("--temperature", type=float, default=0.02,
                        help="Temperature for student softmax")
    parser.add_argument("--use_adaptive_temperature", action="store_true",
                        help="Use adaptive temperature scaling")
    parser.add_argument("--adaptive_temp_min", type=float, default=3.0,
                        help="Minimum adaptive temperature")
    parser.add_argument("--adaptive_temp_max", type=float, default=12.0,
                        help="Maximum adaptive temperature")
    parser.add_argument("--max_steps", type=int, default=500)
    parser.add_argument("--learning_rate", type=float, default=5e-5)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=35)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    output_dir = f"{args.output_dir}/{args.experiment_name}"

    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    cmd = [
        "torchrun",
        "--nproc_per_node=1",
        "--nnodes=1",
        "--module", "BGE_M3.run",
        "--model_name_or_path", "bert-base-multilingual-cased",
        "--use_lora", "true",
        "--lora_r", "32",
        "--lora_alpha", "64",
        "--lora_dropout", "0.05",
        "--unified_finetuning", "true",
        "--colbert_dim", "768",
        "--train_data", args.train_data,
        "--output_dir", output_dir,
        "--query_max_len", "32",
        "--passage_max_len", "128",
        "--same_task_within_batch", "true",
        "--dataloader_num_workers", "2",
        "--per_device_train_batch_size", str(args.batch_size),
        "--gradient_accumulation_steps", str(args.gradient_accumulation_steps),
        "--max_steps", str(args.max_steps),
        "--warmup_steps", "50",
        "--learning_rate", str(args.learning_rate),
        "--lr_scheduler_type", "cosine",
        "--weight_decay", "0.01",
        "--knowledge_distillation", str(args.knowledge_distillation).lower(),
        "--use_self_distill", str(args.use_self_distill).lower(),
        "--loss_function", args.loss_function,
        "--teacher_temperature", str(args.teacher_temperature),
        "--temperature", str(args.temperature),
        "--save_steps", "50",
        "--logging_steps", "20",
        "--overwrite_output_dir",
        "--bf16",
        "--seed", str(args.seed),
        "--use_deterministic", "true",
    ]

    if args.use_adaptive_temperature:
        cmd.extend([
            "--use_adaptive_temperature",
            "--adaptive_temp_min", str(args.adaptive_temp_min),
            "--adaptive_temp_max", str(args.adaptive_temp_max),
        ])

    print(f"Starting experiment: {args.experiment_name}")
    print(f"Output: {output_dir}")
    print(f"Command: {' '.join(cmd)}")

    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
