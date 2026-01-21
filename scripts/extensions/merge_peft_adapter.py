import argparse
import os
import shutil
import torch
from transformers import AutoModel, AutoTokenizer
from peft import PeftModel


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", type=str, required=True, help="The name or path of the base model.")
    parser.add_argument("--peft_model", type=str, required=True, help="The path to the PEFT adapter.")
    parser.add_argument(
        "--output_dir", type=str, default="./merged_model", help="The directory to save the merged model."
    )
    return parser.parse_args()


def copy_additional_layers(peft_model_path, output_dir):
    additional_files = ["colbert_linear.pt", "sparse_linear.pt"]

    for filename in additional_files:
        source_path = os.path.join(peft_model_path, filename)
        if os.path.exists(source_path):
            dest_path = os.path.join(output_dir, filename)
            print(f"Copying {filename} to {output_dir}")
            shutil.copy2(source_path, dest_path)
        else:
            print(f"{filename} not found in {peft_model_path}, skipping.")


def main():
    args = get_args()

    print(f"Loading base model: {args.base_model}")
    base_model = AutoModel.from_pretrained(
        args.base_model,
        return_dict=True,
        torch_dtype=torch.float16,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)

    print(f"Loading PEFT adapter from: {args.peft_model}")
    model = PeftModel.from_pretrained(base_model, args.peft_model)

    print("Merging base model and adapter...")
    merged_model = model.merge_and_unload()

    print(f"Saving merged model and tokenizer to {args.output_dir}")
    merged_model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    copy_additional_layers(args.peft_model, args.output_dir)

    print("Merged model saved locally.")


if __name__ == "__main__":
    main()
