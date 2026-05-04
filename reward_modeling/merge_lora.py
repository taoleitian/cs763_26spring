import torch
import os
import argparse
os.environ["CUDA_VISIBLE_DEVICES"] = "7"
from peft import PeftModel, PeftConfig
from transformers import AutoModelForSequenceClassification, AutoTokenizer

def merge_lora(base_model_path, lora_path, output_path):
    # Load base model and tokenizer
    print(f"Loading base model from {base_model_path}...")
    model = AutoModelForSequenceClassification.from_pretrained(
        base_model_path,
        torch_dtype=torch.float16,
        device_map="auto",
        num_labels=1,
    )
    tokenizer = AutoTokenizer.from_pretrained(base_model_path)

    # Load LoRA weights
    print(f"Loading LoRA weights from {lora_path}...")
    model = PeftModel.from_pretrained(model, lora_path)

    # Merge weights
    print("Merging LoRA weights with base model...")
    model = model.merge_and_unload()

    # Save merged model
    print(f"Saving merged model to {output_path}...")
    model.save_pretrained(output_path)
    tokenizer.save_pretrained(output_path)
    print("Done!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Merge LoRA weights with base model')
    parser.add_argument('--base_model_path', type=str, required=True, help='Path to the base model')
    parser.add_argument('--lora_path', type=str, required=True, help='Path to the LoRA weights')
    parser.add_argument('--output_path', type=str, required=True, help='Path to save the merged model')
    
    args = parser.parse_args()
    merge_lora(args.base_model_path, args.lora_path, args.output_path) 