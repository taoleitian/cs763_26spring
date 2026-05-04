import os
#os.environ['CUDA_VISIBLE_DEVICES']="5,6,7,4"
os.environ['HF_HOME'] = "/nobackup2/taoleitian/HF"
import json
import argparse
from datasets import load_dataset
from torch.utils.data import DataLoader
from vllm import LLM, SamplingParams
from huggingface_hub import login
from tqdm import tqdm


def collator(data):
    return {key: [d[key] for d in data] for key in data[0]}

def clean(text, sep="###"):
    result = text.split(sep)[0]
    return result if len(result) > 0 else " "

def _clean_text(stext):
    if not stext:
        return stext
    stext = clean(stext,"###")
    stext = clean(stext,";")
    stext = clean(stext,"\n\nHuman:")
    stext = clean(stext,"\n")
    return stext

def build_dataset(query_dataset):
    ds = load_dataset(query_dataset, split="test")
    return ds

def main(model_path, save_path, test_path, number, temp, max_tokens, seed, n_samples):

    #dataset = load_dataset("json", data_files='/u/l/e/leitiantao/private/LMFlow/wss/dpo_eval/data/dpo/reference/gt_gt_opt_1.3b.jsonl')['train']
    #dataset = load_dataset("json", data_files='/u/l/e/leitiantao/private/LMFlow/wss/dpo_eval/data/dpo/reference/rm_w2s_w2s_opt_1.3b.jsonl')['train']
    
    dataset = load_dataset("json", data_files=test_path)['train']
    #dataset = load_dataset("json", data_files='/u/l/e/leitiantao/private/bird/wss_hh/results/data/test/gt_vs_llama70b.jsonl')['train']
    #dataset = load_dataset('allenai/preference-test-sets')['shp']
    if number != 0:
        #dataset = dataset.select(range(2000, 2000 + number))
        dataset = dataset.select(range(number))
    sampling_params = SamplingParams(n=n_samples, temperature=temp, max_tokens=max_tokens, seed=seed)
    llm = LLM(model=model_path, dtype="bfloat16", trust_remote_code=True, tensor_parallel_size=1)
    data_loader = DataLoader(dataset, batch_size=2000, shuffle=False, collate_fn=collator)
    #os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, 'w') as file:
        total_samples = 0
        for epoch, batch in enumerate(data_loader):
            prompts = batch["prompt"]
            total_samples += len(prompts)
            print(f"Processing batch {epoch+1}, Total samples: {total_samples}")
            
            outputs = llm.generate(prompts, sampling_params)
            for prompt, output in tqdm(zip(prompts, outputs), total=len(prompts), desc=f"Processing samples in batch {epoch+1}"):
                generated_text = [_clean_text(i.text) for i in output.outputs]
                review_result_pair = {
                    "prompt": prompt, 
                    "answers": generated_text,
                    }
                json_string = json.dumps(review_result_pair)
                file.write(json_string + '\n')
            print(f"Completed batch {epoch+1}, processed {len(prompts)} samples with {sampling_params.n} generations each")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate text with LLM.")
    #parser.add_argument("--model_path", type=str, default='meta-llama/Meta-Llama-3-8B', help="Path to the LLM model.")
    parser.add_argument("--model_path", type=str, default='Qwen/Qwen2.5-7B', help="Path to the LLM model.")
    parser.add_argument("--save_path", type=str, default='/u/l/e/leitiantao/public/npos/test_file/qwen_base.jsonl', help="Path to save the generated text.")
    parser.add_argument("--test_path", type=str, default='/u/l/e/leitiantao/public/npos/dataset_process/ds_path/hh_rlhf/100k/test_2k.jsonl', help="Path to save the generated text.")
    parser.add_argument("--number", type=int, default=0, help="Path to save the generated text.")
    parser.add_argument("--temp", type=int, default=1.0, help="Path to save the generated text.")
    parser.add_argument("--max_tokens", type=int, default=64, help="Path to save the generated text.")
    parser.add_argument("--seed", type=int, default=22, help="Path to save the generated text.")
    parser.add_argument("--n_samples", type=int, default=16, help="Number of samples to generate for each prompt.")
    args = parser.parse_args()
    main(args.model_path, args.save_path, args.test_path, args.number, args.temp, args.max_tokens, args.seed, args.n_samples)
