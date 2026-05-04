import os
import json
import argparse
import subprocess
import threading
from sklearn.model_selection import train_test_split

def read_jsonl(file_path):
    with open(file_path, 'r', encoding='utf-8') as file:
        data = [json.loads(line) for line in file]
    return data

def write_jsonl(data, file_path):
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    with open(file_path, 'w', encoding='utf-8') as file:
        for item in data:
            file.write(json.dumps(item) + '\n')

def split_json_file(input_path, num_splits=4):
    with open(input_path, 'r') as f:
        data = [json.loads(line) for line in f]
    
    splits = []
    for i in range(num_splits - 1):
        data, split = train_test_split(data, test_size=1.0 / (num_splits - i))
        splits.append(split)
    splits.append(data)
    
    return splits

def run_inference_on_gpu(gpu_id, model_path, data, n_samples):
    temp_input_path = f'temp_input_{gpu_id}.jsonl'
    temp_output_path = f'temp_output_{gpu_id}.jsonl'
    
    with open(temp_input_path, 'w') as f:
        for item in data:
            f.write(json.dumps(item) + '\n')
    
    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
    
    cmd = [
        'python', '/u/l/e/leitiantao/public/npos/rm_eval/bon_ft/best_of_n.py',
        '--model_path', model_path,
        '--save_path', temp_output_path,
        '--test_path', temp_input_path,
        '--n_samples', str(n_samples),
    ]
    
    subprocess.run(cmd, env=env)
    
    if not os.path.exists(temp_output_path):
        raise FileNotFoundError(f"Output file {temp_output_path} not found.")
    
    with open(temp_output_path, 'r') as f:
        results = [json.loads(line) for line in f]
    
    os.remove(temp_input_path)
    os.remove(temp_output_path)
    
    return results

def reorder_jsonl(file1_data, input_path, output_path):
    data1_dict = {item['prompt']: item for item in file1_data}
    data2 = read_jsonl(input_path)

    reordered_data = []
    for item in data2:
        if item['prompt'] in data1_dict:
            matched_item = data1_dict[item['prompt']]

            reordered_data.append(matched_item)

    write_jsonl(reordered_data, output_path)

def inference_thread(gpu_id, model_path, data, results, n_samples):
    try:
        gpu_results = run_inference_on_gpu(gpu_id, model_path, data, n_samples)
        results.extend(gpu_results)
    except FileNotFoundError as e:
        print(f"Error in GPU {gpu_id}: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Split dataset and run inference on multiple GPUs.")
    parser.add_argument("--input_path", type=str, default='/u/l/e/leitiantao/public/npos/dataset_process/ds_path/hh_rlhf/100k/test_2k.jsonl', help="Path to the input JSONL file.")    
    parser.add_argument("--model_path", type=str, default='/nobackup2/taoleitian/rm/checkpoint/qwen_base/sft/hh_rlhf/100k', help="Path to the LLM model.")
    #parser.add_argument("--model_path", type=str, default='nicolinho/QRM-Llama3.1-8B-v2', help="Path to the LLM model.")
    #parser.add_argument("--model_path", type=str, default='/nobackup2/taoleitian/adobe/sql/spider/model/sft_dpo/llama_sft_base', help="Path to the LLM model.")
    
    parser.add_argument("--final_output_path", default='/u/l/e/leitiantao/public/npos/test_file/sft_model/llama_sft.jsonl',type=str, help="Path to save the reordered results.")
    parser.add_argument("--gpu_ids", type=str, default="0,1,3,4,5,6,7", help="Comma-separated list of GPU IDs to use.")
    parser.add_argument("--n_samples", type=int, default=1, help="Number of samples to generate for each prompt.")

    args = parser.parse_args()
    
    gpu_ids = list(map(int, args.gpu_ids.split(',')))
    num_gpus = len(gpu_ids)

    data_splits = split_json_file(args.input_path, num_splits=num_gpus)
    all_results = []

    threads = []
    for gpu_id, data_split in zip(gpu_ids, data_splits):
        thread = threading.Thread(target=inference_thread, args=(gpu_id, args.model_path, data_split, all_results, args.n_samples))
        thread.start()
        threads.append(thread)
    
    for thread in threads:
        thread.join()

    # Reorder and save final results
    reorder_jsonl(all_results, args.input_path, args.final_output_path)
