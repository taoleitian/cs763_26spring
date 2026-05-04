#  CUDA_VISIBLE_DEVICES=2,3 accelerate launch --multi_gpu --num_processes 2 /u/l/e/leitiantao/public/npos/rm_eval/reward/compute_reward.py

import os
os.environ['HF_HOME'] = "/nobackup2/taoleitian/HF"
import json
import torch
import numpy as np
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from accelerate import Accelerator
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
import torch.distributed as dist
from accelerate.utils import set_seed
import argparse
import pickle
from collections import defaultdict

# 解析命令行参数
parser = argparse.ArgumentParser(description='计算文本的reward分数')
parser.add_argument('--max_samples', type=int, default=None, help='最大处理样本数，用于快速测试')
parser.add_argument('--output_file', type=str, required=True, help='输出文件路径')
parser.add_argument('--model_path', type=str, default="/nobackup2/taoleitian/neurips/ckpt/rm/meta_llama_3.1_1b_10k_lp_10epoch/", help='reward model路径')
parser.add_argument('--input_file', type=str, required=True, help='输入文件路径')
args = parser.parse_args()

# 初始化 Accelerator
accelerator = Accelerator(
    mixed_precision='bf16',
    gradient_accumulation_steps=1,
    log_with=None
)

# 设置随机种子
set_seed(42)

# 创建输出目录
output_dir = os.path.dirname(args.output_file)
temp_dir = os.path.join(output_dir, "temp")

if not os.path.exists(output_dir):
    os.makedirs(output_dir)

if not os.path.exists(temp_dir):
    os.makedirs(temp_dir, exist_ok=True)

# 定义参数
BATCH_SIZE = 1
MAX_LENGTH = 8192
MAX_SAMPLES = args.max_samples

class TextDataset(Dataset):
    def __init__(self, jsonl_file, max_samples=None):
        self.data = []
        self.raw_data = []
        self.prompt_to_responses = defaultdict(list)
        
        with open(jsonl_file, "r") as f:
            for i, line in enumerate(tqdm(f, desc="加载数据")):
                if max_samples is not None and len(self.data) >= max_samples:
                    break
                    
                data = json.loads(line)
                self.raw_data.append(data)
                
                prompt = data.get("prompt", "")
                response = data.get("response", "")
                
                self.prompt_to_responses[prompt].append({
                    'response': response,
                    'original_data': data
                })
                
                self.data.append({
                    'index': len(self.data),
                    'original_index': i,
                    'text': prompt + response,
                    'prompt': prompt
                })
        
        print(f"加载了 {len(self.data)} 条数据")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self.data[idx]
    
    def get_raw_data(self, idx):
        return self.raw_data[idx]
    
    def get_prompt_responses(self, prompt):
        return self.prompt_to_responses[prompt]

def collate_fn(batch):
    all_texts = []
    all_indices = []
    all_original_indices = []
    
    for item in batch:
        all_texts.append(item['text'])
        all_indices.append(item['index'])
        all_original_indices.append(item['original_index'])
    
    return all_indices, all_original_indices, all_texts

def compute_rewards(texts, model, tokenizer, accelerator):
    inputs = tokenizer(
        texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH
    ).to(accelerator.device)
    
    with torch.no_grad():
        outputs = model(**inputs)
        rewards = outputs.logits.squeeze()
        
        # 确保rewards是一个一维数组
        if rewards.ndim == 0:
            rewards = rewards.unsqueeze(0)
    
    rewards = rewards.cpu().numpy()
    
    del inputs, outputs
    torch.cuda.empty_cache()
    
    return rewards

def main():
    print(f"正在使用 {accelerator.device}，共 {accelerator.num_processes} 个设备进行并行处理")
    
    # 加载模型和tokenizer
    print(f"加载模型: {args.model_path}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        print(f"设置padding token为eos token: {tokenizer.pad_token}")
    
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_path,
        torch_dtype=torch.float16,
        num_labels=1,
        pad_token_id=tokenizer.pad_token_id
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    
    print("准备数据集...")
    dataset = TextDataset(args.input_file, max_samples=MAX_SAMPLES)
    
    if len(dataset) == 0:
        print("没有数据，程序退出")
        return
    
    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0,
        drop_last=False
    )
    
    model, dataloader = accelerator.prepare(model, dataloader)
    model.eval()
    
    all_rewards = {}
    
    print("开始计算reward...")
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="处理批次", disable=not accelerator.is_local_main_process):
            indices, original_indices, texts = batch
            rewards = compute_rewards(texts, model, tokenizer, accelerator)
            
            for i in range(len(indices)):
                idx = indices[i].item() if isinstance(indices[i], torch.Tensor) else indices[i]
                orig_idx = original_indices[i].item() if isinstance(original_indices[i], torch.Tensor) else original_indices[i]
                
                # 更安全的reward处理
                if isinstance(rewards, np.ndarray):
                    reward = float(rewards[i] if rewards.size > 1 else rewards.item())
                else:
                    reward = float(rewards)
                
                all_rewards[idx] = {
                    'original_index': orig_idx,
                    'reward': reward
                }
    
    # 保存当前进程的结果
    temp_file = os.path.join(temp_dir, f"process_{accelerator.process_index}.pkl")
    with open(temp_file, 'wb') as f:
        pickle.dump(all_rewards, f)
    
    # 等待所有进程完成
    if accelerator.num_processes > 1:
        dist.barrier()
    
    # 在主进程中合并结果
    if accelerator.is_local_main_process:
        all_process_rewards = {}
        
        for i in range(accelerator.num_processes):
            temp_file = os.path.join(temp_dir, f"process_{i}.pkl")
            if os.path.exists(temp_file):
                with open(temp_file, 'rb') as f:
                    process_rewards = pickle.load(f)
                    all_process_rewards.update(process_rewards)
        
        print(f"合并了 {accelerator.num_processes} 个进程的结果，共 {len(all_process_rewards)} 个样本")
        
        # 按prompt分组并选择最佳回答
        prompt_best_responses = {}
        for idx in sorted(all_process_rewards.keys()):
            sample = all_process_rewards[idx]
            original_data = dataset.get_raw_data(sample['original_index'])
            prompt = original_data.get('prompt', '')
            
            if prompt not in prompt_best_responses or \
               sample['reward'] > prompt_best_responses[prompt]['reward']:
                prompt_best_responses[prompt] = {
                    'response': original_data.get('response', ''),
                    'reward': sample['reward'],
                    'original_data': original_data
                }
        
        # 保存最佳回答
        with open(args.output_file, 'w', encoding='utf-8') as f:
            for prompt, best_data in prompt_best_responses.items():
                output_data = {
                    'prompt': prompt,
                    'response': best_data['response'],
                    'reward': best_data['reward']
                }
                
                # 保留原始数据中的其他字段
                for key, value in best_data['original_data'].items():
                    if key not in ['prompt', 'response']:
                        output_data[key] = value
                
                f.write(json.dumps(output_data, ensure_ascii=False) + '\n')
        
        # 清理临时文件
        for i in range(accelerator.num_processes):
            temp_file = os.path.join(temp_dir, f"process_{i}.pkl")
            if os.path.exists(temp_file):
                os.remove(temp_file)
        
        print(f"\n计算完成!")
        print(f"结果已保存到: {args.output_file}")
        
        # 计算统计信息
        rewards = [data['reward'] for data in prompt_best_responses.values()]
        if rewards:
            print(f"\n统计信息:")
            print(f"原始样本数量: {len(all_process_rewards)}")
            print(f"最佳回答数量: {len(prompt_best_responses)}")
            print(f"平均reward: {np.mean(rewards):.4f}")
            print(f"最大reward: {np.max(rewards):.4f}")
            print(f"最小reward: {np.min(rewards):.4f}")
            print(f"reward标准差: {np.std(rewards):.4f}")

if __name__ == "__main__":
    main() 