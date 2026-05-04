#  CUDA_VISIBLE_DEVICES=2,3,4,5,6 accelerate launch --multi_gpu /u/l/e/leitiantao/public/npos/rm_eval/reward/compute_reward.py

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
from sklearn.metrics import roc_auc_score  # 添加AUROC计算所需的库

# 解析命令行参数
parser = argparse.ArgumentParser(description='计算数学问题和代码的reward分数')
parser.add_argument('--max_samples', type=int, default=None, help='最大处理样本数，用于快速测试')
parser.add_argument('--output_dir', type=str, default="/nobackup2/taoleitian/rm/rewards/", help='输出目录')
parser.add_argument('--model_path', type=str, default="/nobackup2/taoleitian/neurips/lmflow/math_reasoning/model/rm/qwen_math_1k/checkpoint-501", help='reward model路径')
args = parser.parse_args()

# 初始化 Accelerator
accelerator = Accelerator(
    mixed_precision='bf16',
    gradient_accumulation_steps=1,
    log_with=None
)

# 设置随机种子
set_seed(42)

# 文件路径
# input_file= '/u/l/e/leitiantao/public/npos/Qwen2.5-Math/evaluation/outputs/nobackup2/taoleitian/rm/checkpoint/qwen_math_base/sft/100k_math/model_100k/math_eval/olympiadbench/test_qwen25-math-cot_-1_seed0_t1.0_s0_e-1.jsonl'

input_file = "/u/l/e/leitiantao/public/npos/dataset_process/ds_path/acemath/qwen_math_multi_step/math_code_data.jsonl"
output_jsonl = os.path.join(args.output_dir, "data_with_rewards.jsonl")
temp_dir = os.path.join(args.output_dir, "temp")

# 如果输出目录不存在，创建它
if not os.path.exists(args.output_dir):
    os.makedirs(args.output_dir)

# 创建临时目录用于存储每个进程的结果
if not os.path.exists(temp_dir):
    os.makedirs(temp_dir, exist_ok=True)

# 定义参数
BATCH_SIZE = 1
MAX_LENGTH = 8192
MAX_SAMPLES = args.max_samples

class MathCodeDataset(Dataset):
    def __init__(self, jsonl_file, max_samples=None):
        self.data = []
        self.raw_data = []  # 存储原始数据
        
        with open(jsonl_file, "r") as f:
            for i, line in enumerate(tqdm(f, desc="加载数据")):
                if max_samples is not None and len(self.data) >= max_samples:
                    break
                    
                data = json.loads(line)
                self.raw_data.append(data)  # 保存原始数据
                question = data.get("question", "")
                codes = data.get("code", [])
                
                # 创建问题+代码对
                question_code_pairs = []
                for code in codes:
                    question_code_pairs.append({
                        'question': question,
                        'code': code
                    })
                
                self.data.append({
                    'index': len(self.data),
                    'original_index': i,
                    'question_code_pairs': question_code_pairs
                })
        
        print(f"加载了 {len(self.data)} 条数据")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self.data[idx]
    
    def get_raw_data(self, idx):
        return self.raw_data[idx]

def collate_fn(batch):
    all_texts = []
    all_indices = []
    all_original_indices = []
    all_pair_indices = []
    
    for item in batch:
        idx = item['index']
        orig_idx = item['original_index']
        question_code_pairs = item['question_code_pairs']
        
        for pair_idx, pair in enumerate(question_code_pairs):
            prompt = "### System: You are a math expert. Please reason step by step, and check your final answer inside \\boxed{}.\nUser:" + pair['question'] + "\n\nAssistant:" + pair['code']
            all_texts.append(prompt)
            all_indices.append(idx)
            all_original_indices.append(orig_idx)
            all_pair_indices.append(pair_idx)
    
    return all_indices, all_original_indices, all_pair_indices, all_texts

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
    
    rewards = rewards.cpu().numpy()
    
    del inputs, outputs
    torch.cuda.empty_cache()
    
    return rewards

def main():
    print(f"正在使用 {accelerator.device}，共 {accelerator.num_processes} 个设备进行并行处理")
    
    # 加载模型和tokenizer
    print(f"加载模型: {args.model_path}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    # 设置padding token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        print(f"设置padding token为eos token: {tokenizer.pad_token}")
    
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_path,
        torch_dtype=torch.float16,
        num_labels=1,
        pad_token_id=tokenizer.pad_token_id  # 确保模型知道padding token id
    )
    model.config.pad_token_id = tokenizer.pad_token_id  # 在config中也设置padding token id
    
    print("准备数据集...")
    dataset = MathCodeDataset(input_file, max_samples=MAX_SAMPLES)
    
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
            indices, original_indices, pair_indices, texts = batch
            
            rewards = compute_rewards(texts, model, tokenizer, accelerator)
            
            for i in range(len(indices)):
                idx = indices[i]
                if isinstance(idx, torch.Tensor):
                    idx = idx.item()
                
                pair_idx = pair_indices[i]
                if isinstance(pair_idx, torch.Tensor):
                    pair_idx = pair_idx.item()
                
                orig_idx = original_indices[i]
                if isinstance(orig_idx, torch.Tensor):
                    orig_idx = orig_idx.item()
                
                reward = rewards[i]
                
                if idx not in all_rewards:
                    all_rewards[idx] = {
                        'original_index': orig_idx,
                        'rewards': []
                    }
                
                while len(all_rewards[idx]['rewards']) <= pair_idx:
                    all_rewards[idx]['rewards'].append(None)
                
                all_rewards[idx]['rewards'][pair_idx] = reward.item() if isinstance(reward, (np.ndarray, np.float32)) else float(reward)
    
    # 保存当前进程的结果到临时文件
    temp_file = os.path.join(temp_dir, f"process_{accelerator.process_index}.pkl")
    with open(temp_file, 'wb') as f:
        pickle.dump(all_rewards, f)
    
    # 等待所有进程完成计算
    if accelerator.num_processes > 1:
        dist.barrier()
    
    # 在主进程中合并所有结果
    if accelerator.is_local_main_process:
        # 合并所有进程的结果
        all_process_rewards = {}
        
        for i in range(accelerator.num_processes):
            temp_file = os.path.join(temp_dir, f"process_{i}.pkl")
            if os.path.exists(temp_file):
                with open(temp_file, 'rb') as f:
                    process_rewards = pickle.load(f)
                    all_process_rewards.update(process_rewards)
        
        print(f"合并了 {accelerator.num_processes} 个进程的结果，共 {len(all_process_rewards)} 个样本")
        
        # 计算准确率统计
        total_samples = 0
        correct_samples = 0
        all_rewards = []  # 存储所有的reward值
        all_scores = []   # 存储所有的真实标签

        # 保存为JSONL格式
        with open(output_jsonl, 'w', encoding='utf-8') as f:
            for idx in sorted(all_process_rewards.keys()):
                sample = all_process_rewards[idx]
                original_data = dataset.get_raw_data(idx)
                rewards_list = sample['rewards']
                codes = original_data.get('code', [])
                
                # 确保数据的完整性和有效性
                if len(rewards_list) != len(codes) or None in rewards_list or not all(isinstance(r, (int, float)) for r in rewards_list):
                    continue
                
                # 找到最高reward的索引
                max_reward_idx = int(np.argmax(rewards_list))
                
                # 如果原始数据中有score字段，计算准确率和收集AUROC数据
                if 'score' in original_data:
                    scores = original_data['score']
                    if len(scores) == len(codes) and max_reward_idx < len(scores):
                        total_samples += 1
                        if scores[max_reward_idx] == 1:
                            correct_samples += 1
                        
                        # 收集所有的reward和score用于计算AUROC
                        all_rewards.extend(rewards_list)
                        all_scores.extend(scores)
                
                # 确保数据的完整性
                output_data = {
                    'question': original_data['question'],
                    'code': codes,
                    'rewards': rewards_list,
                    'max_reward_idx': max_reward_idx
                }
                
                # 如果原始数据中有其他字段，也保留它们
                for key, value in original_data.items():
                    if key not in ['question', 'code']:
                        output_data[key] = value
                
                f.write(json.dumps(output_data, ensure_ascii=False) + '\n')
        
        # 清理临时文件
        for i in range(accelerator.num_processes):
            temp_file = os.path.join(temp_dir, f"process_{i}.pkl")
            if os.path.exists(temp_file):
                os.remove(temp_file)
        
        print(f"\n计算完成!")
        print(f"JSONL格式数据保存到: {output_jsonl}")
        if len(all_process_rewards) > 0:
            first_rewards = next(iter(all_process_rewards.values()))['rewards']
            print(f"第一个样本的rewards: {first_rewards}")
            
        # 打印准确率统计
        if total_samples > 0:
            accuracy = (correct_samples / total_samples) * 100
            print(f"\n全局统计信息:")
            print(f"总样本数: {total_samples}")
            print(f"正确样本数: {correct_samples}")
            print(f"准确率: {accuracy:.2f}%")
            
            # 计算并打印AUROC
            if len(all_rewards) > 0 and len(all_scores) > 0:
                try:
                    auroc = roc_auc_score(all_scores, all_rewards)
                    print(f"AUROC分数: {auroc:.4f}")
                except Exception as e:
                    print(f"计算AUROC时出错: {str(e)}")
        else:
            print("\n注意: 没有找到有效的样本进行准确率计算")

if __name__ == "__main__":
    main() 