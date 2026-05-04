## 提取数学问题和代码的embedding
# command: CUDA_VISIBLE_DEVICES=2,3,4,5,7 accelerate launch --multi_gpu  /u/l/e/leitiantao/public/npos/rm_eval/hh_rlhf/embedding_multi.py
import os
os.environ['HF_HOME'] = "/nobackup2/taoleitian/HF"
import json
import torch
import numpy as np
from transformers import AutoModel, AutoTokenizer
from accelerate import Accelerator
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
import torch.distributed as dist
from accelerate.utils import set_seed
import argparse
import pickle
#MODEL_NAME = "meta-llama/Meta-Llama-3.1-8B-Instruct"
#MODEL_NAME = "mistralai/Mistral-7B-Instruct-v0.2"
MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
# 解析命令行参数
#input_file = "/u/l/e/leitiantao/public/npos/test_file/qwen_response/qwen_16_response_gold_reward.jsonl"  # 请替换为您的JSONL文件路径
input_file = "/u/l/e/leitiantao/public/npos/test_file/llama_tldr/llama_8b_16_gold_reward.jsonl"  # 请替换为您的JSONL文件路径
parser = argparse.ArgumentParser(description='提取数学问题和代码的embedding')
parser.add_argument('--max_samples', type=int, default=None, help='最大处理样本数，用于快速测试')
parser.add_argument('--batch_size', type=int, default=1, help='每个分片的batch大小')
parser.add_argument('--output_dir', type=str, default="/nobackup2/taoleitian/neurips/embeddings/hh_rlhf/qwen_instruct_7b/multi_response/", help='输出目录')
args = parser.parse_args()

# 初始化 Accelerator
accelerator = Accelerator(
    mixed_precision='fp16',
    gradient_accumulation_steps=1,
    log_with=None
)

# 设置随机种子
set_seed(42)

# 预训练模型


#MODEL_NAME = "OpenRLHF/Llama-3-8b-rm-mixture"
#MODEL_NAME = "/nobackup2/taoleitian/rm/checkpoint/qwen_base/sft/100k_math/model_100k"
# 文件路径

output_file = os.path.join(args.output_dir, "multi_response_embeddings.npy")
score_output_file = os.path.join(args.output_dir, "multi_response_rewards.npy")  # score输出文件路径
temp_dir = os.path.join(args.output_dir, "temp")

# 如果文件储存的路径不存在，就创建
if not os.path.exists(output_file):
    os.makedirs(os.path.dirname(output_file), exist_ok=True)

# 创建临时目录用于存储每个进程的结果
if not os.path.exists(temp_dir):
    os.makedirs(temp_dir, exist_ok=True)

# 定义参数
BATCH_SIZE = args.batch_size  # 使用命令行参数设置batch大小
MAX_LENGTH = 8192
MAX_SAMPLES = args.max_samples  # 最大处理样本数

# 自定义 Dataset
class MathCodeDataset(Dataset):
    def __init__(self, jsonl_file, max_samples=None):
        self.data = []
        self.filtered_indices = []
        
        with open(jsonl_file, "r") as f:
            for i, line in enumerate(tqdm(f, desc="Loading data")):
                if max_samples is not None and len(self.data) >= max_samples:
                    break
                    
                data = json.loads(line)
                
                # 过滤条件：检查rewards是否存在
                rewards = data['model_rewards']
                if len(rewards) > 0:
                    question = data["prompt"]
                    codes = data["answers"]  
                    
                    # 创建问题+代码对
                    question_code_pairs = []
                    for code, reward in zip(codes, rewards):
                        question_code_pairs.append({
                            'question': question,
                            'code': code,
                            'reward': reward
                        })
                    
                    self.data.append({
                        'index': len(self.data),
                        'original_index': i,
                        'question_code_pairs': question_code_pairs
                    })
                    self.filtered_indices.append(i)
        
        print(f"原始数据条数: {i+1}, 过滤后数据条数: {len(self.data)}")
        if max_samples is not None:
            print(f"由于设置了max_samples={max_samples}，实际使用数据条数: {len(self.data)}")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self.data[idx]

def collate_fn(batch):
    all_texts = []
    all_rewards = []  # 改名从scores到rewards
    all_indices = []
    all_original_indices = []
    all_pair_indices = []
    
    for item in batch:
        idx = item['index']
        orig_idx = item['original_index']
        question_code_pairs = item['question_code_pairs']
        
        for pair_idx, pair in enumerate(question_code_pairs):
            prompt = pair['question'] + pair['code']
            all_texts.append(prompt)
            all_rewards.append(pair['reward'])  # 使用reward替代score
            all_indices.append(idx)
            all_original_indices.append(orig_idx)
            all_pair_indices.append(pair_idx)
    
    return all_indices, all_original_indices, all_pair_indices, all_texts, all_rewards

def process_batch(texts, model, tokenizer, accelerator):
    # 分片处理
    all_features = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch_texts = texts[i:i+BATCH_SIZE]
        
        inputs = tokenizer(
            batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH
        ).to(accelerator.device)
        
        outputs = model(**inputs).hidden_states
        last_tokens = inputs['attention_mask'].sum(dim=1) - 1
        batch_size = last_tokens.size(0)
        
        # 获取最后一层的特征
        last_layer = outputs[-1]
        last_tokens_features = torch.stack([last_layer[i, last_tokens[i], :] for i in range(batch_size)])
        
        # 添加层维度
        features = last_tokens_features.unsqueeze(0)  # 形状变为 [1, batch_size, feature_dim]
        features = features.permute(1, 0, 2)  # 形状变为 [batch_size, 1, feature_dim]
        
        all_features.append(features.cpu())
        
        del inputs, outputs
        torch.cuda.empty_cache()
    
    # 合并所有分片的特征
    return torch.cat(all_features, dim=0)

def print_npy_info(file_path, file_name):
    """打印npy文件的格式和内容摘要"""
    try:
        data = np.load(file_path, allow_pickle=True)
        print(f"\n{file_name}文件信息:")
        print(f"  - 类型: {type(data)}")
        print(f"  - 形状: {data.shape}")
        print(f"  - 数据类型: {data.dtype}")
        
        if isinstance(data, np.ndarray):
            if data.ndim == 1:
                print(f"  - 元素数量: {len(data)}")
                if len(data) > 0:
                    print(f"  - 第一个元素类型: {type(data[0])}")
                    if isinstance(data[0], np.ndarray):
                        print(f"  - 第一个元素形状: {data[0].shape}")
                    elif isinstance(data[0], list):
                        print(f"  - 第一个元素长度: {len(data[0])}")
                        if len(data[0]) > 0:
                            print(f"  - 第一个元素的第一个值: {data[0][0]}")
            else:
                print(f"  - 元素示例: {data[0]}")
        
        # 如果是scores文件，打印更详细的信息
        if "scores" in file_path:
            print("  - Scores详细信息:")
            for i, sample_scores in enumerate(data):
                if i >= 3:  # 只打印前3个样本
                    print(f"    ... (共{len(data)}个样本)")
                    break
                print(f"    样本{i}: {sample_scores}")
    except Exception as e:
        print(f"读取{file_path}时出错: {e}")

def main():
    print(f"正在使用 {accelerator.device}，共 {accelerator.num_processes} 个设备进行并行处理")
    
    # 加载 tokenizer 和模型
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    # 设置padding token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModel.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16,
        output_hidden_states=True
    )
    
    # 初始化 Dataset 和 DataLoader
    print("准备数据集...")
    dataset = MathCodeDataset(input_file, max_samples=MAX_SAMPLES)
    
    if len(dataset) == 0:
        print("没有符合过滤条件的数据，程序退出")
        return
    
    # 确保每个进程看到相同的数据顺序
    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0,
        drop_last=False
    )
    
    # 使用 accelerator 准备
    model, dataloader = accelerator.prepare(model, dataloader)
    model.eval()
    
    # 创建存储特征和scores的字典
    sample_features = {}  # 按样本索引存储特征
    
    # 批量推理
    print("开始批量推理...")
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Processing batches", disable=not accelerator.is_local_main_process):
            indices, original_indices, pair_indices, texts, rewards = batch
            
            # 处理所有文本获取特征
            features = process_batch(texts, model, tokenizer, accelerator)
            features = features.cpu().numpy()
            
            # 按样本索引存储特征和scores
            for i in range(len(indices)):
                # 将张量转换为Python标量（如果需要）
                idx = indices[i]
                if isinstance(idx, torch.Tensor):
                    idx = idx.item()
                
                pair_idx = pair_indices[i]
                if isinstance(pair_idx, torch.Tensor):
                    pair_idx = pair_idx.item()
                
                orig_idx = original_indices[i]
                if isinstance(orig_idx, torch.Tensor):
                    orig_idx = orig_idx.item()
                
                feature = features[i]
                reward = rewards[i]
                
                if idx not in sample_features:
                    sample_features[idx] = {
                        'original_index': orig_idx,
                        'features': [],
                        'rewards': []  # 改名从scores到rewards
                    }
                
                # 确保按照pair_idx的顺序存储
                while len(sample_features[idx]['features']) <= pair_idx:
                    sample_features[idx]['features'].append(None)
                    sample_features[idx]['rewards'].append(None)  # 改名从scores到rewards
                
                sample_features[idx]['features'][pair_idx] = feature
                sample_features[idx]['rewards'][pair_idx] = reward  # 改名从scores到rewards
    
    # 保存每个进程的结果到临时文件
    temp_file = os.path.join(temp_dir, f"process_{accelerator.process_index}.pkl")
    with open(temp_file, 'wb') as f:
        pickle.dump(sample_features, f)
    
    # 使用dist.barrier确保所有进程完成处理
    if accelerator.num_processes > 1:
        dist.barrier()
    
    # 只在主进程上合并结果并保存
    if accelerator.is_local_main_process:
        # 合并所有进程的结果
        all_sample_features = {}
        
        # 读取所有临时文件并合并结果
        for i in range(accelerator.num_processes):
            temp_file = os.path.join(temp_dir, f"process_{i}.pkl")
            if os.path.exists(temp_file):
                with open(temp_file, 'rb') as f:
                    process_features = pickle.load(f)
                    all_sample_features.update(process_features)
        
        print(f"合并了 {accelerator.num_processes} 个进程的结果，共 {len(all_sample_features)} 个样本")
        
        # 整理数据
        all_features = []
        all_original_indices = []
        all_rewards = []  # 改名从scores到rewards
        
        # 按样本索引排序
        for idx in sorted(all_sample_features.keys()):
            sample = all_sample_features[idx]
            
            # 确保所有特征都是numpy数组，并且形状正确
            sample_features = []
            for feature in sample['features']:
                if feature is not None:
                    sample_features.append(feature)
                else:
                    print(f"警告：样本{idx}有缺失的特征，用零填充")
                    ref_shape = next((f for f in sample['features'] if f is not None), None).shape
                    sample_features.append(np.zeros(ref_shape))
            
            features_array = np.array(sample_features)
            all_features.append(features_array)
            all_original_indices.append(sample['original_index'])
            
            # 直接使用rewards值，不需要转换
            all_rewards.append(sample['rewards'])
        
        # 将all_features转换为numpy数组
        all_features_array = np.array(all_features)
        all_rewards_array = np.array(all_rewards)  # 改名从scores到rewards
        all_original_indices_array = np.array(all_original_indices)
        
        # 保存特征、原始索引和rewards
        print("保存特征和rewards中...")  # 更新提示信息
        np.save(output_file, all_features_array)
        np.save(output_file.replace('.npy', '_indices.npy'), all_original_indices_array)
        np.save(score_output_file, all_rewards_array)  # 保持文件名不变，但内容改为rewards
        
        print(f"特征提取完成!")
        print(f"成功提取特征并保存到 {output_file}")
        print(f"原始索引保存到 {output_file.replace('.npy', '_indices.npy')}")
        print(f"Scores保存到 {score_output_file}")
        
        # 打印第一个样本的特征形状作为示例
        if len(all_features_array) > 0:
            print(f"特征数组形状: {all_features_array.shape}")
            print(f"每个特征是问题+代码的嵌入")
            
            # 打印第一个样本的scores
            if len(all_rewards_array) > 0:
                print(f"分数数组形状: {all_rewards_array.shape}")
                print(f"第一个样本scores: {all_rewards_array[0]}")
        
        # 打印所有输出npy文件的格式和内容摘要
        print("\n===== 输出文件格式摘要 =====")
        print_npy_info(output_file, "特征(embeddings)")
        print_npy_info(output_file.replace('.npy', '_indices.npy'), "原始索引(indices)")
        print_npy_info(score_output_file, "分数(scores)")
        
        # 打印整体数据结构
        print("\n===== 整体数据结构 =====")
        print(f"1. 特征文件 ({output_file}):")
        print("   形状: [number_samples, number_response_per_sample, 1, dim_feat]")
        print("   - number_samples: 样本数量")
        print("   - number_response_per_sample: 每个样本的代码响应数量")
        print("   - 1: 特征维度1")
        print("   - dim_feat: 特征维度2 (模型输出维度)")
        print(f"   实际形状: {all_features_array.shape}")
        
        print(f"\n2. 原始索引文件 ({output_file.replace('.npy', '_indices.npy')}):")
        print("   形状: [number_samples]")
        print("   - 每个元素是原始数据中的索引")
        print(f"   实际形状: {all_original_indices_array.shape}")
        
        print(f"\n3. 分数文件 ({score_output_file}):")
        print("   形状: [number_samples, number_response_per_sample]")
        print("   - 每个元素是reward model输出的连续值，表示对应代码响应的质量评分")
        print(f"   实际形状: {all_rewards_array.shape}")
        
        # 清理临时文件
        for i in range(accelerator.num_processes):
            temp_file = os.path.join(temp_dir, f"process_{i}.pkl")
            if os.path.exists(temp_file):
                os.remove(temp_file)

if __name__ == "__main__":
    main() 