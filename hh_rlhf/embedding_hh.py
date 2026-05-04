## 提取2000个正负例的embedding
# command: CUDA_VISIBLE_DEVICES=0,1 accelerate launch --multi_gpu /u/l/e/leitiantao/public/npos/rm_eval/hh_rlhf/embedding_hh.py
import os
os.environ['HF_HOME'] = "/nobackup2/taoleitian/HF"
#os.environ['CUDA_VISIBLE_DEVICES'] = "1,2,3"
import json
import torch
import numpy as np
from transformers import AutoModel, AutoTokenizer
from accelerate import Accelerator
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
import torch.distributed as dist
from accelerate.utils import set_seed
import gc
from functools import partial

# 初始化 Accelerator
accelerator = Accelerator(
    mixed_precision='fp16',
    gradient_accumulation_steps=1,
    log_with=None
)

# 设置随机种子
set_seed(42)

# 预训练模型
# MODEL_NAME = "/nobackup2/taoleitian/rm/checkpoint/llama3-8b-rm"
#MODEL_NAME = "/nobackup2/taoleitian/rm/checkpoint/llama3-8b-rm_3layers"
#MODEL_NAME = "Qwen/Qwen2.5-7B"
#MODEL_NAME = "mistralai/Mistral-7B-Instruct-v0.2"
#MODEL_NAME = "/nobackup2/taoleitian/neurips/ckpt/rm/meta_llama_3.1_8b_10k/"
#MODEL_NAME = "meta-llama/Meta-Llama-3.1-8B-Instruct"
MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"

# 文件路径
input_file = "/u/l/e/leitiantao/public/npos/dataset_process/ds_path/hh_rlhf/10k/train.jsonl"
# input_file = "/u/l/e/leitiantao/public/npos/dataset_process/ds_path/tldr/1k/train.jsonl"
#input_file = "/u/l/e/leitiantao/public/npos/dataset_process/ds_path/acemath_10k_train.jsonl"
# 新的合并输出文件
#combined_output_file = "/nobackup2/taoleitian/neurips/embeddings/tldr/llama_8b_1k/train_1k.npy"
combined_output_file = "/nobackup2/taoleitian/neurips/embeddings/hh_rlhf/qwen_instruct_7b/train_10k.npy"
# 如果文件储存的路径不存在，就创建
if not os.path.exists(combined_output_file):
    os.makedirs(os.path.dirname(combined_output_file), exist_ok=True)

# 定义参数
BATCH_SIZE = 1  # 增加batch size以充分利用多GPU
MAX_LENGTH = 8192
NUM_WORKERS = 4  # 增加数据加载的并行度

# 自定义 Dataset
class PairDataset(Dataset):
    def __init__(self, jsonl_file):
        self.data = []
        # 预先加载所有数据到内存
        with open(jsonl_file, "r") as f:
            lines = f.readlines()
            
        for i, line in enumerate(tqdm(lines, desc="Loading data")):
            data = json.loads(line)
            self.data.append({
                'index': i,
                'positive': data["prompt"] + data["chosen"],
                'negative': data["prompt"] + data["rejected"]
            })
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self.data[idx]

def collate_fn(batch, tokenizer):
    indices = [item['index'] for item in batch]
    pos_texts = [item['positive'] for item in batch]
    neg_texts = [item['negative'] for item in batch]
    
    # 在collate_fn中预处理文本，减少GPU上的处理时间
    pos_inputs = tokenizer(
        pos_texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH
    )
    
    neg_inputs = tokenizer(
        neg_texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH
    )
    
    return indices, pos_inputs, neg_inputs

def process_batch(inputs, model, accelerator):
    # 直接使用预处理好的输入
    inputs = {k: v.to(accelerator.device) for k, v in inputs.items()}
    
    outputs = model(**inputs).hidden_states
    last_tokens = inputs['attention_mask'].sum(dim=1) - 1
    batch_size = last_tokens.size(0)
    
    # 只保留最后一层的特征，但保持维度结构
    last_layer = outputs[-1]  # 获取最后一层的隐藏状态
    
    # 使用索引操作一次性获取所有特征，避免循环
    batch_indices = torch.arange(batch_size, device=accelerator.device)
    last_tokens_features = last_layer[batch_indices, last_tokens]
    
    # 添加层维度，但只有一层
    features = last_tokens_features.unsqueeze(1)  # 形状变为 [batch_size, 1, feature_dim]
    
    # 清理内存
    del inputs, outputs, last_layer
    
    return features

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
        output_hidden_states=True,
    )
    
    # 初始化 Dataset 和 DataLoader
    print("准备数据集...")
    dataset = PairDataset(input_file)
    
    # 使用部分函数将tokenizer传递给collate_fn
    custom_collate_fn = partial(collate_fn, tokenizer=tokenizer)
    
    # 确保每个进程看到相同的数据顺序
    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=custom_collate_fn,
        num_workers=NUM_WORKERS,  # 增加worker数量加速数据加载
        pin_memory=True,  # 使用pin_memory加速数据传输到GPU
        drop_last=False
    )
    
    # 使用 accelerator 准备
    model, dataloader = accelerator.prepare(model, dataloader)
    model.eval()
    
    # 创建存储特征的列表，使用列表而不是字典以保持顺序
    dataset_size = len(dataset)
    # 直接创建一个存储正负例特征的列表
    all_combined_features = [None] * dataset_size
    
    # 批量推理
    print("开始批量推理...")
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Processing batches", disable=not accelerator.is_local_main_process):
            indices, pos_inputs, neg_inputs = batch
            
            # 处理正例和负例
            pos_features = process_batch(pos_inputs, model, accelerator)
            neg_features = process_batch(neg_inputs, model, accelerator)
            
            # 在每个批次中直接合并正例和负例特征
            # 将正例和负例特征在第1维度上堆叠，形成 (batch_size, 2, feature_dim)
            batch_combined_features = torch.stack([pos_features, neg_features], dim=1)
            
            # 收集所有进程的结果
            indices_tensor = torch.tensor(indices, device=accelerator.device)
            gathered_indices = accelerator.gather(indices_tensor).cpu().numpy()
            gathered_combined_features = accelerator.gather(batch_combined_features).cpu().numpy()
            
            # 按原始索引保存特征，使用批处理方式
            for idx, combined_feat in zip(gathered_indices, gathered_combined_features):
                if idx < dataset_size:
                    all_combined_features[idx] = combined_feat
            
            # 主动进行垃圾回收
            if accelerator.is_local_main_process:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
    
    # 只在主进程上保存结果
    if accelerator.is_local_main_process:
        # 过滤掉None值（如果有的话）
        valid_features = [f for f in all_combined_features if f is not None]
        
        # 转换为numpy数组
        combined_features = np.stack(valid_features)
        
        # 保存特征
        print("保存特征中...")
        np.save(combined_output_file, combined_features)
        
        print(f"特征提取完成!")
        print(f"成功提取并合并特征，形状为 {combined_features.shape}，并保存到 {combined_output_file}")
        print(f"其中维度含义为: (样本数, 正/负例, 层数, 特征维度)")

if __name__ == "__main__":
    main()
