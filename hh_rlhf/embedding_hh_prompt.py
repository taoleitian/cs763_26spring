## 提取2000个正负例的embedding
# command: CUDA_VISIBLE_DEVICES=0,1,2,7 accelerate launch --multi_gpu /u/l/e/leitiantao/public/npos/rm_eval/hh_rlhf/embedding_hh_prompt.py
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
MODEL_NAME = "/nobackup2/taoleitian/rm/checkpoint/llama_base/sft/hh_rlhf/100k"
# 文件路径
input_file = "/u/l/e/leitiantao/public/npos/dataset_process/ds_path/hh_rlhf/100k/train.jsonl"
#input_file = "/u/l/e/leitiantao/public/npos/dataset_process/ds_path/acemath_10k_train.jsonl"
# 新的合并输出文件
combined_output_file = "/nobackup2/taoleitian/rm/embeddings/hh_rlhf/llama_sft_100k/train_prompt.npy"
# 如果文件储存的路径不存在，就创建
if not os.path.exists(combined_output_file):
    os.makedirs(os.path.dirname(combined_output_file), exist_ok=True)

# 定义参数
BATCH_SIZE = 8  # 增加batch size以充分利用多GPU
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
                'prompt': data["prompt"]
            })
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self.data[idx]

def collate_fn(batch, tokenizer):
    indices = [item['index'] for item in batch]
    prompts = [item['prompt'] for item in batch]
    
    # 在collate_fn中预处理文本，减少GPU上的处理时间
    prompt_inputs = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH
    )
    
    return indices, prompt_inputs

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
        num_workers=NUM_WORKERS,
        pin_memory=True,
        drop_last=False
    )
    
    # 使用 accelerator 准备
    model, dataloader = accelerator.prepare(model, dataloader)
    model.eval()
    
    # 创建存储特征的列表
    dataset_size = len(dataset)
    all_features = [None] * dataset_size
    
    # 批量推理
    print("开始批量推理...")
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Processing batches", disable=not accelerator.is_local_main_process):
            indices, prompt_inputs = batch
            
            # 处理prompt
            prompt_features = process_batch(prompt_inputs, model, accelerator)
            
            # 收集所有进程的结果
            indices_tensor = torch.tensor(indices, device=accelerator.device)
            gathered_indices = accelerator.gather(indices_tensor).cpu().numpy()
            gathered_features = accelerator.gather(prompt_features).cpu().numpy()
            
            # 按原始索引保存特征，使用批处理方式
            for idx, feat in zip(gathered_indices, gathered_features):
                if idx < dataset_size:
                    all_features[idx] = feat
            
            # 主动进行垃圾回收
            if accelerator.is_local_main_process:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
    
    # 只在主进程上保存结果
    if accelerator.is_local_main_process:
        # 过滤掉None值（如果有的话）
        valid_features = [f for f in all_features if f is not None]
        
        # 转换为numpy数组
        features = np.stack(valid_features)
        
        # 保存特征
        print("保存特征中...")
        np.save(combined_output_file, features)
        
        print(f"特征提取完成!")
        print(f"成功提取特征，形状为 {features.shape}，并保存到 {combined_output_file}")
        print(f"其中维度含义为: (样本数, 层数, 特征维度)")

if __name__ == "__main__":
    main()
