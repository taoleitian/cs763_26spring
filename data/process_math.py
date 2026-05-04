import os
import json
import random
from datasets import load_dataset

# 设置 Hugging Face 数据缓存目录
os.environ['HF_HOME'] = "/nobackup2/taoleitian/HF"

# 加载 Hugging Face 上的 AceMath 数据集
dataset = load_dataset("nvidia/AceMath-RM-Training-Data", split="train")

# 构建 qid 映射，存储 label=0 和 label=1 的样本
qid_dict = {}

for item in dataset:
    qid = item["qid"]
    label = item["label"]
    
    if qid not in qid_dict:
        qid_dict[qid] = {0: None, 1: None}
    
    qid_dict[qid][label] = item  # 记录 label=0 和 label=1 的样本

# 选取同时存在 label 0 和 1 的 qid，并组成 pairs
selected_pairs = []
selected_qids = set()

for qid, labels in qid_dict.items():
    if labels[0] and labels[1]:  # 确保 qid 既有 label=0 也有 label=1
        selected_pairs.append({"qid": qid, "negative": labels[0], "positive": labels[1]})  
        selected_qids.add(qid)  # 记录已选 qid
        
        if len(selected_pairs) < 12000:  # 跳过前12000个
            continue
        if len(selected_pairs) >= 14000:  # 到14000停止
            break

# 保存到 JSONL 文件
output_file = "/u/l/e/leitiantao/public/npos/dataset_process/ds_path/12k_14k.jsonl"
with open(output_file, "w") as f:
    for pair in selected_pairs:
        f.write(json.dumps(pair) + "\n")

print(f"成功提取 {len(selected_pairs)} 对 (qid, label=0, label=1)，并保存到 {output_file}")
