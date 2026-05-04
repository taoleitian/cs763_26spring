#!/usr/bin/env python3
import json
import os

# 源文件和目标文件路径
source_file = "/u/l/e/leitiantao/public/npos/dataset_process/ds_path/hh_rlhf/10k/train.jsonl"
target_file = "/u/l/e/leitiantao/public/npos/dataset_process/ds_path/hh_rlhf/1k/train.jsonl"

# 确保目标目录存在
os.makedirs(os.path.dirname(target_file), exist_ok=True)

# 读取源文件的前1000行并写入目标文件
count = 0
with open(source_file, 'r', encoding='utf-8') as src, open(target_file, 'w', encoding='utf-8') as dst:
    for line in src:
        dst.write(line)
        count += 1
        if count >= 1000:
            break

print(f"已成功提取 {count} 个样本到 {target_file}") 