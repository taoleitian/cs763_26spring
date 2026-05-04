import os
os.environ['CUDA_VISIBLE_DEVICES'] = "1,2,3,4"
os.environ['HF_HOME'] = "/nobackup2/taoleitian/HF"
from vllm import LLM, SamplingParams
import json
import torch
import numpy as np

def load_model():
    """加载Qwen2.5-Math-RM-72B模型"""
    model = LLM(
        model="Qwen/Qwen2.5-Math-RM-72B",
        tensor_parallel_size=4,  # 使用3个GPU
        trust_remote_code=True,
        task="reward"  # 使用reward任务
    )
    return model

def read_jsonl(file_path):
    """读取jsonl文件"""
    data_list = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            data_list.append(json.loads(line.strip()))
    return data_list

def calculate_reward(model, prompt, response):
    """计算单个回答的reward分数"""
    # 将prompt和response组合成完整的输入
    full_input = prompt + response
    
    # 使用encode方法获取reward分数
    output = model.encode(full_input)
    
    # 获取输出数据
    if hasattr(output[0], 'outputs') and hasattr(output[0].outputs, 'data'):
        reward = float(output[0].outputs.data[0])  # 获取第一个reward值
    else:
        reward = 0.0
    
    return reward

def main():
    # 读取jsonl文件
    input_file = "/u/l/e/leitiantao/public/npos/dataset_process/ds_path/acemath/math/test.jsonl"
    output_file = os.path.join(os.path.dirname(input_file), "test_with_rewards.jsonl")
    
    data_list = read_jsonl(input_file)
    
    # 加载模型
    model = load_model()
    
    # 创建输出文件
    with open(output_file, 'w', encoding='utf-8') as f:
        # 对每个数据样本计算reward并保存
        for idx, data in enumerate(data_list):
            print(f"\n处理第 {idx+1} 个样本...")
            
            # 计算reward
            chosen_reward = calculate_reward(model, data["prompt"], data["chosen"])
            rejected_reward = calculate_reward(model, data["prompt"], data["rejected"])
            
            # 添加reward到数据中
            data["chosen_reward"] = chosen_reward
            data["rejected_reward"] = rejected_reward
            
            # 写入文件
            f.write(json.dumps(data, ensure_ascii=False) + '\n')
            
            # 打印进度
            print(f"已完成: {idx+1}/{len(data_list)}")

if __name__ == "__main__":
    main() 