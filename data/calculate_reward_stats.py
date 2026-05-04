import json
import numpy as np

def calculate_reward_stats(file_path):
    rewards = []
    
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            data = json.loads(line)
            if 'reward' in data:
                rewards.append(data['reward'])
    
    rewards = np.array(rewards)
    min_val = np.min(rewards)
    max_val = np.max(rewards)
    
    print(f"Reward统计信息:")
    print(f"样本数量: {len(rewards)}")
    print(f"最小值: {min_val:.4f}")
    print(f"最大值: {max_val:.4f}")
    
    # 计算min-max归一化后的值
    normalized_rewards = (rewards - min_val) / (max_val - min_val)
    print(f"\n归一化后的统计信息:")
    print(f"归一化后最小值: {np.min(normalized_rewards):.4f}")
    print(f"归一化后最大值: {np.max(normalized_rewards):.4f}")
    print(f"归一化后均值: {np.mean(normalized_rewards):.4f}")
    print(f"归一化后方差: {np.var(normalized_rewards):.4f}")

if __name__ == "__main__":
    file_path = "dataset_process/ds_path/qwen_base/lp_ft_100_samples.jsonl"
    calculate_reward_stats(file_path) 