import json
import numpy as np

def analyze_rewards(file_path):
    # 读取JSONL文件中的rewards
    all_rewards = []
    with open(file_path, 'r') as f:
        for line in f:
            data = json.loads(line)
            if 'rewards' in data:
                all_rewards.extend(data['rewards'])
    
    rewards = np.array(all_rewards)
    
    # Min-max归一化
    min_reward = np.min(rewards)
    max_reward = np.max(rewards)
    normalized_rewards = (rewards - min_reward) / (max_reward - min_reward)
    
    # 计算统计信息
    mean_reward = np.mean(rewards)
    std_reward = np.std(rewards)
    mean_normalized = np.mean(normalized_rewards)
    std_normalized = np.std(normalized_rewards)
    
    print(f"原始数据统计:")
    print(f"均值: {mean_reward:.4f}")
    print(f"标准差: {std_reward:.4f}")
    print(f"最小值: {min_reward:.4f}")
    print(f"最大值: {max_reward:.4f}")
    print(f"\n归一化后统计:")
    print(f"均值: {mean_normalized:.4f}")
    print(f"标准差: {std_normalized:.4f}")

if __name__ == "__main__":
    file_path = "qwen_base_16_reward.jsonl"
    analyze_rewards(file_path) 