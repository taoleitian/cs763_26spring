import json
import numpy as np

def calculate_rewards_variance(file_path):
    # 读取所有rewards
    rewards = []
    with open(file_path, 'r') as f:
        for line in f:
            data = json.loads(line)
            if 'rewards' in data:
                rewards.extend(data['rewards'])
    
    rewards = np.array(rewards)
    
    # 计算0-1正则化
    min_reward = np.min(rewards)
    max_reward = np.max(rewards)
    normalized_rewards = (rewards - min_reward) / (max_reward - min_reward + 1e-8)
    
    # 计算总体统计信息
    mean_reward = np.mean(normalized_rewards)
    std_reward = np.std(normalized_rewards)
    
    print(f"原始rewards统计信息:")
    print(f"最小值: {min_reward:.4f}")
    print(f"最大值: {max_reward:.4f}")
    print(f"均值: {np.mean(rewards):.4f}")
    print(f"标准差: {np.std(rewards):.4f}")
    
    print(f"\n正则化后rewards统计信息:")
    print(f"均值: {mean_reward:.4f}")
    print(f"标准差: {std_reward:.4f}")
    
    # 计算每个样本的方差
    sample_variances = []
    with open(file_path, 'r') as f:
        for line in f:
            data = json.loads(line)
            if 'rewards' in data:
                sample_rewards = np.array(data['rewards'])
                # 对每个样本的rewards进行正则化
                sample_min = np.min(sample_rewards)
                sample_max = np.max(sample_rewards)
                sample_normalized = (sample_rewards - sample_min) / (sample_max - sample_min + 1e-8)
                # 计算方差
                sample_variance = np.var(sample_normalized)
                sample_variances.append(sample_variance)
    
    # 计算样本方差的统计信息
    mean_sample_variance = np.mean(sample_variances)
    std_sample_variance = np.std(sample_variances)
    
    print(f"\n每个样本rewards方差的统计信息:")
    print(f"样本数量: {len(sample_variances)}")
    print(f"方差平均值: {mean_sample_variance:.4f}")
    print(f"方差标准差: {std_sample_variance:.4f}")
    print(f"最小方差: {np.min(sample_variances):.4f}")
    print(f"最大方差: {np.max(sample_variances):.4f}")

if __name__ == "__main__":
    file_path = "/nobackup2/taoleitian/rm/rewards/data_with_rewards.jsonl"
    calculate_rewards_variance(file_path) 