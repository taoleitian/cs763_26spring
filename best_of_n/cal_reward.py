import json
import numpy as np

# 文件路径
filepath = "/nobackup2/taoleitian/rm/rewards/hh_rlhf/meta_llama_3.1_1b_10k_lp_10epoch.jsonl"

# 存储处理后的数据和所有记录的 normalized_rewards
processed_data = []
all_normalized_rewards = []

with open(filepath, 'r', encoding='utf-8') as f:
    for line in f:
        # 加载每行 JSON
        record = json.loads(line)
        
        # 获取 rewards 数组
        rewards = record.get("model_rewards", [])
        if not rewards:
            continue

        # 计算最小值和最大值
        min_reward = min(rewards)
        max_reward = max(rewards)
        
        # 如果最小值和最大值相等，避免除0（此时全为同一值，统一设为0）
        if max_reward == min_reward:
            normalized_rewards = [0 for _ in rewards]
        else:
            normalized_rewards = [(r - min_reward) / (max_reward - min_reward) for r in rewards]
        
        # 将归一化结果存回 record 中
        record["normalized_rewards"] = normalized_rewards
        
        # 将当前记录的 normalized_rewards 加入整体列表
        all_normalized_rewards.extend(normalized_rewards)
        
        processed_data.append(record)

# 计算所有记录中 normalized_rewards 的整体均值和方差
if all_normalized_rewards:
    overall_mean = float(np.mean(all_normalized_rewards))
    overall_variance = float(np.var(all_normalized_rewards))
else:
    overall_mean = overall_variance = None

print("整体 normalized_rewards 的均值:", overall_mean)
print("整体 normalized_rewards 的方差:", overall_variance)

# 如有需要，可以输出或保存处理后的数据
# for record in processed_data:
#     print(json.dumps(record, ensure_ascii=False, indent=2))
