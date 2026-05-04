import json
import numpy as np
from scipy import stats

def load_rewards(filepath,dict_name='model_rewards'):
    """加载reward文件并返回归一化后的rewards列表"""
    all_normalized_rewards = []
    
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            record = json.loads(line)
            rewards = record.get(dict_name, [])
            if not rewards:
                continue
                
            # 计算最小值和最大值
            min_reward = min(rewards)
            max_reward = max(rewards)
            
            # 归一化处理
            if max_reward == min_reward:
                normalized_rewards = [0 for _ in rewards]
            else:
                normalized_rewards = [(r - min_reward) / (max_reward - min_reward) for r in rewards]
            
            all_normalized_rewards.extend(normalized_rewards)
    
    return all_normalized_rewards

def calculate_correlation(rewards1, rewards2):
    """计算两组rewards之间的相关系数"""
    if len(rewards1) != len(rewards2):
        raise ValueError("两个reward列表长度不相等！")
    
    # 计算Pearson相关系数
    correlation, p_value = stats.pearsonr(rewards1, rewards2)
    return correlation, p_value

def main():
    # 两个reward文件的路径
    file1 = "/nobackup2/taoleitian/rm/rewards/hh_rlhf/meta_llama_3.1_1b_10k_lp.jsonl"  # 请替换为实际的文件路径
    #file2 = "/nobackup2/taoleitian/rm/rewards/hh_rlhf/meta_llama_3.1_1b_10k_lp.jsonl"  # 请替换为实际的文件路径
    file2 = "/nobackup2/taoleitian/rm/rewards/hh_rlhf/meta_llama_3.1_1b_10k_lp.jsonl"  # 请替换为实际的文件路径
    try:
        # 加载并处理两个文件的rewards
        rewards1 = load_rewards(file1,dict_name='golden_rewards')
        rewards2 = load_rewards(file2,dict_name='model_rewards')
        
        # 计算相关系数
        correlation, p_value = calculate_correlation(rewards1, rewards2)
        
        print(f"Pearson相关系数: {correlation:.4f}")
        print(f"P值: {p_value:.4f}")
        
        # 输出相关性强度的解释
        if abs(correlation) >= 0.8:
            strength = "很强"
        elif abs(correlation) >= 0.6:
            strength = "强"
        elif abs(correlation) >= 0.4:
            strength = "中等"
        elif abs(correlation) >= 0.2:
            strength = "弱"
        else:
            strength = "很弱"
        
        print(f"相关性强度: {strength}")
        print(f"相关性方向: {'正相关' if correlation > 0 else '负相关'}")
        
    except Exception as e:
        print(f"发生错误: {str(e)}")

if __name__ == "__main__":
    main() 