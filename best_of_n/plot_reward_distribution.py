import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

def load_rewards(file_path):
    rewards_by_index = {}
    with open(file_path, 'r') as f:
        for line in f:
            data = json.loads(line)
            model_rewards = data['model_rewards']
            for idx, reward in enumerate(model_rewards):
                if idx >= 2:  # 只保留第3个位置及之后的数据
                    if idx not in rewards_by_index:
                        rewards_by_index[idx] = []
                    rewards_by_index[idx].append(reward)
    return rewards_by_index

def plot_reward_distribution(chosen_file, rejected_file):
    # 加载数据
    chosen_rewards = load_rewards(chosen_file)
    rejected_rewards = load_rewards(rejected_file)
    
    # 计算每个位置的均值
    chosen_means = [np.mean(rewards) for idx, rewards in sorted(chosen_rewards.items())]
    rejected_means = [np.mean(rewards) for idx, rewards in sorted(rejected_rewards.items())]
    
    # 创建图表
    plt.figure(figsize=(12, 6))
    
    # 准备数据点
    x = np.array(range(len(chosen_means)))
    y_chosen = np.array(chosen_means)
    y_rejected = np.array(rejected_means)
    
    # 计算拟合线
    slope_chosen, intercept_chosen, r_value_chosen, p_value_chosen, std_err_chosen = stats.linregress(x, y_chosen)
    slope_rejected, intercept_rejected, r_value_rejected, p_value_rejected, std_err_rejected = stats.linregress(x, y_rejected)
    
    # 绘制原始数据点
    plt.plot(x, y_chosen, 'b-', label='Chosen', marker='o')
    plt.plot(x, y_rejected, 'r-', label='Rejected', marker='o')
    
    # 绘制拟合线
    plt.plot(x, slope_chosen * x + intercept_chosen, 'b--', label=f'Chosen Fit (R²={r_value_chosen**2:.3f})')
    plt.plot(x, slope_rejected * x + intercept_rejected, 'r--', label=f'Rejected Fit (R²={r_value_rejected**2:.3f})')
    
    # 设置图表属性
    plt.title('Reward Distribution with token reduction')
    plt.xlabel('Position Index')
    plt.ylabel('Mean Reward')
    plt.legend()
    plt.grid(True)
    
    # 保存图表
    plt.savefig('reward_distribution.png')
    plt.close()
    
    # 打印数值和拟合信息
    print("\nChosen means by position:")
    for idx, mean in enumerate(chosen_means):
        print(f"Position {idx + 2}: {mean:.4f}")
    
    print("\nRejected means by position:")
    for idx, mean in enumerate(rejected_means):
        print(f"Position {idx + 2}: {mean:.4f}")
    
    print("\nFitting Information:")
    print(f"Chosen - Slope: {slope_chosen:.4f}, R²: {r_value_chosen**2:.4f}")
    print(f"Rejected - Slope: {slope_rejected:.4f}, R²: {r_value_rejected**2:.4f}")

if __name__ == "__main__":
    chosen_file = "/nobackup2/taoleitian/rm/rewards/hh_rlhf/decompose_token/chosen_16.jsonl"
    rejected_file = "/nobackup2/taoleitian/rm/rewards/hh_rlhf/decompose_token/rejected_16.jsonl"
    plot_reward_distribution(chosen_file, rejected_file) 