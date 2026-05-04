import numpy as np
import json
from scipy import stats
import torch
from torch.nn.functional import cosine_similarity

def load_rewards(jsonl_path):
    reward_diffs = []
    chosen_greater_count = 0
    total_count = 0
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for line in f:
            data = json.loads(line)
            chosen_reward = data['reward_chosen']
            rejected_reward = data['reward_rejected']
            diff = abs(chosen_reward - rejected_reward)
            reward_diffs.append(diff)
            if chosen_reward > rejected_reward:
                chosen_greater_count += 1
            total_count += 1
    chosen_greater_ratio = chosen_greater_count / total_count if total_count > 0 else 0
    return np.array(reward_diffs), chosen_greater_ratio

def compute_cosine_sims(embeddings):
    # embeddings shape: (2299, 2, n_layer, feature)
    cosine_sims = []
    for i in range(len(embeddings)):
        # 对每一层计算cosine similarity
        layer_sims = []
        for layer in range(embeddings.shape[2]):
            pos = embeddings[i, 0, layer]  # positive embedding
            neg = embeddings[i, 1, layer]  # negative embedding
            sim = cosine_similarity(
                torch.tensor(pos).unsqueeze(0), 
                torch.tensor(neg).unsqueeze(0)
            ).item()
            layer_sims.append(sim)
        # 取所有层的平均值作为这对数据的相似度
        cosine_sims.append(np.mean(layer_sims))
    return np.array(cosine_sims)

def main():
    # 加载数据
    jsonl_path = '/u/l/e/leitiantao/public/npos/dataset_process/ds_path/acemath/math/test_with_reward.jsonl'
    npy_path = '/nobackup2/taoleitian/rm/embeddings/base/qwen_base/test_2k.npy'
    
    reward_diffs, chosen_greater_ratio = load_rewards(jsonl_path)
    print(f"Chosen reward 大于 Rejected reward 的比例: {chosen_greater_ratio:.2%}")
    
    embeddings = np.load(npy_path)
    print(embeddings.shape)
    # 计算cosine similarities
    cosine_sims = compute_cosine_sims(embeddings)
    
    # 确保两个数组长度相同
    min_len = min(len(reward_diffs), len(cosine_sims))
    reward_diffs = reward_diffs[:min_len]
    cosine_sims = cosine_sims[:min_len]
    
    # 计算Pearson相关系数
    correlation, p_value = stats.pearsonr(reward_diffs, cosine_sims)
    
    print(f"Pearson相关系数: {correlation:.4f}")
    print(f"P值: {p_value:.4f}")
    
    # 计算Spearman相关系数
    spearman_corr, spearman_p = stats.spearmanr(reward_diffs, cosine_sims)
    print(f"Spearman相关系数: {spearman_corr:.4f}")
    print(f"Spearman P值: {spearman_p:.4f}")

if __name__ == "__main__":
    main() 