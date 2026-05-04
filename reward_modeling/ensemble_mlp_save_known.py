#!/usr/bin/env python
"""
synthetic_mlp_ensemble_test_bestofn.py

该脚本分别独立训练三类MLP奖励模型：
  1. 原始模型（仅用已知正负样本对训练）
  2. 合成模型（仅用合成负样本训练）
  3. 组合模型（用已知样本与合成负样本的并集训练）

训练过程中各模型互不干扰，测试阶段除了使用pairwise方式计算准确率外，
还利用multi_response_features和对应的multi_response_scores采用best-of-n方式评估模型。
在测试时，对于每个模型类型，不同种子下的预测结果将ensemble（按样本奖励均值）以计算ensemble后的准确率，
并最终将各种子下的准确率和ensemble后的准确率写入txt文件。
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from tqdm import tqdm
import faiss
import random
import argparse

# --------------------- 工具函数 ---------------------
def set_seed(seed=1000):
    """设置随机种子，确保实验可重复性"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    print(f"随机种子设为 {seed}")

class BradleyTerryDataset(Dataset):
    """
    用于Bradley-Terry模型的Dataset，将正负样本按索引配对
    """
    def __init__(self, positive_features, negative_features, num_pairs=None):
        self.positive_features = positive_features.astype(np.float32)
        self.negative_features = negative_features.astype(np.float32)
        assert len(positive_features) == len(negative_features), "正负样本数量必须相等"
        self.indices = list(range(len(positive_features)))
        if num_pairs is not None and num_pairs < len(self.indices):
            self.indices = self.indices[:num_pairs]
    
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        index = self.indices[idx]
        return (torch.tensor(self.positive_features[index], dtype=torch.float32),
                torch.tensor(self.negative_features[index], dtype=torch.float32))

class RewardModel(nn.Module):
    """
    MLP奖励模型，输入特征经过隐藏层后输出一个标量奖励
    """
    def __init__(self, input_dim, hidden_dim=256, dropout_rate=0.2):
        super(RewardModel, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim // 2, 1)
        )
    
    def forward(self, x):
        return self.model(x).squeeze()

def bradley_terry_loss(reward_pos, reward_neg, lambda_reg=1e-4):
    """
    Bradley-Terry损失 + 奖励正则项
    $$ Loss = -\\log(\\sigma(reward_{pos}-reward_{neg})) + \\lambda(\\mathbb{E}[reward_{pos}^2]+\\mathbb{E}[reward_{neg}^2]) $$
    """
    logits = reward_pos - reward_neg
    loss = -torch.mean(torch.log(torch.sigmoid(logits)))
    reg = lambda_reg * (torch.mean(reward_pos**2) + torch.mean(reward_neg**2))
    return loss + reg

def synthesize_negatives_from_known_pairs(known_positives, known_negatives, target_positives, k=1, 
                                          neighbor_strategy='top', percentiles=None, output_dir="synthetic_results"):
    """
    根据已知正负样本对计算转移向量，然后为目标正样本生成合成负样本。
    若设置percentiles，则对每个目标正样本在不同百分位上生成合成负样本。
    """
    os.makedirs(output_dir, exist_ok=True)
    known_positives = known_positives.astype(np.float32)
    known_negatives = known_negatives.astype(np.float32)
    target_positives = target_positives.astype(np.float32)
    
    print("计算转移向量...")
    transfer_vectors = known_positives - known_negatives
    # 特征归一化
    known_pos_norm = np.linalg.norm(known_positives, axis=1, keepdims=True)
    known_pos_normalized = known_positives / known_pos_norm
    target_pos_norm = np.linalg.norm(target_positives, axis=1, keepdims=True)
    target_pos_normalized = target_positives / target_pos_norm
    
    print("构造Faiss索引...")
    dim = known_pos_normalized.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(known_pos_normalized)
    pool_size = len(known_positives)
    similarities, indices = index.search(target_pos_normalized, pool_size)
    all_selected_indices = []
    
    if percentiles is not None:
        n_targets = len(target_positives)
        n_percentiles = len(percentiles)
        synthetic_negatives = np.zeros((n_targets * n_percentiles, target_positives.shape[1]))
        target_indices = np.repeat(np.arange(n_targets), n_percentiles)
        for i in range(n_targets):
            candidate_indices = indices[i]
            for p_idx, percentile in enumerate(percentiles):
                percentile_idx = int(np.round((pool_size - 1) * (percentile / 100)))
                start_idx = max(0, min(percentile_idx, pool_size - k))
                selected = candidate_indices[start_idx:start_idx + k]
                avg_vector = np.mean(transfer_vectors[selected], axis=0)
                synthetic_negatives[i * n_percentiles + p_idx] = target_positives[i] - avg_vector
            all_selected_indices.append(selected)
    else:
        synthetic_negatives = np.zeros_like(target_positives)
        target_indices = np.arange(len(target_positives))
        for i in range(len(target_positives)):
            candidate_indices = indices[i]
            if neighbor_strategy == 'top':
                selected = candidate_indices[:k]
            elif neighbor_strategy == 'bottom':
                selected = candidate_indices[-k:]
            elif neighbor_strategy == 'middle':
                start = (pool_size - k) // 2
                selected = candidate_indices[start:start + k]
            else:
                raise ValueError("邻居选择策略无效")
            all_selected_indices.append(selected)
            avg_vector = np.mean(transfer_vectors[selected], axis=0)
            synthetic_negatives[i] = target_positives[i] - avg_vector
    
    all_selected_indices = np.array(all_selected_indices)
    return synthetic_negatives, all_selected_indices, target_indices

def train_reward_model(train_positive, train_negative, val_positive, val_negative,
                       batch_size=64, epochs=50, lr=1e-4, hidden_dim=256, dropout_rate=0.2,
                       early_stopping_patience=5, output_dir="reward_model_results", num_pairs=None,
                       lambda_reg=1e-4):
    """
    单独训练一个Bradley-Terry奖励模型，采用奖励正则化
    """
    os.makedirs(output_dir, exist_ok=True)
    train_positive = train_positive.astype(np.float32)
    train_negative = train_negative.astype(np.float32)
    val_positive = val_positive.astype(np.float32)
    val_negative = val_negative.astype(np.float32)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    
    train_dataset = BradleyTerryDataset(train_positive, train_negative, num_pairs)
    val_dataset = BradleyTerryDataset(val_positive, val_negative, num_pairs)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    input_dim = train_positive.shape[1]
    model = RewardModel(input_dim, hidden_dim, dropout_rate).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    best_val_acc = 0.0
    patience_counter = 0
    best_model_state = None
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for pos_batch, neg_batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]"):
            pos_batch, neg_batch = pos_batch.to(device), neg_batch.to(device)
            optimizer.zero_grad()
            reward_pos = model(pos_batch)
            reward_neg = model(neg_batch)
            loss = bradley_terry_loss(reward_pos, reward_neg, lambda_reg)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)
        
        model.eval()
        correct = 0
        total = 0
        for pos_batch, neg_batch in tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} [Val]"):
            pos_batch, neg_batch = pos_batch.to(device), neg_batch.to(device)
            with torch.no_grad():
                reward_pos = model(pos_batch)
                reward_neg = model(neg_batch)
            correct += torch.sum(reward_pos > reward_neg).item()
            total += pos_batch.size(0)
        val_acc = correct / total
        print(f"Epoch {epoch+1}: Train Loss = {train_loss:.4f}, Val Acc = {val_acc:.4f}")
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_state = model.state_dict()
            patience_counter = 0
        else:
            patience_counter += 1
        if patience_counter >= early_stopping_patience:
            print("Early stopping触发")
            break
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    torch.save(best_model_state, os.path.join(output_dir, "reward_model.pt"))
    return model

def evaluate_reward_model(model, test_positive, test_negative, output_dir="reward_model_results"):
    """
    在测试集上通过pairwise比较评估模型，返回准确率及正负样本的奖励值
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    test_positive = test_positive.astype(np.float32)
    test_negative = test_negative.astype(np.float32)
    test_pos_tensor = torch.tensor(test_positive, dtype=torch.float32).to(device)
    test_neg_tensor = torch.tensor(test_negative, dtype=torch.float32).to(device)
    with torch.no_grad():
        rewards_pos = model(test_pos_tensor).cpu().numpy()
        rewards_neg = model(test_neg_tensor).cpu().numpy()
    correct = np.sum(rewards_pos > rewards_neg)
    acc = correct / len(test_positive)
    return acc, rewards_pos, rewards_neg

def evaluate_best_of_n(model, test_features, scores=None, best_of_n=1, output_dir="best_of_n_results"):
    """
    评估best-of-n的准确率
    
    参数:
        model: 训练好的奖励模型
        test_features: 测试集特征，形状为 [n_samples, n_responses, n_layers, dim] 或 [n_samples, n_responses, dim]
        scores: 分数数组，形状为 [n_samples, n_responses]，值为0或1，表示每个响应是否为正例
        best_of_n: best-of-n中n的值
        output_dir: 输出目录
    
    返回:
        results: 包含评估指标的字典
    """
    os.makedirs(output_dir, exist_ok=True)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    
    # 确保输入数据是float32类型
    test_features = test_features.astype(np.float32)
    
    # 处理四维特征，取最后一层
    if len(test_features.shape) == 4:
        n_samples, n_responses, n_layers, feature_dim = test_features.shape
        # 取最后一层特征
        test_features = test_features[:, :, -1, :]
    else:
        n_samples, n_responses, feature_dim = test_features.shape
    
    print(f"样本数: {n_samples}, 每个样本的响应数: {n_responses}, 特征维度: {feature_dim}")
    
    if scores is None:
        print("未提供scores，假设每个样本的第一个响应是正例，其余是负例")
        scores = np.zeros((n_samples, n_responses), dtype=int)
        scores[:, 0] = 1
    else:
        print(f"使用提供的scores，形状: {scores.shape}")
    
    all_rewards = []
    
    print("计算所有响应的奖励值...")
    for i in tqdm(range(n_samples)):
        sample_rewards = []
        for j in range(n_responses):
            feature = test_features[i, j]
            with torch.no_grad():
                reward = model(torch.tensor(feature, dtype=torch.float32).unsqueeze(0).to(device)).item()
            sample_rewards.append(reward)
        all_rewards.append(sample_rewards)
    
    all_rewards = np.array(all_rewards)
    
    n = best_of_n
    print(f"评估 best-of-{n}...")
    
    correct_count = 0
    for i in range(n_samples):
        sample_rewards = all_rewards[i]
        sample_scores = scores[i]
        reward_score_pairs = list(zip(sample_rewards, sample_scores))
        sorted_pairs = sorted(reward_score_pairs, key=lambda x: x[0], reverse=True)
        top_n = sorted_pairs[:n]
        if any(score == 1 for _, score in top_n):
            correct_count += 1
    
    accuracy = correct_count / n_samples
    
    results = {
        'accuracy': accuracy,
        'correct_count': correct_count,
        'total_count': n_samples,
        'best_of_n_accuracy': accuracy,
        'all_rewards': all_rewards  # 返回所有奖励值，便于后续ensemble
    }
    
    with open(f'{output_dir}/best_of_n_results.txt', 'w') as f:
        f.write("Best-of-N 准确率评估\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Best-of-{n}:\n")
        f.write(f"  准确率: {accuracy:.4f}\n")
        f.write(f"  正确数量: {correct_count} / {n_samples}\n")
    
    print(f"Best-of-N 评估结果已保存到 '{output_dir}/best_of_n_results.txt'")
    print(f"Best-of-{n} 准确率: {accuracy:.4f}")
    
    return results

def evaluate_ensemble_best_of_n(models_rewards, scores, best_of_n=1, output_dir="ensemble_best_of_n_results"):
    """
    基于多个模型的奖励值进行ensemble后的best-of-n评估
    
    参数:
        models_rewards: 字典，键为模型类型，值为该类型下所有模型对所有样本的奖励值列表
                       形状为 [n_models, n_samples, n_responses]
        scores: 分数数组，形状为 [n_samples, n_responses]，值为0或1，表示每个响应是否为正例
        best_of_n: best-of-n中n的值
        output_dir: 输出目录
    
    返回:
        results: 包含评估指标的字典
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 合并所有模型类型的奖励值
    all_model_rewards = []
    for model_type, rewards_list in models_rewards.items():
        all_model_rewards.extend(rewards_list)
    
    all_model_rewards = np.array(all_model_rewards)  # [n_total_models, n_samples, n_responses]
    n_models, n_samples, n_responses = all_model_rewards.shape
    
    print(f"Ensemble评估: 总模型数: {n_models}, 样本数: {n_samples}, 每个样本的响应数: {n_responses}")
    
    # 对每个模型的奖励值进行0-1正则化
    normalized_rewards = np.zeros_like(all_model_rewards)
    for i in range(n_models):
        for j in range(n_samples):
            model_sample_rewards = all_model_rewards[i, j]
            min_reward = np.min(model_sample_rewards)
            max_reward = np.max(model_sample_rewards)
            if max_reward > min_reward:  # 避免除以零
                normalized_rewards[i, j] = (model_sample_rewards - min_reward) / (max_reward - min_reward)
            else:
                normalized_rewards[i, j] = np.zeros_like(model_sample_rewards)
    
    # 计算ensemble后的奖励值（所有模型的平均）
    ensemble_rewards = np.mean(normalized_rewards, axis=0)  # [n_samples, n_responses]
    
    n = best_of_n
    print(f"评估ensemble后的 best-of-{n}...")
    
    correct_count = 0
    for i in range(n_samples):
        sample_rewards = ensemble_rewards[i]
        sample_scores = scores[i]
        reward_score_pairs = list(zip(sample_rewards, sample_scores))
        sorted_pairs = sorted(reward_score_pairs, key=lambda x: x[0], reverse=True)
        top_n = sorted_pairs[:n]
        if any(score == 1 for _, score in top_n):
            correct_count += 1
    
    accuracy = correct_count / n_samples
    
    results = {
        'accuracy': accuracy,
        'correct_count': correct_count,
        'total_count': n_samples,
        'ensemble_best_of_n_accuracy': accuracy
    }
    
    with open(f'{output_dir}/ensemble_best_of_n_results.txt', 'w') as f:
        f.write("Ensemble Best-of-N 准确率评估\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Ensemble Best-of-{n}:\n")
        f.write(f"  准确率: {accuracy:.4f}\n")
        f.write(f"  正确数量: {correct_count} / {n_samples}\n")
    
    print(f"Ensemble Best-of-N 评估结果已保存到 '{output_dir}/ensemble_best_of_n_results.txt'")
    print(f"Ensemble Best-of-{n} 准确率: {accuracy:.4f}")
    
    return results

# --------------------- 主流程 ---------------------
def main():
    parser = argparse.ArgumentParser(description="独立训练模型，测试时采用best-of-n评估（使用multi_response_features）")
    parser.add_argument('--seeds', type=str, default="101,102,103", help="用逗号分隔的随机种子列表")
    parser.add_argument('--n_known_pairs', type=int, default=100, help="已知样本对数量")
    parser.add_argument('--k', type=int, default=10, help="合成负样本时邻居数量")
    parser.add_argument('--lr', type=float, default=1e-4, help="学习率")
    parser.add_argument('--hidden_dim', type=int, default=256, help="隐藏层维度")
    parser.add_argument('--dropout_rate', type=float, default=0.0, help="Dropout比例")
    parser.add_argument('--batch_size', type=int, default=128, help="合成/组合模型的batch size")
    parser.add_argument('--original_batch_size', type=int, default=32, help="原始模型的batch size")
    parser.add_argument('--patience', type=int, default=5, help="Early stopping耐心值")
    parser.add_argument('--epochs', type=int, default=1, help="最大训练epoch")
    parser.add_argument('--lambda_reg', type=float, default=1e-4, help="奖励正则化系数")
    parser.add_argument('--output_dir', type=str, default="ensemble_results", help="输出目录")
    parser.add_argument('--neighbor_strategy', type=str, default="top", choices=["top", "middle", "bottom"],
                        help="邻居选择策略")
    parser.add_argument('--percentiles', type=str, default=None,
                        help="逗号分隔的百分位列表（若设置，则覆盖neighbor_strategy）")
    parser.add_argument('--multi_response_features', type=str, default='/nobackup2/taoleitian/rm/embeddings/qwen_multi_step/math_code_embeddings.npy', help='Path to multi-response features file')
    parser.add_argument('--multi_response_scores', type=str, default='/nobackup2/taoleitian/rm/embeddings/qwen_multi_step/math_code_scores.npy', help='Path to multi-response scores file')
    parser.add_argument('--best_of_n', type=int, default=1, help="best-of-n中n的值")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    seed_list = [int(s) for s in args.seeds.split(',')]

    # --------------------- 数据加载 ---------------------
    print("加载训练和测试特征...")
    # 请修改以下路径为实际数据路径
    train_features = np.load('/nobackup2/taoleitian/rm/embeddings/qwen_instruct/train_100k.npy').astype(np.float32)
    test_features = np.load('/nobackup2/taoleitian/rm/embeddings/qwen_instruct/test_2K_MathQwen25.npy').astype(np.float32)
    # 假设特征形状为 [n_samples, 2, n_layers, feature_dim]，取最后一层
    last_layer = -1
    train_positive_features = train_features[:, 0][:, last_layer, :]
    train_negative_features = train_features[:, 1][:, last_layer, :]
    test_positive_features = test_features[:, 0][:, last_layer, :]
    test_negative_features = test_features[:, 1][:, last_layer, :]

    total_samples = len(train_positive_features)
    # 固定种子选取已知样本对（所有种子共用）
    np.random.seed(40)
    known_indices = np.random.choice(total_samples, args.n_known_pairs, replace=False)
    known_positives = train_positive_features[known_indices]
    known_negatives = train_negative_features[known_indices]
    # 剩余样本用于生成合成负样本
    available_indices = np.setdiff1d(np.arange(total_samples), known_indices)
    target_positives = train_positive_features[available_indices]

    # 处理percentiles参数
    percentiles = None
    if args.percentiles is not None:
        percentiles = [float(p) for p in args.percentiles.split(',')]
        print(f"使用百分位：{percentiles}")

    synthetic_negatives, _, _ = synthesize_negatives_from_known_pairs(
        known_positives, known_negatives, target_positives,
        k=args.k, neighbor_strategy=args.neighbor_strategy,
        percentiles=percentiles, output_dir=args.output_dir
    )
    if percentiles is not None:
        # 当每个正样本生成多个负样本时，正样本需重复扩展以匹配负样本数量
        expanded_target_positives = np.repeat(target_positives, len(percentiles), axis=0)
    else:
        expanded_target_positives = target_positives

    # 加载multi_response_features及可选的multi_response_scores（若未提供，默认第一个响应为正例）
    print("加载multi_response数据...")
    multi_response_features = np.load(args.multi_response_features).astype(np.float32)
    if args.multi_response_scores is not None:
        multi_response_scores = np.load(args.multi_response_scores)
    else:
        multi_response_scores = None

    # --------------------- 保存各模型类型的结果 ---------------------
    results_dict = {"original": {}, "synthetic": {}, "combined": {}}
    # 保存各模型类型在测试集上pairwise的奖励结果，便于后续ensemble
    ensemble_preds = {"original": {"pos": [], "neg": []},
                      "synthetic": {"pos": [], "neg": []},
                      "combined": {"pos": [], "neg": []}}
    # 保存best-of-n评估结果（每个种子的预测结果，用于ensemble）
    ensemble_bestofn = {"original": [], "synthetic": [], "combined": []}
    # 保存每个模型对multi_response_features的奖励值，用于后续ensemble
    all_model_rewards = {"original": [], "synthetic": [], "combined": []}

    # --------------------- 针对每个随机种子分别训练 ---------------------
    for seed in seed_list:
        print(f"\n===== 运行种子 {seed} =====")
        set_seed(seed)
        
        # 原始模型：仅用已知正负样本对训练
        print("训练原始模型...")
        original_out_dir = os.path.join(args.output_dir, f"original_seed{seed}")
        os.makedirs(original_out_dir, exist_ok=True)
        original_model = train_reward_model(
            known_positives, known_negatives,
            test_positive_features, test_negative_features,
            batch_size=args.original_batch_size,
            epochs=args.epochs,
            lr=args.lr,
            hidden_dim=args.hidden_dim,
            dropout_rate=args.dropout_rate,
            early_stopping_patience=args.patience,
            output_dir=original_out_dir,
            lambda_reg=args.lambda_reg
        )
        orig_acc, orig_rewards_pos, orig_rewards_neg = evaluate_reward_model(
            original_model, test_positive_features, test_negative_features,
            output_dir=original_out_dir
        )
        results_dict["original"][seed] = orig_acc
        ensemble_preds["original"]["pos"].append(orig_rewards_pos)
        ensemble_preds["original"]["neg"].append(orig_rewards_neg)
        bestofn_orig = evaluate_best_of_n(original_model, multi_response_features,
                                          scores=multi_response_scores,
                                          best_of_n=args.best_of_n,
                                          output_dir=os.path.join(original_out_dir, "best_of_n"))
        ensemble_bestofn["original"].append(bestofn_orig["best_of_n_accuracy"])
        all_model_rewards["original"].append(bestofn_orig["all_rewards"])
        print(f"种子 {seed} 原始模型 best-of-{args.best_of_n} 准确率: {bestofn_orig['best_of_n_accuracy']:.4f}")
        
        # 合成模型：仅用合成负样本训练
        print("训练合成模型...")
        synthetic_out_dir = os.path.join(args.output_dir, f"synthetic_seed{seed}")
        os.makedirs(synthetic_out_dir, exist_ok=True)
        synthetic_model = train_reward_model(
            expanded_target_positives, synthetic_negatives,
            test_positive_features, test_negative_features,
            batch_size=args.batch_size,
            epochs=args.epochs,
            lr=args.lr,
            hidden_dim=args.hidden_dim,
            dropout_rate=args.dropout_rate,
            early_stopping_patience=args.patience,
            output_dir=synthetic_out_dir,
            lambda_reg=args.lambda_reg
        )
        synth_acc, synth_rewards_pos, synth_rewards_neg = evaluate_reward_model(
            synthetic_model, test_positive_features, test_negative_features,
            output_dir=synthetic_out_dir
        )
        results_dict["synthetic"][seed] = synth_acc
        ensemble_preds["synthetic"]["pos"].append(synth_rewards_pos)
        ensemble_preds["synthetic"]["neg"].append(synth_rewards_neg)
        bestofn_synth = evaluate_best_of_n(synthetic_model, multi_response_features,
                                           scores=multi_response_scores, 
                                           best_of_n=args.best_of_n,
                                           output_dir=os.path.join(synthetic_out_dir, "best_of_n"))
        ensemble_bestofn["synthetic"].append(bestofn_synth["best_of_n_accuracy"])
        all_model_rewards["synthetic"].append(bestofn_synth["all_rewards"])
        print(f"种子 {seed} 合成模型 best-of-{args.best_of_n} 准确率: {bestofn_synth['best_of_n_accuracy']:.4f}")
        
        # 组合模型：用已知样本与合成负样本的并集训练
        print("训练组合模型...")
        combined_out_dir = os.path.join(args.output_dir, f"combined_seed{seed}")
        os.makedirs(combined_out_dir, exist_ok=True)
        if percentiles is not None:
            combined_positives = np.vstack([known_positives, expanded_target_positives])
            combined_negatives = np.vstack([known_negatives, synthetic_negatives])
        else:
            combined_positives = np.vstack([known_positives, target_positives])
            combined_negatives = np.vstack([known_negatives, synthetic_negatives])
        combined_model = train_reward_model(
            combined_positives, combined_negatives,
            test_positive_features, test_negative_features,
            batch_size=args.batch_size,
            epochs=args.epochs,
            lr=args.lr,
            hidden_dim=args.hidden_dim,
            dropout_rate=args.dropout_rate,
            early_stopping_patience=args.patience,
            output_dir=combined_out_dir,
            lambda_reg=args.lambda_reg
        )
        comb_acc, comb_rewards_pos, comb_rewards_neg = evaluate_reward_model(
            combined_model, test_positive_features, test_negative_features,
            output_dir=combined_out_dir
        )
        results_dict["combined"][seed] = comb_acc
        ensemble_preds["combined"]["pos"].append(comb_rewards_pos)
        ensemble_preds["combined"]["neg"].append(comb_rewards_neg)
        bestofn_comb = evaluate_best_of_n(combined_model, multi_response_features,
                                          scores=multi_response_scores, 
                                          best_of_n=args.best_of_n,
                                          output_dir=os.path.join(combined_out_dir, "best_of_n"))
        ensemble_bestofn["combined"].append(bestofn_comb["best_of_n_accuracy"])
        all_model_rewards["combined"].append(bestofn_comb["all_rewards"])
        print(f"种子 {seed} 组合模型 best-of-{args.best_of_n} 准确率: {bestofn_comb['best_of_n_accuracy']:.4f}")

    # --------------------- 测试时ensemble（pairwise方式） ---------------------
    def compute_ensemble_accuracy(rewards_list_pos, rewards_list_neg):
        ensemble_pos = np.mean(np.stack(rewards_list_pos, axis=0), axis=0)
        ensemble_neg = np.mean(np.stack(rewards_list_neg, axis=0), axis=0)
        correct = np.sum(ensemble_pos > ensemble_neg)
        return correct / len(ensemble_pos)
    
    ensemble_orig_acc = compute_ensemble_accuracy(ensemble_preds["original"]["pos"], ensemble_preds["original"]["neg"])
    ensemble_synth_acc = compute_ensemble_accuracy(ensemble_preds["synthetic"]["pos"], ensemble_preds["synthetic"]["neg"])
    ensemble_comb_acc = compute_ensemble_accuracy(ensemble_preds["combined"]["pos"], ensemble_preds["combined"]["neg"])
    
    # --------------------- 执行ensemble best-of-n评估 ---------------------
    # 1. 同一类型模型的ensemble
    ensemble_bestofn_results = {}
    for model_type in ["original", "synthetic", "combined"]:
        ensemble_bestofn_results[model_type] = evaluate_ensemble_best_of_n(
            {model_type: all_model_rewards[model_type]},
            multi_response_scores,
            best_of_n=args.best_of_n,
            output_dir=os.path.join(args.output_dir, f"{model_type}_ensemble_best_of_n")
        )
    
    # 2. 所有模型的ensemble
    all_models_ensemble_result = evaluate_ensemble_best_of_n(
        all_model_rewards,
        multi_response_scores,
        best_of_n=args.best_of_n,
        output_dir=os.path.join(args.output_dir, "all_models_ensemble_best_of_n")
    )
    
    # --------------------- 保存结果 ---------------------
    out_path = os.path.join(args.output_dir, "ensemble_evaluation.txt")
    with open(out_path, "w") as f:
        f.write("【各模型类型的单模型pairwise准确率】\n")
        for model_type in ["original", "synthetic", "combined"]:
            f.write(f"\n【{model_type}模型】\n")
            for seed in sorted(results_dict[model_type].keys()):
                f.write(f"  种子 {seed}: pairwise准确率 = {results_dict[model_type][seed]:.4f}\n")
        f.write("\n【测试时ensemble后的pairwise准确率】\n")
        f.write(f"  原始模型 Ensemble Accuracy: {ensemble_orig_acc:.4f}\n")
        f.write(f"  合成模型 Ensemble Accuracy: {ensemble_synth_acc:.4f}\n")
        f.write(f"  组合模型 Ensemble Accuracy: {ensemble_comb_acc:.4f}\n")
        f.write("\n【各模型类型的best-of-n单模型准确率】\n")
        for model_type in ["original", "synthetic", "combined"]:
            f.write(f"  {model_type}模型: {np.mean(ensemble_bestofn[model_type]):.4f} (各种子best-of-{args.best_of_n}准确率均值)\n")
        f.write("\n【各模型类型内部ensemble后的best-of-n准确率】\n")
        for model_type in ["original", "synthetic", "combined"]:
            f.write(f"  {model_type}模型: {ensemble_bestofn_results[model_type]['ensemble_best_of_n_accuracy']:.4f}\n")
        f.write("\n【所有模型ensemble后的best-of-n准确率】\n")
        f.write(f"  所有模型: {all_models_ensemble_result['ensemble_best_of_n_accuracy']:.4f}\n")
    print(f"\n结果已保存至 {out_path}")

if __name__ == "__main__":
    main()
