import os
os.environ['HF_HOME'] = "/nobackup2/taoleitian/HF"
os.environ['CUDA_VISIBLE_DEVICES'] = "0,3,4,5,6"
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, Dataset
import matplotlib.pyplot as plt
import os
from sklearn.metrics import accuracy_score, precision_recall_curve, auc, roc_curve, roc_auc_score
from tqdm import tqdm
import argparse
import datetime
import random
import json

def set_seed(seed=1000):
    """
    设置随机种子以确保实验可重复性
    
    参数:
        seed: 随机种子值
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    print(f"随机种子设置为 {seed} 以确保实验可重复性")

class BradleyTerryDataset(Dataset):
    """
    用于Bradley-Terry模型的数据集
    将正负例特征按照索引一一对应配对
    """
    def __init__(self, positive_features, negative_features, num_pairs=None):
        self.positive_features = positive_features
        self.negative_features = negative_features
        
        # 确保正负例数量相同
        assert len(positive_features) == len(negative_features), "正例和负例数量必须相同"
        
        # 直接按索引配对，每个正例对应相同索引的负例
        # 这与原始的PairDataset类的逻辑一致，每个样本都有一个索引index，并且正负样本是成对的
        self.indices = list(range(len(positive_features)))
        
        # 如果指定了对数限制，则只取前num_pairs个
        if num_pairs is not None and num_pairs < len(self.indices):
            self.indices = self.indices[:num_pairs]
    
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        index = self.indices[idx]
        return self.positive_features[index], self.negative_features[index]

class RewardModel(nn.Module):
    """
    奖励模型
    """
    def __init__(self, input_dim, hidden_dim=256, dropout_rate=0.0, num_layers=2):
        super(RewardModel, self).__init__()
        
        # 构建层列表
        layers = []
        
        # 添加输入层
        layers.append(nn.Linear(input_dim, hidden_dim,bias=False))
        layers.append(nn.ReLU())
        layers.append(nn.Dropout(dropout_rate))
        
        # 根据层数添加中间层
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            #layers.append(nn.ReLU())
            #layers.append(nn.Dropout(dropout_rate))
        
        # 添加输出层
        layers.append(nn.Linear(hidden_dim, 1))
        
        self.model = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.model(x).squeeze()

def bradley_terry_loss(reward_pos, reward_neg):
    """
    Bradley-Terry模型的损失函数
    
    参数:
        reward_pos: 正例的奖励值
        reward_neg: 负例的奖励值
        
    返回:
        损失值
    """
    # 计算正例相对于负例的偏好概率
    logits = reward_pos - reward_neg
    loss = -torch.mean(torch.log(torch.sigmoid(logits)))
    return loss

def train_reward_model(train_positive, train_negative, val_positive=None, val_negative=None, 
                       batch_size=64, epochs=50, lr=1e-4, hidden_dim=256, dropout_rate=0.0, 
                       early_stopping_patience=5, output_dir="reward_model_results", num_pairs=None,
                       num_layers=2):
    """
    训练Bradley-Terry奖励模型
    
    参数:
        train_positive: 训练集正例特征
        train_negative: 训练集负例特征
        val_positive: 验证集正例特征，如果为None则从训练集中划分
        val_negative: 验证集负例特征，如果为None则从训练集中划分
        batch_size: 批次大小
        epochs: 训练轮数
        lr: 学习率
        hidden_dim: 隐藏层维度
        dropout_rate: Dropout比率
        early_stopping_patience: 早停耐心值
        output_dir: 输出目录
        num_pairs: 训练时使用的正负例对数量，如果为None则使用所有可能的配对
        num_layers: MLP的层数（1-3）
    
    返回:
        训练好的模型
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    
    # 准备训练数据
    if val_positive is None or val_negative is None:
        # 从训练集中划分验证集
        val_ratio = 0.1
        val_pos_size = int(len(train_positive) * val_ratio)
        val_neg_size = int(len(train_negative) * val_ratio)
        
        val_positive = train_positive[-val_pos_size:]
        val_negative = train_negative[-val_neg_size:]
        
        train_positive = train_positive[:-val_pos_size]
        train_negative = train_negative[:-val_neg_size]
    
    # 创建数据集和数据加载器
    train_dataset = BradleyTerryDataset(train_positive, train_negative, num_pairs=num_pairs)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    val_dataset = BradleyTerryDataset(val_positive, val_negative, num_pairs=num_pairs // 10 if num_pairs else None)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    
    # 创建模型
    input_dim = train_positive.shape[1]
    model = RewardModel(input_dim, hidden_dim, dropout_rate, num_layers).to(device)
    
    # 定义优化器
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    # 训练模型
    best_val_loss = float('inf')
    patience_counter = 0
    train_losses = []
    val_losses = []
    
    print(f"开始训练，共{epochs}个epoch，每个epoch约{len(train_loader)}个batch")
    
    for epoch in range(epochs):
        # 训练阶段
        model.train()
        train_loss = 0.0
        
        for pos_inputs, neg_inputs in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]"):
            pos_inputs, neg_inputs = pos_inputs.to(device), neg_inputs.to(device)
            
            # 前向传播
            reward_pos = model(pos_inputs)
            reward_neg = model(neg_inputs)
            
            # 计算损失
            loss = bradley_terry_loss(reward_pos, reward_neg)
            
            # 反向传播和优化
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * pos_inputs.size(0)
        
        train_loss /= len(train_loader.dataset)
        train_losses.append(train_loss)
        
        # 验证阶段
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for pos_inputs, neg_inputs in tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} [Val]"):
                pos_inputs, neg_inputs = pos_inputs.to(device), neg_inputs.to(device)
                
                # 前向传播
                reward_pos = model(pos_inputs)
                reward_neg = model(neg_inputs)
                
                # 计算损失
                loss = bradley_terry_loss(reward_pos, reward_neg)
                
                val_loss += loss.item() * pos_inputs.size(0)
                
                # 计算准确率（正例奖励值应该大于负例）
                val_correct += torch.sum(reward_pos > reward_neg).item()
                val_total += pos_inputs.size(0)
        
        val_loss /= len(val_loader.dataset)
        val_losses.append(val_loss)
        val_accuracy = val_correct / val_total
        
        print(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, Val Accuracy: {val_accuracy:.4f}")
        
        # 早停
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            # 保存最佳模型
            torch.save(model.state_dict(), f"{output_dir}/best_model.pt")
        else:
            patience_counter += 1
            if patience_counter >= early_stopping_patience:
                print(f"Early stopping at epoch {epoch+1}")
                break
    
    # 绘制损失曲线
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='训练损失')
    plt.plot(val_losses, label='验证损失')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('训练和验证损失曲线')
    plt.legend()
    plt.grid(True)
    plt.savefig(f"{output_dir}/loss_curve.png", dpi=300)
    plt.close()
    
    # 加载最佳模型
    model.load_state_dict(torch.load(f"{output_dir}/best_model.pt"))
    
    return model

def evaluate_reward_model(model, test_positive, test_negative, output_dir="reward_model_results"):
    """
    评估奖励模型
    
    参数:
        model: 训练好的模型
        test_positive: 测试集正例特征
        test_negative: 测试集负例特征
        output_dir: 输出目录
    """
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 确保正负例数量相同
    assert len(test_positive) == len(test_negative), "测试集正例和负例数量必须相同"
    
    # 计算成对比较的准确率
    print("计算成对比较的准确率...")
    
    # 直接按索引配对，每个正例对应相同索引的负例
    indices = list(range(len(test_positive)))
    
    # 计算每对的奖励值
    pair_correct = 0
    
    # 保存预测值和真值
    all_pos_rewards = []
    all_neg_rewards = []
    
    for index in tqdm(indices):
        pos_reward = model(torch.FloatTensor(test_positive[index:index+1]).to(device)).item()
        neg_reward = model(torch.FloatTensor(test_negative[index:index+1]).to(device)).item()
        
        all_pos_rewards.append(pos_reward)
        all_neg_rewards.append(neg_reward)
        
        if pos_reward > neg_reward:
            pair_correct += 1
    
    pair_accuracy = pair_correct / len(indices)
    
    print(f"成对比较准确率: {pair_accuracy:.4f} (基于{len(indices)}对样本)")
    
    # 计算正则化后的reward统计信息
    print("\n计算正则化后的reward统计信息...")
    
    # 将所有reward合并成一个数组
    all_rewards = np.array(all_pos_rewards + all_neg_rewards)
    
    # 计算0-1正则化
    min_reward = np.min(all_rewards)
    max_reward = np.max(all_rewards)
    normalized_rewards = (all_rewards - min_reward) / (max_reward - min_reward + 1e-8)
    
    # 计算统计信息
    mean_reward = np.mean(normalized_rewards)
    std_reward = np.std(normalized_rewards)
    
    print(f"正则化后reward的均值: {mean_reward:.4f}")
    print(f"正则化后reward的标准差: {std_reward:.4f}")
    
    # 将成对比较结果保存到评估结果文件
    os.makedirs(output_dir, exist_ok=True)
    with open(f'{output_dir}/evaluation_results.txt', 'w') as f:
        f.write(f"成对比较准确率: {pair_accuracy:.4f} (基于{len(indices)}对样本)\n")
        f.write(f"\n正则化后的reward统计信息:\n")
        f.write(f"均值: {mean_reward:.4f}\n")
        f.write(f"标准差: {std_reward:.4f}\n")
    
    # 保存预测值和真值
    predictions_data = {
        'positive_rewards': all_pos_rewards,
        'negative_rewards': all_neg_rewards,
        'ground_truth': [1] * len(indices),  # 正例的真值为1
        'normalized_rewards': normalized_rewards,
        'reward_stats': {
            'mean': float(mean_reward),
            'std': float(std_reward),
            'min': float(min_reward),
            'max': float(max_reward)
        }
    }
    
    np.savez(f'{output_dir}/pair_predictions.npz', **predictions_data)
    print(f"成对比较的预测值和真值已保存到 '{output_dir}/pair_predictions.npz'")
    
    return {
        'pair_accuracy': pair_accuracy,
        'reward_stats': {
            'mean': mean_reward,
            'std': std_reward,
            'min': min_reward,
            'max': max_reward
        }
    }

def evaluate_best_of_n(model, test_features, scores=None, output_dir="best_of_n_results"):
    """
    评估模型在多响应数据上的准确率，计算top1准确率和AUROC
    
    参数:
        model: 训练好的奖励模型
        test_features: 测试集特征，形状为 [n_samples, n_responses, dim]
        scores: 分数数组，形状为 [n_samples, n_responses]，值为0或1，表示每个响应是否为正例
        output_dir: 输出目录
    
    返回:
        results: 包含评估指标的字典
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 获取样本数和每个样本的响应数
    n_samples, n_responses, feature_dim = test_features.shape
    print(f"样本数: {n_samples}, 每个样本的响应数: {n_responses}, 特征维度: {feature_dim}")
    
    # 如果没有提供scores，则假设所有样本的第一个响应是正例，其余是负例
    if scores is None:
        print("未提供scores，假设每个样本的第一个响应是正例，其余是负例")
        scores = np.zeros((n_samples, n_responses), dtype=int)
        scores[:, 0] = 1
    else:
        print(f"使用提供的scores，形状: {scores.shape}")
    
    # 计算baseline：如果始终选择第一个回答的正确率
    first_answer_correct = 0
    for i in range(n_samples):
        if scores[i, 0] == 1:
            first_answer_correct += 1
    
    first_answer_accuracy = first_answer_correct / n_samples
    print(f"Baseline - 始终选择第一个回答的正确率: {first_answer_accuracy:.4f} ({first_answer_correct}/{n_samples})")
    
    # 计算major vote baseline
    major_vote_correct = 0
    major_vote_predictions = []
    
    for i in range(n_samples):
        # 获取该样本的所有响应的真实标签
        sample_scores = scores[i]
        
        # 计算标记为1的响应数量和标记为0的响应数量
        positive_count = np.sum(sample_scores == 1)
        negative_count = np.sum(sample_scores == 0)
        
        # 如果标记为1的响应数量多于标记为0的响应数量，则major vote判断为正确
        if positive_count > negative_count:
            major_vote_correct += 1
            # 随机选择一个标记为1的响应作为预测
            positive_indices = np.where(sample_scores == 1)[0]
            major_vote_idx = np.random.choice(positive_indices)
        else:
            # 随机选择一个标记为0的响应作为预测
            negative_indices = np.where(sample_scores == 0)[0]
            if len(negative_indices) > 0:
                major_vote_idx = np.random.choice(negative_indices)
            else:
                # 如果没有标记为0的响应，随机选择一个响应
                major_vote_idx = np.random.randint(0, n_responses)
        
        major_vote_predictions.append(major_vote_idx)
    
    major_vote_accuracy = major_vote_correct / n_samples
    print(f"Baseline - Major Vote正确率: {major_vote_accuracy:.4f} ({major_vote_correct}/{n_samples})")
    
    # 计算每个样本的每个响应的奖励值
    all_rewards = []
    
    print("计算所有响应的奖励值...")
    for i in tqdm(range(n_samples)):
        sample_rewards = []
        
        for j in range(n_responses):
            # 获取特征
            feature = test_features[i, j]
            
            # 计算奖励值
            reward = model(torch.FloatTensor(feature).unsqueeze(0).to(device)).item()
            sample_rewards.append(reward)
        
        all_rewards.append(sample_rewards)
    
    all_rewards = np.array(all_rewards)
    
    # 计算AUROC
    print("\n计算AUROC...")
    # 将rewards和scores展平成一维数组
    flat_rewards = all_rewards.flatten()
    flat_scores = scores.flatten()
    
    # 计算ROC曲线和AUROC
    fpr, tpr, _ = roc_curve(flat_scores, flat_rewards)
    auroc = roc_auc_score(flat_scores, flat_rewards)
    print(f"AUROC: {auroc:.4f}")
    
    # 绘制ROC曲线
    plt.figure(figsize=(8, 8))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUROC = {auroc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.savefig(f'{output_dir}/roc_curve.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 计算正则化后的reward统计信息
    print("\n计算正则化后的reward统计信息...")
    
    # 将所有reward展平成一个数组
    flattened_rewards = all_rewards.flatten()
    
    # 计算0-1正则化
    min_reward = np.min(flattened_rewards)
    max_reward = np.max(flattened_rewards)
    normalized_rewards = (flattened_rewards - min_reward) / (max_reward - min_reward + 1e-8)
    
    # 计算统计信息
    mean_reward = np.mean(normalized_rewards)
    std_reward = np.std(normalized_rewards)
    
    # 计算每个样本的多个embedding的方差
    print("\n计算每个样本的多个embedding方差...")
    sample_variances = []
    for i in range(n_samples):
        # 获取当前样本的所有embedding的reward
        sample_rewards = normalized_rewards[i * n_responses:(i + 1) * n_responses]
        # 计算方差
        sample_variance = np.var(sample_rewards)
        sample_variances.append(sample_variance)
    
    # 计算所有样本方差的平均值
    mean_sample_variance = np.mean(sample_variances)
    std_sample_variance = np.std(sample_variances)
    
    print(f"正则化后reward的均值: {mean_reward:.4f}")
    print(f"正则化后reward的标准差: {std_reward:.4f}")
    print(f"每个样本的多个embedding方差的平均值: {mean_sample_variance:.4f}")
    print(f"每个样本的多个embedding方差的标准差: {std_sample_variance:.4f}")
    
    # 只评估 top1 的准确率
    print("评估 top1 准确率...")
    
    correct_count = 0
    top_predictions = []
    best_of_n_results = []  # 保存每个样本的best-of-n结果
    
    # 用于计算ECE的数据
    confidences = []  # 存储预测的置信度
    accuracies = []   # 存储实际准确率
    
    for i in range(n_samples):
        # 获取该样本的所有响应的奖励值和正确标签
        sample_rewards = all_rewards[i]
        sample_scores = scores[i]

        # 找到奖励值最高的响应的索引
        top_idx = np.argmax(sample_rewards)
        top_predictions.append(top_idx)
        
        # 计算预测的置信度（使用softmax）
        rewards_exp = np.exp(sample_rewards)
        confidence = rewards_exp[top_idx] / np.sum(rewards_exp)
        confidences.append(confidence)
        
        # 检查该响应是否为正例
        is_correct = sample_scores[top_idx] == 1
        accuracies.append(1 if is_correct else 0)
        if is_correct:
            correct_count += 1
        
        # 计算该样本中标记为1和标记为0的响应数量
        positive_count = np.sum(sample_scores == 1)
        negative_count = np.sum(sample_scores == 0)
        
        # 保存该样本的best-of-n结果
        sample_result = {
            'sample_id': i,
            'rewards': sample_rewards.tolist(),
            'scores': sample_scores.tolist(),
            'top_prediction_idx': int(top_idx),
            'is_correct': bool(is_correct),
            'top_reward': float(sample_rewards[top_idx]),
            'confidence': float(confidence),
            'major_vote_idx': int(major_vote_predictions[i]),
            'positive_count': int(positive_count),
            'negative_count': int(negative_count),
            'major_vote_correct': bool(positive_count > negative_count)
        }
        best_of_n_results.append(sample_result)
        
    accuracy = correct_count / n_samples
    
    # 计算ECE
    print("\n计算Expected Calibration Error (ECE)...")
    n_bins = 10  # 将置信度分成10个区间
    bin_edges = np.linspace(0, 1, n_bins + 1)
    
    # 将confidences和accuracies转换为numpy数组
    confidences = np.array(confidences)
    accuracies = np.array(accuracies)
    
    # 计算每个样本属于哪个bin
    bin_indices = np.digitize(confidences, bin_edges) - 1
    
    ece = 0
    bin_stats = []
    
    for bin_idx in range(n_bins):
        # 获取当前bin的样本索引
        bin_mask = bin_indices == bin_idx
        if np.sum(bin_mask) == 0:
            continue
            
        # 计算当前bin的统计信息
        bin_conf = float(np.mean(confidences[bin_mask]))  # 转换为Python float
        bin_acc = float(np.mean(accuracies[bin_mask]))    # 转换为Python float
        bin_size = int(np.sum(bin_mask))                 # 转换为Python int
        
        # 计算当前bin的校准误差
        bin_error = float(abs(bin_conf - bin_acc))       # 转换为Python float
        bin_weight = float(bin_size / len(confidences))  # 转换为Python float
        ece += bin_error * bin_weight
        
        bin_stats.append({
            'bin_idx': int(bin_idx),                     # 转换为Python int
            'bin_start': float(bin_edges[bin_idx]),      # 转换为Python float
            'bin_end': float(bin_edges[bin_idx + 1]),    # 转换为Python float
            'confidence': bin_conf,
            'accuracy': bin_acc,
            'size': bin_size,
            'error': bin_error,
            'weight': bin_weight
        })
    
    print(f"ECE: {ece:.4f}")
    
    # 记录结果
    results = {
        'top1_accuracy': {
            'accuracy': float(accuracy),                  # 转换为Python float
            'correct_count': int(correct_count),          # 转换为Python int
            'total_count': int(n_samples)                 # 转换为Python int
        },
        'baseline_first_answer': {
            'accuracy': float(first_answer_accuracy),     # 转换为Python float
            'correct_count': int(first_answer_correct),   # 转换为Python int
            'total_count': int(n_samples)                 # 转换为Python int
        },
        'baseline_major_vote': {
            'accuracy': float(major_vote_accuracy),       # 转换为Python float
            'correct_count': int(major_vote_correct),     # 转换为Python int
            'total_count': int(n_samples)                 # 转换为Python int
        },
        'auroc': {
            'score': float(auroc),                       # 转换为Python float
            'fpr': fpr.tolist(),                        # 转换为Python list
            'tpr': tpr.tolist()                         # 转换为Python list
        },
        'calibration': {
            'ece': float(ece),                           # 转换为Python float
            'bin_stats': bin_stats
        }
    }
    
    # 保存准确率结果
    with open(f'{output_dir}/evaluation_results.txt', 'w') as f:
        f.write("评估结果\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Top1 准确率: {accuracy:.4f}\n")
        f.write(f"正确数量: {correct_count} / {n_samples}\n\n")
        f.write("AUROC评估\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"AUROC: {auroc:.4f}\n\n")
        f.write("Baseline 评估\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"始终选择第一个回答的正确率: {first_answer_accuracy:.4f}\n")
        f.write(f"正确数量: {first_answer_correct} / {n_samples}\n\n")
        f.write(f"Major Vote正确率 (标记为1的响应数量 > 标记为0的响应数量): {major_vote_accuracy:.4f}\n")
        f.write(f"正确数量: {major_vote_correct} / {n_samples}\n\n")
        f.write("校准评估\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Expected Calibration Error (ECE): {ece:.4f}\n\n")
        f.write("各区间统计信息:\n")
        for stat in bin_stats:
            f.write(f"区间 [{stat['bin_start']:.2f}, {stat['bin_end']:.2f}]:\n")
            f.write(f"  样本数量: {stat['size']}\n")
            f.write(f"  平均置信度: {stat['confidence']:.4f}\n")
            f.write(f"  实际准确率: {stat['accuracy']:.4f}\n")
            f.write(f"  校准误差: {stat['error']:.4f}\n")
            f.write(f"  权重: {stat['weight']:.4f}\n\n")
    
    # 保存预测值和真值
    predictions_data = {
        'all_rewards': all_rewards,
        'ground_truth_scores': scores,
        'top_predictions': top_predictions,
        'baseline_first_accuracy': first_answer_accuracy,
        'baseline_major_vote_accuracy': major_vote_accuracy,
        'major_vote_predictions': major_vote_predictions,
        'confidences': confidences,
        'accuracies': accuracies,
        'auroc': auroc,
        'roc_curve': {
            'fpr': fpr,
            'tpr': tpr
        },
        'ece': ece,
        'bin_stats': bin_stats,
        'normalized_rewards': normalized_rewards,
        'sample_variances': sample_variances,
        'reward_stats': {
            'mean': float(mean_reward),
            'std': float(std_reward),
            'min': float(min_reward),
            'max': float(max_reward),
            'mean_sample_variance': float(mean_sample_variance),
            'std_sample_variance': float(std_sample_variance)
        }
    }
    
    np.savez(f'{output_dir}/best_of_n_predictions.npz', **predictions_data)
    
    # 保存详细的best-of-n结果
    with open(f'{output_dir}/best_of_n_detailed_results.json', 'w') as f:
        json.dump({
            'model_results': best_of_n_results,
            'baseline_first_answer': {
                'accuracy': first_answer_accuracy,
                'correct_count': first_answer_correct,
                'total_count': n_samples
            },
            'baseline_major_vote': {
                'accuracy': major_vote_accuracy,
                'correct_count': major_vote_correct,
                'total_count': n_samples,
                'description': '标记为1的响应数量 > 标记为0的响应数量'
            },
            'auroc': {
                'score': auroc,
                'fpr': fpr.tolist(),
                'tpr': tpr.tolist()
            },
            'calibration': {
                'ece': ece,
                'bin_stats': bin_stats
            },
            'reward_stats': {
                'mean': float(mean_reward),
                'std': float(std_reward),
                'min': float(min_reward),
                'max': float(max_reward),
                'mean_sample_variance': float(mean_sample_variance),
                'std_sample_variance': float(std_sample_variance)
            }
        }, f, indent=2)
    
    print(f"Best-of-N的预测值和真值已保存到 '{output_dir}/best_of_n_predictions.npz'")
    print(f"详细的Best-of-N结果已保存到 '{output_dir}/best_of_n_detailed_results.json'")
    
    print(f"Top1 准确率: {accuracy:.4f} (正确: {correct_count}/{n_samples})")
    print(f"AUROC: {auroc:.4f}")
    print(f"Baseline - 始终选择第一个回答的正确率: {first_answer_accuracy:.4f} ({first_answer_correct}/{n_samples})")
    print(f"Baseline - Major Vote正确率 (标记为1的响应数量 > 标记为0的响应数量): {major_vote_accuracy:.4f} ({major_vote_correct}/{n_samples})")
    print(f"Expected Calibration Error (ECE): {ece:.4f}")
    print(f"评估结果已保存到 '{output_dir}/evaluation_results.txt'")
    
    return results

def main():
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='训练Bradley-Terry奖励模型')
    parser.add_argument('--train_size', type=float, default=5.0, 
                        help='训练样本数量，单位为k (千)。例如：10表示10k个数据，0.1表示100个数据，-1表示使用全部数据。')
    parser.add_argument('--batch_size', type=int, default=512, 
                        help='训练批次大小')
    parser.add_argument('--epochs', type=int, default=100, 
                        help='训练轮数')
    parser.add_argument('--lr', type=float, default=1e-4, 
                        help='学习率')
    parser.add_argument('--hidden_dim', type=int, default=256, 
                        help='隐藏层维度')
    parser.add_argument('--dropout', type=float, default=0.1, 
                        help='Dropout比率')
    parser.add_argument('--seed', type=int, default=1,
                        help='随机种子，用于确保实验可重复性')
    parser.add_argument('--num_layers', type=int, default=3,
                        choices=[1, 2, 3],
                        help='MLP的层数（1-3）')
    args = parser.parse_args()
    
    # 设置随机种子
    set_seed(args.seed)
    
    # 设置训练样本数量，单位为k (千)
    train_sample_size = args.train_size
    
    # 创建输出目录，包含训练样本数量信息
    if train_sample_size > 0:
        # 对于整数值，显示为"10k"；对于小数值，显示为"0.1k"
        if train_sample_size.is_integer():
            sample_size_str = f"{int(train_sample_size)}k"
        else:
            sample_size_str = f"{train_sample_size}k"
    else:
        sample_size_str = "all"
    
    output_dir = f"reward_model_results_{sample_size_str}"
    best_of_n_dir = f"best_of_n_results_{sample_size_str}"
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(best_of_n_dir, exist_ok=True)
    
    # 保存训练配置
    with open(f"{output_dir}/config.txt", "w") as f:
        if train_sample_size > 0:
            if train_sample_size.is_integer():
                f.write(f"训练样本数量: {int(train_sample_size)}k\n")
            else:
                f.write(f"训练样本数量: {train_sample_size}k\n")
        else:
            f.write(f"训练样本数量: 全部\n")
        f.write(f"批次大小: {args.batch_size}\n")
        f.write(f"训练轮数: {args.epochs}\n")
        f.write(f"学习率: {args.lr}\n")
        f.write(f"隐藏层维度: {args.hidden_dim}\n")
        f.write(f"Dropout比率: {args.dropout}\n")
        f.write(f"MLP层数: {args.num_layers}\n")
        f.write(f"训练时间: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # 加载特征
    print("加载特征文件...")
    
    # 加载合并的特征文件
    train_features = np.load("/nobackup2/taoleitian/rm/embeddings/base/qwen_base/train_100k.npy").astype(np.float32)
    test_features = np.load("/nobackup2/taoleitian/rm/embeddings/base/qwen_base/test_2k.npy").astype(np.float32)
    #train_features = np.load("/nobackup2/taoleitian/rm/embeddings/qwen_instruct/train_100k.npy")
    print(f"测试集特征形状: {test_features.shape}")
    print(f"训练集特征形状: {train_features.shape}")
    
    # 加载多响应测试特征（用于best-of-n评估）
    multi_response_features_file = '/nobackup2/taoleitian/rm/embeddings/base/qwen_base/multi_response/math_code_embeddings.npy'
    multi_response_scores_file = '/nobackup2/taoleitian/rm/embeddings/base/qwen_base/multi_response/math_code_scores.npy'
    
    multi_response_features = np.load(multi_response_features_file)
    multi_response_scores = np.load(multi_response_scores_file)
    
    print(f"多响应测试特征形状: {multi_response_features.shape}")
    print(f"多响应测试分数形状: {multi_response_scores.shape}")
    
    # 从合并特征中分离正例和负例
    # 检查测试特征的维度并相应地处理
    if len(test_features.shape) == 3:  # 形状为 (样本数, 正/负例, 特征维度)
        test_positive_features = test_features[:, 0, :]  # 提取所有测试集正例
        test_negative_features = test_features[:, 1, :]  # 提取所有测试集负例
    elif len(test_features.shape) == 4:  # 形状为 (样本数, 正/负例, 层数, 特征维度)
        test_positive_features = test_features[:, 0, :, :]  # 提取所有测试集正例
        test_negative_features = test_features[:, 1, :, :]  # 提取所有测试集负例
    else:
        raise ValueError(f"不支持的测试特征形状: {test_features.shape}")
    
    # 检查训练特征的维度并相应地处理
    if len(train_features.shape) == 3:  # 形状为 (样本数, 正/负例, 特征维度)
        train_positive_features = train_features[:, 0, :]  # 提取所有训练集正例
        train_negative_features = train_features[:, 1, :]  # 提取所有训练集负例
    elif len(train_features.shape) == 4:  # 形状为 (样本数, 正/负例, 层数, 特征维度)
        train_positive_features = train_features[:, 0, :, :]  # 提取所有训练集正例
        train_negative_features = train_features[:, 1, :, :]  # 提取所有训练集负例
    else:
        raise ValueError(f"不支持的训练特征形状: {train_features.shape}")
    
    # 根据train_sample_size选择训练样本数量
    if train_sample_size > 0:
        # 将k转换为实际样本数
        sample_count = int(train_sample_size * 1000)
        # 确保不超过可用样本数
        sample_count = min(sample_count, train_positive_features.shape[0])
        
        # 随机选择样本而不是取前若干个
        total_samples = train_positive_features.shape[0]
        random_indices = np.random.choice(total_samples, sample_count, replace=False)
        
        train_positive_features = train_positive_features[random_indices]
        train_negative_features = train_negative_features[random_indices]
        
        print(f"随机选择{train_sample_size}k个样本进行训练 (实际样本数: {sample_count})")
    else:
        print(f"使用全部训练样本: {train_positive_features.shape[0]}个")
    
    print(f"测试集Positive特征形状: {test_positive_features.shape}")
    print(f"测试集Negative特征形状: {test_negative_features.shape}")
    print(f"训练集Positive特征形状: {train_positive_features.shape}")
    print(f"训练集Negative特征形状: {train_negative_features.shape}")
    
    # 获取最后一层特征
    last_layer_idx = -1
    
    # 根据特征维度处理最后一层
    if len(test_positive_features.shape) == 3:  # 形状为 (样本数, 层数, 特征维度)
        test_positive_last_layer = test_positive_features[:, last_layer_idx, :]
        test_negative_last_layer = test_negative_features[:, last_layer_idx, :]
    elif len(test_positive_features.shape) == 2:  # 形状为 (样本数, 特征维度)
        test_positive_last_layer = test_positive_features
        test_negative_last_layer = test_negative_features
    else:
        raise ValueError(f"不支持的测试特征形状: {test_positive_features.shape}")
    
    if len(train_positive_features.shape) == 3:  # 形状为 (样本数, 层数, 特征维度)
        train_positive_last_layer = train_positive_features[:, last_layer_idx, :]
        train_negative_last_layer = train_negative_features[:, last_layer_idx, :]
    elif len(train_positive_features.shape) == 2:  # 形状为 (样本数, 特征维度)
        train_positive_last_layer = train_positive_features
        train_negative_last_layer = train_negative_features
    else:
        raise ValueError(f"不支持的训练特征形状: {train_positive_features.shape}")
    
    print(f"使用最后一层特征进行计算")
    
    # 训练奖励模型
    print("\n开始训练Bradley-Terry奖励模型...")
    model = train_reward_model(
        train_positive_last_layer, 
        train_negative_last_layer,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        hidden_dim=args.hidden_dim,
        dropout_rate=args.dropout,
        output_dir=output_dir,
        num_layers=args.num_layers
    )
    
    # 评估奖励模型
    print("\n评估奖励模型...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    
    # 传统的成对比较评估
    bt_results = evaluate_reward_model(model, test_positive_last_layer, test_negative_last_layer, output_dir)
    
    # 准备多响应测试数据用于best-of-n评估
    # 将特征reshape为 [n_samples, n_responses, dim]
    print(f"多响应特征原始形状: {multi_response_features.shape}")
    
    # 检查特征的形状，确保正确reshape
    if len(multi_response_features.shape) == 4:
        # 形状为 [n_samples, n_responses, n_layers, dim]
        n_samples, n_responses, n_layers, feature_dim = multi_response_features.shape
        # 使用最后一层特征
        multi_response_features_last_layer = multi_response_features[:, :, -1, :]
        print(f"使用最后一层特征，形状: {multi_response_features_last_layer.shape}")
    else:
        # 形状为 [n_samples, n_responses, dim]
        multi_response_features_last_layer = multi_response_features
    
    # Best-of-N评估
    print("\n进行Best-of-N评估...")
    best_of_n_results = evaluate_best_of_n(model, multi_response_features_last_layer, scores=multi_response_scores, output_dir=best_of_n_dir)
    
    # 打印最终结果
    print("\n最终结果:")
    print(f"奖励模型成对比较准确率: {bt_results['pair_accuracy']:.4f}")
    
    # 打印Top1的准确率结果
    top1_accuracy = best_of_n_results['top1_accuracy']['accuracy']
    print(f"Top1准确率: {top1_accuracy:.4f}")
    
    # 保存最终模型权重
    final_model_path = os.path.join(output_dir, "final_model.pt")
    torch.save(model.state_dict(), final_model_path)
    print(f"\n最终模型权重已保存到: {final_model_path}")

if __name__ == "__main__":
    main() 