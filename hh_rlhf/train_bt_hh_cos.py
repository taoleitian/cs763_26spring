import os
os.environ['HF_HOME'] = "/nobackup2/taoleitian/HF"
os.environ['CUDA_VISIBLE_DEVICES'] = "1,2,3,4"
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

def compute_cosine_similarity(features1, features2):
    """
    计算两组特征之间的cosine similarity
    
    参数:
        features1: 第一组特征，形状为 [n_samples, n_layers, feature_dim] 或 [n_samples, feature_dim]
        features2: 第二组特征，形状为 [n_samples, n_layers, feature_dim] 或 [n_samples, feature_dim]
        
    返回:
        similarities: 形状为 [n_samples] 的cosine similarity数组
    """
    # 确保输入是numpy数组
    features1 = np.array(features1)
    features2 = np.array(features2)
    
    # 如果特征是3D的，使用最后一层
    if len(features1.shape) == 3:
        features1 = features1[:, -1, :]
    if len(features2.shape) == 3:
        features2 = features2[:, -1, :]
    
    # 计算cosine similarity
    similarities = np.sum(features1 * features2, axis=1) / (
        np.sqrt(np.sum(features1**2, axis=1)) * np.sqrt(np.sum(features2**2, axis=1))
    )
    return similarities

def select_samples_by_cosine(positive_features, negative_features, min_percentile, max_percentile):
    """
    根据cosine similarity的百分比排名选择样本
    
    参数:
        positive_features: 正例特征，形状为 [n_samples, n_layers, feature_dim] 或 [n_samples, feature_dim]
        negative_features: 负例特征，形状为 [n_samples, n_layers, feature_dim] 或 [n_samples, feature_dim]
        min_percentile: cosine similarity的最小百分位数（0-100）
        max_percentile: cosine similarity的最大百分位数（0-100）
        
    返回:
        selected_pos_features: 选择的正例特征
        selected_neg_features: 选择的负例特征
    """
    # 计算cosine similarity
    similarities = compute_cosine_similarity(positive_features, negative_features)
    
    # 计算百分位数阈值
    min_threshold = np.percentile(similarities, min_percentile)
    max_threshold = np.percentile(similarities, max_percentile)
    
    # 根据阈值范围选择样本
    mask = (similarities >= min_threshold) & (similarities <= max_threshold)
    
    # 根据特征维度选择样本
    if len(positive_features.shape) == 3:  # 3D特征
        selected_pos_features = positive_features[mask]
        selected_neg_features = negative_features[mask]
    else:  # 2D特征
        selected_pos_features = positive_features[mask]
        selected_neg_features = negative_features[mask]
    
    print(f"原始样本数: {len(positive_features)}")
    print(f"选择后样本数: {len(selected_pos_features)}")
    print(f"选择的样本比例: {len(selected_pos_features)/len(positive_features):.2%}")
    print(f"选择的样本cosine similarity范围: [{min_threshold:.3f}, {max_threshold:.3f}]")
    print(f"对应的百分位数范围: [{min_percentile:.1f}, {max_percentile:.1f}]")
    print(f"选择样本的平均cosine similarity: {np.mean(similarities[mask]):.3f}")
    print(f"选择样本的cosine similarity标准差: {np.std(similarities[mask]):.3f}")
    
    return selected_pos_features, selected_neg_features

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
    奖励模型，输出一个标量reward值
    """
    def __init__(self, input_dim, hidden_dim=256, dropout_rate=0.0):
        super(RewardModel, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, 1)
        )
    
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
                       early_stopping_patience=5, output_dir="reward_model_results", num_pairs=None):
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
    model = RewardModel(input_dim, hidden_dim, dropout_rate).to(device)
    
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
    
    # 将成对比较结果保存到评估结果文件
    os.makedirs(output_dir, exist_ok=True)
    with open(f'{output_dir}/evaluation_results.txt', 'w') as f:
        f.write(f"成对比较准确率: {pair_accuracy:.4f} (基于{len(indices)}对样本)\n")
    
    # 保存预测值和真值
    predictions_data = {
        'positive_rewards': all_pos_rewards,
        'negative_rewards': all_neg_rewards,
        'ground_truth': [1] * len(indices)  # 正例的真值为1
    }
    
    np.savez(f'{output_dir}/pair_predictions.npz', **predictions_data)
    print(f"成对比较的预测值和真值已保存到 '{output_dir}/pair_predictions.npz'")
    
    return {
        'pair_accuracy': pair_accuracy
    }

def evaluate_best_of_n(model, test_features, golden_rewards=None, output_dir="best_of_n_results"):
    """
    评估模型在多响应数据上的表现
    
    参数:
        model: 训练好的奖励模型
        test_features: 测试集特征，形状为 [n_samples, n_responses, dim]
        golden_rewards: 真实的reward值，形状为 [n_samples, n_responses]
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
    
    # 计算每个样本的每个响应的奖励值
    all_predicted_rewards = []
    
    print("计算所有响应的预测奖励值...")
    for i in tqdm(range(n_samples)):
        sample_rewards = []
        
        for j in range(n_responses):
            # 获取特征
            feature = test_features[i, j]
            
            # 计算奖励值
            reward = model(torch.FloatTensor(feature).unsqueeze(0).to(device)).item()
            sample_rewards.append(reward)
        
        all_predicted_rewards.append(sample_rewards)
    
    all_predicted_rewards = np.array(all_predicted_rewards)
    
    # 对每个样本，找到预测reward最高的回答
    print("评估模型选择的回答的golden reward...")
    
    correct_count = 0
    top_predictions = []
    best_of_n_results = []
    selected_golden_rewards = []
    
    # 用于计算ECE的数据
    ece_data = {
        'predicted_probs': [],  # 预测概率
        'actual_correct': [],   # 实际是否正确
        'golden_rewards': []    # 实际golden rewards
    }
    
    for i in range(n_samples):
        # 获取该样本的所有响应的预测奖励值和真实奖励值
        sample_predicted_rewards = all_predicted_rewards[i]
        sample_golden_rewards = golden_rewards[i] if golden_rewards is not None else None
        
        # 找到预测奖励值最高的响应的索引
        top_idx = np.argmax(sample_predicted_rewards)
        top_predictions.append(top_idx)
        
        # 计算预测概率（使用sigmoid函数）
        max_reward = sample_predicted_rewards[top_idx]
        predicted_prob = 1 / (1 + np.exp(-max_reward))
        
        # 记录被选中回答的golden reward
        if sample_golden_rewards is not None:
            selected_golden_reward = sample_golden_rewards[top_idx]
            selected_golden_rewards.append(selected_golden_reward)
            
            # 判断选择是否正确（golden reward是否最高）
            is_correct = selected_golden_reward == np.max(sample_golden_rewards)
            
            # 收集ECE计算所需的数据
            ece_data['predicted_probs'].append(predicted_prob)
            ece_data['actual_correct'].append(is_correct)
            ece_data['golden_rewards'].append(selected_golden_reward)
        
        # 保存该样本的结果
        sample_result = {
            'sample_id': i,
            'predicted_rewards': sample_predicted_rewards.tolist(),
            'golden_rewards': sample_golden_rewards.tolist() if sample_golden_rewards is not None else None,
            'top_prediction_idx': int(top_idx),
            'selected_golden_reward': float(selected_golden_reward) if sample_golden_rewards is not None else None,
            'top_predicted_reward': float(sample_predicted_rewards[top_idx]),
            'predicted_prob': float(predicted_prob)
        }
        best_of_n_results.append(sample_result)
    
    # 计算平均golden reward
    if len(selected_golden_rewards) > 0:
        mean_golden_reward = np.mean(selected_golden_rewards)
        print(f"\n模型选择的回答的平均golden reward: {mean_golden_reward:.4f}")
    
    # 计算ECE
    if len(ece_data['predicted_probs']) > 0:
        n_bins = 10  # 分箱数量
        bin_edges = np.linspace(0, 1, n_bins + 1)
        
        # 将预测概率分配到对应的bin中
        bin_indices = np.digitize(ece_data['predicted_probs'], bin_edges) - 1
        bin_indices = np.clip(bin_indices, 0, n_bins - 1)
        
        # 计算每个bin的统计信息
        bin_stats = {}
        for bin_idx in range(n_bins):
            mask = bin_indices == bin_idx
            if np.any(mask):
                bin_probs = np.array(ece_data['predicted_probs'])[mask]
                bin_correct = np.array(ece_data['actual_correct'])[mask]
                bin_size = len(bin_probs)
                
                bin_stats[bin_idx] = {
                    'size': bin_size,
                    'mean_prob': np.mean(bin_probs),
                    'mean_correct': np.mean(bin_correct),
                    'confidence': np.mean(bin_probs),
                    'accuracy': np.mean(bin_correct)
                }
        
        # 计算ECE
        ece = 0
        total_samples = len(ece_data['predicted_probs'])
        
        for bin_idx in range(n_bins):
            if bin_idx in bin_stats:
                stats = bin_stats[bin_idx]
                bin_weight = stats['size'] / total_samples
                bin_ece = bin_weight * abs(stats['confidence'] - stats['accuracy'])
                ece += bin_ece
        
        print(f"\nECE (Expected Calibration Error): {ece:.4f}")
        
        # 保存ECE相关的详细信息
        ece_results = {
            'ece': float(ece),
            'bin_stats': bin_stats,
            'total_samples': total_samples
        }
        
        # 将ECE结果保存到文件
        with open(f'{output_dir}/ece_results.json', 'w') as f:
            json.dump(ece_results, f, indent=2)
        
        # 绘制可靠性图
        plt.figure(figsize=(10, 6))
        confidences = []
        accuracies = []
        bin_sizes = []
        
        for bin_idx in range(n_bins):
            if bin_idx in bin_stats:
                stats = bin_stats[bin_idx]
                confidences.append(stats['confidence'])
                accuracies.append(stats['accuracy'])
                bin_sizes.append(stats['size'])
        
        plt.plot(confidences, accuracies, 'b-', label='Accuracy')
        plt.plot([0, 1], [0, 1], 'r--', label='Perfect Calibration')
        plt.xlabel('Confidence')
        plt.ylabel('Accuracy')
        plt.title('Reliability Diagram')
        plt.legend()
        plt.grid(True)
        plt.savefig(f'{output_dir}/reliability_diagram.png', dpi=300)
        plt.close()
    
    # 记录结果
    results = {
        'mean_golden_reward': mean_golden_reward if len(selected_golden_rewards) > 0 else None,
        'selected_golden_rewards': selected_golden_rewards,
        'predictions': {
            'top_indices': top_predictions,
            'predicted_rewards': all_predicted_rewards.tolist()
        }
    }
    
    # 如果有ECE结果，添加到结果中
    if len(ece_data['predicted_probs']) > 0:
        results['ece'] = ece
    
    # 保存详细结果
    with open(f'{output_dir}/best_of_n_results.txt', 'w') as f:
        f.write("Best-of-N 评估结果\n")
        f.write("=" * 50 + "\n\n")
        if len(selected_golden_rewards) > 0:
            f.write(f"模型选择的回答的平均golden reward: {mean_golden_reward:.4f}\n")
            f.write(f"样本数量: {len(selected_golden_rewards)}\n")
        if len(ece_data['predicted_probs']) > 0:
            f.write(f"ECE (Expected Calibration Error): {ece:.4f}\n")
    
    # 保存预测值和真值
    predictions_data = {
        'predicted_rewards': all_predicted_rewards,
        'golden_rewards': golden_rewards,
        'top_predictions': top_predictions,
        'selected_golden_rewards': selected_golden_rewards,
        'ece_data': ece_data
    }
    
    np.savez(f'{output_dir}/best_of_n_predictions.npz', **predictions_data)
    
    # 保存详细的best-of-n结果
    with open(f'{output_dir}/best_of_n_detailed_results.json', 'w') as f:
        json.dump({
            'model_results': best_of_n_results,
            'mean_golden_reward': float(mean_golden_reward) if len(selected_golden_rewards) > 0 else None,
            'sample_count': len(selected_golden_rewards),
            'ece': float(ece) if len(ece_data['predicted_probs']) > 0 else None
        }, f, indent=2)
    
    print(f"Best-of-N的预测值和真值已保存到 '{output_dir}/best_of_n_predictions.npz'")
    print(f"详细的Best-of-N结果已保存到 '{output_dir}/best_of_n_detailed_results.json'")
    
    return results

def main():
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='训练Bradley-Terry奖励模型')
    parser.add_argument('--train_size', type=float, default=100.0, 
                        help='训练样本数量，单位为k (千)。例如：10表示10k个数据，0.1表示100个数据，-1表示使用全部数据。')
    parser.add_argument('--batch_size', type=int, default=512, 
                        help='训练批次大小')
    parser.add_argument('--epochs', type=int, default=50, 
                        help='训练轮数')
    parser.add_argument('--lr', type=float, default=1e-4, 
                        help='学习率')
    parser.add_argument('--hidden_dim', type=int, default=256, 
                        help='隐藏层维度')
    parser.add_argument('--dropout', type=float, default=0.1, 
                        help='Dropout比率')
    parser.add_argument('--seed', type=int, default=100,
                        help='随机种子，用于确保实验可重复性')
    parser.add_argument('--cos_min_percentile', type=float, default=45.0,
                        help='cosine similarity的最小百分位数（0-100）')
    parser.add_argument('--cos_max_percentile', type=float, default=50.0,
                        help='cosine similarity的最大百分位数（0-100）')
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
    
    # 添加cosine similarity百分位数相关的信息到输出目录名
    cos_str = f"_cos_p{args.cos_min_percentile:.0f}_{args.cos_max_percentile:.0f}"
    output_dir = f"reward_model_results_{sample_size_str}{cos_str}"
    best_of_n_dir = f"best_of_n_results_{sample_size_str}{cos_str}"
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
        f.write(f"Cosine Similarity百分位数范围: [{args.cos_min_percentile:.1f}, {args.cos_max_percentile:.1f}]\n")
        f.write(f"训练时间: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # 加载特征
    print("加载特征文件...")
    
    # 加载合并的特征文件
    train_features = np.load("/nobackup2/taoleitian/rm/embeddings/hh_rlhf/llama_sft_100k/train.npy").astype(np.float32)
    test_features = np.load("/nobackup2/taoleitian/rm/embeddings/hh_rlhf/llama_sft_100k/test.npy").astype(np.float32)
    print(f"测试集特征形状: {test_features.shape}")
    print(f"训练集特征形状: {train_features.shape}")
    
    # 加载多响应测试特征（用于best-of-n评估）
    multi_response_features_file = '/nobackup2/taoleitian/rm/embeddings/hh_rlhf/llama_sft_100k/multi_response/multi_response_embeddings.npy'
    multi_response_rewards_file = '/nobackup2/taoleitian/rm/embeddings/hh_rlhf/llama_sft_100k/multi_response/multi_response_rewards.npy'
    
    multi_response_features = np.load(multi_response_features_file)
    multi_response_rewards = np.load(multi_response_rewards_file)
    
    print(f"多响应测试特征形状: {multi_response_features.shape}")
    print(f"多响应测试golden rewards形状: {multi_response_rewards.shape}")
    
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
    
    # 根据cosine similarity百分位数选择样本
    if args.cos_min_percentile != 0.0 or args.cos_max_percentile != 100.0:
        print(f"\n根据cosine similarity百分位数范围选择样本 [{args.cos_min_percentile:.1f}, {args.cos_max_percentile:.1f}]...")
        train_positive_features, train_negative_features = select_samples_by_cosine(
            train_positive_features, 
            train_negative_features, 
            args.cos_min_percentile,
            args.cos_max_percentile
        )
    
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
        output_dir=output_dir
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
    best_of_n_results = evaluate_best_of_n(
        model, 
        multi_response_features_last_layer, 
        golden_rewards=multi_response_rewards,  # 使用golden rewards
        output_dir=best_of_n_dir
    )
    
    # 打印最终结果
    print("\n最终结果:")
    print(f"奖励模型成对比较准确率: {bt_results['pair_accuracy']:.4f}")
    
    # 打印平均golden reward
    if 'mean_golden_reward' in best_of_n_results and best_of_n_results['mean_golden_reward'] is not None:
        print(f"模型选择的回答的平均golden reward: {best_of_n_results['mean_golden_reward']:.4f}")

if __name__ == "__main__":
    main() 