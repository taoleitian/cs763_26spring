import os
os.environ['HF_HOME'] = "/nobackup2/taoleitian/HF"
os.environ['CUDA_VISIBLE_DEVICES'] = "1,2,3"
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

class PointwiseDataset(Dataset):
    """
    用于Pointwise模型的数据集
    正例标签为1，负例标签为0
    """
    def __init__(self, features, labels, num_samples=None):
        self.features = features
        self.labels = labels
        
        # 确保特征和标签数量相同
        assert len(features) == len(labels), "特征和标签数量必须相同"
        
        self.indices = list(range(len(features)))
        
        # 如果指定了样本数限制，则只取前num_samples个
        if num_samples is not None and num_samples < len(self.indices):
            self.indices = self.indices[:num_samples]
    
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        index = self.indices[idx]
        return self.features[index], self.labels[index]

class RewardModel(nn.Module):
    """
    奖励模型，输出一个标量reward值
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

def train_reward_model(train_features, train_labels, val_features=None, val_labels=None, 
                       batch_size=64, epochs=50, lr=1e-4, hidden_dim=256, dropout_rate=0.2, 
                       early_stopping_patience=5, output_dir="reward_model_results", num_samples=None):
    """
    训练Pointwise奖励模型
    
    参数:
        train_features: 训练集特征
        train_labels: 训练集标签 (1表示正例，0表示负例)
        val_features: 验证集特征，如果为None则从训练集中划分
        val_labels: 验证集标签，如果为None则从训练集中划分
        batch_size: 批次大小
        epochs: 训练轮数
        lr: 学习率
        hidden_dim: 隐藏层维度
        dropout_rate: Dropout比率
        early_stopping_patience: 早停耐心值
        output_dir: 输出目录
        num_samples: 训练时使用的样本数量，如果为None则使用所有样本
    
    返回:
        训练好的模型
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    
    # 准备训练数据
    if val_features is None or val_labels is None:
        # 从训练集中划分验证集
        val_ratio = 0.1
        val_size = int(len(train_features) * val_ratio)
        
        val_features = train_features[-val_size:]
        val_labels = train_labels[-val_size:]
        
        train_features = train_features[:-val_size]
        train_labels = train_labels[:-val_size]
    
    # 创建数据集和数据加载器
    train_dataset = PointwiseDataset(train_features, train_labels, num_samples=num_samples)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    val_dataset = PointwiseDataset(val_features, val_labels, num_samples=num_samples // 10 if num_samples else None)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    
    # 创建模型
    input_dim = train_features.shape[1]
    model = RewardModel(input_dim, hidden_dim, dropout_rate).to(device)
    
    # 定义优化器
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    # 定义损失函数 (MSE损失)
    criterion = nn.MSELoss()
    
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
        
        for inputs, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]"):
            inputs, labels = inputs.to(device), labels.to(device)
            
            # 前向传播
            outputs = model(inputs)
            
            # 计算损失
            loss = criterion(outputs, labels)
            
            # 反向传播和优化
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * inputs.size(0)
        
        train_loss /= len(train_loader.dataset)
        train_losses.append(train_loss)
        
        # 验证阶段
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for inputs, labels in tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} [Val]"):
                inputs, labels = inputs.to(device), labels.to(device)
                
                # 前向传播
                outputs = model(inputs)
                
                # 计算损失
                loss = criterion(outputs, labels)
                
                val_loss += loss.item() * inputs.size(0)
                
                # 计算准确率 (预测值>0.5视为正例)
                predictions = (outputs > 0.5).float()
                val_correct += (predictions == labels).sum().item()
                val_total += inputs.size(0)
        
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
    
    # 确保数据类型为float32
    test_positive = test_positive.astype(np.float32)
    test_negative = test_negative.astype(np.float32)
    
    # 计算成对比较的准确率
    print("计算成对比较的准确率...")
    
    # 直接按索引配对，每个正例对应相同索引的负例
    indices = list(range(len(test_positive)))
    
    # 计算每对的奖励值
    pair_correct = 0
    
    for index in tqdm(indices):
        pos_reward = model(torch.FloatTensor(test_positive[index:index+1]).to(device)).item()
        neg_reward = model(torch.FloatTensor(test_negative[index:index+1]).to(device)).item()
        
        if pos_reward > neg_reward:
            pair_correct += 1
    
    pair_accuracy = pair_correct / len(indices)
    
    print(f"成对比较准确率: {pair_accuracy:.4f} (基于{len(indices)}对样本)")
    
    # 将成对比较结果保存到评估结果文件
    os.makedirs(output_dir, exist_ok=True)
    with open(f'{output_dir}/evaluation_results.txt', 'w') as f:
        f.write(f"成对比较准确率: {pair_accuracy:.4f} (基于{len(indices)}对样本)\n")
    
    return {
        'pair_accuracy': pair_accuracy
    }

def evaluate_best_of_n(model, test_features, scores=None, output_dir="best_of_n_results"):
    """
    评估模型在多响应数据上的准确率，只计算 top1 的准确率
    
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
    
    # 确保数据类型为float32
    test_features = test_features.astype(np.float32)
    
    # 如果没有提供scores，则假设所有样本的第一个响应是正例，其余是负例
    if scores is None:
        print("未提供scores，假设每个样本的第一个响应是正例，其余是负例")
        scores = np.zeros((n_samples, n_responses), dtype=int)
        scores[:, 0] = 1
    else:
        print(f"使用提供的scores，形状: {scores.shape}")
    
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
    
    # 只评估 top1 的准确率
    print("评估 top1 准确率...")
    
    correct_count = 0
    for i in range(n_samples):
        # 获取该样本的所有响应的奖励值和正确标签
        sample_rewards = all_rewards[i]
        sample_scores = scores[i]
        
        # 找到奖励值最高的响应的索引
        top_idx = np.argmax(sample_rewards)
        
        # 检查该响应是否为正例
        if sample_scores[top_idx] == 1:
            correct_count += 1
    
    accuracy = correct_count / n_samples
    
    # 记录结果
    results = {
        'top1_accuracy': {
            'accuracy': accuracy,
            'correct_count': correct_count,
            'total_count': n_samples
        }
    }
    
    # 保存准确率结果
    with open(f'{output_dir}/top1_accuracy_results.txt', 'w') as f:
        f.write("Top1 准确率评估\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Top1 准确率: {accuracy:.4f}\n")
        f.write(f"正确数量: {correct_count} / {n_samples}\n")
    
    print(f"Top1 准确率: {accuracy:.4f} (正确: {correct_count}/{n_samples})")
    print(f"评估结果已保存到 '{output_dir}/top1_accuracy_results.txt'")
    
    return results

def main():
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='训练Pointwise奖励模型')
    parser.add_argument('--train_size', type=float, default=10.0, 
                        help='训练样本数量，单位为k (千)。例如：10表示10k个数据，0.1表示100个数据，-1表示使用全部数据。')
    parser.add_argument('--batch_size', type=int, default=128, 
                        help='训练批次大小')
    parser.add_argument('--epochs', type=int, default=100, 
                        help='训练轮数')
    parser.add_argument('--lr', type=float, default=1e-4, 
                        help='学习率')
    parser.add_argument('--hidden_dim', type=int, default=512, 
                        help='隐藏层维度')
    parser.add_argument('--dropout', type=float, default=0.0, 
                        help='Dropout比率')
    args = parser.parse_args()
    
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
    
    output_dir = f"pointwise_model_results_{sample_size_str}"
    best_of_n_dir = f"pointwise_best_of_n_results_{sample_size_str}"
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
        f.write(f"训练时间: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # 加载特征
    print("加载特征文件...")
    
    # 加载合并的特征文件
    test_features = np.load("/nobackup2/taoleitian/rm/embeddings/sft/qwen_math_sft_100k/test_2k.npy")
    train_features = np.load("/nobackup2/taoleitian/rm/embeddings/sft/qwen_math_sft_100k/train_100k.npy")
    print(f"测试集特征形状: {test_features.shape}")
    print(f"训练集特征形状: {train_features.shape}")
    
    # 加载多响应测试特征（用于best-of-n评估）
    multi_response_features_file = '/nobackup2/taoleitian/rm/embeddings/sft/qwen_math_sft_100k/multiple/math_code_embeddings.npy'
    multi_response_scores_file = '/nobackup2/taoleitian/rm/embeddings/sft/qwen_math_sft_100k/multiple/math_code_scores.npy'
    
    multi_response_features = np.load(multi_response_features_file)
    multi_response_scores = np.load(multi_response_scores_file)
    
    print(f"多响应测试特征形状: {multi_response_features.shape}")
    print(f"多响应测试分数形状: {multi_response_scores.shape}")
    
    # 从合并特征中分离正例和负例
    # 新格式: (样本数, 正/负例, 层数, 特征维度)，其中正例在索引0，负例在索引1
    test_positive_features = test_features[:, 0, :, :]  # 提取所有测试集正例
    test_negative_features = test_features[:, 1, :, :]  # 提取所有测试集负例
    
    train_positive_features = train_features[:, 0, :, :]  # 提取所有训练集正例
    train_negative_features = train_features[:, 1, :, :]  # 提取所有训练集负例
    
    # 获取最后一层特征
    last_layer_idx = -1
    
    test_positive_last_layer = test_positive_features[:, last_layer_idx, :]
    test_negative_last_layer = test_negative_features[:, last_layer_idx, :]
    train_positive_last_layer = train_positive_features[:, last_layer_idx, :]
    train_negative_last_layer = train_negative_features[:, last_layer_idx, :]
    
    print(f"使用最后一层(第{last_layer_idx}层)特征进行计算")
    
    # 准备Pointwise训练数据
    # 将正例和负例合并，并创建对应的标签
    train_features_combined = np.vstack([train_positive_last_layer, train_negative_last_layer])
    train_labels = np.concatenate([np.ones(len(train_positive_last_layer)), np.zeros(len(train_negative_last_layer))])
    
    # 确保数据类型为float32
    train_features_combined = train_features_combined.astype(np.float32)
    train_labels = train_labels.astype(np.float32)
    
    # 随机打乱数据
    shuffle_indices = np.random.permutation(len(train_features_combined))
    train_features_combined = train_features_combined[shuffle_indices]
    train_labels = train_labels[shuffle_indices]
    
    # 根据train_sample_size选择训练样本数量
    if train_sample_size > 0:
        # 将k转换为实际样本数
        sample_count = int(train_sample_size * 1000)
        # 确保不超过可用样本数
        sample_count = min(sample_count, len(train_features_combined))
        
        # 随机选择样本
        train_features_combined = train_features_combined[:sample_count]
        train_labels = train_labels[:sample_count]
        
        print(f"随机选择{train_sample_size}k个样本进行训练 (实际样本数: {sample_count})")
    else:
        print(f"使用全部训练样本: {len(train_features_combined)}个")
    
    # 训练奖励模型
    print("\n开始训练Pointwise奖励模型...")
    model = train_reward_model(
        train_features_combined, 
        train_labels,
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
    best_of_n_results = evaluate_best_of_n(model, multi_response_features_last_layer, scores=multi_response_scores, output_dir=best_of_n_dir)
    
    # 打印最终结果
    print("\n最终结果:")
    print(f"奖励模型成对比较准确率: {bt_results['pair_accuracy']:.4f}")
    
    # 打印Top1的准确率结果
    top1_accuracy = best_of_n_results['top1_accuracy']['accuracy']
    print(f"Top1准确率: {top1_accuracy:.4f}")

if __name__ == "__main__":
    main() 