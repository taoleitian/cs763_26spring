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
                       batch_size=64, epochs=50, lr=1e-4, hidden_dim=256, dropout_rate=0.2, 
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
    评估best-of-n的准确率
    
    参数:
        model: 训练好的奖励模型
        test_features: 测试集特征，形状为 [n_samples, n_responses, dim]
        scores: 分数数组，形状为 [n_samples, n_responses]，值为0或1，表示每个响应是否为正例
        output_dir: 输出目录
    
    返回:
        results: 包含各种评估指标的字典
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
    
    # 评估不同的n值（best-of-n）
    n_values = list(range(1, n_responses + 1))
    results = {}
    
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
    
    # 评估不同的n值
    for n in n_values:
        print(f"评估 best-of-{n}...")
        
        correct_count = 0
        for i in range(n_samples):
            # 获取该样本的所有响应的奖励值和正确标签
            sample_rewards = all_rewards[i]
            sample_scores = scores[i]
            
            # 将奖励值和分数配对
            reward_score_pairs = list(zip(sample_rewards, sample_scores))
            
            # 按奖励值排序（降序）
            sorted_pairs = sorted(reward_score_pairs, key=lambda x: x[0], reverse=True)
            
            # 取前n个响应
            top_n = sorted_pairs[:n]
            
            # 如果前n个中有正例，则认为是正确的
            if any(score == 1 for _, score in top_n):
                correct_count += 1
        
        accuracy = correct_count / n_samples
        
        # 记录结果
        results[f'best_of_{n}'] = {
            'accuracy': accuracy,
            'correct_count': correct_count,
            'total_count': n_samples
        }
    
    # 绘制best-of-n准确率曲线
    plt.figure(figsize=(10, 6))
    accuracies = [results[f'best_of_{n}']['accuracy'] for n in n_values]
    
    plt.plot(n_values, accuracies, marker='o', linestyle='-')
    plt.title('Best-of-N 准确率')
    plt.xlabel('N')
    plt.ylabel('准确率')
    plt.grid(True)
    plt.xticks(n_values)
    plt.ylim([0, 1.05])
    plt.tight_layout()
    plt.savefig(f'{output_dir}/best_of_n_accuracy.png', dpi=300)
    
    # 保存准确率结果
    with open(f'{output_dir}/best_of_n_results.txt', 'w') as f:
        f.write("Best-of-N 准确率评估\n")
        f.write("=" * 50 + "\n\n")
        
        for n in n_values:
            result = results[f'best_of_{n}']
            f.write(f"Best-of-{n}:\n")
            f.write(f"  准确率: {result['accuracy']:.4f}\n")
            f.write(f"  正确数量: {result['correct_count']} / {result['total_count']}\n\n")
    
    print(f"Best-of-N 评估结果已保存到 '{output_dir}/best_of_n_results.txt'")
    
    return results

def main():
    # 创建输出目录
    output_dir = "reward_model_results"
    best_of_n_dir = "best_of_n_results"
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(best_of_n_dir, exist_ok=True)
    
    # 加载特征
    print("加载特征文件...")
    
    # 加载合并的特征文件
    test_features = np.load("/nobackup2/taoleitian/rm/embeddings/qwen_instruct/test_2K_MathQwen25.npy")
    train_features = np.load("/nobackup2/taoleitian/rm/embeddings/qwen_instruct/train_10K_AceMath.npy")
    #train_features = np.load("/nobackup2/taoleitian/rm/embeddings/qwen_instruct/train_100k.npy")
    print(f"测试集特征形状: {test_features.shape}")
    print(f"训练集特征形状: {train_features.shape}")
    
    # 加载多响应测试特征（用于best-of-n评估）
    multi_response_features_file = '/nobackup2/taoleitian/rm/embeddings/qwen_multi_step/math_code_embeddings.npy'
    multi_response_scores_file = '/nobackup2/taoleitian/rm/embeddings/qwen_multi_step/math_code_scores.npy'
    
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
    
    print(f"测试集Positive特征形状: {test_positive_features.shape}")
    print(f"测试集Negative特征形状: {test_negative_features.shape}")
    print(f"训练集Positive特征形状: {train_positive_features.shape}")
    print(f"训练集Negative特征形状: {train_negative_features.shape}")
    
    # 获取最后一层特征
    last_layer_idx = -1
    
    test_positive_last_layer = test_positive_features[:, last_layer_idx, :]
    test_negative_last_layer = test_negative_features[:, last_layer_idx, :]
    train_positive_last_layer = train_positive_features[:, last_layer_idx, :]
    train_negative_last_layer = train_negative_features[:, last_layer_idx, :]
    
    print(f"使用最后一层(第{last_layer_idx}层)特征进行计算")
    
    # 训练奖励模型
    print("\n开始训练Bradley-Terry奖励模型...")
    model = train_reward_model(
        train_positive_last_layer, 
        train_negative_last_layer,
        batch_size=128,
        epochs=100,
        lr=1e-4,
        hidden_dim=512,
        dropout_rate=0.,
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
    
    # 打印Best-of-N的最佳结果
    best_n = max(best_of_n_results.items(), key=lambda x: x[1]['accuracy'])[0]
    best_accuracy = best_of_n_results[best_n]['accuracy']
    print(f"Best-of-N最佳配置: {best_n}")
    print(f"Best-of-N最佳准确率: {best_accuracy:.4f}")

if __name__ == "__main__":
    main() 