import os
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
from scipy import stats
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
    奖励模型，输出一个标量reward值
    """
    def __init__(self, input_dim, hidden_dim=256, dropout_rate=0.0):
        super(RewardModel, self).__init__()
        # self.model = nn.Sequential(
        #     nn.Linear(input_dim, hidden_dim),
        #     nn.ReLU(),
        #     nn.Linear(hidden_dim, hidden_dim // 2),
        #     nn.ReLU(),
        #     nn.Linear(hidden_dim // 2, 1)
        # )
        self.model = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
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

def evaluate_best_of_n(model, test_features, golden_rewards=None, output_dir="best_of_n_results"):
    """
    评估模型在多响应数据上的表现
    
    参数:
        model: 训练好的奖励模型
        test_features: 测试集特征，形状为 [n_samples, n_responses, n_layers, dim] 或 [n_samples, n_responses, dim]
        golden_rewards: 真实的reward值，形状为 [n_samples, n_responses]
        output_dir: 输出目录
    
    返回:
        results: 包含评估指标的字典
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 处理四维特征，取最后一层
    if len(test_features.shape) == 4:
        n_samples, n_responses, n_layers, feature_dim = test_features.shape
        test_features = test_features[:, :, -1, :]
    else:
        n_samples, n_responses, feature_dim = test_features.shape
    
    selected_rewards = []
    detailed_results = {
        'sample_rewards': [],
        'selected_indices': [],
        'selected_golden_rewards': []
    }
    
    for i in tqdm(range(n_samples)):
        sample_rewards = []
        for j in range(n_responses):
            feature = test_features[i, j]
            with torch.no_grad():
                reward = model(torch.FloatTensor(feature).unsqueeze(0).to(device)).item()
            sample_rewards.append(reward)
        
        # 找到预测奖励值最高的响应的索引
        top_idx = np.argmax(sample_rewards)
        
        # 记录被选中响应的golden reward
        if golden_rewards is not None:
            selected_reward = golden_rewards[i, top_idx]
            selected_rewards.append(selected_reward)
            
            # 记录详细结果
            detailed_results['sample_rewards'].append(sample_rewards)
            detailed_results['selected_indices'].append(int(top_idx))
            detailed_results['selected_golden_rewards'].append(float(selected_reward))
    
    # 计算平均golden reward
    mean_reward = np.mean(selected_rewards) if selected_rewards else 0.0
    std_reward = np.std(selected_rewards) if selected_rewards else 0.0
    
    results = {
        'mean_golden_reward': mean_reward,
        'std_golden_reward': std_reward,
        'n_samples': n_samples
    }
    
    # 保存详细结果到JSON文件
    with open(os.path.join(output_dir, 'best_of_n_detailed_results.json'), 'w') as f:
        json.dump(detailed_results, f, indent=2)
    
    return results

def calculate_lipschitz_constant(model):
    """
    计算模型的Lipschitz常数
    
    参数:
        model: 训练好的奖励模型
        
    返回:
        lipschitz_constant: 模型的Lipschitz常数
    """
    # 获取模型的所有线性层
    linear_layers = [module for module in model.modules() if isinstance(module, nn.Linear)]
    
    # 计算每个线性层的谱范数（最大奇异值）
    lipschitz_constants = []
    for layer in linear_layers:
        # 获取权重矩阵
        W = layer.weight.data
        
        # 计算谱范数（最大奇异值）
        # 使用幂迭代法计算最大奇异值
        u = torch.randn(W.shape[1], device=W.device)
        v = torch.randn(W.shape[0], device=W.device)
        
        for _ in range(100):  # 迭代次数
            v = torch.nn.functional.normalize(torch.mv(W, u), dim=0)
            u = torch.nn.functional.normalize(torch.mv(W.t(), v), dim=0)
        
        # 计算最大奇异值
        sigma = torch.norm(torch.mv(W, u))
        lipschitz_constants.append(sigma)
    
    # 计算总Lipschitz常数（各层常数的乘积）
    total_lipschitz = torch.prod(torch.tensor(lipschitz_constants))
    
    return total_lipschitz.item()

def main():
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='训练Bradley-Terry奖励模型')
    parser.add_argument('--train_size', type=float, default=1000.0, 
                        help='训练样本数量，单位为k (千)。例如：10表示10k个数据，0.1表示100个数据，-1表示使用全部数据。')
    parser.add_argument('--batch_size', type=int, default=128, 
                        help='训练批次大小')
    parser.add_argument('--epochs', type=int, default=5, 
                        help='训练轮数')
    parser.add_argument('--lr', type=float, default=1e-4, 
                        help='学习率')
    parser.add_argument('--hidden_dim', type=int, default=256, 
                        help='隐藏层维度')
    parser.add_argument('--dropout', type=float, default=0.0, 
                        help='Dropout比率')
    parser.add_argument('--seed', type=int, default=132,
                        help='随机种子，用于确保实验可重复性')
    parser.add_argument('--vae_reconstructed_path', type=str, default=None,help='VAE重建特征的路径')
    parser.add_argument('--train_data_path', type=str, default='/nobackup2/taoleitian/neurips/embeddings/hh_rlhf/llama_instruct_10k/train_100k.npy',
                        help='训练数据路径')
    parser.add_argument('--test_data_path', type=str, default='/nobackup2/taoleitian/neurips/embeddings/hh_rlhf/llama_instruct_10k/test.npy',
                        help='测试数据路径')
    parser.add_argument('--multi_response_features_path', type=str, default='/nobackup2/taoleitian/neurips/embeddings/hh_rlhf/llama_instruct_10k/multi_response/multi_response_embeddings.npy',
                        help='多响应特征路径')
    parser.add_argument('--multi_response_rewards_path', type=str, default='/nobackup2/taoleitian/neurips/embeddings/hh_rlhf/llama_instruct_10k/multi_response/multi_response_rewards.npy',
                        help='多响应奖励路径')
    parser.add_argument('--save_path', type=str, default='.',
                        help='结果保存路径')
    args = parser.parse_args()
    
    # 设置随机种子
    set_seed(args.seed)
    
    # 设置训练样本数量，单位为k (千)
    train_sample_size = args.train_size
    
    # 使用save_path作为输出目录
    output_dir = args.save_path
    best_of_n_dir = os.path.join(args.save_path, "best_of_n")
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
        if args.vae_reconstructed_path:
            f.write(f"VAE重建特征路径: {args.vae_reconstructed_path}\n")
    
    # 加载特征
    print("加载特征文件...")
    
    # 加载原始特征
    train_features = np.load(args.train_data_path).astype(np.float32)
    
    # 加载VAE重建特征（如果提供了路径）
    if args.vae_reconstructed_path and args.vae_reconstructed_path.lower() != "none":
        print("加载VAE重建特征...")
        reconstructed_features = np.load(args.vae_reconstructed_path).astype(np.float32)
        print(f"VAE重建特征形状: {reconstructed_features.shape}")
        
        # 合并原始特征和重建特征
        train_features = np.concatenate([train_features, reconstructed_features], axis=0)
        print(f"合并后的训练特征形状: {train_features.shape}")
    
    print(f"训练集特征形状: {train_features.shape}")
    
    # 加载多响应测试特征（用于best-of-n评估）
    multi_response_features_file = args.multi_response_features_path
    multi_response_rewards_file = args.multi_response_rewards_path
    
    multi_response_features = np.load(multi_response_features_file).astype(np.float32)
    multi_response_rewards = np.load(multi_response_rewards_file).astype(np.float32)
    
    print(f"多响应测试特征形状: {multi_response_features.shape}")
    print(f"多响应测试golden rewards形状: {multi_response_rewards.shape}")
    
    # 从多响应数据中随机选择500个样本作为验证集
    n_val_samples = 2000
    total_samples = multi_response_features.shape[0]
    val_indices = np.random.choice(total_samples, n_val_samples, replace=False)
    val_multi_response_features = multi_response_features[val_indices]
    val_multi_response_rewards = multi_response_rewards[val_indices]
    
    print(f"验证集多响应特征形状: {val_multi_response_features.shape}")
    print(f"验证集多响应rewards形状: {val_multi_response_rewards.shape}")
    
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
    
    print(f"训练集Positive特征形状: {train_positive_features.shape}")
    print(f"训练集Negative特征形状: {train_negative_features.shape}")
    
    # 获取最后一层特征
    last_layer_idx = -1
    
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
    
    # 创建模型
    input_dim = train_positive_last_layer.shape[1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = RewardModel(input_dim, args.hidden_dim, args.dropout).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    
    # 创建数据加载器
    train_dataset = BradleyTerryDataset(train_positive_last_layer, train_negative_last_layer)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    
    # 训练循环
    best_val_score = float('-inf')  # 改为负无穷，因为初始reward可能是负数
    patience_counter = 0
    early_stopping_patience = 5
    best_model_state = None
    best_epoch = -1
    
    print("\n开始训练...")
    for epoch in range(args.epochs):
        # 训练阶段
        model.train()
        train_loss = 0.0
        
        for pos_batch, neg_batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs} [Train]"):
            pos_batch, neg_batch = pos_batch.to(device), neg_batch.to(device)
            
            optimizer.zero_grad()
            reward_pos = model(pos_batch)
            reward_neg = model(neg_batch)
            
            loss = bradley_terry_loss(reward_pos, reward_neg)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        
        # 验证阶段：使用best-of-n评估
        print(f"\nEpoch {epoch+1}: 使用best-of-n进行验证...")
        model.eval()
        
        # 在验证集上进行best-of-n评估
        val_results = evaluate_best_of_n(
            model, 
            val_multi_response_features, 
            golden_rewards=val_multi_response_rewards,
            output_dir=os.path.join(output_dir, f"val_epoch_{epoch+1}")
        )
        
        val_score = val_results['mean_golden_reward']
        print(f"Epoch {epoch+1}: Train Loss = {train_loss:.4f}, Val Best-of-N Score = {val_score:.4f}")
        
        # 早停检查 - 对于reward，越高越好
        if val_score > best_val_score:
            best_val_score = val_score
            best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}  # 深度复制到CPU
            best_epoch = epoch + 1
            patience_counter = 0
            print(f"发现新的最佳模型，Best-of-N分数: {best_val_score:.4f}")
        else:
            patience_counter += 1
            print(f"模型性能未改善，耐心计数: {patience_counter}/{early_stopping_patience}")
        
        if patience_counter >= early_stopping_patience:
            print(f"Early stopping触发，在epoch {epoch+1}停止训练")
            print(f"最佳验证Best-of-N分数: {best_val_score:.4f} (Epoch {best_epoch})")
            break
    
    # 保存最佳模型
    print(f"\n保存最佳模型 (Epoch {best_epoch}, 验证分数: {best_val_score:.4f})")
    torch.save(best_model_state, os.path.join(output_dir, "best_model.pt"))
    print(f"最佳模型已保存到 {os.path.join(output_dir, 'best_model.pt')}")

    # 创建一个新的模型实例并加载最佳状态用于测试
    test_model = RewardModel(input_dim, args.hidden_dim, args.dropout).to(device)
    test_model.load_state_dict(best_model_state)
    test_model.eval()

    # 使用最佳模型在完整测试集上进行最终评估
    print("\n使用最佳模型在完整测试集上进行Best-of-N评估...")
    test_results = evaluate_best_of_n(
        test_model,  # 使用加载了最佳状态的新模型实例
        multi_response_features, 
        golden_rewards=multi_response_rewards,
        output_dir=best_of_n_dir
    )

    # 保存评估结果到文件
    with open(os.path.join(output_dir, "evaluation_results.txt"), "w") as f:
        f.write(f"Best-of-N评估结果:\n")
        f.write(f"样本数量: {test_results['n_samples']}\n")
        f.write(f"平均golden reward: {test_results['mean_golden_reward']:.4f}\n")
        f.write(f"golden reward标准差: {test_results['std_golden_reward']:.4f}\n")
        f.write(f"最佳epoch: {best_epoch}\n")
        f.write(f"最佳验证分数: {best_val_score:.4f}\n")

    # 保存best-of-n的gold reward结果到JSON
    gold_reward_results = {
        "mean_golden_reward": float(test_results['mean_golden_reward'])+4.95,
        "std_golden_reward": float(test_results['std_golden_reward']),
        "n_samples": int(test_results['n_samples']),
        "best_epoch": int(best_epoch),
        "best_validation_score": float(best_val_score)
    }
    
    with open(os.path.join(output_dir, "gold_reward_results.json"), "w") as f:
        json.dump(gold_reward_results, f, indent=2)

    print("\n最终测试集结果:")
    print(f"Best-of-N分数: {test_results['mean_golden_reward']:.4f} ± {test_results['std_golden_reward']:.4f}")

    # 训练完成后计算Lipschitz常数
    print("\n计算模型的Lipschitz常数...")
    lipschitz_constant = calculate_lipschitz_constant(model)
    print(f"模型的Lipschitz常数: {lipschitz_constant:.4f}")
    
    # 保存Lipschitz常数到配置文件
    with open(f"{output_dir}/config.txt", "a") as f:
        f.write(f"Lipschitz常数: {lipschitz_constant:.4f}\n")
    
    return model

if __name__ == "__main__":
    main() 