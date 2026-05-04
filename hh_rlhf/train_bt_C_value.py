import os
os.environ['HF_HOME'] = "/nobackup2/taoleitian/HF"
os.environ['CUDA_VISIBLE_DEVICES'] = "3"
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
import json # Added for JSON output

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
        self.model = nn.Sequential(
            #nn.Linear(input_dim, hidden_dim),
            #nn.ReLU(),
            #nn.Linear(hidden_dim, hidden_dim // 2),
            #nn.ReLU(),
            nn.Linear(input_dim, 1)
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
    
    return model, best_val_loss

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

def main():
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='训练Bradley-Terry奖励模型')
    parser.add_argument('--train_size', type=float, default=10.0, 
                        help='训练样本数量，单位为k (千)。例如：10表示10k个数据，0.1表示100个数据，-1表示使用全部数据。')
    parser.add_argument('--batch_size', type=int, default=8, 
                        help='训练批次大小')
    parser.add_argument('--epochs', type=int, default=10, 
                        help='训练轮数')
    parser.add_argument('--lr', type=float, default=1e-4, 
                        help='学习率')
    parser.add_argument('--hidden_dim', type=int, default=512, 
                        help='隐藏层维度')
    parser.add_argument('--dropout', type=float, default=0.0, 
                        help='Dropout比率')
    parser.add_argument('--seed', type=int, default=3,
                        help='随机种子，用于确保实验可重复性')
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
    os.makedirs(output_dir, exist_ok=True)
    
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
    #train_features = np.load("/nobackup2/taoleitian/rm/vae_results/hh_rlhf/llama_sft_10k/reconstructed_train_features.npy").astype(np.float32)
    # train_features = np.load("/nobackup2/taoleitian/neurips/embeddings/hh_rlhf/llama_instruct_10k/train_10k.npy").astype(np.float32)
    train_features = np.load("/nobackup2/taoleitian/neurips/embeddings/hh_rlhf/rm/llama_instruct_10k/train_10k.npy").astype(np.float32)
    #train_features = np.load("/nobackup2/taoleitian/rm/vae_results/hh_rlhf/llama_sft_10k/seeds_samples/10k_4.npy").astype(np.float32)
    test_features = np.load("/nobackup2/taoleitian/neurips/embeddings/hh_rlhf/llama_instruct_10k/test.npy").astype(np.float32)
    #train_features = np.load("/nobackup2/taoleitian/rm/embeddings/qwen_instruct/train_100k.npy")
    print(f"测试集特征形状: {test_features.shape}")
    print(f"训练集特征形状: {train_features.shape}")
    
    # Load multi-response features but not rewards
    multi_response_features_file = '/nobackup2/taoleitian/neurips/embeddings/hh_rlhf/rm/llama_instruct_10k/multi_response/multi_response_embeddings.npy'
    # multi_response_rewards_file = '/nobackup2/taoleitian/neurips/embeddings/hh_rlhf/rm/llama_instruct_10k/multi_response/multi_response_rewards.npy'
    
    multi_response_features = np.load(multi_response_features_file)
    # multi_response_rewards = np.load(multi_response_rewards_file)
    
    print(f"多响应测试特征形状: {multi_response_features.shape}")
    # print(f"多响应测试golden rewards形状: {multi_response_rewards.shape}")
    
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
    
    # Determine the number of training samples N and feature dimension d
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
        
        N_train_pairs = sample_count
        print(f"随机选择{train_sample_size}k个样本进行训练 (实际样本数: {N_train_pairs})")
    else:
        N_train_pairs = train_positive_features.shape[0]
        print(f"使用全部训练样本: {N_train_pairs}个")

    # 获取特征维度 d (在处理层数之后获取)
    if len(train_positive_features.shape) == 3: # (样本数, 层数, 特征维度)
        d_features = train_positive_features.shape[2]
    elif len(train_positive_features.shape) == 2: # (样本数, 特征维度)
        d_features = train_positive_features.shape[1]
    else:
        raise ValueError(f"无法确定特征维度: {train_positive_features.shape}")
    print(f"特征维度 d: {d_features}")
        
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
    model, best_val_loss = train_reward_model(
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
    
    # 计算常数 C
    print("\n计算泛化误差界限常数 C...")
    pair_accuracy = bt_results['pair_accuracy']
    E_pair = 1.0 - pair_accuracy
    delta = 0.05  # Confidence parameter
    
    # Use the determined N_train_pairs and d_features
    if N_train_pairs > 0:
        C = E_pair / np.sqrt((d_features + np.log(1 / delta)) / N_train_pairs)
        print(f"  使用参数:")
        print(f"    测试集准确率 (pair_accuracy): {pair_accuracy:.4f}")
        print(f"    泛化误差估计 (E_pair): {E_pair:.4f}")
        print(f"    训练对数 (N): {N_train_pairs}")
        print(f"    特征维度 (d): {d_features}")
        print(f"    置信度参数 (delta): {delta}")
        print(f"  计算得到的常数 C: {C:.4f}")
    else:
        print("  无法计算 C，因为训练样本数 N 为 0。")
    
    # 打印最终结果
    print("\n最终结果:")
    
    # 计算选中样本的余弦相似度
    def cosine_similarity(x1, x2):
        # 计算余弦相似度
        dot_product = np.sum(x1 * x2, axis=1)
        norm1 = np.sqrt(np.sum(x1 * x1, axis=1))
        norm2 = np.sqrt(np.sum(x2 * x2, axis=1))
        return dot_product / (norm1 * norm2)
    
    # 获取最后一层特征
    if len(train_positive_features.shape) == 3:  # 形状为 (样本数, 层数, 特征维度)
        train_positive_last_layer = train_positive_features[:, -1, :]
        train_negative_last_layer = train_negative_features[:, -1, :]
    else:  # 形状为 (样本数, 特征维度)
        train_positive_last_layer = train_positive_features
        train_negative_last_layer = train_negative_features
    
    
    print(f"奖励模型成对比较准确率: {bt_results['pair_accuracy']:.4f}")
    
    # Prepare results for JSON output
    results_dict = {
        'pair_accuracy': bt_results.get('pair_accuracy', None),
        'best_val_loss': best_val_loss if 'best_val_loss' in locals() else None,
        'N_train_pairs': N_train_pairs if 'N_train_pairs' in locals() else None,
        'd_features': d_features if 'd_features' in locals() else None,
        'seed': args.seed,
        'train_size_k': args.train_size,
        'final_C': C if 'C' in locals() and N_train_pairs > 0 else None # Include C if calculated
    }

    # Print results as JSON string (ensure this is the last print statement for easy parsing)
    print("\n---JSON_RESULTS_START---")
    print(json.dumps(results_dict))
    print("---JSON_RESULTS_END---")

if __name__ == "__main__":
    main() 